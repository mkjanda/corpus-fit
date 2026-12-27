"""Bottleneck autoencoder that maps 1500-d chunk embeddings onto a 256-d manifold.

Architecture (README):

    encoder:  1500 → 1024 → 512 → 256
    decoder:   256 →  512 → 1024 → 1500   (used only while training)

Training minimises reconstruction loss: the mean squared error between each
original 1500-d vector and the vector the decoder rebuilds from the 256-d
bottleneck. After training the decoder is discarded. Only the encoder is kept,
and that encoder is what later projects stored chunk vectors (and, at query
time, question vectors) onto the 256-d nonlinear manifold.

The hidden layers use ReLU, so the map from 1500-d to 256-d is nonlinear.
A linear projection of the same rank would be ordinary PCA; the extra hidden
layers let nearby document embeddings stay nearby even when the collection
does not lie on a flat subspace.

CPU training and projection use NumPy. When a usable CUDA device is present,
the same steps run on that GPU through Torch or CuPy. Saved encoder files
stay NumPy ``.npz`` archives so a collection trained on one device still
loads on the other.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from corpusfit import EMBEDDING_DIM, HIDDEN_DIMS, MANIFOLD_DIM
from corpusfit.device import as_numpy, device_of, resolve_compute, select_device


def hidden_dims_for_input(input_dim: int) -> tuple[int, ...]:
    """Choose two ReLU hidden layer widths bridging ``input_dim`` to 256-d.

    Preserves the README's ``(1024, 512)`` widths for 1500-d and larger inputs
    (including 2048-d Voyage embeddings) and narrows monotonically for 1024-d
    (``768 -> 512``) and smaller Matryoshka widths.
    """
    if input_dim < 1:
        raise ValueError(f"input_dim must be positive; got {input_dim}")
    if input_dim > 1024:
        return HIDDEN_DIMS
    if input_dim == 1024:
        return (768, 512)
    if input_dim > 512:
        return (max(512, (input_dim * 3) // 4), 512)
    if input_dim > MANIFOLD_DIM:
        first = max(MANIFOLD_DIM, (input_dim * 3) // 4)
        second = max(MANIFOLD_DIM, (input_dim * 5) // 8)
        return (first, second)
    return (MANIFOLD_DIM, MANIFOLD_DIM)


def _relu(x: np.ndarray) -> np.ndarray:
    """Rectified linear unit: keep positive values, zero the rest.

    ReLU is the nonlinearity that makes the bottleneck a manifold rather than
    a linear subspace. It is applied after every layer except the final
    reconstruction layer, which must be free to reproduce signed embedding
    coordinates.
    """
    return np.maximum(x, 0.0)


def _relu_grad(x: np.ndarray) -> np.ndarray:
    """Derivative of ReLU with respect to its pre-activation.

    The gradient is 1 where the pre-activation was positive and 0 otherwise.
    Backpropagation multiplies the incoming gradient by this mask.
    """
    return (x > 0).astype(x.dtype)


class Autoencoder:
    """Feed-forward bottleneck autoencoder for one collection's embeddings.

    Layer widths are fixed by the package constants:

        1500 → 1024 → 512 → 256 → 512 → 1024 → 1500

    ``bottleneck_index`` is 3, meaning the first three weight matrices are
    the encoder (they produce the 256-d code) and the remaining three are
    the decoder (they rebuild 1500-d from that code).
    """

    def __init__(
        self,
        rng: np.random.Generator | None = None,
        device: str | None = None,
        *,
        input_dim: int = EMBEDDING_DIM,
        hidden_dims: Sequence[int] | None = None,
    ) -> None:
        # A fixed default seed keeps skeleton /train runs reproducible. Callers
        # that want a different initialisation can pass their own generator.
        rng = rng or np.random.default_rng(0)
        self.compute = resolve_compute(force=device)
        self.device = self.compute.device
        self.last_compute_device = self.device
        if int(input_dim) < 1:
            raise ValueError(f"input_dim must be positive; got {input_dim}")
        self.input_dim = int(input_dim)
        self.hidden_dims = tuple(
            int(width)
            for width in (
                hidden_dims
                if hidden_dims is not None
                else hidden_dims_for_input(self.input_dim)
            )
        )

        # Full stack used during training. After discard_decoder() only the
        # encoder layers remain meaningful.
        dims = [
            self.input_dim,
            *self.hidden_dims,
            MANIFOLD_DIM,
            *reversed(self.hidden_dims),
            self.input_dim,
        ]
        self.weights: list = []
        self.biases: list = []
        for fan_in, fan_out in zip(dims, dims[1:]):
            # He initialisation: variance 2/fan_in is the usual choice when the
            # following activation is ReLU, and it also works for the linear
            # output layer at this scale.
            scale = np.sqrt(2.0 / fan_in)
            self.weights.append(self.compute.from_numpy(rng.normal(0.0, scale, size=(fan_in, fan_out))))
            self.biases.append(self.compute.from_numpy(np.zeros(fan_out, dtype=np.float64)))

        # Encoder layers are indices 0..bottleneck_index-1.
        self.bottleneck_index = len(self.hidden_dims) + 1
        self.decoder_discarded = False

    @property
    def encoder_dims(self) -> tuple[int, ...]:
        """Layer widths from full embedding dimension through the 256-d bottleneck."""
        return (self.input_dim, *self.hidden_dims, MANIFOLD_DIM)

    @property
    def parameter_device(self) -> str:
        """Device that currently holds the first live weight matrix."""
        for weight in self.weights:
            if weight is not None:
                return device_of(weight)
        return self.device

    def numpy_weights(self) -> list[np.ndarray | None]:
        """Host copies of every live weight matrix."""
        return [None if weight is None else as_numpy(weight) for weight in self.weights]

    def numpy_biases(self) -> list[np.ndarray | None]:
        """Host copies of every live bias vector."""
        return [None if bias is None else as_numpy(bias) for bias in self.biases]

    def _require_decoder(self) -> None:
        """Refuse reconstruction after the decoder weights have been dropped."""
        if self.decoder_discarded:
            raise RuntimeError(
                "decoder was discarded after training; only encode() is available"
            )

    def _layer(self, index: int):
        """Return one weight matrix and bias, or raise if that layer is gone."""
        weight = self.weights[index]
        bias = self.biases[index]
        if weight is None or bias is None:
            raise RuntimeError(f"layer {index} is no longer available")
        return weight, bias

    def _place(self, array: np.ndarray):
        return self.compute.from_numpy(np.asarray(array, dtype=np.float64))

    def _forward(self, x) -> tuple[list, list]:
        """Run the full autoencoder and keep every activation for backprop.

        Returns ``(activations, preacts)``:

        - ``activations[0]`` is the input batch.
        - ``activations[i+1]`` is the output of layer ``i``.
        - ``preacts[i]`` is the affine result ``hidden @ W + b`` before ReLU.

        Hidden layers (including the 256-d bottleneck) apply ReLU. The last
        layer is linear so the reconstruction can match the original embedding.
        """
        self._require_decoder()
        hidden = x if not isinstance(x, np.ndarray) else self._place(x)
        self.last_compute_device = device_of(hidden)
        activations = [hidden]
        preacts: list = []
        last = len(self.weights) - 1
        compute = self.compute
        for i in range(len(self.weights)):
            weight, bias = self._layer(i)
            z = compute.add(compute.matmul(hidden, weight), bias)
            preacts.append(z)
            hidden = z if i == last else compute.relu(z)
            activations.append(hidden)
        return activations, preacts

    def encode(self, x: np.ndarray, *, batch_size: int = 4096) -> np.ndarray:
        """Project 1500-d rows onto the 256-d nonlinear manifold.

        Only the encoder layers run. This is the operation used after training
        to fill ``chunks.vector_256`` and, later, to project a question vector.
        ReLU is applied at the bottleneck, so every stored 256-d coordinate is
        non-negative.
        """
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(f"expected vectors of shape (N, {self.input_dim})")
        rows = np.asarray(x, dtype=np.float64)
        compute = self.compute

        def _encode_slice(slice_rows: np.ndarray) -> np.ndarray:
            hidden = self._place(slice_rows)
            self.last_compute_device = device_of(hidden)
            for i in range(self.bottleneck_index):
                weight, bias = self._layer(i)
                hidden = compute.relu(compute.add(compute.matmul(hidden, weight), bias))
            return compute.to_numpy(hidden)

        if rows.shape[0] <= batch_size:
            encoded = _encode_slice(rows)
        else:
            parts = [
                _encode_slice(rows[start : start + batch_size])
                for start in range(0, rows.shape[0], batch_size)
            ]
            encoded = np.vstack(parts)
        if encoded.shape[1] != MANIFOLD_DIM:
            raise RuntimeError("encoder output is not 256-dimensional")
        return encoded

    def reconstruct(self, x: np.ndarray) -> np.ndarray:
        """Encode then decode. Available only while the decoder is still present."""
        activations, _ = self._forward(x)
        return self.compute.to_numpy(activations[-1])

    def reconstruction_loss(self, vectors: np.ndarray) -> float:
        """Mean squared reconstruction error over ``vectors``.

        This is the training objective. It can be measured before the decoder
        is discarded, which is useful for tests and for logging.
        """
        recon = self.reconstruct(vectors)
        host = np.asarray(vectors, dtype=np.float64)
        return float(np.mean((recon - host) ** 2))

    def train(
        self,
        vectors: np.ndarray,
        epochs: int = 25,
        lr: float = 1e-3,
        batch_size: int = 32,
        on_epoch: Callable[[int, int, float], None] | None = None,
    ) -> float:
        """Fit encoder and decoder to ``vectors`` with reconstruction loss.

        ``vectors`` must have shape ``(N, 1500)``. Each epoch shuffles the
        rows, walks them in mini-batches, and takes a gradient step on the
        mean squared error between the reconstruction and the original batch.

        Returns the mean reconstruction loss of the last epoch. The decoder
        is still present when this method returns; the collection fitter
        discards it immediately afterwards.
        """
        self._require_decoder()
        if vectors.ndim != 2 or vectors.shape[1] != self.input_dim:
            raise ValueError(f"expected vectors of shape (N, {self.input_dim})")
        n = vectors.shape[0]
        if n == 0:
            raise ValueError("no vectors to train on")
        if epochs < 1:
            raise ValueError("epochs must be at least 1")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")

        data = np.asarray(vectors, dtype=np.float64)
        if not np.all(np.isfinite(data)):
            raise ValueError("training vectors must be finite")
        # Shuffle seed is independent of the weight-initialisation seed so a
        # reloaded encoder and a freshly trained one stay comparable in tests.
        rng = np.random.default_rng(1)
        last_loss = 0.0
        compute = self.compute
        select_device(log=True)
        for epoch in range(1, epochs + 1):
            order = rng.permutation(n)
            epoch_loss = 0.0
            for start in range(0, n, batch_size):
                batch = self._place(data[order[start : start + batch_size]])
                self.last_compute_device = device_of(batch)
                activations, preacts = self._forward(batch)
                recon = activations[-1]

                # Reconstruction loss for this batch: mean of squared residuals.
                error = compute.subtract(recon, batch)
                epoch_loss += compute.mean_square(error) * int(batch.shape[0])

                # d/d(recon) of mean((recon - batch)^2) = 2/B * (recon - batch).
                grad = compute.scale(error, 2.0 / int(batch.shape[0]))

                # Backpropagate from the output layer toward the input.
                for i in reversed(range(len(self.weights))):
                    weight, _bias = self._layer(i)
                    # Gradient of a linear layer y = xW + b.
                    dw = compute.matmul(compute.transpose(activations[i]), grad)
                    db = compute.sum_rows(grad)
                    if i > 0:
                        # Push the gradient through this layer, then through
                        # the ReLU that produced the previous activation.
                        grad = compute.multiply(
                            compute.matmul(grad, compute.transpose(weight)),
                            compute.relu_grad(preacts[i - 1]),
                        )
                    self.weights[i] = compute.subtract(weight, compute.scale(dw, lr))
                    bias = self.biases[i]
                    assert bias is not None
                    self.biases[i] = compute.subtract(bias, compute.scale(db, lr))
            last_loss = epoch_loss / n
            if on_epoch is not None:
                on_epoch(epoch, epochs, last_loss)
        return last_loss

    def discard_decoder(self) -> None:
        """Drop decoder weights so only the encoder remains.

        README: the encoder is retained and the decoder is discarded after
        training. Query-time projection never needs to reconstruct 1500-d
        vectors; re-ranking uses the original ``vector_1500`` values instead.
        """
        for i in range(self.bottleneck_index, len(self.weights)):
            self.weights[i] = None
            self.biases[i] = None
        self.decoder_discarded = True

    def save_encoder(self, path: Path) -> None:
        """Write only the encoder weights to ``path`` (a ``.npz`` file).

        Decoder matrices are omitted even if they have not been discarded yet,
        so a saved file cannot be used to reconstruct embeddings.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {}
        for i in range(self.bottleneck_index):
            weight, bias = self._layer(i)
            payload[f"w{i}"] = as_numpy(weight)
            payload[f"b{i}"] = as_numpy(bias)
        np.savez(path, **payload)

    @classmethod
    def load_encoder(cls, path: Path, device: str | None = None) -> "Autoencoder":
        """Rebuild an encoder-only model from a file written by ``save_encoder``.

        Infers ``input_dim`` and ``hidden_dims`` directly from the saved weight
        shapes so collections trained with any embedding dimension (e.g. 1024-d
        Voyage or 1500-d Qwen) reload seamlessly. The returned object can
        ``encode`` but cannot ``reconstruct``.
        """
        # Copy arrays out of the archive so Windows can delete the file after
        # the context manager closes the zip handle.
        with np.load(path) as data:
            layer_indices = sorted(
                int(key[1:])
                for key in data.files
                if key.startswith("w") and key[1:].isdigit()
            )
            if not layer_indices:
                raise ValueError(f"encoder archive {path} contains no weight matrices")
            weights = [np.array(data[f"w{i}"], copy=True) for i in layer_indices]
            biases = [np.array(data[f"b{i}"], copy=True) for i in layer_indices]
        input_dim = int(weights[0].shape[0])
        hidden_dims = tuple(int(w.shape[1]) for w in weights[:-1])
        model = cls(device=device, input_dim=input_dim, hidden_dims=hidden_dims)
        for i, (weight, bias) in enumerate(zip(weights, biases)):
            model.weights[i] = model._place(weight)
            model.biases[i] = model._place(bias)
        model.discard_decoder()
        return model

    def save_checkpoint(self, path: Path) -> None:
        """Write encoder and decoder weights so later fine-tuning can resume.

        Query-time retrieval still loads only the encoder file. The checkpoint
        exists so an incremental train can continue from the same weights
        instead of fitting a new autoencoder from scratch.
        """
        self._require_decoder()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {}
        for i in range(len(self.weights)):
            weight, bias = self._layer(i)
            payload[f"w{i}"] = as_numpy(weight)
            payload[f"b{i}"] = as_numpy(bias)
        np.savez(path, **payload)

    @classmethod
    def load_checkpoint(cls, path: Path, device: str | None = None) -> "Autoencoder":
        """Rebuild a trainable autoencoder from ``save_checkpoint``."""
        with np.load(path) as data:
            layer_indices = sorted(
                int(key[1:])
                for key in data.files
                if key.startswith("w") and key[1:].isdigit()
            )
            if not layer_indices or len(layer_indices) % 2 != 0:
                raise ValueError(f"checkpoint archive {path} has invalid layer count")
            weights = [np.array(data[f"w{i}"], copy=True) for i in layer_indices]
            biases = [np.array(data[f"b{i}"], copy=True) for i in layer_indices]
        bottleneck = len(weights) // 2
        input_dim = int(weights[0].shape[0])
        hidden_dims = tuple(int(w.shape[1]) for w in weights[: bottleneck - 1])
        model = cls(device=device, input_dim=input_dim, hidden_dims=hidden_dims)
        for i, (weight, bias) in enumerate(zip(weights, biases)):
            model.weights[i] = model._place(weight)
            model.biases[i] = model._place(bias)
        model.decoder_discarded = False
        return model

    def restore_encoder_weights(self, encoder: "Autoencoder") -> None:
        """Copy encoder layers from a previously saved encoder-only model."""
        for i in range(self.bottleneck_index):
            weight, bias = encoder._layer(i)
            self.weights[i] = self._place(as_numpy(weight))
            self.biases[i] = self._place(as_numpy(bias))
        self.decoder_discarded = False
