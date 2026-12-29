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

from corpusfit import (
    COARSE_DIM,
    EMBEDDING_DIM,
    HIDDEN_DIMS,
    MANIFOLD_DIM,
    STEPDOWN_32_HIDDEN_DIMS,
)
from corpusfit.device import as_numpy, device_of, resolve_compute, select_device
from corpusfit.metrics import TrainingMonitor, safely


def hidden_dims_for_input(
    input_dim: int,
    bottleneck_dim: int = MANIFOLD_DIM,
) -> tuple[int, ...]:
    """Choose two ReLU hidden layer widths bridging ``input_dim`` to ``bottleneck_dim``.

    Preserves the README's ``(1024, 512)`` widths for 1500-d and larger inputs
    (including 2048-d Voyage embeddings) targeting 256-d, narrows monotonically
    for 1024-d (``768 -> 512``), and uses ``(128, 64)`` for the staged
    ``256 -> 32`` stepdown.
    """
    if input_dim < 1:
        raise ValueError(f"input_dim must be positive; got {input_dim}")
    if bottleneck_dim < 1:
        raise ValueError(f"bottleneck_dim must be positive; got {bottleneck_dim}")
    if bottleneck_dim == MANIFOLD_DIM:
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
    if input_dim == MANIFOLD_DIM and bottleneck_dim == COARSE_DIM:
        return STEPDOWN_32_HIDDEN_DIMS
    if input_dim > bottleneck_dim:
        first = max(bottleneck_dim, input_dim // 2)
        second = max(bottleneck_dim, first // 2)
        return (first, second)
    return (bottleneck_dim, bottleneck_dim)


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize each row to unit length, leaving zero vectors as zero."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    nonzero = norms > 1e-12
    safe = np.where(nonzero, norms, 1.0)
    return np.where(nonzero, matrix / safe, 0.0)


def _relu(x: np.ndarray) -> np.ndarray:
    """Rectified linear unit: keep positive values, zero the rest.

    ReLU is the nonlinearity that makes the bottleneck a manifold rather than
    a linear subspace. It is applied after hidden layers and optionally at the
    bottleneck; the final reconstruction layer is always linear so it can
    reproduce signed embedding coordinates.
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

    Default layer widths match the README 256-d manifold stage:

        1500 → 1024 → 512 → 256 → 512 → 1024 → 1500

    The same class also supports variable full-embedding widths and the staged
    ``256 → 128 → 64 → 32`` stepdown (with optional input L2-normalization and
    a linear signed 32-d bottleneck).
    """

    def __init__(
        self,
        rng: np.random.Generator | None = None,
        device: str | None = None,
        *,
        input_dim: int = EMBEDDING_DIM,
        bottleneck_dim: int = MANIFOLD_DIM,
        hidden_dims: Sequence[int] | None = None,
        bottleneck_relu: bool = True,
        normalize_input: bool = False,
    ) -> None:
        # A fixed default seed keeps skeleton /train runs reproducible. Callers
        # that want a different initialisation can pass their own generator.
        rng = rng or np.random.default_rng(0)
        self.compute = resolve_compute(force=device)
        self.device = self.compute.device
        self.last_compute_device = self.device
        if int(input_dim) < 1:
            raise ValueError(f"input_dim must be positive; got {input_dim}")
        if int(bottleneck_dim) < 1:
            raise ValueError(f"bottleneck_dim must be positive; got {bottleneck_dim}")
        self.input_dim = int(input_dim)
        self.bottleneck_dim = int(bottleneck_dim)
        self.hidden_dims = tuple(
            int(width)
            for width in (
                hidden_dims
                if hidden_dims is not None
                else hidden_dims_for_input(self.input_dim, self.bottleneck_dim)
            )
        )
        self.bottleneck_relu = bool(bottleneck_relu)
        self.normalize_input = bool(normalize_input)

        # Full stack used during training. After discard_decoder() only the
        # encoder layers remain meaningful.
        dims = [
            self.input_dim,
            *self.hidden_dims,
            self.bottleneck_dim,
            *reversed(self.hidden_dims),
            self.input_dim,
        ]
        self.weights: list = []
        self.biases: list = []
        for fan_in, fan_out in zip(dims, dims[1:]):
            # He initialisation: variance 2/fan_in is the usual choice when the
            # following activation is ReLU, and it also works for the linear
            # output/bottleneck layers at this scale.
            scale = np.sqrt(2.0 / fan_in)
            self.weights.append(self.compute.from_numpy(rng.normal(0.0, scale, size=(fan_in, fan_out))))
            self.biases.append(self.compute.from_numpy(np.zeros(fan_out, dtype=np.float64)))

        # Encoder layers are indices 0..bottleneck_index-1.
        self.bottleneck_index = len(self.hidden_dims) + 1
        self.decoder_discarded = False
        # Diagnostics from the latest ``train`` call; never saved with weights.
        self.epoch_stats: list[dict] = []
        self.training_stats: dict = {}

    @property
    def encoder_dims(self) -> tuple[int, ...]:
        """Layer widths from input dimension through the bottleneck."""
        return (self.input_dim, *self.hidden_dims, self.bottleneck_dim)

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

    def _prepare_inputs(self, x: np.ndarray) -> np.ndarray:
        rows = np.asarray(x, dtype=np.float64)
        if rows.ndim == 1:
            rows = rows.reshape(1, -1)
        if rows.ndim != 2 or rows.shape[1] != self.input_dim:
            raise ValueError(f"expected vectors of shape (N, {self.input_dim})")
        if self.normalize_input:
            rows = _l2_normalize_rows(rows)
        return rows

    def _layer_has_relu(self, layer_index: int) -> bool:
        if layer_index == len(self.weights) - 1:
            return False
        if layer_index == self.bottleneck_index - 1:
            return self.bottleneck_relu
        return True

    def _forward(self, x) -> tuple[list, list]:
        """Run the full autoencoder and keep every activation for backprop.

        Returns ``(activations, preacts)``:

        - ``activations[0]`` is the input batch.
        - ``activations[i+1]`` is the output of layer ``i``.
        - ``preacts[i]`` is the affine result ``hidden @ W + b`` before activation.

        Hidden layers apply ReLU; the bottleneck applies ReLU only when
        ``bottleneck_relu`` is True. The final reconstruction layer is linear.
        """
        self._require_decoder()
        hidden = x if not isinstance(x, np.ndarray) else self._place(x)
        self.last_compute_device = device_of(hidden)
        activations = [hidden]
        preacts: list = []
        compute = self.compute
        for i in range(len(self.weights)):
            weight, bias = self._layer(i)
            z = compute.add(compute.matmul(hidden, weight), bias)
            preacts.append(z)
            hidden = compute.relu(z) if self._layer_has_relu(i) else z
            activations.append(hidden)
        return activations, preacts

    def encode(self, x: np.ndarray, *, batch_size: int = 4096) -> np.ndarray:
        """Project input rows onto the bottleneck manifold.

        Only the encoder layers run. When ``normalize_input`` is True, rows are
        L2-normalized before layer 0 without mutating the caller's array.
        """
        rows = self._prepare_inputs(x)
        compute = self.compute
        bottleneck_layer = self.bottleneck_index - 1

        def _encode_slice(slice_rows: np.ndarray) -> np.ndarray:
            hidden = self._place(slice_rows)
            self.last_compute_device = device_of(hidden)
            for i in range(self.bottleneck_index):
                weight, bias = self._layer(i)
                z = compute.add(compute.matmul(hidden, weight), bias)
                if i == bottleneck_layer and not self.bottleneck_relu:
                    hidden = z
                else:
                    hidden = compute.relu(z)
            return compute.to_numpy(hidden)

        if rows.shape[0] <= batch_size:
            encoded = _encode_slice(rows)
        else:
            parts = [
                _encode_slice(rows[start : start + batch_size])
                for start in range(0, rows.shape[0], batch_size)
            ]
            encoded = np.vstack(parts)
        if encoded.shape[1] != self.bottleneck_dim:
            raise RuntimeError(
                f"encoder output is not {self.bottleneck_dim}-dimensional"
            )
        return encoded

    def reconstruct(self, x: np.ndarray) -> np.ndarray:
        """Encode then decode. Available only while the decoder is still present."""
        prepared = self._prepare_inputs(x)
        activations, _ = self._forward(prepared)
        return self.compute.to_numpy(activations[-1])

    def reconstruction_loss(self, vectors: np.ndarray) -> float:
        """Mean squared reconstruction error over ``vectors``.

        This is the training objective. When ``normalize_input`` is True, loss
        is measured against the L2-normalized inputs that ``train()`` targets.
        """
        target = self._prepare_inputs(vectors)
        activations, _ = self._forward(target)
        recon = self.compute.to_numpy(activations[-1])
        return float(np.mean((recon - target) ** 2))

    def train(
        self,
        vectors: np.ndarray,
        epochs: int = 25,
        lr: float = 1e-3,
        batch_size: int = 32,
        on_epoch: Callable[[int, int, float], None] | None = None,
    ) -> float:
        """Fit encoder and decoder to ``vectors`` with reconstruction loss.

        ``vectors`` must have shape ``(N, input_dim)``. Each epoch shuffles the
        rows, walks them in mini-batches, and takes a gradient step on the
        mean squared error between the reconstruction and the target batch.

        Loss is accumulated on the active compute device across mini-batches
        and synced to host once per epoch so CUDA runs avoid per-batch stalls.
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
        if self.normalize_input:
            data = _l2_normalize_rows(data)
        # Shuffle seed is independent of the weight-initialisation seed so a
        # reloaded encoder and a freshly trained one stay comparable in tests.
        rng = np.random.default_rng(1)
        last_loss = 0.0
        compute = self.compute
        select_device(log=True)
        total_elements = n * self.input_dim
        self.epoch_stats = []
        self.training_stats = {}
        monitor = safely("training", lambda: TrainingMonitor(self, data))
        for epoch in range(1, epochs + 1):
            order = rng.permutation(n)
            epoch_sq_sum = compute.scalar_zero()
            for start in range(0, n, batch_size):
                batch = self._place(data[order[start : start + batch_size]])
                self.last_compute_device = device_of(batch)
                activations, preacts = self._forward(batch)
                recon = activations[-1]

                # Accumulate sum of squared residuals on-device; sync once per epoch.
                error = compute.subtract(recon, batch)
                epoch_sq_sum = compute.add(epoch_sq_sum, compute.sum_square(error))

                # d/d(recon) of mean((recon - batch)^2) = 2/B * (recon - batch).
                grad = compute.scale(error, 2.0 / int(batch.shape[0]))

                # Backpropagate from the output layer toward the input.
                for i in reversed(range(len(self.weights))):
                    weight, _bias = self._layer(i)
                    # Gradient of a linear layer y = xW + b.
                    dw = compute.matmul(compute.transpose(activations[i]), grad)
                    db = compute.sum_rows(grad)
                    if i > 0:
                        grad = compute.matmul(grad, compute.transpose(weight))
                        if self._layer_has_relu(i - 1):
                            grad = compute.multiply(
                                grad,
                                compute.relu_grad(preacts[i - 1]),
                            )
                    self.weights[i] = compute.subtract(weight, compute.scale(dw, lr))
                    bias = self.biases[i]
                    assert bias is not None
                    self.biases[i] = compute.subtract(bias, compute.scale(db, lr))
            last_loss = compute.scalar_to_float(epoch_sq_sum) / total_elements
            if monitor is not None:
                entry = safely("epoch", lambda: monitor.record_epoch(epoch, last_loss))
                if entry is None:
                    monitor = None
                    self.epoch_stats = []
                else:
                    self.epoch_stats.append(entry)
            if on_epoch is not None:
                on_epoch(epoch, epochs, last_loss)
        if monitor is not None:
            self.training_stats = safely("training", monitor.finish, {})
        return last_loss

    def discard_decoder(self) -> None:
        """Drop decoder weights so only the encoder remains.

        README: the encoder is retained and the decoder is discarded after
        training. Query-time projection never needs to reconstruct input
        vectors; re-ranking uses the original full embeddings instead.
        """
        for i in range(self.bottleneck_index, len(self.weights)):
            self.weights[i] = None
            self.biases[i] = None
        self.decoder_discarded = True

    def save_encoder(self, path: Path) -> None:
        """Write only the encoder weights and metadata to ``path`` (a ``.npz`` file).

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
        payload["bottleneck_relu"] = np.array(self.bottleneck_relu, dtype=np.bool_)
        payload["normalize_input"] = np.array(self.normalize_input, dtype=np.bool_)
        np.savez(path, **payload)

    @classmethod
    def load_encoder(cls, path: Path, device: str | None = None) -> "Autoencoder":
        """Rebuild an encoder-only model from a file written by ``save_encoder``.

        Infers ``input_dim``, ``hidden_dims``, and ``bottleneck_dim`` directly
        from the saved weight shapes, and loads ``bottleneck_relu`` /
        ``normalize_input`` with backwards-compatible defaults (``True``,
        ``False``) when reading legacy ``.npz`` archives.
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
            bottleneck_relu = (
                bool(np.asarray(data["bottleneck_relu"]).item())
                if "bottleneck_relu" in data.files
                else True
            )
            normalize_input = (
                bool(np.asarray(data["normalize_input"]).item())
                if "normalize_input" in data.files
                else False
            )
        input_dim = int(weights[0].shape[0])
        hidden_dims = tuple(int(w.shape[1]) for w in weights[:-1])
        bottleneck_dim = int(weights[-1].shape[1])
        model = cls(
            device=device,
            input_dim=input_dim,
            bottleneck_dim=bottleneck_dim,
            hidden_dims=hidden_dims,
            bottleneck_relu=bottleneck_relu,
            normalize_input=normalize_input,
        )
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
        payload["bottleneck_relu"] = np.array(self.bottleneck_relu, dtype=np.bool_)
        payload["normalize_input"] = np.array(self.normalize_input, dtype=np.bool_)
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
            bottleneck_relu = (
                bool(np.asarray(data["bottleneck_relu"]).item())
                if "bottleneck_relu" in data.files
                else True
            )
            normalize_input = (
                bool(np.asarray(data["normalize_input"]).item())
                if "normalize_input" in data.files
                else False
            )
        bottleneck = len(weights) // 2
        input_dim = int(weights[0].shape[0])
        hidden_dims = tuple(int(w.shape[1]) for w in weights[: bottleneck - 1])
        bottleneck_dim = int(weights[bottleneck - 1].shape[1])
        model = cls(
            device=device,
            input_dim=input_dim,
            bottleneck_dim=bottleneck_dim,
            hidden_dims=hidden_dims,
            bottleneck_relu=bottleneck_relu,
            normalize_input=normalize_input,
        )
        for i, (weight, bias) in enumerate(zip(weights, biases)):
            model.weights[i] = model._place(weight)
            model.biases[i] = model._place(bias)
        model.decoder_discarded = False
        return model

    def restore_encoder_weights(self, encoder: "Autoencoder") -> None:
        """Copy encoder layers from a previously saved encoder-only model."""
        if (
            encoder.input_dim != self.input_dim
            or encoder.bottleneck_dim != self.bottleneck_dim
            or encoder.hidden_dims != self.hidden_dims
        ):
            raise ValueError(
                f"cannot restore encoder of shape {encoder.encoder_dims} "
                f"into model of shape {self.encoder_dims}"
            )
        for i in range(self.bottleneck_index):
            weight, bias = encoder._layer(i)
            self.weights[i] = self._place(as_numpy(weight))
            self.biases[i] = self._place(as_numpy(bias))
        self.bottleneck_relu = encoder.bottleneck_relu
        self.normalize_input = encoder.normalize_input
        self.decoder_discarded = False
