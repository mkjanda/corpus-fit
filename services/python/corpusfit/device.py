"""Choose CPU or GPU for CorpusFit array work.

The default install includes Torch. Linux PyPI wheels are CUDA-capable; Windows
PyPI wheels are CPU-only, so a Windows NVIDIA GPU needs the CUDA Torch index
from the README. CUDA is used when Torch can allocate on a local GPU; CuPy is a
secondary probe if it is already installed. NumPy is the CPU fallback. A GPU is
never required: missing drivers, a missing CUDA runtime, or a failed allocation
all select CPU and keep the rest of the pipeline running.

Qwen embeddings stay on the local Ollama process at ``http://127.0.0.1:11434``.
This module does not reimplement that model. When Ollama already owns the GPU,
CorpusFit still uses CUDA for autoencoder training, projection, and matrix
work that runs inside this process.

``CORPUSFIT_DEVICE`` may be ``auto`` (the default), ``cpu``, or ``cuda``.
``cuda`` falls back to CPU when no usable GPU is found.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import numpy as np

LOGGER = logging.getLogger("corpusfit.device")
if not LOGGER.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    LOGGER.addHandler(_handler)
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False

_ALLOWED_REQUESTS = {"auto", "cpu", "cuda", "gpu"}


@dataclass(frozen=True)
class DeviceInfo:
    """Resolved compute target for this process."""

    name: str
    backend: str
    requested: str
    reason: str

    @property
    def is_cuda(self) -> bool:
        return self.name == "cuda"


_SELECTED: DeviceInfo | None = None
_LOGGED = False


def requested_device() -> str:
    """Return the normalised ``CORPUSFIT_DEVICE`` value, defaulting to auto."""
    raw = os.environ.get("CORPUSFIT_DEVICE", "auto")
    value = str(raw).strip().lower() or "auto"
    if value not in _ALLOWED_REQUESTS:
        return "auto"
    if value == "gpu":
        return "cuda"
    return value


def reset_device_cache() -> None:
    """Drop the cached selection. Tests use this after changing the environment."""
    global _SELECTED, _LOGGED
    _SELECTED = None
    _LOGGED = False


def _torch_cuda_probe() -> tuple[bool, str]:
    try:
        import torch
    except ImportError:
        return False, "torch is not installed"
    try:
        if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
            return False, "torch is installed but CUDA is not available"
        probe = torch.zeros(1, device="cuda", dtype=torch.float64)
        probe = probe + 1
        torch.cuda.synchronize()
        del probe
        return True, f"torch {torch.__version__} CUDA"
    except Exception as exc:
        return False, f"torch CUDA probe failed: {exc}"


def _cupy_cuda_probe() -> tuple[bool, str]:
    try:
        import cupy
    except ImportError:
        return False, "cupy is not installed"
    try:
        count = int(cupy.cuda.runtime.getDeviceCount())
        if count < 1:
            return False, "cupy is installed but no CUDA device was found"
        probe = cupy.zeros(1, dtype=cupy.float64)
        probe = probe + 1
        cupy.cuda.Device().synchronize()
        del probe
        return True, f"cupy {cupy.__version__} CUDA"
    except Exception as exc:
        return False, f"cupy CUDA probe failed: {exc}"


def probe_cuda() -> tuple[str | None, str]:
    """Return ``(backend, reason)`` for a usable CUDA library, or ``(None, reason)``."""
    torch_ok, torch_reason = _torch_cuda_probe()
    if torch_ok:
        return "torch", torch_reason
    cupy_ok, cupy_reason = _cupy_cuda_probe()
    if cupy_ok:
        return "cupy", cupy_reason
    return None, f"{torch_reason}; {cupy_reason}"


def gpu_available() -> bool:
    """True when a CUDA library can allocate and run on a local GPU."""
    backend, _reason = probe_cuda()
    return backend is not None


def gpu_present() -> bool:
    """True when this machine exposes an NVIDIA GPU, even if CUDA cannot run yet.

    Tests skip GPU-only checks only when this is false. If a GPU is visible but
    training stayed on CPU, those checks fail instead of skipping.
    """
    from pathlib import Path

    if any(Path("/dev").glob("nvidia[0-9]*")):
        return True
    try:
        import subprocess

        listed = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if listed.returncode == 0 and "GPU" in (listed.stdout or ""):
            return True
    except Exception:
        pass
    try:
        import torch

        if bool(torch.cuda.is_available()) and int(torch.cuda.device_count()) > 0:
            return True
    except Exception:
        pass
    try:
        import cupy

        if int(cupy.cuda.runtime.getDeviceCount()) > 0:
            return True
    except Exception:
        pass
    return False


def select_device(force: str | None = None, *, log: bool = True) -> DeviceInfo:
    """Pick CPU or CUDA and optionally log the choice.

    The default selection is cached. ``force`` bypasses the cache so a caller
    can pin one model to CPU while the process default stays on GPU.
    """
    global _SELECTED, _LOGGED
    requested = requested_device() if force is None else str(force).strip().lower() or "auto"
    if requested == "gpu":
        requested = "cuda"
    if requested not in _ALLOWED_REQUESTS and requested not in {"cpu", "cuda", "auto"}:
        requested = "auto"

    if force is None and _SELECTED is not None:
        if log and not _LOGGED:
            _log_selection(_SELECTED)
        return _SELECTED

    if requested == "cpu":
        info = DeviceInfo(
            name="cpu",
            backend="numpy",
            requested=requested,
            reason="CPU was requested",
        )
    else:
        backend, reason = probe_cuda()
        if backend is not None:
            info = DeviceInfo(
                name="cuda",
                backend=backend,
                requested=requested,
                reason=reason,
            )
        else:
            fallback = (
                "CUDA was requested but no usable GPU library was found; using CPU"
                if requested == "cuda"
                else "no usable GPU was found; using CPU"
            )
            info = DeviceInfo(
                name="cpu",
                backend="numpy",
                requested=requested,
                reason=f"{fallback} ({reason})",
            )

    if force is None:
        _SELECTED = info
    if log:
        _log_selection(info)
        if force is None:
            _LOGGED = True
    return info


def _log_selection(info: DeviceInfo) -> None:
    LOGGER.info(
        "CorpusFit compute device: %s (backend=%s, requested=%s, %s)",
        info.name,
        info.backend,
        info.requested,
        info.reason,
    )


def selected_device_info() -> dict[str, str | bool]:
    """JSON-friendly view of the process compute device."""
    info = select_device()
    return {
        "device": info.name,
        "backend": info.backend,
        "requested": info.requested,
        "gpu_available": gpu_available(),
        "gpu_present": gpu_present(),
        "reason": info.reason,
    }


def as_numpy(value) -> np.ndarray:
    """Copy an array-like value onto the host as a NumPy array."""
    if value is None:
        raise ValueError("cannot convert None to a NumPy array")
    if isinstance(value, np.ndarray):
        return np.array(value, copy=True)
    detach = getattr(value, "detach", None)
    if callable(detach):
        tensor = detach()
        cpu = tensor.cpu() if hasattr(tensor, "cpu") else tensor
        numpy_fn = getattr(cpu, "numpy", None)
        if callable(numpy_fn):
            return np.array(numpy_fn(), copy=True)
    get = getattr(value, "get", None)
    if callable(get):
        return np.array(get(), copy=True)
    return np.array(value, copy=True)


def device_of(value) -> str:
    """Return ``cpu`` or ``cuda`` for a NumPy, Torch, or CuPy array."""
    if value is None:
        return "cpu"
    device = getattr(value, "device", None)
    if device is not None:
        text = str(device).lower()
        if "cuda" in text or text.startswith("gpu"):
            return "cuda"
        return "cpu"
    module = type(value).__module__
    if module.startswith("cupy"):
        return "cuda"
    return "cpu"


class ComputeContext:
    """Array backend bound to one device name (``cpu`` or ``cuda``)."""

    def __init__(self, info: DeviceInfo) -> None:
        self.info = info
        self.device = info.name
        self.backend = info.backend

    def from_numpy(self, array: np.ndarray):
        raise NotImplementedError

    def to_numpy(self, array) -> np.ndarray:
        return as_numpy(array)

    def matmul(self, left, right):
        raise NotImplementedError

    def add(self, left, right):
        raise NotImplementedError

    def subtract(self, left, right):
        raise NotImplementedError

    def multiply(self, left, right):
        raise NotImplementedError

    def relu(self, array):
        raise NotImplementedError

    def relu_grad(self, array):
        raise NotImplementedError

    def transpose(self, array):
        raise NotImplementedError

    def sum_rows(self, array):
        raise NotImplementedError

    def sum_square(self, array):
        raise NotImplementedError

    def scalar_zero(self):
        return 0.0

    def scalar_to_float(self, value) -> float:
        return float(value)

    def mean_square(self, array) -> float:
        host = self.to_numpy(array)
        return float(np.mean(host ** 2))

    def scale(self, array, factor: float):
        raise NotImplementedError

    def all_finite(self, array) -> bool:
        return bool(np.all(np.isfinite(self.to_numpy(array))))


class NumpyCompute(ComputeContext):
    def from_numpy(self, array: np.ndarray) -> np.ndarray:
        return np.array(array, dtype=np.float64, copy=True)

    def matmul(self, left, right):
        return left @ right

    def add(self, left, right):
        return left + right

    def subtract(self, left, right):
        return left - right

    def multiply(self, left, right):
        return left * right

    def relu(self, array):
        return np.maximum(array, 0.0)

    def relu_grad(self, array):
        return (array > 0).astype(array.dtype)

    def transpose(self, array):
        return array.T

    def sum_rows(self, array):
        return array.sum(axis=0)

    def sum_square(self, array):
        return float(np.sum(array * array))

    def scale(self, array, factor: float):
        return array * factor


class TorchCompute(ComputeContext):
    def __init__(self, info: DeviceInfo) -> None:
        super().__init__(info)
        import torch

        self._torch = torch
        self._device = torch.device("cuda" if info.name == "cuda" else "cpu")

    def from_numpy(self, array: np.ndarray):
        host = np.array(array, dtype=np.float64, copy=True)
        return self._torch.as_tensor(host, dtype=self._torch.float64, device=self._device)

    def matmul(self, left, right):
        return self._torch.matmul(left, right)

    def add(self, left, right):
        return left + right

    def subtract(self, left, right):
        return left - right

    def multiply(self, left, right):
        return left * right

    def relu(self, array):
        return self._torch.relu(array)

    def relu_grad(self, array):
        return (array > 0).to(dtype=array.dtype)

    def transpose(self, array):
        return array.T

    def sum_rows(self, array):
        return array.sum(dim=0)

    def sum_square(self, array):
        return (array * array).sum()

    def scalar_zero(self):
        return self._torch.zeros((), dtype=self._torch.float64, device=self._device)

    def scalar_to_float(self, value) -> float:
        return float(value.item())

    def mean_square(self, array) -> float:
        return float((array * array).mean().item())

    def scale(self, array, factor: float):
        return array * factor

    def all_finite(self, array) -> bool:
        return bool(self._torch.isfinite(array).all().item())


class CupyCompute(ComputeContext):
    def __init__(self, info: DeviceInfo) -> None:
        super().__init__(info)
        import cupy

        self._cupy = cupy

    def from_numpy(self, array: np.ndarray):
        return self._cupy.asarray(np.array(array, dtype=np.float64, copy=True))

    def matmul(self, left, right):
        return left @ right

    def add(self, left, right):
        return left + right

    def subtract(self, left, right):
        return left - right

    def multiply(self, left, right):
        return left * right

    def relu(self, array):
        return self._cupy.maximum(array, 0.0)

    def relu_grad(self, array):
        return (array > 0).astype(array.dtype)

    def transpose(self, array):
        return array.T

    def sum_rows(self, array):
        return array.sum(axis=0)

    def sum_square(self, array):
        return self._cupy.sum(array * array)

    def scalar_zero(self):
        return self._cupy.zeros((), dtype=self._cupy.float64)

    def scalar_to_float(self, value) -> float:
        return float(value.item())

    def mean_square(self, array) -> float:
        return float(self._cupy.mean(array * array).item())

    def scale(self, array, factor: float):
        return array * factor


def resolve_compute(force: str | None = None) -> ComputeContext:
    """Return the array backend for ``force`` or the process default."""
    info = select_device(force=force)
    if info.backend == "torch":
        return TorchCompute(info)
    if info.backend == "cupy":
        return CupyCompute(info)
    return NumpyCompute(info)


def max_cosine_against_matrix(
    corpus_vector: np.ndarray, question_vectors: np.ndarray
) -> float | None:
    """Best cosine on the selected GPU, or ``None`` to keep the CPU path.

    Returning ``None`` lets retrieval keep its existing NumPy loop when no
    usable GPU is present, which preserves the manifold threshold tests.
    """
    info = select_device(log=False)
    if not info.is_cuda:
        return None
    compute = resolve_compute()
    corpus = compute.from_numpy(np.ravel(np.asarray(corpus_vector, dtype=np.float64)))
    queries = np.asarray(question_vectors, dtype=np.float64)
    if queries.ndim == 1:
        queries = queries.reshape(1, -1)
    query_matrix = compute.from_numpy(queries)
    dots = compute.matmul(query_matrix, corpus)
    corpus_norm = float(np.linalg.norm(compute.to_numpy(corpus)))
    query_norms = np.linalg.norm(compute.to_numpy(query_matrix), axis=1)
    dots_host = np.ravel(compute.to_numpy(dots))
    best = -1.0
    for dot, query_norm in zip(dots_host, query_norms):
        denom = float(query_norm * corpus_norm)
        if denom == 0.0 or not np.isfinite(denom):
            score = 0.0
        else:
            score = float(max(-1.0, min(1.0, float(dot) / denom)))
        best = max(best, score)
    return best
