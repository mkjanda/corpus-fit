"""Run the CorpusFit Python service: python -m corpusfit"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Allow `python -m corpusfit` from services/python or via PYTHONPATH.
_SERVICE_ROOT = Path(__file__).resolve().parents[1]
if str(_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(_SERVICE_ROOT))

import uvicorn


def _uvicorn_keep_alive_timeout() -> int:
    raw = os.environ.get("CORPUSFIT_UVICORN_TIMEOUT_KEEP_ALIVE", "").strip()
    if raw:
        try:
            value = int(raw)
            if value >= 1:
                return value
        except ValueError:
            pass
    return 75


def main() -> None:
    host = os.environ.get("CORPUSFIT_HOST", "127.0.0.1")
    port = int(os.environ.get("CORPUSFIT_PORT", "8000"))
    uvicorn.run(
        "corpusfit.app:app",
        host=host,
        port=port,
        reload=False,
        timeout_keep_alive=_uvicorn_keep_alive_timeout(),
    )


if __name__ == "__main__":
    main()
