"""music-discovery: local-first personal audio music discovery engine."""

from __future__ import annotations

import os
import sys
from contextlib import suppress

# Avoid catastrophic OpenBLAS SMT oversubscription (32+ busy-wait threads fighting PyTorch OpenMP)
# on high-core-count CPUs when the caller has not explicitly configured BLAS thread limits.
_LOGICAL_CPUS = os.cpu_count() or 4
_DEFAULT_BLAS_THREADS_INT = max(1, min(16, _LOGICAL_CPUS // 2 if _LOGICAL_CPUS >= 8 else _LOGICAL_CPUS))
_DEFAULT_BLAS_THREADS = str(_DEFAULT_BLAS_THREADS_INT)
_BLAS_ENV_UNSET = not any(
    os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
)
os.environ.setdefault("OPENBLAS_NUM_THREADS", _DEFAULT_BLAS_THREADS)
os.environ.setdefault("MKL_NUM_THREADS", _DEFAULT_BLAS_THREADS)
os.environ.setdefault("OMP_NUM_THREADS", _DEFAULT_BLAS_THREADS)
if _BLAS_ENV_UNSET and ("numpy" in sys.modules or "scipy" in sys.modules):
    with suppress(ImportError, RuntimeError):
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=_DEFAULT_BLAS_THREADS_INT, user_api="blas")

__version__ = "0.1.0"
