"""Build locally or set REAP_C_LIBRARY to a trusted, compatible shared library."""

import ctypes as ct
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().with_name("_reap_fast.c")
_LIB = _SRC.with_suffix(".dll" if os.name == "nt" else ".so")
_external = os.environ.get("REAP_C_LIBRARY")
if _external:
    _LIB = Path(_external).expanduser().resolve()
_I, _D = ct.c_int, ct.c_double
_P = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
_COMMON = [_P, _P, _I, _P, _P, _I, _I, _P]


_FLAGS = ["-std=c11", "-Wall", "-Wextra", "-O3", "-march=native", "-fno-math-errno"]
_SIGNATURES = {
    "laplace_path_c": _COMMON + [_I, _D, _I, _I, _P, _P, _P],
    "hmc_chains_c": _COMMON
    + [_P, _I, _D, _I, _P, _P, ct.c_uint64, _I, _I, _P, ct.POINTER(_I)],
}


def _mingw():
    gcc = shutil.which("gcc")
    if os.name == "nt" and gcc:
        root = Path(gcc).parent.parent
        if (root / "x86_64-w64-mingw32/include/math.h").exists():
            return ["--target=x86_64-w64-windows-gnu", f"--sysroot={root}"]
    return []


def _load():
    lib = ct.CDLL(str(_LIB))
    for name, types in _SIGNATURES.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = types, _I
    return lib


def _current():
    return _LIB.exists() and _LIB.stat().st_mtime_ns > _SRC.stat().st_mtime_ns


def _init():
    if _external or _current():
        return _load()
    flags = [*_FLAGS, "-shared"]
    if os.name != "nt":
        flags.append("-fPIC")
    errors = []
    for compiler in ("clang", "gcc") if os.name == "nt" else ("gcc", "clang"):
        exe = shutil.which(compiler)
        if not exe:
            continue
        # Publish a complete binary even when several workers start together.
        with tempfile.TemporaryDirectory(dir=_SRC.parent) as tmp:
            binary = Path(tmp) / _LIB.name
            cmd = [exe, *flags, str(_SRC), "-o", str(binary)]
            if compiler == "clang" and _mingw():
                cmd[1:1] = [*_mingw(), "-fuse-ld=lld"]
            if os.name != "nt":
                cmd.append("-lm")
            try:
                subprocess.run(cmd, check=True, capture_output=True, timeout=90)
                if not _current():
                    binary.replace(_LIB)
                return _load()
            except (OSError, subprocess.SubprocessError, AttributeError) as exc:
                if _current():
                    return _load()
                errors.append(str(getattr(exc, "stderr", None) or exc))
    raise OSError("; ".join(errors) or "gcc and clang unavailable")


_error = None
try:
    _lib = _init()
except (
    OSError,
    AttributeError,
    RuntimeError,
    ImportError,
    subprocess.SubprocessError,
) as exc:
    _lib, _error = None, str(exc)
HAS_C_BACKEND = _lib is not None


def backend_info():
    kind = "shared" if HAS_C_BACKEND else "numba"
    return {
        "available": HAS_C_BACKEND,
        "backend": kind,
        "library": str(_LIB),
        "error": _error,
    }


def _arrays(*args):
    return [np.require(a, dtype=np.float64, requirements=["C", "A"]) for a in args]


def _inputs(X, y, S, z, A, p):
    if not HAS_C_BACKEND:
        raise RuntimeError(_error)
    X, y, S, z, A = _arrays(X, y, S, z, A)
    n, d = X.shape
    m = len(S)
    if (
        S.shape != (m, d)
        or y.shape != (n,)
        or z.shape != (m,)
        or A.ndim != 1
        or not A.size
        or not 0 < d <= 46340
        or max(n, m, A.size) >= 2**31
        or not p > 0
    ):
        raise ValueError("Invalid GLM inputs")
    return X, y, n, S, z, m, d, A


def _check(status):
    if status:
        raise RuntimeError(
            {
                2: "Allocation failed",
                3: "Cholesky failed",
                4: "Newton failed",
                5: "Invalid HMC initial state",
            }.get(status, "Invalid kernel arguments")
        )


def laplace_path_c(X, y, S, z, A, p, logistic, real):
    args = _inputs(X, y, S, z, A, p)
    d, Q = args[6], len(args[7])
    B, V, Z = np.empty((Q, d)), np.empty((Q, d, d)), np.empty(Q)
    _check(_lib.laplace_path_c(*args, Q, p, int(logistic), int(real), B, V, Z))
    return B, V, Z


def hmc_chains_c(X, y, S, z, A, L, p, logistic, mean, F, seed, warm, draws):
    args = _inputs(X, y, S, z, A, p)
    d, Q = args[6], len(args[7])
    L, mean, F = _arrays(L, mean, F)
    if (
        L.shape != (Q,)
        or mean.shape != (d,)
        or F.shape != (d, d)
        or warm < 0
        or draws < 1
        or warm + draws > 2**29 - 1
    ):
        raise ValueError("Invalid HMC inputs")
    out, div = np.empty((4, draws, d + 1)), _I()
    _check(
        _lib.hmc_chains_c(
            *args,
            L,
            Q,
            p,
            int(logistic),
            mean,
            F,
            seed,
            warm,
            draws,
            out,
            ct.byref(div),
        )
    )
    return out, div.value
