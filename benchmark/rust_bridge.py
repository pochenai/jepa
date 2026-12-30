"""Thin ctypes bridge to the compiled pure-Rust RGB policy (libjepa_policy.so).

Nothing crosses the FFI boundary except raw 240x320x3 uint8 RGB frames going in
and either a camera index (0/1/2), a 14-DOF joint vector, or done (4) coming out.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Generator

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LIB = ROOT / "target" / "release" / "libjepa_policy.so"

_LIB_CACHE: dict[Path, ctypes.CDLL] = {}


def load_lib(lib_path: Path | None = None) -> ctypes.CDLL:
    path = (lib_path or DEFAULT_LIB).resolve()
    if path not in _LIB_CACHE:
        if not path.is_file():
            raise FileNotFoundError(
                f"Compiled Rust policy not found at {path}. Run `cargo build --release` first."
            )
        lib = ctypes.CDLL(str(path))
        lib.policy_new.argtypes = []
        lib.policy_new.restype = ctypes.c_void_p
        lib.policy_free.argtypes = [ctypes.c_void_p]
        lib.policy_free.restype = None
        lib.policy_step.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.policy_step.restype = ctypes.c_int32
        _LIB_CACHE[path] = lib
    return _LIB_CACHE[path]


def make_policy(lib_path: Path | None = None):
    """Return a zero-argument generator factory compatible with benchmark.scene.run."""
    lib = load_lib(lib_path)

    def policy() -> Generator[int | np.ndarray, np.ndarray | None, None]:
        ptr = lib.policy_new()
        if not ptr:
            raise RuntimeError("policy_new returned NULL")
        out = np.empty(14, dtype=np.float64)
        out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        null_rgb = ctypes.POINTER(ctypes.c_uint8)()
        rgb_ptr = null_rgb
        keep_buf = None
        try:
            while True:
                code = lib.policy_step(ptr, rgb_ptr, out_ptr)
                if code in (0, 1, 2):
                    frame = yield int(code)
                    if frame is None or frame.shape != (240, 320, 3) or frame.dtype != np.uint8:
                        raise ValueError("Expected (240, 320, 3) uint8 RGB frame")
                    keep_buf = np.ascontiguousarray(frame)
                    rgb_ptr = keep_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
                elif code == 3:
                    rgb_ptr = null_rgb
                    keep_buf = None
                    yield out.copy()
                elif code == 4:
                    return
                else:
                    raise ValueError(f"Rust policy returned error status {code}")
        finally:
            lib.policy_free(ptr)

    return policy
