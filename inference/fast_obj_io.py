"""Exact, fast replacements for trimesh's OBJ load/export on plain triangle OBJs.

    arrays = load_obj_arrays(path)   # (V float64 [n,3], F int64 [m,3]) or None -> use trimesh
    ok = write_obj(path, V, F)       # False -> use trimesh

Equivalence contract:
  * load_obj_arrays == np.asarray(trimesh.load(path, force="scene", process=False)
    .to_geometry().vertices/.faces) exactly, INCLUDING trimesh's quirk of dropping vertices no
    face references (and renumbering faces), which it does even with process=False.
  * write_obj produces the same BYTES as
    trimesh.Trimesh(vertices=V, faces=F, process=False).export(path, file_type="obj").
Anything outside the supported subset (normals, uvs, groups, quads, colours, negative or slashed
indices, non-finite values, empty meshes) returns None/False so callers fall back to trimesh.
Set FAST_OBJ_IO=0 to force the trimesh path everywhere.

The C core (fast_obj_io.c) is compiled on first use with the system gcc and cached under ~/.cache.
"""
from __future__ import annotations

import ctypes
import fcntl
import hashlib
import os
import subprocess
from pathlib import Path

import numpy as np

_SRC = Path(__file__).with_name("fast_obj_io.c")
_lib = None


def enabled() -> bool:
    return os.environ.get("FAST_OBJ_IO", "1") != "0"


def _load():
    global _lib
    if _lib is not None:
        return _lib
    tag = hashlib.sha1(_SRC.read_bytes()).hexdigest()[:10]
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "fast_obj_io"
    cache.mkdir(parents=True, exist_ok=True)
    so = cache / f"fast_obj_io_{tag}.so"
    if not so.is_file():
        with open(cache / ".build.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not so.is_file():
                tmp = so.with_suffix(f".{os.getpid()}.tmp")
                subprocess.run(["gcc", "-O2", "-fopenmp", "-shared", "-fPIC", str(_SRC),
                                "-o", str(tmp)], check=True)
                os.replace(tmp, so)
    lib = ctypes.CDLL(str(so))
    i64, p = ctypes.c_int64, ctypes.c_void_p
    lib.obj_count.restype = ctypes.c_int
    lib.obj_count.argtypes = [ctypes.c_char_p, i64, i64, p, p, ctypes.c_int]
    lib.obj_parse.restype = ctypes.c_int
    lib.obj_parse.argtypes = [ctypes.c_char_p, i64, i64, p, p, p, p, ctypes.c_int]
    lib.obj_write.restype = ctypes.c_int
    lib.obj_write.argtypes = [ctypes.c_char_p, p, i64, p, i64, i64, ctypes.c_int]
    _lib = lib
    return lib


def _ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def _threads() -> int:
    return max(1, int(os.environ.get("FAST_OBJ_IO_THREADS", "4")))


def _nchunks(n_bytes_or_rows: int, unit: int) -> int:
    return int(max(1, min(_threads() * 4, n_bytes_or_rows // unit)))


def load_obj_arrays(path) -> tuple[np.ndarray, np.ndarray] | None:
    path = Path(path)
    if not enabled() or path.suffix.lower() != ".obj":
        return None
    raw = path.read_bytes()
    lib = _load()
    nch = _nchunks(len(raw), 1 << 20)
    cv = np.zeros(nch, np.int64)
    cf = np.zeros(nch, np.int64)
    if lib.obj_count(raw, len(raw), nch, _ptr(cv), _ptr(cf), _threads()) != 0:
        return None
    nv, nf = int(cv.sum()), int(cf.sum())
    if nv == 0 or nf == 0:
        return None
    ov = np.ascontiguousarray(np.r_[0, np.cumsum(cv)[:-1]], np.int64)
    of = np.ascontiguousarray(np.r_[0, np.cumsum(cf)[:-1]], np.int64)
    V = np.empty((nv, 3), np.float64)
    F = np.empty((nf, 3), np.int64)
    if lib.obj_parse(raw, len(raw), nch, _ptr(ov), _ptr(of), _ptr(V), _ptr(F), _threads()) != 0:
        return None
    if F.max() >= nv or not np.isfinite(V).all():
        return None
    used = np.zeros(nv, bool)
    used[F.ravel()] = True
    if not used.all():
        remap = np.cumsum(used, dtype=np.int64) - 1
        V, F = V[used], remap[F]
    return V, F


def write_obj(path, vertices, faces) -> bool:
    if not enabled():
        return False
    V = np.ascontiguousarray(vertices, dtype=np.float64)
    F = np.ascontiguousarray(faces, dtype=np.int64)
    if V.ndim != 2 or V.shape[1] != 3 or F.ndim != 2 or F.shape[1] != 3:
        return False
    if len(V) == 0 or len(F) == 0 or not np.isfinite(V).all() or F.min() < 0:
        return False
    nch = _nchunks(len(V) + len(F), 1 << 15)
    return _load().obj_write(os.fsencode(str(path)), _ptr(V), len(V), _ptr(F), len(F), nch, _threads()) == 0
