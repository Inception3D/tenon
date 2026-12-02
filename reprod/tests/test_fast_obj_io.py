"""Edge cases for fast_obj_io: exact-rounding ties, signs, and every unsupported OBJ feature
(which must fall back -> None, never mis-parse). Run: python reprod/tests/test_fast_obj_io.py"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fast_obj_io as fio  # noqa: E402

ok = True
tmp = Path(tempfile.mkdtemp())


def ref_load(p):
    m = trimesh.load(p, force="scene", process=False)
    m = m.to_geometry() if isinstance(m, trimesh.Scene) else m
    return np.asarray(m.vertices), np.asarray(m.faces)


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"{'OK  ' if cond else 'FAIL'} {name}")


# ---- writer: byte-identical on nasty values ---------------------------------------------------
rng = np.random.default_rng(0)
ties = np.array([2.0 ** -9, -2.0 ** -9, 3 * 2.0 ** -9, 2.0 ** -10, 5 * 2.0 ** -11, 0.5, 0.125,
                 0.0, -0.0, 1e-9, -1e-9, 4.9999999e-9, -5e-9, 1e6, -123456.789, 2.0 ** -30])
cases = {
    "rounding ties / signed zero / tiny / large": ties.reshape(-1, 1).repeat(3, 1),
    "random float32 in [-1,1]": rng.uniform(-1, 1, (50000, 3)).astype(np.float32),
    "random float32 tiny (|x|<1e-6)": (rng.uniform(-1, 1, (20000, 3)) * 1e-6).astype(np.float32),
    "random float64 wide range": rng.normal(size=(20000, 3)) * 10.0 ** rng.integers(-12, 8, (20000, 3)),
}
for name, V in cases.items():
    F = rng.integers(0, len(V), (max(len(V) * 2, 3), 3))
    a, b = tmp / "a.obj", tmp / "b.obj"
    trimesh.Trimesh(vertices=V, faces=F, process=False).export(a, file_type="obj")
    check(f"write: {name}", fio.write_obj(b, V, F) and a.read_bytes() == b.read_bytes())

# ---- reader: supported variants must equal trimesh ------------------------------------------
supported = {
    "no header, no trailing newline": "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3",
    "CRLF line endings": "v 0 0 0\r\nv 1 0 0\r\nv 0 1 0\r\nf 1 2 3\r\n",
    "comments + blank lines + extra spaces": "# hi\n\nv  0 0 0 \nv 1 0 0\n# mid\nv 0 1 0\n\nf 1  2 3 \n",
    "exponent notation": "v 1e-3 -2.5E+2 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
    "unreferenced vertices (trimesh drops them)": "v 9 9 9\nv 0 0 0\nv 8 8 8\nv 1 0 0\nv 0 1 0\nf 2 4 5\n",
}
for name, text in supported.items():
    p = tmp / "s.obj"
    p.write_text(text)
    got, (V0, F0) = fio.load_obj_arrays(p), ref_load(p)
    check(f"read: {name}", got is not None and np.array_equal(got[0], V0) and np.array_equal(got[1], F0))

# ---- reader: unsupported variants must FALL BACK (None) ---------------------------------------
unsupported = {
    "vertex normals": "v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 1\nf 1//1 2//1 3//1\n",
    "uvs": "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nf 1/1 2/1 3/1\n",
    "quad": "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\nf 1 2 4 3\n",
    "vertex colours": "v 0 0 0 1 0 0\nv 1 0 0 1 0 0\nv 0 1 0 1 0 0\nf 1 2 3\n",
    "negative indices": "v 0 0 0\nv 1 0 0\nv 0 1 0\nf -3 -2 -1\n",
    "object/group lines": "o a\nv 0 0 0\nv 1 0 0\nv 0 1 0\ng g1\nf 1 2 3\n",
    "material": "mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl m\nf 1 2 3\n",
    "v after f": "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\nv 0 0 1\nf 1 2 4\n",
    "index out of range": "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 9\n",
    "nan": "v nan 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
    "hex float": "v 0x1p-3 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
    "2-coordinate vertex": "v 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
    "no faces": "v 0 0 0\nv 1 0 0\n",
}
for name, text in unsupported.items():
    p = tmp / "u.obj"
    p.write_text(text)
    check(f"fallback: {name}", fio.load_obj_arrays(p) is None)

# ---- many-chunk path: a big file parsed with many chunks/threads equals 1 chunk ----------------
V = rng.uniform(-1, 1, (300000, 3)).astype(np.float32)
F = rng.integers(0, len(V), (600000, 3))
p = tmp / "big.obj"
trimesh.Trimesh(vertices=V, faces=F, process=False).export(p, file_type="obj")
V0, F0 = ref_load(p)
got = fio.load_obj_arrays(p)
check("read: 300k-vertex file, chunked", got is not None and np.array_equal(got[0], V0) and np.array_equal(got[1], F0))

print("ALL PASS" if ok else "FAILURES")
sys.exit(0 if ok else 1)
