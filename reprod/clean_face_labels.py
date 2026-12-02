#!/usr/bin/env python3
"""CPU-only: remove label fragments from per-face part labels (post-processing for any readout).

Each part keeps its largest face-connected piece; every other piece is reassigned to the label it
shares the most face contacts with, iterated until stable. Faces are connected when they share a
vertex (the fragmentation metric's graph). A piece touching no other label (a floating mesh
component) keeps its label, so K never changes and no part disappears.

--keep-skins VOX: thin walls remesh as two skins that are often separate mesh components, so a
part can come out of the vote as two equal pieces (outer + inner skin). The original rule keeps the
larger and hands the other skin to a neighbour, which shows up as a doubled part when exploded.
With this flag a piece that covers >= 1% of its sheet and lies within VOX of the rest of its own
part stays with that part, and an orphan only merges into a LARGER neighbouring piece, so speckle is
still removed but a whole sheet is never relabelled through a few stray faces.

    python reprod/clean_face_labels.py --mesh-root <run>/remeshed --labels-root <labels dir> \
        --output-root <new labels dir> [--ids-file reprod/datasets/eval_set_406_ids.txt] [--workers 32]
Writes <output-root>/<dataset>/<uid>.npy and <output-root>/clean_stats.json (fragmentation before/after).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def vertex_face_pairs(faces: np.ndarray):
    """Face pairs sharing a vertex: each face linked to the first face of each of its vertices."""
    nf = len(faces)
    fi = np.repeat(np.arange(nf), 3)
    vi = faces.reshape(-1)
    order = np.argsort(vi, kind="stable")
    vs, fs = vi[order], fi[order]
    first = np.r_[True, vs[1:] != vs[:-1]]
    rep = np.maximum.accumulate(np.where(first, np.arange(len(vs)), 0))
    a, b = fs, fs[rep]
    keep = a != b
    return a[keep], b[keep]


def pieces(labels, a, b, nf):
    same = labels[a] == labels[b]
    g = coo_matrix((np.ones(same.sum()), (a[same], b[same])), shape=(nf, nf))
    return connected_components(g, directed=False)[1]


def fragmentation(labels, a, b):
    nf = len(labels)
    cc = pieces(labels, a, b, nf)
    off, n_pieces = 0, []
    for p in np.unique(labels):
        counts = np.bincount(cc[labels == p])
        counts = counts[counts > 0]
        off += counts.sum() - counts.max()
        n_pieces.append(len(counts))
    return off / nf, float(np.mean(n_pieces))


def skin_pieces(cc, size, piece_label, best, centroids, skin_vox, sheet, min_share):
    """Pieces that lie on the other skin of their own part: covering >= min_share of their surface
    sheet (mesh component; vote speckle is ~0.001%) or >= 10% of their own label (a skin on a sheet
    that is the whole object is a small share of it), and with median distance to the rest of their
    label < skin_vox at 512. A part's inner skin is often a separate sheet that mirrors only a patch
    of its outer surface, so this is one-directional, against all of the label's other faces (densely
    sampled: a sparse sample inflates the distance by its own spacing)."""
    from scipy.spatial import cKDTree
    from reprod.readout_shell_merge import _sample
    thresh = skin_vox / 512
    rng = np.random.default_rng(0)
    sheet_size = np.bincount(sheet)
    piece_sheet = np.zeros(len(size), np.int64)
    piece_sheet[cc] = sheet
    main = set(best.values())
    label_size = np.bincount(piece_label, weights=size)
    big = (size >= min_share * sheet_size[piece_sheet]) | (size >= 0.1 * label_size[piece_label])
    cand = [c for c in np.flatnonzero(big) if c not in main]
    keep = []
    for c in cand:
        rest = np.flatnonzero((piece_label[cc] == piece_label[c]) & (cc != c))
        if len(rest) == 0:
            continue
        if len(rest) > 200_000:
            rest = rng.choice(rest, 200_000, replace=False)
        d = cKDTree(centroids[rest]).query(_sample(centroids, np.flatnonzero(cc == c)),
                                           distance_upper_bound=thresh)[0]
        if np.median(d) < thresh:
            keep.append(int(c))
    return keep


def _piece_table(labels, a, b, nf):
    cc = pieces(labels, a, b, nf)
    size = np.bincount(cc)
    piece_label = np.zeros(len(size), np.int64)
    piece_label[cc] = labels
    best = {}  # the largest piece of each label is its main piece
    for c in np.argsort(-size, kind="stable"):
        best.setdefault(int(piece_label[c]), int(c))
    return cc, size, piece_label, best


def clean(labels, a, b, max_rounds=20, centroids=None, skin_vox=0.0, min_share=0.01):
    """skin_vox > 0: each label's main piece and skins on the input labels are locked for all rounds
    (a main piece can otherwise be outgrown by another piece of its label and flip), and an orphan only
    joins the neighbouring PIECE it touches most when that piece is larger (speckle merges into its
    surroundings; a whole sheet never flips because a few stray faces of another label touch it)."""
    labels = labels.copy()
    nf = len(labels)
    ea, eb = np.r_[a, b], np.r_[b, a]
    locked = None
    if skin_vox > 0:  # surface sheets = connected components of the whole mesh
        sheet = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(nf, nf)),
                                     directed=False)[1]
        cc, size, piece_label, best = _piece_table(labels, a, b, nf)
        locked = np.isin(cc, list(best.values()) +
                         skin_pieces(cc, size, piece_label, best, centroids, skin_vox, sheet, min_share))
    for _ in range(max_rounds):
        cc, size, piece_label, best = _piece_table(labels, a, b, nf)
        n_cc = len(size)
        orphan = np.ones(n_cc, bool)
        orphan[list(best.values())] = False
        if locked is not None:
            orphan[np.unique(cc[locked])] = False
        if not orphan.any():
            break
        # contacts from orphan pieces to other labels (both directions of each pair)
        m = orphan[cc[ea]] & (labels[ea] != labels[eb])
        if not m.any():
            break
        if locked is None:
            n_lab = labels.max() + 1
            votes = coo_matrix((np.ones(m.sum()), (cc[ea[m]], labels[eb[m]])), shape=(n_cc, n_lab)).tocsr()
            touched = np.flatnonzero(np.asarray(votes.sum(1)).ravel() > 0)
            touched = touched[orphan[touched]]
            if len(touched) == 0:
                break
            new = np.asarray(votes[touched].argmax(1)).ravel()
        else:
            votes = coo_matrix((np.ones(m.sum()), (cc[ea[m]], cc[eb[m]])), shape=(n_cc, n_cc)).tocsr()
            touched = np.flatnonzero(np.asarray(votes.sum(1)).ravel() > 0)
            touched = touched[orphan[touched]]
            nbr = np.asarray(votes[touched].argmax(1)).ravel()
            grow = size[nbr] > size[touched]
            touched, new = touched[grow], piece_label[nbr[grow]]
            if len(touched) == 0:
                break
        remap = piece_label.copy()
        remap[touched] = new
        if np.array_equal(remap, piece_label):
            break
        labels = remap[cc]
    return np.unique(labels, return_inverse=True)[1].astype(np.int32)


def one(task):
    mesh_path, label_path, out_path, skin_vox = task
    from reprod import fast_obj_io
    vertices, faces = fast_obj_io.load_obj_arrays(str(mesh_path))
    faces = np.asarray(faces, np.int64)
    labels = np.unique(np.load(label_path), return_inverse=True)[1]
    if len(labels) != len(faces):
        raise ValueError(f"{label_path}: {len(labels)} labels for {len(faces)} faces")
    a, b = vertex_face_pairs(faces)
    before = fragmentation(labels, a, b)
    centroids = np.asarray(vertices, np.float64)[faces].mean(1) if skin_vox > 0 else None
    cleaned = clean(labels, a, b, centroids=centroids, skin_vox=skin_vox)
    after = fragmentation(cleaned, a, b)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".tmp.npy")
    np.save(tmp, cleaned)
    tmp.replace(out_path)
    return {"id": f"{out_path.parent.name}/{out_path.stem}", "K_before": int(labels.max() + 1),
            "K_after": int(cleaned.max() + 1), "off_before": before[0], "pieces_before": before[1],
            "off_after": after[0], "pieces_after": after[1],
            "changed_faces": float(np.mean(cleaned != np.unique(labels, return_inverse=True)[1]))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh-root", type=Path, required=True)
    parser.add_argument("--labels-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--ids-file", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--keep-skins", type=float, default=0.0, metavar="VOX",
                        help="keep a piece (>= 1%% of its sheet) with its own part when it lies within "
                             "VOX voxels at 512 of the rest of that part, e.g. 6; 0 = off (original cleanup)")
    args = parser.parse_args()
    if args.output_root.resolve() == args.labels_root.resolve():
        parser.error("--output-root must differ from --labels-root")
    if args.ids_file:
        ids = [l.strip() for l in args.ids_file.read_text().splitlines()
               if l.strip() and not l.startswith("#")]
    else:
        ids = [f"{p.parent.name}/{p.stem}" for p in sorted(args.labels_root.glob("*/*.npy"))]
    tasks = []
    for i in ids:
        ds, uid = i.split("/")
        lab, mesh = args.labels_root / ds / f"{uid}.npy", args.mesh_root / ds / f"{uid}.obj"
        if lab.is_file() and mesh.is_file():
            tasks.append((mesh, lab, args.output_root / ds / f"{uid}.npy", args.keep_skins))
    print(f"{len(tasks)} assets", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        stats = list(pool.map(one, tasks, chunksize=1))
    assert all(s["K_before"] == s["K_after"] for s in stats), "part count changed"
    summary = {k: float(np.mean([s[k] for s in stats])) for k in
               ("off_before", "off_after", "pieces_before", "pieces_after", "changed_faces")}
    summary["count"] = len(stats)
    (args.output_root / "clean_stats.json").write_text(json.dumps({"summary": summary, "results": stats}, indent=1))
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
