#!/usr/bin/env python3
"""CPU-only: cluster on the decoder's VOXELS (dual vertices) and carry labels to the faces.

Same inputs, frame and scoring as readout_variants.py (dumped features from
readout_centroid_oracle.py --dump-dir, the run's saved remesh, its scored yaw, 10k samples/part,
Hungarian on symmetric part CD). Labelings, all at GT K:

  ward_face         shipped readout: Ward on k=3-projected face features, repaired face adjacency
  ward_lloyd_face   ... then spherical Lloyd from the Ward means (opt-in: fragments parts on generated meshes)
  ward_vox6         Ward on the unit-normalised voxel embeddings, 6-neighbour lattice adjacency
  ward_vox26        ... 26-neighbour lattice adjacency
  ward_lloyd_vox26  ward_vox26 then Lloyd on the voxels

Voxel labels reach the faces by the k=3 nearest voxels to each face centre (majority vote, the
nearest voxel breaks a three-way tie) -- the same neighbours the feature projection uses.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reprod"))

from reprod.readout_variants import cluster_means, lloyd, unit_rows  # noqa: E402

ALL_VARIANTS = ("ward_face", "ward_lloyd_face", "ward_vox6", "ward_vox26", "ward_lloyd_vox26")
# Default = plain Ward. Lloyd ignores connectivity and fragments parts on generated meshes (~22%
# of faces off their part's largest piece vs ~9% for Ward, ~250 vs ~35 pieces/part) for a small
# CD gain, so the Lloyd variants are opt-in. Only requested variants are scored/saved; vox6
# (fragments diagonal shells, lost to vox26 on the 100-asset test) only runs when asked for.
DEFAULT_VARIANTS = ("ward_face", "ward_vox26")
RESOLUTION = 512


def lattice_adjacency(raw_vertices: np.ndarray, neighbourhood: int):
    """Symmetric [n, n] adjacency between dual vertices whose voxel cells touch."""
    from scipy.sparse import coo_matrix

    cells = np.floor((raw_vertices.astype(np.float64) + 0.5) * RESOLUTION).astype(np.int64) + 1
    side = int(cells.max()) + 2
    keys = (cells[:, 0] * side + cells[:, 1]) * side + cells[:, 2]
    order = np.argsort(keys)
    sorted_keys = keys[order]
    if neighbourhood == 6:
        offsets = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    else:  # 26: one of each +/- pair
        offsets = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                   if (dx, dy, dz) > (0, 0, 0)]
    rows, cols = [], []
    for dx, dy, dz in offsets:
        target = keys + (dx * side + dy) * side + dz
        pos = np.searchsorted(sorted_keys, target)
        pos = np.minimum(pos, len(sorted_keys) - 1)
        hit = sorted_keys[pos] == target
        src = np.flatnonzero(hit)
        dst = order[pos[hit]]
        keep = src != dst
        rows.append(src[keep]); cols.append(dst[keep])
    r = np.concatenate(rows); c = np.concatenate(cols)
    n = len(raw_vertices)
    graph = coo_matrix((np.ones(2 * len(r), np.int8), (np.r_[r, c], np.r_[c, r])), shape=(n, n))
    # Same cheap repair as the face path (_repaired_face_adjacency / PartField): chain each
    # component's first vertex in component-id order, so ward_tree never falls back to sklearn's
    # dense feature-space bridging (infeasible at millions of voxels).
    from scipy.sparse.csgraph import connected_components
    count, comp = connected_components(graph.tocsr(), directed=False)
    if count > 1:
        rep = np.unique(comp, return_index=True)[1]
        a, b = rep[:-1], rep[1:]
        graph = coo_matrix((np.r_[graph.data, np.ones(2 * len(a), np.int8)],
                            (np.r_[graph.row, a, b], np.r_[graph.col, b, a])), shape=(n, n))
    return graph.tocsr(), int(len(np.unique(keys))), int(count)


def lloyd_keep(emb: np.ndarray, labels: np.ndarray, k: int, max_iter: int):
    """Lloyd from the Ward means; keep Ward if a part empties (extract_partflow_parts_testset)."""
    sums, counts = cluster_means(emb, labels, k)
    refined, iters = lloyd(emb, sums / counts[:, None], max_iter)
    return (labels, iters) if len(np.unique(refined)) != k else (refined, iters)


def partition_agreement(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of faces on which two labelings agree under the best one-to-one label matching
    (the extractor and hc_cut may number the same clusters differently)."""
    from scipy.optimize import linear_sum_assignment
    a = np.unique(a, return_inverse=True)[1]
    b = np.unique(b, return_inverse=True)[1]
    table = np.zeros((a.max() + 1, b.max() + 1), np.int64)
    np.add.at(table, (a, b), 1)
    rows, cols = linear_sum_assignment(-table)
    return float(table[rows, cols].sum() / len(a))


def vote_to_faces(voxel_labels: np.ndarray, nn: np.ndarray) -> np.ndarray:
    v = voxel_labels[nn]  # [F, 3], column 0 = nearest
    out = v[:, 0].copy()
    pair12 = (v[:, 1] == v[:, 2]) & (v[:, 0] != v[:, 1])
    out[pair12] = v[pair12, 1]
    return out


def run_one(task):
    record, yaw, dump, k_proj, max_iter, save_dir, variants = task
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial import cKDTree
    from agglo_cluster_custom import hc_cut, ward_tree
    from reprod.evaluate_generated_parts import (_load_gt_parts, _normalization, _transform_mesh,
                                               _compact_submesh, _pair_metrics, _seed)
    from reprod.evaluate_geometry import _rotation_matrix, sample_surface_points
    from reprod.extract_partflow_parts_testset import _project_to_faces, _repaired_face_adjacency
    from reprod.remesh_geometry_like_example import exported_y_up_to_internal_z_up, load_mesh

    label = f"{record['dataset']}/{record['uid']}"
    # _load_gt_parts already brings GT_TO_Y_UP datasets (SimReady) to +Y up, as the main scorer.
    with np.load(dump) as d:
        vertex_embedding = np.asarray(d["embedding"], np.float32)
        raw_vertices = np.asarray(d["raw_vertices"], np.float32)
    mesh = load_mesh(Path(record["output_mesh"]))
    V, F = np.asarray(mesh.vertices), np.asarray(mesh.faces, dtype=np.int64)
    centres = exported_y_up_to_internal_z_up(V)[F].mean(1)
    emb, _ = _project_to_faces(raw_vertices, vertex_embedding, centres, k_proj)
    _, nn = cKDTree(raw_vertices).query(centres, k=3)
    K = int(record["gt_num_parts"])
    n = len(F)
    info = {"id": label, "K": K, "n_faces": n, "n_voxels": len(raw_vertices)}
    labelings = {}
    if K == 1:
        for v in ("ward_face", *variants):
            labelings[v] = np.zeros(n, np.int64)
    else:
        if {"ward_face", "ward_lloyd_face"} & set(variants):  # voxel-only runs skip the face path
            connectivity, _ = _repaired_face_adjacency(F)
            ward = hc_cut(K, ward_tree(emb, connectivity), n).astype(np.int64)
            labelings["ward_face"] = ward
            if "ward_lloyd_face" in variants:
                labelings["ward_lloyd_face"], _ = lloyd_keep(emb, ward, K, max_iter)
            del connectivity
        del emb
        vox = unit_rows(vertex_embedding).astype(np.float32)
        del vertex_embedding
        nv = len(vox)
        hoods = [h for h in (6, 26) if f"ward_vox{h}" in variants]
        if "ward_lloyd_vox26" in variants and 26 not in hoods:
            hoods.append(26)
        for hood in hoods:
            graph, info["n_cells"], info[f"vox{hood}_components"] = lattice_adjacency(
                raw_vertices, hood)
            vlab = hc_cut(K, ward_tree(vox, graph), nv).astype(np.int64)
            del graph
            labelings[f"ward_vox{hood}"] = vote_to_faces(vlab, nn)
            if hood == 26 and "ward_lloyd_vox26" in variants:
                vl, info["vox_lloyd_iters"] = lloyd_keep(vox, vlab, K, max_iter)
                labelings["ward_lloyd_vox26"] = vote_to_faces(vl, nn)
        del vox

    saved = Path(record["face_labels"])
    if saved.is_file() and "ward_face" in labelings:
        info["ward_matches_run"] = partition_agreement(np.load(saved), labelings["ward_face"])
    labelings = {name: labels for name, labels in labelings.items() if name in variants}

    if save_dir is not None:  # face labels per variant, for the official export + scorer
        for name, labels in labelings.items():
            dest = save_dir / name / record["dataset"] / f"{record['uid']}.npy"
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.stem + ".tmp.npy")
            np.save(tmp, np.unique(labels, return_inverse=True)[1].astype(np.int32))
            tmp.replace(dest)

    datasets_root = Path(record["ground_truth_part_labels"]).parents[2]
    gt_whole, gt_parts, _ = _load_gt_parts(datasets_root, record["dataset"], record["uid"])
    gc_, ge = _normalization(gt_whole)
    gt_pts = [sample_surface_points(_transform_mesh(p, gc_, ge), 10_000, _seed(0, label, "gt", i))
              for i, p in enumerate(gt_parts)]
    pc, pe = _normalization(mesh)
    pred_n = _transform_mesh(mesh, pc, pe, _rotation_matrix(yaw, "y"))
    Vn, Fn = np.asarray(pred_n.vertices), np.asarray(pred_n.faces, dtype=np.int64)
    for name, labels in labelings.items():
        parts = [_compact_submesh(Vn, Fn, labels == c) for c in np.unique(labels)]
        pred_pts = [sample_surface_points(p, 10_000, _seed(0, label, "pred", i))
                    for i, p in enumerate(parts)]
        M = np.empty((len(pred_pts), len(gt_pts))); vals = {}
        for i, p in enumerate(pred_pts):
            for j, g in enumerate(gt_pts):
                v = _pair_metrics(p, g, (0.1,), 1); M[i, j] = v["cd"]; vals[i, j] = v
        pi, gi = linear_sum_assignment(M)
        matched = [vals[i, j] for i, j in zip(pi, gi)]
        info[f"{name}_cd"] = float(np.mean([v["cd"] for v in matched]))
        info[f"{name}_f1"] = float(sum(v["f1"]["0.1"]["f1"] for v in matched)
                                   / max(len(pred_pts), len(gt_pts)))
        info[f"{name}_parts"] = len(parts)
    return info


def summarize(results, variants):
    ok = [r for r in results if "error" not in r]
    print(f"n={len(ok)} (errors {len(results) - len(ok)})")
    base = np.array([r[f"{variants[0]}_cd"] for r in ok])
    for v in variants:
        cd = np.array([r[f"{v}_cd"] for r in ok]); f1 = np.array([r[f"{v}_f1"] for r in ok])
        print(f"  {v:18s} partCD {cd.mean():.4f}  F1 {f1.mean():.4f}  "
              f"better/worse than {variants[0]} (CD): {(cd < base - 1e-6).sum()}/{(cd > base + 1e-6).sum()}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recon-root", type=Path, required=True)
    parser.add_argument("--whole-metrics", type=Path, required=True)
    parser.add_argument("--dump-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="results .json (resumable)")
    parser.add_argument("--uid-file", type=Path)
    parser.add_argument("--projection-k", type=int, default=3)
    parser.add_argument("--max-iter", type=int, default=50)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--variants", default=",".join(DEFAULT_VARIANTS),
                        help=f"comma list from {','.join(ALL_VARIANTS)}")
    parser.add_argument("--save-labels", type=Path, default=None,
                        help="also write <dir>/<variant>/<dataset>/<uid>.npy face labels")
    args = parser.parse_args()

    variants = tuple(v for v in args.variants.split(",") if v)
    if not variants or set(variants) - set(ALL_VARIANTS):
        parser.error(f"--variants: comma list from {ALL_VARIANTS} (first = comparison baseline)")
    records = json.loads((args.recon_root / "manifest_merged.json").read_text())["records"]
    records = [r for r in records if r.get("status") == "success"]
    if args.uid_file:
        wanted = {l.strip() for l in args.uid_file.read_text().splitlines() if l.strip()}
        records = [r for r in records if r["uid"] in wanted]
    whole = json.loads(args.whole_metrics.read_text())["results"]
    yaws = {r["id"]: float(r["metrics"]["selected"]["yaw_degrees"])
            for r in whole if r.get("status", "success") == "success"}
    results = json.loads(args.output.read_text()) if args.output.is_file() else []
    done = {r["id"] for r in results if "error" not in r}
    results = [r for r in results if r["id"] in done]
    tasks = []
    for r in records:
        label = f"{r['dataset']}/{r['uid']}"
        dump = args.dump_dir / r["dataset"] / f"{r['uid']}.npz"
        if label in done or label not in yaws or not dump.is_file():
            continue
        tasks.append((r, yaws[label], dump, args.projection_k, args.max_iter, args.save_labels, variants))
    print(f"{len(tasks)} to run, {len(done)} done", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(run_one, t): t for t in tasks}
        for i, fut in enumerate(as_completed(futures), 1):
            t = futures[fut]
            try:
                info = fut.result()
            except Exception as error:
                info = {"id": f"{t[0]['dataset']}/{t[0]['uid']}",
                        "error": f"{type(error).__name__}: {error}"}
            results.append(info)
            print(f"[{i}/{len(tasks)}] {str(info)[:300]}", flush=True)
            tmp = args.output.with_name(args.output.name + ".tmp")
            tmp.write_text(json.dumps(results, indent=1))
            tmp.replace(args.output)
    summarize(results, variants)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
