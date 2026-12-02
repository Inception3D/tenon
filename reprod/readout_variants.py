#!/usr/bin/env python3
"""CPU-only readout variants on dumped decoder features (readout_centroid_oracle.py --dump-dir).

Same inputs and scoring as readout_centroid_oracle.py (k=3 projection onto the run's saved
remesh, unit-box normalisation, the run's scored yaw, 10k samples/part, Hungarian on symmetric
part CD), but every labeling is derived from ONE Ward tree per asset, so variants are compared
on identical features:

  ward            shipped readout: Ward at GT K (reproduces the run; ward_matches_run)
  centroid_gt     reference: nearest-centroid with GT-placed centres (needs GT, not a method)
  ward_c1         Ward's own K cluster means, ONE nearest-centroid pass   (diagnostic)
  ward_lloyd      ... iterated to convergence (centres = means, cosine)   (idea 1)
  over3_fps_lloyd Ward cut at 3K; K centres picked from the 3K fragment means by farthest-
                  point (cosine; seeded with the largest fragment); then Lloyd   (idea 2)

ward_c1 ~ centroid_gt -> Ward finds the right parts, only its boundaries are wrong.
ward_c1 ~ ward        -> Ward's K clusters are the wrong parts (merged/killed) -> need idea 2.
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

VARIANTS = ("ward", "centroid_gt", "ward_c1", "ward_lloyd", "over3_fps_lloyd")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recon-root", type=Path, required=True)
    parser.add_argument("--whole-metrics", type=Path, required=True)
    parser.add_argument("--dump-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="results .json (resumable)")
    parser.add_argument("--uid-file", type=Path)
    parser.add_argument("--projection-k", type=int, default=3)
    parser.add_argument("--overcut", type=int, default=3)
    parser.add_argument("--max-iter", type=int, default=50)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def unit_rows(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def cluster_means(emb, labels, n):
    # One-hot sparse matmul: same float64 sums as np.add.at (verified bit-identical), ~13x faster.
    from scipy import sparse

    onehot = sparse.csr_matrix(
        (np.ones(len(labels)), (labels, np.arange(len(labels)))), shape=(n, len(labels)))
    return np.asarray(onehot @ emb.astype(np.float64, copy=False)), np.bincount(labels, minlength=n)


def nearest(emb, centres):
    return np.argmax(emb @ unit_rows(centres).astype(np.float32).T, axis=1)


def lloyd(emb, centres, max_iter):
    """Spherical k-means from fixed seeds (deterministic); an emptied centre keeps its position."""
    labels = nearest(emb, centres)
    emb64 = emb.astype(np.float64)  # hoisted: the per-iteration float64 copy was half the cost
    iters = 0
    for iters in range(1, max_iter + 1):
        sums, counts = cluster_means(emb64, labels, len(centres))
        keep = counts > 0
        centres = centres.copy()
        centres[keep] = sums[keep] / counts[keep, None]
        new = nearest(emb, centres)
        if np.array_equal(new, labels):
            break
        labels = new
    return labels, iters


def farthest_point_centres(means, sizes, k):
    u = unit_rows(means)
    chosen = [int(np.argmax(sizes))]
    dist = 1.0 - u @ u[chosen[0]]
    for _ in range(1, k):
        nxt = int(np.argmax(dist))
        chosen.append(nxt)
        dist = np.minimum(dist, 1.0 - u @ u[nxt])
    return means[chosen]


def run_one(task):
    record, yaw, dump, k_proj, overcut, max_iter = task
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial import cKDTree
    from agglo_cluster_custom import hc_cut, ward_tree
    from reprod.evaluate_generated_parts import (_load_gt_parts, _normalization, _transform_mesh,
                                               _compact_submesh, _pair_metrics, _seed)
    from reprod.evaluate_geometry import GT_TO_Y_UP, _rotation_matrix, sample_surface_points
    from reprod.extract_partflow_parts_testset import _project_to_faces, _repaired_face_adjacency
    from reprod.remesh_geometry_like_example import exported_y_up_to_internal_z_up, load_mesh

    label = f"{record['dataset']}/{record['uid']}"
    if record["dataset"] in GT_TO_Y_UP:
        raise ValueError("GT frame correction not handled here (PhysX only)")
    with np.load(dump) as d:
        vertex_embedding = np.asarray(d["embedding"], np.float32)
        raw_vertices = np.asarray(d["raw_vertices"], np.float32)
    mesh = load_mesh(Path(record["output_mesh"]))
    V, F = np.asarray(mesh.vertices), np.asarray(mesh.faces, dtype=np.int64)
    internal = exported_y_up_to_internal_z_up(V)
    emb, _ = _project_to_faces(raw_vertices, vertex_embedding, internal[F].mean(1), k_proj)
    del vertex_embedding
    K = int(record["gt_num_parts"])

    # GT parts in the scorer's frame, and each face's GT part (only for centroid_gt).
    datasets_root = Path(record["ground_truth_part_labels"]).parents[2]
    gt_whole, gt_parts, _ = _load_gt_parts(datasets_root, record["dataset"], record["uid"])
    gc_, ge = _normalization(gt_whole)
    gt_pts = [sample_surface_points(_transform_mesh(p, gc_, ge), 10_000, _seed(0, label, "gt", i))
              for i, p in enumerate(gt_parts)]
    lab_pts = np.concatenate(gt_pts)
    lab = np.concatenate([np.full(len(p), i) for i, p in enumerate(gt_pts)])
    pc, pe = _normalization(mesh)
    pred_n = _transform_mesh(mesh, pc, pe, _rotation_matrix(yaw, "y"))
    Vn, Fn = np.asarray(pred_n.vertices), np.asarray(pred_n.faces, dtype=np.int64)
    face_gt = lab[cKDTree(lab_pts).query(pred_n.triangles_center)[1]]

    n = len(F)
    info = {"id": label, "K": K, "n_faces": n}
    labelings = {}
    if K == 1:
        for v in VARIANTS:
            labelings[v] = np.zeros(n, np.int64)
    else:
        connectivity, _ = _repaired_face_adjacency(F)
        children = ward_tree(emb, connectivity)
        ward = hc_cut(K, children, n).astype(np.int64)
        labelings["ward"] = ward
        present = np.unique(face_gt)
        gt_means = np.stack([emb[face_gt == c].mean(0) for c in present])
        labelings["centroid_gt"] = nearest(emb, gt_means)
        sums, counts = cluster_means(emb, ward, K)
        labelings["ward_c1"] = nearest(emb, sums / counts[:, None])
        labelings["ward_lloyd"], info["ward_lloyd_iters"] = lloyd(
            emb, sums / counts[:, None], max_iter)
        fine = hc_cut(min(overcut * K, n), children, n).astype(np.int64)
        nf = int(fine.max()) + 1
        fsums, fcounts = cluster_means(emb, fine, nf)
        seeds = farthest_point_centres(fsums / fcounts[:, None], fcounts, K)
        labelings["over3_fps_lloyd"], info["over3_fps_lloyd_iters"] = lloyd(emb, seeds, max_iter)

    saved = Path(record["face_labels"])
    if saved.is_file():
        info["ward_matches_run"] = float((np.load(saved) == labelings["ward"]).mean())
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


def summarize(results):
    ok = [r for r in results if "error" not in r]
    print(f"n={len(ok)} (errors {len(results) - len(ok)})")
    for v in VARIANTS:
        cd = np.array([r[f"{v}_cd"] for r in ok]); f1 = np.array([r[f"{v}_f1"] for r in ok])
        base = np.array([r["ward_cd"] for r in ok])
        print(f"  {v:16s} partCD {cd.mean():.4f}  F1 {f1.mean():.4f}  "
              f"better/worse than ward (CD): {(cd < base - 1e-6).sum()}/{(cd > base + 1e-6).sum()}")


def main() -> int:
    args = parse_args()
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
        tasks.append((r, yaws[label], dump, args.projection_k, args.overcut, args.max_iter))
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
            print(f"[{i}/{len(tasks)}] {str(info)[:260]}", flush=True)
            tmp = args.output.with_name(args.output.name + ".tmp")
            tmp.write_text(json.dumps(results, indent=1))
            tmp.replace(args.output)
    summarize(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
