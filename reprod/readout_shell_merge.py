#!/usr/bin/env python3
"""CPU-only: face Ward with a nested-shell merge, from the same dumped features as readout_voxel.py.

Thin walls decode as two parallel skins a few voxels apart, and Ward at GT K sometimes spends a
part on one whole skin, so the exploded view shows that surface twice. Here the face Ward tree is
cut at K+m and the closest pair of clusters that are offset copies of each other is merged until K
remain. A pair is a shell pair when BOTH directed median nearest-centroid distances are below
--thresh-vox voxels at 512: two skins of one wall score ~2-5, parts that only touch along a seam
score high (most of each part is far from the other). m grows while the extra cut can be absorbed
by shell merges and stops at the first m that needs a non-shell merge (at most --max-extra, default
K), so each asset over-splits only as far as its skins go. Purely geometric: the features only
build the tree.

--space voxel does the same on the voxel Ward tree (26-neighbour lattice, as readout_voxel.py's
ward_vox26), with shell distances on the voxel positions, then the k=3 vote to faces.

Writes face labels <save-labels>/ward_{face,vox26}_shell/<dataset>/<uid>.npy for
export_label_parts.py + evaluate_generated_parts.py. Per asset it records m, the merges, and the number of shell pairs
among the parts of each labeling: ward_face, ward_face_shell, every --extra-labels dir, and GT
(control: real parts that sit close, e.g. a door in its frame, also count).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reprod"))

RESOLUTION = 512
SAMPLE_CAP = 20_000  # points per cluster for the shell distance (as the 2026-10-27 Sonic test)
GT_SAMPLES = 10_000


def _sample(points: np.ndarray, idx: np.ndarray) -> np.ndarray:
    if len(idx) > SAMPLE_CAP:
        idx = np.random.default_rng(len(idx)).choice(idx, SAMPLE_CAP, replace=False)
    return points[idx]


def _shell_distance(pa, ta, pb, tb, thresh: float) -> float:
    """max of the two directed median nearest-point distances (small only for offset copies).
    Queries stop at `thresh`, so values >= thresh come back as inf (only < thresh is ever used)."""
    da = np.median(tb.query(pa, distance_upper_bound=thresh)[0])
    if da >= thresh:
        return np.inf
    return float(max(da, np.median(ta.query(pb, distance_upper_bound=thresh)[0])))


class ShellCache:
    """Sampled clouds, KD-trees and pair distances keyed by face set, so the K+1..K+m cuts (each
    one split away from the last) and the pair counts reuse each other's work."""

    def __init__(self, points: np.ndarray, thresh: float):
        self.points, self.thresh = points, thresh
        self.clouds, self.dist = {}, {}

    def add(self, idx: np.ndarray):
        """idx: sorted face indices. Returns the set's key."""
        from scipy.spatial import cKDTree
        key = (len(idx), int(idx[0]), int(idx[-1]), int(idx.sum()))
        if key not in self.clouds:
            cloud = _sample(self.points, idx)
            self.clouds[key] = (cloud, cKDTree(cloud))
        return key

    def distance(self, ka, kb) -> float:
        pair = (ka, kb) if ka < kb else (kb, ka)
        if pair not in self.dist:
            self.dist[pair] = _shell_distance(*self.clouds[pair[0]], *self.clouds[pair[1]], self.thresh)
        return self.dist[pair]


def count_shell_pairs(cache: ShellCache, labels: np.ndarray) -> int:
    keys = [cache.add(np.flatnonzero(labels == c)) for c in np.unique(labels)]
    return sum(cache.distance(a, b) < cache.thresh
               for i, a in enumerate(keys) for b in keys[i + 1:])


def merge_shells(labels: np.ndarray, k: int, cache: ShellCache):
    """Greedily merge the closest shell pair until k clusters remain.

    Returns (labels 0..k-1, merges, None), or (None, merges, failing distance) when the closest
    remaining pair is not a shell pair."""
    groups = {int(c): np.flatnonzero(labels == c) for c in np.unique(labels)}
    keys = {c: cache.add(g) for c, g in groups.items()}
    merges = []
    while len(groups) > k:
        ids = sorted(groups)
        d, a, b = min((cache.distance(keys[a], keys[b]), a, b)
                      for i, a in enumerate(ids) for b in ids[i + 1:])
        if d >= cache.thresh:
            return None, merges, d
        merges.append({"dist_vox": d * RESOLUTION, "faces": [len(groups[a]), len(groups[b])]})
        groups[a] = np.sort(np.concatenate([groups[a], groups.pop(b)]))
        keys[a] = cache.add(groups[a]); del keys[b]
    out = np.empty(len(labels), np.int32)
    for new, c in enumerate(sorted(groups)):
        out[groups[c]] = new
    return out, merges, None


def run_one(task):
    record, dump, k_proj, thresh_vox, max_extra, save_dir, extra_labels, space, reference = task
    from agglo_cluster_custom import hc_cut, ward_tree
    from reprod.evaluate_generated_parts import _load_gt_parts, _normalization, _transform_mesh, _seed
    from reprod.evaluate_geometry import sample_surface_points
    from reprod.extract_partflow_parts_testset import _project_to_faces, _repaired_face_adjacency
    from reprod.readout_voxel import partition_agreement
    from reprod.remesh_geometry_like_example import exported_y_up_to_internal_z_up, load_mesh

    t0 = time.time()
    label = f"{record['dataset']}/{record['uid']}"
    with np.load(dump) as d:
        vertex_embedding = np.asarray(d["embedding"], np.float32)
        raw_vertices = np.asarray(d["raw_vertices"], np.float32)
    mesh = load_mesh(Path(record["output_mesh"]))
    V, F = np.asarray(mesh.vertices), np.asarray(mesh.faces, dtype=np.int64)
    # Decoder cube units ([-0.5, 0.5]), so 1/512 = one voxel; the frame rotation is irrelevant here.
    cent = V[F].mean(1)
    K = int(record["gt_num_parts"])
    n = len(F)
    thresh = thresh_vox / RESOLUTION
    info = {"id": label, "K": K, "n_faces": n}
    cache = ShellCache(cent, thresh)

    if K == 1:
        ward = shell = np.zeros(n, np.int32)
        info.update(m=0, merges=[])
    else:
        centres = exported_y_up_to_internal_z_up(V)[F].mean(1)
        if space == "face":
            emb, _ = _project_to_faces(raw_vertices, vertex_embedding, centres, k_proj)
            del vertex_embedding
            connectivity, _ = _repaired_face_adjacency(F)
            children = ward_tree(emb, connectivity)
            del emb, connectivity
            leaves, tree_cache = n, cache
        else:
            from scipy.spatial import cKDTree
            from reprod.readout_variants import unit_rows
            from reprod.readout_voxel import lattice_adjacency
            _, nn = cKDTree(raw_vertices).query(centres, k=3)
            vox = unit_rows(vertex_embedding).astype(np.float32)
            del vertex_embedding
            graph = lattice_adjacency(raw_vertices, 26)[0]
            children = ward_tree(vox, graph)
            del vox, graph
            leaves, tree_cache = len(raw_vertices), ShellCache(raw_vertices.astype(np.float64), thresh)
        info["t_tree"] = time.time() - t0
        ward = hc_cut(K, children, leaves).astype(np.int32)
        shell, m, merges = ward, 0, []
        for extra in range(1, (max_extra or K) + 1):
            lab, mg, fail = merge_shells(hc_cut(K + extra, children, leaves), K, tree_cache)
            if lab is None:
                info["stop_dist_vox"] = None if np.isinf(fail) else fail * RESOLUTION
                break
            shell, m, merges = lab, extra, mg
        info.update(m=m, merges=merges)
        if space == "voxel":
            from reprod.readout_voxel import vote_to_faces
            ward, shell = vote_to_faces(ward, nn), vote_to_faces(shell, nn)

    base = "ward_face" if space == "face" else "ward_vox26"
    saved = (Path(record["face_labels"]) if space == "face"
             else reference / record["dataset"] / f"{record['uid']}.npy" if reference else Path("/nonexistent"))
    if saved.is_file():
        info["ward_matches_run"] = partition_agreement(np.load(saved), ward)
    info["changed_faces"] = 1.0 - partition_agreement(ward, shell)

    if save_dir is not None:
        dest = save_dir / f"{base}_shell" / record["dataset"] / f"{record['uid']}.npy"
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.stem + ".tmp.npy")
        np.save(tmp, np.unique(shell, return_inverse=True)[1].astype(np.int32))
        tmp.replace(dest)

    pairs = {base: count_shell_pairs(cache, ward), f"{base}_shell": count_shell_pairs(cache, shell)}
    for name, root in extra_labels.items():
        path = root / record["dataset"] / f"{record['uid']}.npy"
        if path.is_file():
            pairs[name] = count_shell_pairs(cache, np.load(path))
    # GT control in the scorer's normalised frame (max extent 1, ~ the decoder cube), area samples
    # because GT meshes are often a few large triangles.
    datasets_root = Path(record["ground_truth_part_labels"]).parents[2]
    gt_whole, gt_parts, _ = _load_gt_parts(datasets_root, record["dataset"], record["uid"])
    gc_, ge = _normalization(gt_whole)
    gt_pts = [sample_surface_points(_transform_mesh(p, gc_, ge), GT_SAMPLES, _seed(0, label, "gt", i))
              for i, p in enumerate(gt_parts)]
    gt_cache = ShellCache(np.concatenate(gt_pts), thresh)
    offsets = np.cumsum([0] + [len(p) for p in gt_pts])
    gt_keys = [gt_cache.add(np.arange(offsets[i], offsets[i + 1])) for i in range(len(gt_pts))]
    pairs["gt"] = sum(gt_cache.distance(a, b) < thresh
                      for i, a in enumerate(gt_keys) for b in gt_keys[i + 1:])
    info["shell_pairs"] = pairs
    info["t_total"] = time.time() - t0
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recon-root", type=Path, required=True, help="parts_gt_k dir (face Ward run)")
    parser.add_argument("--dump-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="results .json (resumable)")
    parser.add_argument("--uid-file", type=Path)
    parser.add_argument("--projection-k", type=int, default=3)
    parser.add_argument("--thresh-vox", type=float, default=6.0)
    parser.add_argument("--max-extra", type=int, default=0, help="cap on m (0 = K)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--save-labels", type=Path, default=None)
    parser.add_argument("--space", choices=("face", "voxel"), default="face")
    parser.add_argument("--reference-labels", type=Path, default=None,
                        help="voxel space: the run's ward_vox26 face labels, to check the re-cut tree")
    parser.add_argument("--extra-labels", action="append", default=[],
                        help="name=labels_root, counted for shell pairs only (repeatable)")
    args = parser.parse_args()

    extra = dict(item.split("=", 1) for item in args.extra_labels)
    extra = {k: Path(v) for k, v in extra.items()}
    records = json.loads((args.recon_root / "manifest_merged.json").read_text())["records"]
    records = [r for r in records if r.get("status") == "success"]
    if args.uid_file:
        wanted = {l.strip() for l in args.uid_file.read_text().splitlines() if l.strip()}
        records = [r for r in records if r["uid"] in wanted or f"{r['dataset']}/{r['uid']}" in wanted]
    results = json.loads(args.output.read_text()) if args.output.is_file() else []
    done = {r["id"] for r in results if "error" not in r}
    results = [r for r in results if r["id"] in done]
    tasks = []
    for r in records:
        dump = args.dump_dir / r["dataset"] / f"{r['uid']}.npz"
        if f"{r['dataset']}/{r['uid']}" in done or not dump.is_file():
            continue
        tasks.append((r, dump, args.projection_k, args.thresh_vox, args.max_extra, args.save_labels, extra,
                      args.space, args.reference_labels))
    print(f"{len(tasks)} to run, {len(done)} done", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(run_one, t): t for t in tasks}
        for i, fut in enumerate(as_completed(futures), 1):
            t = futures[fut]
            try:
                info = fut.result()
            except Exception as error:
                info = {"id": f"{t[0]['dataset']}/{t[0]['uid']}", "error": repr(error)}
            results.append(info)
            tmp = args.output.with_suffix(".tmp")
            tmp.write_text(json.dumps(results, indent=1))
            tmp.replace(args.output)
            print(f"[{i}/{len(tasks)}] {info['id']} m={info.get('m')} "
                  f"pairs={info.get('shell_pairs')} {info.get('error', '')}", flush=True)
    ok = [r for r in results if "error" not in r]
    print(f"n={len(ok)} errors={len(results) - len(ok)}  assets with m>0: "
          f"{sum(r['m'] > 0 for r in ok)}  mean changed faces {np.mean([r['changed_faces'] for r in ok]):.4f}")
    for name in sorted({k for r in ok for k in r["shell_pairs"]}):
        v = [r["shell_pairs"][name] for r in ok if name in r["shell_pairs"]]
        print(f"  shell pairs {name:18s} assets>0 {sum(x > 0 for x in v)}/{len(v)}  mean {np.mean(v):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
