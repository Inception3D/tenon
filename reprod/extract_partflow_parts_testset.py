#!/usr/bin/env python3
"""Reproduce PartFlow part embeddings and export parts on the remeshed outputs.

The geometry benchmark intentionally discarded the decoder's part embedding.  This
runner repeats only the deterministic SLat/decoder pass, projects its normalized
dual-vertex embeddings to the final 512-remesh faces, and applies the same repaired
face-adjacency Ward readout as ``eval_parts.py``.  GT labels supply K only; assets
above ``--max-gt-parts`` are excluded from the common evaluation set.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Sequence

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
DEFAULT_SOURCE_MANIFEST = REPO_ROOT / "reprod/results_gen/partflow/manifest_merged.json"
DEFAULT_REMESH_MANIFEST = REPO_ROOT / "reprod/results_gen/partflow_remeshed/manifest_merged.json"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "reprod/results_gen/partflow_parts_gt_k"
DEFAULT_PARTFLOW_RUN = REPO_ROOT / "checkpoints" / "shape_flow_image"
PROTOCOL_FAMILY = "remesh_faces_chain_ward_v1"


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _atomic_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + f".{os.getpid()}.tmp.npy")
    np.save(temporary, value)
    temporary.replace(path)


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp.npz")
    np.savez(temporary, **arrays)
    temporary.replace(path)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _parse_part_count_overrides(values: Sequence[str] | None) -> dict[tuple[str, str], int]:
    """Parse repeatable ``DATASET/UID=K`` overrides for inputs without GT labels."""

    overrides: dict[tuple[str, str], int] = {}
    for value in values or []:
        selector, separator, count_text = value.rpartition("=")
        dataset, slash, uid = selector.partition("/")
        if not separator or not slash or not dataset or not uid:
            raise ValueError(
                f"Invalid --part-count {value!r}; expected DATASET/UID=K"
            )
        try:
            count = int(count_text)
        except ValueError as error:
            raise ValueError(
                f"Invalid --part-count {value!r}; K must be an integer"
            ) from error
        if count < 1:
            raise ValueError(f"Invalid --part-count {value!r}; K must be positive")
        key = (dataset, uid)
        if key in overrides:
            raise ValueError(f"Duplicate --part-count override for {dataset}/{uid}")
        overrides[key] = count
    return overrides


def _recover_source_settings(source: dict[str, Any], source_manifest: Path) -> dict[str, Any]:
    """Recover inference settings omitted by the old merged-manifest utility."""

    if source.get("partflow_run"):
        return source
    candidates = source.get("settings", {}).get("merged_shards", [])
    for candidate in candidates:
        path = Path(candidate).expanduser()
        if not path.is_absolute():
            path = source_manifest.parent / path
        if not path.is_file():
            continue
        shard = _read_json(path)
        if shard.get("partflow_run") and shard.get("sampler"):
            return shard
    return {}


def _valid_parts_marker(
    path: Path,
    protocol_version: str,
    expected_parts: int | None = None,
) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        value = _read_json(path)
        outputs = value.get("output_parts", [])
        if (
            value.get("protocol_version") == protocol_version
            and outputs
            and (expected_parts is None or len(outputs) == expected_parts)
            and all(Path(item).is_file() for item in outputs)
        ):
            return value
    except (OSError, ValueError, TypeError):
        pass
    return None


def _project_to_faces(
    source_xyz: np.ndarray,
    source_embedding: np.ndarray,
    face_xyz: np.ndarray,
    k: int,
) -> tuple[np.ndarray, dict[str, float]]:
    """Match ``eval_parts.py``'s deterministic k-NN face projection."""

    from scipy.spatial import cKDTree

    if k < 1:
        raise ValueError("projection k must be positive")
    k = min(k, len(source_xyz))
    projection_workers = int(os.environ.get("PARTFLOW_PROJECTION_THREADS", "1"))
    if projection_workers < 1:
        raise ValueError("PARTFLOW_PROJECTION_THREADS must be positive")
    distance, index = cKDTree(source_xyz).query(
        face_xyz, k=k, workers=projection_workers
    )
    if k == 1:
        feature = source_embedding[index]
        nearest_distance = distance
    else:
        weight = 1.0 / np.maximum(distance, 1e-8)
        weight /= weight.sum(1, keepdims=True)
        feature = np.einsum(
            "fk,fkd->fd", weight, source_embedding[index], optimize=True
        )
        nearest_distance = distance[:, 0]
    feature /= np.maximum(np.linalg.norm(feature, axis=1, keepdims=True), 1e-12)
    stats = {
        "nearest_mean": float(nearest_distance.mean()),
        "nearest_p50": float(np.percentile(nearest_distance, 50)),
        "nearest_p95": float(np.percentile(nearest_distance, 95)),
        "nearest_p99": float(np.percentile(nearest_distance, 99)),
        "nearest_max": float(nearest_distance.max()),
    }
    return feature.astype(np.float32, copy=False), stats


def _repaired_face_adjacency(faces: np.ndarray):
    """Face adjacency with PartField's cheap disconnected-component repair.

    Faces sharing an undirected edge are adjacent.  If that graph is disconnected,
    component representatives are connected in component-id order using C-1 edges.
    This is the established ``eval_parts.py``/PartField option-0 behavior and, most
    importantly, prevents sklearn from invoking its dense all-pairs graph repair.
    """

    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n_faces = len(faces)
    edges = np.concatenate(
        (faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]), axis=0
    )
    owners = np.tile(np.arange(n_faces, dtype=np.int64), 3)
    edges.sort(axis=1)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, owners = edges[order], owners[order]

    change = np.r_[True, np.any(edges[1:] != edges[:-1], axis=1), True]
    bounds = np.flatnonzero(change)
    run_sizes = np.diff(bounds)

    # The overwhelmingly common manifold case has exactly two incident faces and
    # can be assembled without millions of tiny Python arrays.  Preserve the old
    # all-pairs behavior for the rare non-manifold edge with >2 incident faces.
    pair_starts = bounds[:-1][run_sizes == 2]
    row_chunks = [owners[pair_starts]]
    col_chunks = [owners[pair_starts + 1]]
    for start, size in zip(bounds[:-1][run_sizes > 2], run_sizes[run_sizes > 2]):
        incident = np.unique(owners[start : start + size])
        if len(incident) > 1:
            left, right = np.triu_indices(len(incident), 1)
            row_chunks.append(incident[left])
            col_chunks.append(incident[right])
    row = np.concatenate(row_chunks) if row_chunks else np.empty(0, dtype=np.int64)
    col = np.concatenate(col_chunks) if col_chunks else np.empty(0, dtype=np.int64)
    rr, cc = np.r_[row, col], np.r_[col, row]
    graph = coo_matrix(
        (np.ones(len(rr), np.int8), (rr, cc)), shape=(n_faces, n_faces)
    ).tocsr()

    component_count, component_labels = connected_components(graph, directed=False)
    if component_count > 1:
        representatives = np.unique(component_labels, return_index=True)[1]
        left, right = representatives[:-1], representatives[1:]
        rr, cc = np.r_[left, right], np.r_[right, left]
        graph = graph + coo_matrix(
            (np.ones(len(rr), np.int8), (rr, cc)), shape=(n_faces, n_faces)
        ).tocsr()
    return graph, int(component_count)


def _cluster_part_embeddings(
    faces: np.ndarray,
    embedding: np.ndarray,
    count: int,
    method: str,
) -> tuple[np.ndarray, int]:
    """Cluster projected remesh-face embeddings using the established protocol."""

    from threadpoolctl import threadpool_limits

    # Ward's merge loop is sequential. Extra BLAS/OpenMP workers only spin and
    # reduce the number of assets that can be clustered concurrently; one thread
    # preserves the exact tree while making the host-level shard pool efficient.
    cluster_threads = int(os.environ.get("PARTFLOW_CLUSTER_THREADS", "1"))
    if cluster_threads < 1:
        raise ValueError("PARTFLOW_CLUSTER_THREADS must be positive")
    with threadpool_limits(limits=cluster_threads):
        if method == "kmeans":
            from sklearn.cluster import KMeans

            rng = np.random.default_rng(0)
            subset = embedding[
                rng.choice(len(embedding), min(50_000, len(embedding)), replace=False)
            ]
            labels = KMeans(n_clusters=count, random_state=0).fit(subset).predict(embedding)
            return labels.astype(np.int32, copy=False), 0

        n_faces = len(faces)
        count = int(max(1, min(count, n_faces)))
        if count == 1:
            return np.zeros(n_faces, dtype=np.int32), 1
        connectivity, component_count = _repaired_face_adjacency(faces)
        # PARTFLOW_WARD_OVERCUT=m (>1): cut the Ward tree at m*k, then _merge_fragments to k.
        overcut = int(os.environ.get("PARTFLOW_WARD_OVERCUT", "1"))
        if os.environ.get("WARD_IMPL", "custom") == "custom":
            # agglo_cluster_custom: sklearn's exact children_, and hc_cut gives labels_ with the
            # same ids (the label smoothing below breaks ties by id). WARD_IMPL=sklearn = reference.
            from agglo_cluster_custom import hc_cut, ward_tree

            children = ward_tree(embedding, connectivity)
            if overcut > 1:
                fine = hc_cut(min(overcut * count, n_faces), children, n_faces)
                return _merge_fragments(fine, embedding, count), component_count
            return hc_cut(count, children, n_faces).astype(np.int32, copy=False), component_count

        from sklearn.cluster import AgglomerativeClustering

        model = AgglomerativeClustering(
            connectivity=connectivity,
            n_clusters=min(overcut * count, n_faces),
            compute_full_tree=True,
            linkage="ward",
        ).fit(embedding)
        if overcut > 1:
            return _merge_fragments(model.labels_, embedding, count), component_count
        return model.labels_.astype(np.int32, copy=False), component_count


def _merge_fragments(fine: np.ndarray, embedding: np.ndarray, count: int) -> np.ndarray:
    """Merge an over-cut Ward partition down to `count` parts in feature space.

    Ward's variance cost absorbs small parts into large neighbours early, so cutting at
    k*overcut lets them survive as fragments; unweighted average linkage on the fragments'
    mean embeddings (cosine, no size term, no adjacency) then merges back to k.
    """

    from scipy.cluster.hierarchy import fcluster, linkage

    ids, fine = np.unique(fine, return_inverse=True)
    if len(ids) <= count:
        return fine.astype(np.int32, copy=False)
    sums = np.zeros((len(ids), embedding.shape[1]), np.float64)
    np.add.at(sums, fine, embedding)
    means = sums / np.bincount(fine, minlength=len(ids))[:, None]
    groups = fcluster(linkage(means, method="average", metric="cosine"), count, "maxclust")
    _, labels = np.unique(groups[fine], return_inverse=True)
    return labels.astype(np.int32, copy=False)


def _smooth_face_labels(
    face_labels: np.ndarray, faces: np.ndarray, iterations: int
) -> np.ndarray:
    """Match remesh_part_mesh.smooth_face_labels without importing CUDA modules."""

    edges = np.sort(
        np.stack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], 1).reshape(-1, 2),
        axis=1,
    )
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    sorted_edges = edges[order]
    face_index = (np.arange(len(edges)) // 3)[order]
    duplicates = np.where(np.all(sorted_edges[1:] == sorted_edges[:-1], axis=1))[0]
    left = np.concatenate([face_index[duplicates], face_index[duplicates + 1]])
    right = np.concatenate([face_index[duplicates + 1], face_index[duplicates]])
    labels = face_labels.copy()
    count = int(labels.max()) + 1
    for _ in range(iterations):
        votes = np.zeros((len(faces), count), np.int32)
        np.add.at(votes, (left, labels[right]), 1)
        np.add.at(votes, (np.arange(len(faces)), labels), 1)
        labels = votes.argmax(1)
    return labels


def _export_parts(
    output_dir: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    face_labels: np.ndarray,
    count: int,
) -> list[str]:
    import trimesh
    from generation_common import export_mesh_atomic

    output_paths: list[str] = []
    for part_id in range(count):
        selected = faces[face_labels == part_id]
        if not len(selected):
            raise ValueError(f"Cluster {part_id} has no faces after remesh transfer")
        used, inverse = np.unique(selected.reshape(-1), return_inverse=True)
        compact_faces = inverse.reshape(-1, 3)
        part = trimesh.Trimesh(
            vertices=vertices[used], faces=compact_faces, process=False
        )
        output_path = output_dir / f"part_{part_id:03d}.ply"
        export_mesh_atomic(output_path, part)
        output_paths.append(str(output_path))
    return output_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, default=DEFAULT_SOURCE_MANIFEST)
    parser.add_argument("--remesh-manifest", type=Path, default=DEFAULT_REMESH_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--datasets-root", type=Path, default=REPO_ROOT / "reprod/datasets")
    parser.add_argument("--run", type=Path, default=None)
    parser.add_argument("--step", type=int, default=None)
    parser.add_argument("--partflow-weights", choices=("raw", "ema"), default=None)
    parser.add_argument("--vae-decoder-weights", choices=("raw", "ema"), default=None)
    parser.add_argument("--slat-sampler", choices=("shipped", "plain"), default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--cfg", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--cluster", choices=("tree", "kmeans"), default="tree")
    parser.add_argument(
        "--stage",
        choices=("all", "decode", "ward", "export", "cluster"),
        default="all",
        help=(
            "all runs decode+Ward+export serially; decode caches dual-vertex features; "
            "ward projects them to remesh faces and performs CPU-only repaired Ward; "
            "export writes parts from cached remesh-face labels; cluster combines ward+export"
        ),
    )
    parser.add_argument(
        "--decode-cache-root",
        type=Path,
        default=None,
        help="decoder-array cache (default: <output-root>/.decode_cache)",
    )
    parser.add_argument(
        "--ward-cache-root",
        type=Path,
        default=None,
        help="remesh-face label cache (default: <output-root>/.ward_face_cache_k<projection-k>)",
    )
    parser.add_argument(
        "--projection-k",
        type=int,
        default=3,
        help="nearest dual vertices used for inverse-distance face-feature projection",
    )
    parser.add_argument(
        "--max-gt-parts",
        type=int,
        default=16,
        help="exclude larger K so the main set exactly matches PartCrafter's supported set; 0 disables",
    )
    parser.add_argument(
        "--smooth-remesh",
        type=int,
        default=0,
        help="optional post-clustering face-label smoothing (off for the canonical protocol)",
    )
    parser.add_argument("--dataset", action="append")
    parser.add_argument("--uid", action="append")
    parser.add_argument(
        "--part-count",
        action="append",
        metavar="DATASET/UID=K",
        help=(
            "explicit cluster count for an input without GT part labels; repeat per asset. "
            "When supplied, this overrides the GT-derived count for that asset."
        ),
    )
    parser.add_argument("--max", type=int, default=None)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument(
        "--labels-only",
        action="store_true",
        help=(
            "persist the final per-face label array without exporting one mesh per part; "
            "useful for latency benchmarks whose endpoint is the in-memory face labels"
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.world_size < 1 or not 0 <= args.rank < args.world_size:
        raise ValueError("--rank must satisfy 0 <= rank < world-size")
    if args.smooth_remesh < 0 or args.projection_k < 1:
        raise ValueError("--smooth-remesh must be nonnegative and --projection-k positive")

    source_manifest = args.source_manifest.expanduser().resolve()
    remesh_manifest = args.remesh_manifest.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    protocol_version = (
        f"{PROTOCOL_FAMILY}_k{args.projection_k}_smooth{args.smooth_remesh}"
    )
    decode_cache_root = (
        args.decode_cache_root.expanduser().resolve()
        if args.decode_cache_root is not None
        else output_root / ".decode_cache"
    )
    ward_cache_root = (
        args.ward_cache_root.expanduser().resolve()
        if args.ward_cache_root is not None
        else output_root / f".ward_face_cache_k{args.projection_k}"
    )
    datasets_root = args.datasets_root.expanduser().resolve()
    source = _read_json(source_manifest)
    remesh = _read_json(remesh_manifest)
    part_count_overrides = _parse_part_count_overrides(args.part_count)
    recovered = _recover_source_settings(source, source_manifest)
    sampler_settings = recovered.get("sampler", {})
    args.run = (
        args.run.expanduser().resolve()
        if args.run is not None
        else Path(recovered.get("partflow_run", DEFAULT_PARTFLOW_RUN)).expanduser().resolve()
    )
    args.step = args.step if args.step is not None else recovered.get("partflow_step")
    args.partflow_weights = (
        args.partflow_weights
        or recovered.get("partflow_weights")
        or "raw"
    )
    args.vae_decoder_weights = (
        args.vae_decoder_weights
        or recovered.get("vae_decoder_weights")
        or "raw"
    )
    args.slat_sampler = args.slat_sampler or sampler_settings.get("slat", "shipped")
    args.steps = args.steps if args.steps is not None else int(sampler_settings.get("slat_steps", 12))
    args.cfg = args.cfg if args.cfg is not None else float(sampler_settings.get("slat_cfg", 7.5))
    args.seed = args.seed if args.seed is not None else int(sampler_settings.get("seed", 0))
    if not args.run.is_dir():
        raise FileNotFoundError(f"PartFlow run does not exist: {args.run}")

    remesh_by_id = {
        (str(record["dataset"]), str(record["uid"])): record
        for record in remesh.get("records", [])
        if record.get("status") == "success"
    }
    selected_datasets = set(args.dataset or [])
    selected_uids = set(args.uid or [])
    records: list[dict[str, Any]] = []
    unsupported = 0
    used_part_count_overrides: set[tuple[str, str]] = set()
    for record in source.get("records", []):
        if record.get("status") != "success":
            continue
        dataset, uid = str(record["dataset"]), str(record["uid"])
        if selected_datasets and dataset not in selected_datasets:
            continue
        if selected_uids and uid not in selected_uids:
            continue
        remesh_record = remesh_by_id.get((dataset, uid))
        if remesh_record is None:
            raise ValueError(f"No completed remesh for {dataset}/{uid}")
        key = (dataset, uid)
        explicit_count = part_count_overrides.get(key)
        labels_path = datasets_root / dataset / f"{dataset}_instance_gt" / f"{uid}.npy"
        if explicit_count is not None:
            gt_count = explicit_count
            part_count_source = "explicit --part-count (qualitative input without GT)"
            ground_truth_part_labels = None
            used_part_count_overrides.add(key)
        else:
            if not labels_path.is_file():
                raise FileNotFoundError(
                    f"Missing GT part labels: {labels_path}; pass "
                    f"--part-count {dataset}/{uid}=K for a qualitative input"
                )
            labels = np.load(labels_path, mmap_mode="r")
            ids = np.unique(labels)
            gt_count = int(np.count_nonzero(ids >= 0))
            if gt_count < 1:
                raise ValueError(f"No nonnegative GT labels: {labels_path}")
            part_count_source = "annotated GT instance count"
            ground_truth_part_labels = str(labels_path)
        if args.max_gt_parts and gt_count > args.max_gt_parts:
            unsupported += 1
            continue
        parts_dir = output_root / "parts" / dataset / uid
        marker = parts_dir / "manifest.json"
        item = {
            "dataset": dataset,
            "uid": uid,
            "image_path": record["image_path"],
            "ground_truth_mesh": record["ground_truth_mesh"],
            "ground_truth_part_labels": ground_truth_part_labels,
            "gt_num_parts": gt_count,
            "part_count_source": part_count_source,
            "coords_cache": record["coords_cache"],
            "preprocessed_image": record["preprocessed_image"],
            "source_mesh": record["output_mesh"],
            "output_mesh": remesh_record["output_mesh"],
            "face_labels": str(output_root / "face_labels" / dataset / f"{uid}.npy"),
            "parts_manifest": str(marker),
            "decode_cache": str(decode_cache_root / dataset / f"{uid}.npz"),
            "ward_cache": str(ward_cache_root / dataset / f"{uid}.npy"),
            "status": "pending",
        }
        completed = _valid_parts_marker(marker, protocol_version, gt_count)
        if completed is not None:
            item.update(
                status="success",
                output_parts=completed["output_parts"],
                n_generated_parts=len(completed["output_parts"]),
            )
        elif Path(item["ward_cache"]).is_file():
            item["status"] = "clustered"
        elif Path(item["decode_cache"]).is_file():
            item["status"] = "decoded"
        records.append(item)

    unused_part_count_overrides = sorted(
        set(part_count_overrides) - used_part_count_overrides
    )
    if unused_part_count_overrides:
        first_dataset, first_uid = unused_part_count_overrides[0]
        raise ValueError(
            f"--part-count did not match a selected successful source record: "
            f"{first_dataset}/{first_uid}"
        )

    records.sort(key=lambda item: (item["dataset"], item["uid"]))
    if args.max is not None:
        if args.max < 1:
            raise ValueError("--max must be positive")
        records = records[: args.max]
    total = len(records)
    records = records[args.rank :: args.world_size]
    if not records:
        raise ValueError(f"Rank {args.rank} received no records from {total} selected assets")
    if args.stage == "decode":
        pending = [
            record
            for record in records
            if record["status"] != "success"
            and (args.overwrite or not Path(record["decode_cache"]).is_file())
        ]
    elif args.stage == "ward":
        pending = [
            record
            for record in records
            if record["status"] != "success"
            and (args.overwrite or not Path(record["ward_cache"]).is_file())
        ]
    else:
        pending = [
            record for record in records if args.overwrite or record["status"] != "success"
        ]
    if args.stage in {"ward", "cluster"}:
        missing_cache = [
            record for record in pending if not Path(record["decode_cache"]).is_file()
        ]
        if missing_cache:
            first = missing_cache[0]
            raise FileNotFoundError(
                f"{len(missing_cache)} selected records lack decode caches; first is "
                f"{first['dataset']}/{first['uid']}: {first['decode_cache']}"
            )
    if args.stage == "export":
        missing_ward = [
            record for record in pending if not Path(record["ward_cache"]).is_file()
        ]
        if missing_ward:
            first = missing_ward[0]
            raise FileNotFoundError(
                f"{len(missing_ward)} selected records lack Ward caches; first is "
                f"{first['dataset']}/{first['uid']}: {first['ward_cache']}"
            )
    manifest_path = (
        output_root / f"manifest_rank{args.rank:03d}_of_{args.world_size:03d}.json"
        if args.world_size > 1
        else output_root / "manifest.json"
    )
    settings = {
        "source_manifest": str(source_manifest),
        "remesh_manifest": str(remesh_manifest),
        "partflow_run": str(args.run),
        "partflow_step": args.step,
        "partflow_weights": args.partflow_weights,
        "vae_decoder_weights": args.vae_decoder_weights,
        "slat_sampler": args.slat_sampler,
        "slat_steps": args.steps,
        "slat_cfg": args.cfg,
        "seed": args.seed,
        "part_count_source": (
            "per-asset --part-count override when supplied; otherwise annotated GT "
            "instance count. GT labels are otherwise unused"
        ),
        "membership_filter": f"GT part count <= {args.max_gt_parts}",
        "projection": (
            f"inverse-distance interpolation from {args.projection_k} nearest normalized "
            "decoder dual-vertex embeddings to final remesh face centroids"
        ),
        "projection_k": args.projection_k,
        "clustering": (
            "connectivity-constrained Ward over final remesh faces; disconnected face "
            "components joined in component-id order with C-1 representative edges"
            if args.cluster == "tree"
            else "sampled projected face-embedding k-means (diagnostic only)"
        ),
        "protocol_version": protocol_version,
        "smooth_remesh_iterations": args.smooth_remesh,
        "stage": args.stage,
        "labels_only": args.labels_only,
        "decode_cache_root": str(decode_cache_root),
        "ward_cache_root": str(ward_cache_root),
        "rank": args.rank,
        "world_size": args.world_size,
    }

    def write_manifest() -> None:
        _atomic_json(
            manifest_path,
            {
                "method": "PartFlow parts at GT K on 512 remesh",
                "counts": {
                    status: sum(record["status"] == status for record in records)
                    for status in sorted({record["status"] for record in records})
                },
                "excluded_above_max_gt_parts_before_sharding": unsupported,
                "settings": settings,
                "records": records,
            },
        )

    write_manifest()
    print(
        f"Selected {total} supported assets ({unsupported} excluded above K={args.max_gt_parts}); "
        f"rank {args.rank}/{args.world_size} owns {len(records)}: "
        f"{len(records) - len(pending)} complete, {len(pending)} pending",
        flush=True,
    )
    print(
        f"PartFlow run={args.run}, step={args.step}, sampler={args.slat_sampler}, "
        f"steps={args.steps}, cfg={args.cfg}, seed={args.seed}, cluster={args.cluster}",
        flush=True,
    )
    if args.dry_run:
        if pending:
            print(f"First pending: {pending[0]['dataset']}/{pending[0]['uid']}")
        return 0
    if not pending:
        return 0

    from reprod.remesh_geometry_like_example import (
        exported_y_up_to_internal_z_up,
        load_mesh,
    )

    torch = None
    infer_partflow = trainer = config = dataset = sampler = sampler_extra = None
    if args.stage in {"all", "decode"}:
        import torch
        import torch.nn.functional as functional
        from PIL import Image
        from inference import example_parts
        from trellis2.modules.sparse import SparseTensor
        from reprod.infer_partflow_testset import _load_coords, _load_partflow

        if not torch.cuda.is_available():
            raise RuntimeError("PartFlow decoder caching requires CUDA")
        infer_partflow, trainer, config, dataset, sampler, sampler_extra = _load_partflow(args)

    def autocast_context():
        return (
            torch.autocast(device_type="cuda", dtype=trainer.mix_precision_dtype)
            if trainer.mix_precision_mode == "amp"
            else torch.autocast("cuda", enabled=False)
        )

    failures = 0
    try:
        for position, record in enumerate(pending, 1):
            started = time.time()
            stage_timings: dict[str, float] = {}
            label = f"{record['dataset']}/{record['uid']}"
            count = int(record["gt_num_parts"])
            print(f"[{position}/{len(pending)}] {label} K={count}", flush=True)
            try:
                if args.stage in {"ward", "cluster"}:
                    stage_started = time.time()
                    with np.load(record["decode_cache"]) as cached:
                        embedding = np.asarray(cached["embedding"], dtype=np.float32)
                        raw_vertices = np.asarray(cached["raw_vertices"], dtype=np.float32)
                    stage_timings["decode_cache_load"] = time.time() - stage_started
                elif args.stage == "export":
                    remesh_labels = np.asarray(
                        np.load(record["ward_cache"]), dtype=np.int32
                    )
                else:
                    coords = _load_coords(Path(record["coords_cache"]))
                    with Image.open(record["preprocessed_image"]) as opened:
                        processed = opened.convert("RGB")
                    with torch.inference_mode(), autocast_context():
                        condition = trainer.get_inference_cond(
                            cond=example_parts.cond_from_image(
                                processed, config.dataset.args.image_size
                            )
                        )
                        torch.manual_seed(args.seed)
                        noise = SparseTensor(
                            feats=torch.randn(
                                coords.shape[0],
                                trainer.models["denoiser"].in_channels,
                                device="cuda",
                            ),
                            coords=coords,
                        )
                        latent = sampler.sample(
                            trainer.models["denoiser"],
                            noise=noise,
                            **condition,
                            steps=args.steps,
                            guidance_strength=args.cfg,
                            **sampler_extra,
                            verbose=False,
                        ).samples
                    with torch.inference_mode():
                        meshes, part_embedding = infer_partflow.decode_keep_coords(dataset, latent)
                        mesh = meshes[0]
                        selected = part_embedding.coords[:, 0] == 0
                        embedding = functional.normalize(
                            part_embedding.feats[selected].float(), dim=-1
                        ).cpu().numpy()
                        raw_vertices = mesh.vertices.detach().cpu().numpy().astype(np.float32)
                        raw_faces = mesh.faces.detach().cpu().numpy().astype(np.int64)
                if args.stage != "export" and len(embedding) != len(raw_vertices):
                    raise ValueError(
                        f"{len(embedding)} part embeddings for {len(raw_vertices)} mesh vertices"
                    )

                if args.stage == "decode":
                    _atomic_npz(
                        Path(record["decode_cache"]),
                        embedding=embedding,
                        raw_vertices=raw_vertices,
                        raw_faces=raw_faces,
                    )
                    record.update(
                        status="decoded",
                        n_raw_vertices=len(raw_vertices),
                        elapsed_seconds=time.time() - started,
                    )
                    record.pop("error", None)
                    record.pop("traceback", None)
                    del (
                        coords, condition, noise, latent, meshes, part_embedding, mesh,
                        embedding, raw_vertices, raw_faces,
                    )
                    write_manifest()
                    continue

                stage_started = time.time()
                remeshed = load_mesh(Path(record["output_mesh"]))
                remesh_vertices = np.asarray(remeshed.vertices, dtype=np.float32)
                remesh_faces = np.asarray(remeshed.faces, dtype=np.int64)
                stage_timings["remesh_load"] = time.time() - stage_started
                if args.stage != "export":
                    remesh_internal = exported_y_up_to_internal_z_up(remesh_vertices)
                    remesh_centroids = remesh_internal[remesh_faces].mean(axis=1)
                    stage_started = time.time()
                    face_embedding, projection_stats = _project_to_faces(
                        raw_vertices,
                        embedding,
                        remesh_centroids,
                        args.projection_k,
                    )
                    stage_timings["feature_projection"] = time.time() - stage_started
                    stage_started = time.time()
                    remesh_labels, disconnected_components = _cluster_part_embeddings(
                        remesh_faces, face_embedding, count, args.cluster
                    )
                    stage_timings["ward_clustering"] = time.time() - stage_started
                    # PARTFLOW_LLOYD_CACHE_ROOT=dir: also save Ward->spherical-Lloyd labels
                    # (readout_variants.py's ward_lloyd) in the ward-cache layout, so a later
                    # `--stage export --ward-cache-root dir` scores them without re-decoding.
                    lloyd_root = os.environ.get("PARTFLOW_LLOYD_CACHE_ROOT")
                    if lloyd_root:
                        from reprod.readout_variants import cluster_means, lloyd

                        stage_started = time.time()
                        lloyd_labels = remesh_labels
                        if count > 1:
                            sums, sizes = cluster_means(face_embedding, remesh_labels, count)
                            lloyd_labels, _ = lloyd(face_embedding, sums / sizes[:, None], 50)
                            if len(np.unique(lloyd_labels)) != count:
                                lloyd_labels = remesh_labels  # Lloyd emptied a part: keep Ward's
                        _atomic_npy(
                            Path(lloyd_root) / record["dataset"] / f"{record['uid']}.npy",
                            np.asarray(lloyd_labels, dtype=np.int32),
                        )
                        stage_timings["lloyd"] = time.time() - stage_started
                    if args.smooth_remesh:
                        smoothed = _smooth_face_labels(
                            remesh_labels, remesh_faces, args.smooth_remesh
                        )
                        if len(np.unique(smoothed)) == count:
                            remesh_labels = smoothed
                    if len(np.unique(remesh_labels)) != count:
                        raise ValueError(
                            f"Expected {count} clusters, found {len(np.unique(remesh_labels))}"
                        )
                    if args.stage == "ward":
                        _atomic_npy(Path(record["ward_cache"]), remesh_labels)
                        record.update(
                            status="clustered",
                            n_raw_vertices=len(raw_vertices),
                            n_remeshed_faces=len(remesh_faces),
                            face_graph_components_before_repair=disconnected_components,
                            stage_timings_seconds=stage_timings,
                            **{f"projection_{key}": value for key, value in projection_stats.items()},
                            elapsed_seconds=time.time() - started,
                        )
                        record.pop("error", None)
                        record.pop("traceback", None)
                        del (
                            embedding,
                            raw_vertices,
                            remeshed,
                            remesh_vertices,
                            remesh_faces,
                            remesh_internal,
                            remesh_centroids,
                            face_embedding,
                            remesh_labels,
                        )
                        write_manifest()
                        continue
                if len(np.unique(remesh_labels)) != count:
                    raise ValueError(
                        f"Expected {count} cached clusters, found {len(np.unique(remesh_labels))}"
                    )
                stage_started = time.time()
                _atomic_npy(Path(record["face_labels"]), remesh_labels.astype(np.int32))
                if args.labels_only:
                    stage_timings["face_label_persistence"] = time.time() - stage_started
                    record.update(
                        status="labels_complete",
                        n_generated_parts=count,
                        n_remeshed_faces=len(remesh_faces),
                        stage_timings_seconds=stage_timings,
                        elapsed_seconds=time.time() - started,
                    )
                    record.pop("output_parts", None)
                else:
                    output_parts = _export_parts(
                        Path(record["parts_manifest"]).parent,
                        remesh_vertices,
                        remesh_faces,
                        remesh_labels,
                        count,
                    )
                    stage_timings["part_export"] = time.time() - stage_started
                    marker = {
                        "protocol_version": protocol_version,
                        "dataset": record["dataset"],
                        "uid": record["uid"],
                        "gt_num_parts": count,
                        "part_count_source": record["part_count_source"],
                        "n_generated_parts": len(output_parts),
                        "face_labels": record["face_labels"],
                        "output_parts": output_parts,
                    }
                    _atomic_json(Path(record["parts_manifest"]), marker)
                    record.update(
                        status="success",
                        output_parts=output_parts,
                        n_generated_parts=len(output_parts),
                        n_remeshed_faces=len(remesh_faces),
                        stage_timings_seconds=stage_timings,
                        elapsed_seconds=time.time() - started,
                    )
                if args.stage != "export":
                    record.update(
                        n_raw_vertices=len(raw_vertices),
                        face_graph_components_before_repair=disconnected_components,
                        **{f"projection_{key}": value for key, value in projection_stats.items()},
                    )
                record.pop("error", None)
                record.pop("traceback", None)
                if args.stage == "all":
                    del (
                        coords,
                        condition,
                        noise,
                        latent,
                        meshes,
                        part_embedding,
                        mesh,
                        raw_faces,
                    )
                if args.stage in {"all", "cluster"}:
                    del embedding, raw_vertices, remesh_internal, remesh_centroids, face_embedding
                del remeshed, remesh_vertices, remesh_faces, remesh_labels
            except Exception as error:
                failures += 1
                record.update(
                    status="error",
                    error=f"{type(error).__name__}: {error}",
                    traceback=traceback.format_exc(),
                    elapsed_seconds=time.time() - started,
                )
                print(f"  ERROR: {record['error']}", flush=True)
                if args.fail_fast:
                    write_manifest()
                    raise
            finally:
                gc.collect()
                if torch is not None:
                    torch.cuda.empty_cache()
            write_manifest()
    finally:
        if trainer is not None:
            del trainer, dataset, sampler
        gc.collect()
        if torch is not None:
            torch.cuda.empty_cache()

    print(f"Done: {manifest_path}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
