#!/usr/bin/env python3
"""Pick the fixed test images for the latency sweep (random with a recorded seed; CPU only).

Rule: numpy.random.default_rng(--seed).permutation over the ids of
reprod/splits/generation_406_ids.txt (file order); the first drawn id is the warm-up image (run first
by every method, then discarded), the next --n-images ids are the measured images, kept in draw
order.  Each entry also records its GT part count (non-negative ids in
<dataset>_instance_gt/<uid>.npy).

Writes <output-root>/selected_images.json (+ selected_images.txt).

    python reprod/timing_sweep/select_images.py --n-images 20 --seed 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from timing_common import (  # noqa: E402
    DATASETS_ROOT,
    DEFAULT_OUTPUT_ROOT,
    IDS_FILE,
    RENDER_DIRECTORY,
    SELECTION_NAME,
    atomic_json,
    now,
)


def read_ids(path: Path) -> list[str]:
    ids = [line.strip() for line in path.read_text().splitlines()
           if line.strip() and not line.startswith("#")]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate ids in {path}")
    return ids


def gt_part_count(dataset: str, uid: str) -> int:
    labels = np.load(DATASETS_ROOT / dataset / f"{dataset}_instance_gt" / f"{uid}.npy", mmap_mode="r")
    return int(np.count_nonzero(np.unique(labels) >= 0))


def render_image(dataset: str, uid: str, manifests: dict) -> Path:
    """Resolve the conditioning image exactly like generation_common.discover_rendered_inputs."""
    if dataset not in manifests:
        path = DATASETS_ROOT / dataset / RENDER_DIRECTORY / "manifest.json"
        records = json.loads(path.read_text())["records"]
        manifests[dataset] = (path, {str(r["uid"]): r for r in records if r.get("status") == "success"})
    path, records = manifests[dataset]
    if uid not in records:
        raise KeyError(f"{dataset}/{uid} has no successful record in {path}")
    image = Path(str(records[uid]["output_path"])).expanduser()
    if not image.is_absolute():
        image = path.parent / image
    if not image.is_file():
        image = path.parent / "images" / f"{uid}.png"
    if not image.is_file():
        raise FileNotFoundError(f"missing conditioning image for {dataset}/{uid}")
    return image.resolve()


def select(ids: list[str], n: int, seed: int) -> tuple[list[str], str]:
    if n < 1:
        raise ValueError("--n-images must be >= 1")
    if n + 1 > len(ids):
        raise ValueError(f"need {n + 1} assets (incl. warm-up), only {len(ids)} available")
    order = np.random.default_rng(seed).permutation(len(ids))
    return [ids[i] for i in order[1:n + 1]], ids[order[0]]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-images", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0, help="numpy default_rng seed of the draw")
    parser.add_argument("--ids-file", type=Path, default=IDS_FILE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--force", action="store_true", help="overwrite a selection with a different N")
    parser.add_argument("--print-only", action="store_true", help="print, do not write")
    args = parser.parse_args()

    ids = read_ids(args.ids_file)
    counts = {}
    for identifier in ids:
        dataset, uid = identifier.split("/", 1)
        counts[identifier] = gt_part_count(dataset, uid)
    chosen, warmup = select(ids, args.n_images, args.seed)
    manifests: dict = {}

    def entry(identifier: str) -> dict:
        dataset, uid = identifier.split("/", 1)
        return {
            "id": identifier,
            "dataset": dataset,
            "uid": uid,
            "image_path": str(render_image(dataset, uid, manifests)),
            "gt_num_parts": counts[identifier],
        }

    images = [entry(i) for i in chosen]  # draw order
    selection = {
        "created_by": "reprod/timing_sweep/select_images.py",
        "created_at": now(),
        "ids_file": str(args.ids_file.resolve()),
        "render_directory": RENDER_DIRECTORY,
        "n_images": len(images),
        "seed": args.seed,
        "rule": ("numpy.random.default_rng(seed).permutation(len(ids)) over the ids file (file "
                 "order): first draw = warm-up, next n_images = measured (draw order)"),
        "gt_part_count_histogram": {str(k): sum(v == k for v in counts.values())
                                    for k in sorted(set(counts.values()))},
        "warmup": entry(warmup),
        "images": images,
    }
    for e in [selection["warmup"], *images]:
        print(f"{'warmup' if e is selection['warmup'] else 'image ':6s}  K_gt={e['gt_num_parts']:2d}  {e['id']}")
    if args.print_only:
        return 0
    out = args.output_root / SELECTION_NAME
    if out.is_file() and not args.force:
        old = json.loads(out.read_text())
        old_ids = [old["warmup"]["id"]] + [e["id"] for e in old["images"]]
        new_ids = [selection["warmup"]["id"]] + [e["id"] for e in images]
        if old_ids != new_ids or old.get("seed") != args.seed:
            raise SystemExit(f"{out} exists with a different selection; pass --force to replace it "
                             "(completed timing units for the old selection will then be re-run)")
        print(f"unchanged: {out}")
        return 0
    atomic_json(out, selection)
    (args.output_root / "selected_images.txt").write_text(
        f"# seed {args.seed}; warm-up (discarded) first, then the measured images in draw order; "
        "<dataset>/<uid>  K_gt\n"
        + "\n".join(f"{e['id']}  {e['gt_num_parts']}" for e in [selection["warmup"], *images]) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
