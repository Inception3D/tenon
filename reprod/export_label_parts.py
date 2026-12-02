#!/usr/bin/env python3
"""Export part PLYs from saved remesh-face labels + write a parts manifest for evaluate_generated_parts.

For readout labels produced outside the extractor (readout_voxel.py --save-labels). Mirrors
run_gtcoords.export_lloyd: every successful record of --parts-manifest whose labels exist gets
<out>/parts/<dataset>/<uid>/part_###.ply, and <out>/manifest_merged.json is the input manifest with
output_parts/face_labels repointed. Unlike the extractor's export stage, a label set with fewer
than gt_num_parts non-empty parts (possible when voxel labels are voted to faces) is exported as
is -- the scorer pads F1 for the missing parts -- and counted in the printed summary.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reprod"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts-manifest", type=Path, required=True)
    parser.add_argument("--labels-root", type=Path, required=True, help="<root>/<dataset>/<uid>.npy")
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    import trimesh
    from reprod import fast_obj_io
    from reprod.extract_partflow_parts_testset import _export_parts

    payload = json.loads(args.parts_manifest.read_text())
    records, short, missing = [], 0, 0
    for record in payload["records"]:
        if record.get("status") != "success":
            continue
        labels_path = args.labels_root / record["dataset"] / f"{record['uid']}.npy"
        if not labels_path.is_file():
            missing += 1
            continue
        labels = np.unique(np.load(labels_path), return_inverse=True)[1]
        loaded = fast_obj_io.load_obj_arrays(record["output_mesh"])
        if loaded is None:
            mesh = trimesh.load(record["output_mesh"], process=False, force="mesh")
            loaded = (np.asarray(mesh.vertices), np.asarray(mesh.faces))
        vertices, faces = loaded
        if len(labels) != len(faces):
            raise ValueError(f"{record['uid']}: {len(labels)} labels for {len(faces)} faces")
        count = int(labels.max()) + 1
        short += count < int(record["gt_num_parts"])
        parts_dir = args.output_root / "parts" / record["dataset"] / record["uid"]
        done = [parts_dir / f"part_{i:03d}.ply" for i in range(count)]
        if not all(p.is_file() for p in done):
            done = _export_parts(parts_dir, vertices, faces, labels, count)
        records.append({**record, "output_parts": [str(p) for p in done],
                        "n_generated_parts": count, "face_labels": str(labels_path),
                        "parts_manifest": None})
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "manifest_merged.json").write_text(
        json.dumps({**payload, "records": records}, indent=2) + "\n")
    print(f"exported {len(records)} assets; {short} with fewer than GT-K parts; "
          f"{missing} without labels")


if __name__ == "__main__":
    main()
