#!/usr/bin/env python3
"""Stage 1: Ingest one or more object images (RGB or RGBA) into a canonical real2sim workspace.

Creates `<work_dir>/manifest.json`, `<work_dir>/scene_meta.json`, and per-object
`objects/<name>/best_rgb_crop.png` + `objects/<name>/transform.json` ready for Stage 2 (`02_tenon_img2parts.py`).

Examples:
  # Single object image:
  python3 01_ingest_image.py --input examples/image/slimline_laptop.png \
      --name slimline_laptop --target-extent-m 0.35 --work-dir outputs/real2sim_laptop

  # Multi-object batch from JSON:
  python3 01_ingest_image.py --objects-json scene_objects.json --work-dir outputs/real2sim_scene
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import clean_runtime_env, ensure_dir, load_runtime_config, parse_config_arg


def _maybe_reexec_for_pil():
    try:
        import PIL  # noqa: F401
        return
    except ImportError:
        pass
    if os.environ.get("_REAL2SIM_IN_PIL_ENV") == "1":
        return
    cfg = load_runtime_config(parse_config_arg())
    for key in ("sim_python", "tenon_python"):
        target_py = Path(cfg["environments"][key]).resolve()
        if target_py != Path(sys.executable).resolve() and target_py.is_file():
            env = clean_runtime_env({"_REAL2SIM_IN_PIL_ENV": "1"})
            os.execvpe(str(target_py), [str(target_py), *sys.argv], env)


_maybe_reexec_for_pil()


def _parse_xy(raw: str) -> list[float]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != 2:
        raise ValueError(f"--pos-xy must be 'x,y' (metres), got {raw!r}")
    return [float(parts[0]), float(parts[1])]


def _ingest_one(work: Path, spec: dict, base_dir: Path, default_support_z: float = 0.0) -> dict:
    name = str(spec["name"]).strip()
    if not name or "/" in name or "\\" in name:
        raise ValueError(f"Invalid object name: {name!r}")
    img_raw = Path(str(spec["image"])).expanduser()
    src_img = img_raw.resolve() if img_raw.is_absolute() else (base_dir / img_raw).resolve()
    if not src_img.is_file():
        raise FileNotFoundError(f"Input image for {name!r} not found: {src_img}")

    target_extent = float(spec.get("target_extent_m", 0.60))
    if target_extent <= 0.0:
        raise ValueError(f"target_extent_m for {name!r} must be positive, got {target_extent}")
    raw_sz = spec.get("support_z")
    support_z = float(default_support_z if raw_sz is None else raw_sz)
    yaw_deg = float(spec.get("yaw_deg", 0.0))
    pos_xy = [float(x) for x in spec.get("pos_xy", [0.0, 0.0])]
    if len(pos_xy) != 2:
        raise ValueError(f"pos_xy for {name!r} must have 2 floats, got {pos_xy!r}")
    articulated = bool(spec.get("articulated", False))

    from PIL import Image

    obj_dir = ensure_dir(work / "objects" / name)
    crop_out = obj_dir / "best_rgb_crop.png"
    with Image.open(src_img) as im:
        im.save(crop_out)

    tr = {
        "name": name,
        "mode": "object-image",
        "source_input": str(src_img),
        "target_extent_m": target_extent,
        "support_z": support_z,
        "pos_xy": pos_xy,
        "yaw_deg": yaw_deg,
        "rgb_crop": str(crop_out),
    }
    (obj_dir / "transform.json").write_text(json.dumps(tr, indent=2))
    print(
        f"[ingest] {name:20s}: {src_img.name} -> {crop_out} "
        f"(extent={target_extent:.3f}m, pos_xy={pos_xy}, yaw={yaw_deg:+.1f} deg, z={support_z:.3f}m)"
    )
    return {
        "name": name,
        "articulated": articulated,
        "dir": str(obj_dir),
        "transform_json": str(obj_dir / "transform.json"),
        "best_rgb_crop": str(crop_out),
        "rgb_crop": str(crop_out),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", type=Path, help="Single input RGB/RGBA image (.png/.jpg/.webp)")
    src.add_argument("--objects-json", type=Path, help="JSON list or {'z_floor': 0.0, 'objects': [...]} batch spec")
    ap.add_argument("--work-dir", type=Path, required=True, help="Output workspace directory")
    ap.add_argument("--name", default="", help="Object name for --input (default: input filename stem)")
    ap.add_argument("--target-extent-m", type=float, default=0.60, help="Target max dimension in metres (default: 0.60)")
    ap.add_argument("--support-z", type=float, default=0.0, help="Support/floor plane Z in metres (default: 0.0)")
    ap.add_argument("--pos-xy", default="0,0", help="Horizontal world placement 'x,y' in metres (default: '0,0')")
    ap.add_argument("--yaw-deg", type=float, default=0.0, help="Initial world yaw around +Z in degrees (default: 0.0)")
    ap.add_argument("--articulated", action="store_true", help="Mark object as requiring >=1 movable actuator in Stage 5 QA")
    ap.add_argument("--config", type=Path, default=None)
    args = ap.parse_args()

    work = ensure_dir(args.work_dir.expanduser().resolve())
    if args.input is not None:
        in_p = args.input.expanduser().resolve()
        obj_name = args.name.strip() or in_p.stem
        z_floor = float(args.support_z)
        specs = [{
            "name": obj_name,
            "image": str(in_p),
            "target_extent_m": float(args.target_extent_m),
            "support_z": z_floor,
            "pos_xy": _parse_xy(args.pos_xy),
            "yaw_deg": float(args.yaw_deg),
            "articulated": bool(args.articulated),
        }]
        base_dir = Path.cwd()
    else:
        spec_p = args.objects_json.expanduser().resolve()
        if not spec_p.is_file():
            raise FileNotFoundError(f"Objects JSON not found: {spec_p}")
        raw = json.loads(spec_p.read_text())
        if isinstance(raw, list):
            specs = raw
            z_floor = float(args.support_z)
        elif isinstance(raw, dict) and isinstance(raw.get("objects"), list):
            specs = raw["objects"]
            z_floor = float(raw.get("z_floor", args.support_z))
        else:
            raise ValueError(f"{spec_p} must be a JSON list or an object with an 'objects' list")
        if not specs:
            raise ValueError(f"{spec_p} contains zero objects")
        base_dir = spec_p.parent

    entries = []
    seen = set()
    for item in specs:
        ent = _ingest_one(work, item, base_dir, default_support_z=z_floor)
        if ent["name"] in seen:
            raise ValueError(f"Duplicate object name in ingest: {ent['name']!r}")
        seen.add(ent["name"])
        entries.append(ent)

    (work / "scene_meta.json").write_text(json.dumps({
        "mode": "object-image",
        "work_dir": str(work),
        "room_yaw_deg": 0.0,
        "z_floor": z_floor,
    }, indent=2))

    manifest = {
        "mode": "object-image",
        "work_dir": str(work),
        "scene_meta": str(work / "scene_meta.json"),
        "objects": entries,
    }
    (work / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[ingest] Wrote {work / 'manifest.json'} ({len(entries)} object(s))")


if __name__ == "__main__":
    main()
