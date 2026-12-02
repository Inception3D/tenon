#!/usr/bin/env python3
"""
compute_latent_stats.py -- per-channel mean/std of a shape/PBR latent directory.

The generation configs (configs/gen/*.json) hard-code a `normalization` block:

    "normalization": {"mean": [...32 floats...], "std": [...32 floats...]}

used by SLat.get_instance to whiten x_0:  feats = (feats - mean) / std.  Nothing in
this repo computes it -- the shipped numbers were derived offline from the TRELLIS.2
training set and pasted in.  Re-encoding with a different (e.g. finetuned) encoder
moves the latent distribution, so those constants stop being correct and must be
recomputed.  That is what this script is for.

Why --max_tokens: SLat.filter_metadata drops assets with more than `max_tokens`
voxels, so they never train.  Statistics are VOXEL-weighted, and the excluded assets
are the largest ones, so including them measurably skews the result (on artiverse the
297 assets above 8192 tokens hold 22% of all voxels).  Default matches the config.

Usage:
    python data_toolkit/compute_latent_stats.py <latent_dir>
    python data_toolkit/compute_latent_stats.py <latent_dir> --max_tokens 8192
    python data_toolkit/compute_latent_stats.py <latent_dir> --compare configs/gen/<cfg>.json
"""
import argparse
import glob
import json
import os

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description="per-channel mean/std of a latent directory")
    ap.add_argument("latent_dir", help="e.g. datasets/artiverse/shape_latents/<name>_512")
    ap.add_argument("--max_tokens", type=int, default=8192,
                    help="skip assets with more voxels than this, matching the dataset filter "
                         "(0 = no filter). Default 8192, as in the shipped gen configs.")
    ap.add_argument("--key", default="feats", help="array name inside the .npz (default: feats)")
    ap.add_argument("--compare", default=None,
                    help="a gen config to diff against, to see how far the distribution moved")
    ap.add_argument("--out", default=None, help="write the normalization block to this JSON file")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.latent_dir, "*.npz")))
    if not files:
        raise SystemExit(f"no .npz files under {args.latent_dir}")

    # Streaming accumulation: sum and sum-of-squares per channel, so memory stays O(C)
    # regardless of dataset size.  float64 throughout -- fp32 accumulation over ~10^7
    # voxels loses enough precision to visibly shift the variance.
    n = 0
    s = s2 = None
    skipped = 0
    for i, f in enumerate(files):
        x = np.load(f)[args.key].astype(np.float64)
        if args.max_tokens and len(x) > args.max_tokens:
            skipped += 1
            continue
        if s is None:
            s, s2 = np.zeros(x.shape[1]), np.zeros(x.shape[1])
        n += len(x)
        s += x.sum(0)
        s2 += (x ** 2).sum(0)
        if (i + 1) % 500 == 0:
            print(f"  ...{i+1}/{len(files)}")

    if n == 0:
        raise SystemExit("every asset was filtered out -- check --max_tokens")

    mean = s / n
    var = np.maximum(s2 / n - mean ** 2, 0.0)      # clamp: catches fp cancellation
    std = np.sqrt(var)

    print(f"\n{len(files)-skipped}/{len(files)} assets used "
          f"({skipped} skipped by --max_tokens {args.max_tokens}), {n:,} voxels, {len(mean)} channels")
    print(f"pooled mean {mean.mean():+.4f}   pooled std {std.mean():.4f}")

    if args.compare:
        c = json.load(open(args.compare))["dataset"]["args"]
        block = c.get("normalization") or c.get("shape_slat_normalization")
        cm, cs = np.array(block["mean"]), np.array(block["std"])
        print(f"\nvs {args.compare}:")
        print(f"  corr(mean) {np.corrcoef(cm, mean)[0,1]:+.4f}   mean|Δ| {np.abs(cm-mean).mean():.4f}")
        print(f"  corr(std)  {np.corrcoef(cs, std)[0,1]:+.4f}   mean|Δ| {np.abs(cs-std).mean():.4f}")
        print(f"  max std ratio {np.max(std/cs):.3f}  min {np.min(std/cs):.3f}   (1.0 = unchanged)")

    norm = {"mean": [round(float(v), 6) for v in mean], "std": [round(float(v), 6) for v in std]}
    print("\npaste into the config's dataset.args (as \"normalization\", or "
          "\"shape_slat_normalization\" for the texture config):\n")
    print(json.dumps(norm))
    if args.out:
        json.dump({"normalization": norm}, open(args.out, "w"), indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
