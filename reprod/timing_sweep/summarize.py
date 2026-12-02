#!/usr/bin/env python3
"""Tabulate and plot the cost-vs-K sweep: units/*.json -> summary.md, summary.json,
cumulative_cost.pdf / .png and cost_vs_k.pdf / .png (CPU only).

Cumulative cost (the paper plot): the K of the sweep are requested one after another in ascending
order, and each extra K is charged only the work it invalidates (see cumulative()).  Assets enter
only if every method succeeded on them at every K, so the three curves are over the same assets.

Per (method, K): full per-asset inference seconds (mean +- sample std over the images that
succeeded; warm-up never included), peak GPU memory (torch max_memory_allocated, weights
included; table = max over images, plot = mean +- std, with the card's capacity as a reference
line), and how many images succeeded / OOMed / timed out / failed.  Ours at K = generation + Ward
tree + cut(K), with the components reported separately.  Plot: x = K, one line per method, std
error bars; a (method, K) with no successful image is drawn as an x marker at the top of the axis
labelled with its failure; partial failures are annotated n=ok/N.

    python reprod/timing_sweep/summarize.py [--output-root reprod/results_gen/timing_sweep]
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from timing_common import DEFAULT_OUTPUT_ROOT, atomic_json, now, read_json  # noqa: E402

GEN_STAGES = ("coords_preprocess", "coords_cond", "coords_flow", "shape_cond", "shape_flow",
              "decode", "to_host", "remesh")
# Reference categorical palette (dataviz skill), slots 1-3: validated all-pairs, light surface.
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"  # white: the plots go on the paper page
STYLE = {"Ours": ("#2a78d6", "o"), "PartCrafter": ("#eb6834", "s"), "OmniPart": ("#1baf7a", "^")}
FAILURE_ORDER = ("oom", "timeout", "crash", "error", "unsupported", "pending")


def stats(values) -> dict:
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if not len(v):
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None, "median": None}
    return {"n": int(len(v)), "mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "min": float(v.min()), "max": float(v.max()), "median": float(np.median(v))}


def fmt(s: dict, digits: int = 2) -> str:
    if not s or not s.get("n"):
        return "-"
    return f"{s['mean']:.{digits}f} ± {s['std']:.{digits}f}"


def ok(record: dict) -> bool:
    return record.get("status") == "success"


def slope_fit(points: dict[str, dict[int, float]], reps: int = 1000) -> dict | None:
    """OLS t = a + b*K over successful (image, K) points; 95% CI by resampling images."""
    images = [img for img, by_k in points.items() if len(by_k) >= 2]
    if len(images) < 2:
        return None

    def fit(chosen):
        k = np.array([kk for img in chosen for kk in points[img]], float)
        t = np.array([points[img][kk] for img in chosen for kk in points[img]], float)
        if np.ptp(k) == 0:
            return np.nan, np.nan
        b, a = np.polyfit(k, t, 1)
        return a, b

    a, b = fit(images)
    rng = np.random.default_rng(0)
    boot = np.array([fit([images[i] for i in rng.integers(0, len(images), len(images))])[1] for _ in range(reps)])
    boot = boot[np.isfinite(boot)]
    return {"intercept_s": float(a), "slope_s_per_part": float(b),
            "slope_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "n_images": len(images), "bootstrap_reps": reps}


def collect(units: dict) -> tuple[list[dict], dict]:
    """-> rows (one per method/K cell) and per-method {image: {K: seconds}} points."""
    rows, points = [], {"Ours": {}, "PartCrafter": {}, "OmniPart": {}}
    ours = units.get("ours")
    if ours:
        images = ours.get("images", [])
        good = [r for r in images if ok(r)]
        for k in ours.get("ks") or []:
            key = str(k)
            for r in good:
                points["Ours"].setdefault(r["id"], {})[k] = r["latency_seconds"]["by_k"][key]
            rows.append({
                "method": "Ours", "K": k, "unit": "ours", "images": images,
                "latency": stats(r["latency_seconds"]["by_k"][key] for r in good),
                "components": {"generation": stats(r["latency_seconds"]["generation"] for r in good),
                               "ward_tree": stats(r["latency_seconds"]["readout_tree"] for r in good),
                               "cut": stats(r["cut_seconds"][key] for r in good)},
                "peak": stats(r.get("peak_alloc_gb") for r in good),
                "device_peak": stats(r.get("peak_device_used_gb") for r in good),
                "produced": stats(r["produced_parts"].get(key) for r in good),
            })
    for name, unit in units.items():
        for prefix, method in (("partcrafter_K", "PartCrafter"), ("omnipart_K", "OmniPart")):
            if not name.startswith(prefix):
                continue
            images = unit.get("images", [])
            good = [r for r in images if ok(r) and r.get("latency_seconds") is not None]
            control = name.endswith("_tensor")
            mode = (unit.get("settings") or {}).get("num_parts_mode_used")
            if not control:
                for r in good:
                    points[method].setdefault(r["id"], {})[unit["K"]] = r["latency_seconds"]
            row = {"method": method, "K": unit["K"], "unit": name, "images": images, "control": control,
                   "num_parts_mode": mode,
                   "latency": stats(r["latency_seconds"] for r in good),
                   "peak": stats(r.get("peak_alloc_gb") for r in good),
                   "device_peak": stats(r.get("peak_device_used_gb") for r in good),
                   "produced": stats(r.get("produced_parts") for r in good)}
            if method == "OmniPart":
                row["mask_regions"] = stats(r.get("mask_regions_model_input") for r in good)
                row["bboxes"] = stats(r.get("n_bboxes") for r in good)
            rows.append(row)
    for row in rows:
        counts = {}
        for r in row["images"]:
            counts[r.get("status", "pending")] = counts.get(r.get("status", "pending"), 0) + 1
        row["status_counts"] = counts
        row["n_total"] = len(row["images"])
        row["n_ok"] = counts.get("success", 0)
        row.pop("images")
    order = {"Ours": 0, "PartCrafter": 1, "OmniPart": 2}
    rows.sort(key=lambda r: (order[r["method"]], r.get("control", False), r["K"]))
    return rows, points


def gpu_label(units: dict) -> str:
    seen = {}
    for unit in units.values():
        cuda = unit.get("cuda") or {}
        if cuda.get("device_name"):
            seen[(cuda["device_name"], round(cuda.get("device_total_gb") or 0, 1))] = True
    if not seen:
        return "GPU unknown"
    return "; ".join(f"{name}, {mem:.1f} GiB" for name, mem in seen)


def failure_tag(counts: dict) -> str:
    for status in FAILURE_ORDER:
        if counts.get(status):
            return {"oom": "OOM", "crash": "crash", "unsupported": "not supported"}.get(status, status)
    return "no data"


def cumulative(units: dict) -> dict | None:
    """Per-asset cost of each successive request K_1 < K_2 < ... (the sweep's K, ascending), charging
    an extra K only the stages that depend on it:
      Ours         K_1: generation + Ward tree + cut;  extra K: one cut (+vote, cleanup)
      PartCrafter  K_1: full latency;  extra K: part_generation (image preprocessing is reused)
      OmniPart     K_1: full latency;  extra K: latency - sparse_structure (its coarse voxels are
                   image-only, get_coords(image), so they are reused).  Producing a new 2D mask
                   for the new K (SAM + merging) is excluded, as SAM is excluded everywhere.
    Both reuse rules favour the baselines.  Only K at which every measured method has a success are
    used (K > 16 drops out for PartCrafter), and only assets complete for every method at all of
    them.  -> {"ks", "ids", "increments": {method: (assets x len(ks)) seconds}} or None."""
    ours = units.get("ours") or {}
    runs: dict[str, dict[str, dict[int, float | list]]] = {"Ours": {}, "PartCrafter": {}, "OmniPart": {}}
    for r in ours.get("images", []):
        if ok(r):
            base = r["latency_seconds"]["generation"] + r["latency_seconds"]["readout_tree"]
            runs["Ours"][r["id"]] = {int(k): (base, cut) for k, cut in r["cut_seconds"].items()}
    reused = {"PartCrafter": "image_preprocess", "OmniPart": "sparse_structure"}
    for name, unit in units.items():
        for prefix, method in (("partcrafter_K", "PartCrafter"), ("omnipart_K", "OmniPart")):
            if name.startswith(prefix) and not name.endswith("_tensor"):
                for r in unit.get("images", []):
                    if ok(r) and r.get("latency_seconds") is not None:
                        full = r["latency_seconds"]
                        runs[method].setdefault(r["id"], {})[unit["K"]] = (full, full - r["stages_seconds"][reused[method]])
    present = [m for m in runs if runs[m]]
    if not present:
        return None
    ks = sorted(k for k in {k for m in present for by_k in runs[m].values() for k in by_k}
                if all(any(k in by_k for by_k in runs[m].values()) for m in present))
    ids = sorted(set.intersection(*({img for img, by_k in runs[m].items() if all(k in by_k for k in ks)}
                                    for m in present)))
    if not ks or not ids:
        return None
    increments = {}
    for m in present:
        if m == "Ours":
            # (base, cut): the first request pays generation + tree, every request pays its cut
            increments[m] = np.array([[runs[m][img][k][1] + (runs[m][img][k][0] if i == 0 else 0.0)
                                       for i, k in enumerate(ks)] for img in ids])
        else:
            # (full, extra): the first request pays the full run, later ones the non-reusable part
            increments[m] = np.array([[runs[m][img][k][0 if i == 0 else 1] for i, k in enumerate(ks)]
                                      for img in ids])
    return {"ks": ks, "ids": ids, "increments": increments}


def load_units(root: Path) -> dict:
    units = {}
    for path in sorted((root / "units").glob("*.json")):
        if path.name.endswith((".heartbeat.json", ".forced.json")):
            continue
        try:
            units[path.stem] = read_json(path)
        except ValueError:
            print(f"skip unreadable {path}")
    return units


def merge_repeats(repeats: list[dict]) -> dict:
    """Units present in every repeat, each image reduced to the per-component median over repeats
    (latency, every stage, ours' generation / tree / each cut).  An image counts as a success only
    if it succeeded in every repeat; otherwise it keeps the first failing record."""
    merged = {}
    for name in sorted(set.intersection(*(set(r) for r in repeats))):
        unit = copy.deepcopy(repeats[0][name])
        by_id = [{r["id"]: r for r in rep[name].get("images", [])} for rep in repeats]
        images = []
        for record in unit.get("images", []):
            records = [b.get(record["id"]) for b in by_id]
            failed = [r for r in records if r is None or not ok(r)]
            if failed:
                images.append(next((r for r in failed if r is not None), {**record, "status": "missing"}))
                continue
            med = lambda values: float(np.median(list(values)))  # noqa: E731
            record["stages_seconds"] = {s: med(r["stages_seconds"][s] for r in records)
                                        for s in record["stages_seconds"]}
            if "cut_seconds" in record:
                record["cut_seconds"] = {k: med(r["cut_seconds"][k] for r in records) for k in record["cut_seconds"]}
            latency = record.get("latency_seconds")
            if isinstance(latency, dict):  # ours
                generation = med(r["latency_seconds"]["generation"] for r in records)
                tree = med(r["latency_seconds"]["readout_tree"] for r in records)
                record["latency_seconds"] = {"generation": generation, "readout_tree": tree,
                                             "by_k": {k: generation + tree + c for k, c in record["cut_seconds"].items()}}
            elif latency is not None:
                record["latency_seconds"] = med(r["latency_seconds"] for r in records)
            if record.get("peak_alloc_gb") is not None:
                record["peak_alloc_gb"] = med(r["peak_alloc_gb"] for r in records)
            record["n_repeats"] = len(records)
            images.append(record)
        unit["images"] = images
        merged[name] = unit
    return merged


def setup_matplotlib(font_size: float):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": font_size, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                         "legend.frameon": False, "pdf.fonttype": 42})
    return plt


def plot_cumulative(cum: dict, out: Path, stat: str = "mean") -> list[Path]:
    """One CVPR column: cumulative seconds per asset vs the latest requested part count, mean over
    assets with a +-1 std band (stat="median": median with an interquartile band), the total after
    the last request labelled at the line end."""
    plt = setup_matplotlib(8)
    ks = cum["ks"]
    x = np.asarray(ks, dtype=float)
    step = float(np.min(np.diff(x))) if len(x) > 1 else 1.0
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for method, (colour, marker) in STYLE.items():
        if method not in cum["increments"]:
            continue
        totals = np.cumsum(cum["increments"][method], axis=1)
        if stat == "median":
            mean = np.median(totals, axis=0)
            low, high = np.percentile(totals, [25, 75], axis=0)
        else:
            mean = totals.mean(axis=0)
            std = totals.std(axis=0, ddof=1) if len(totals) > 1 else np.zeros_like(mean)
            low, high = mean - std, mean + std
        ax.fill_between(x, low, high, color=colour, alpha=0.15, lw=0, zorder=1)
        ax.plot(x, mean, color=colour, lw=2, marker=marker, ms=5, mec=SURFACE, mew=1, zorder=3, label=method)
        ax.annotate(f"{mean[-1]:.0f} s", (x[-1], mean[-1]), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=7.5, color=INK)
    ax.set_ylim(bottom=0)
    ax.set_xlim(x[0] - 0.3 * step, x[-1] + 0.9 * step)
    ax.set_xticks(x, labels=ks)
    ax.set_xlabel(r"Latest requested part count $K$")
    ax.set_ylabel("Cumulative seconds per asset")
    ax.legend(loc="upper left", fontsize=7.5, handlelength=1.6)
    fig.tight_layout()
    paths = []
    for suffix in ("pdf", "png"):
        path = out / f"cumulative_cost.{suffix}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths


def plot(rows: list[dict], gpu: str, capacity_gb: float | None, out: Path) -> list[Path]:
    plt = setup_matplotlib(9)
    main_rows = [r for r in rows if not r.get("control")]
    ks = sorted({r["K"] for r in main_rows})
    span = (max(ks) - min(ks)) if len(ks) > 1 else 1
    offsets = {"Ours": -0.012 * span, "PartCrafter": 0.0, "OmniPart": 0.012 * span}
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
    panels = (("latency", "Seconds per asset (mean ± std)", "(a) Full inference cost vs K"),
              ("peak", "Peak GPU memory, GiB (mean ± std)", "(b) Peak GPU memory vs K"))
    for ax, (field, ylabel, title) in zip(axes, panels):
        tops = [r[field]["mean"] + r[field]["std"] for r in main_rows if r[field]["n"]]
        if field == "peak" and capacity_gb:
            tops.append(capacity_gb)
        top = (max(tops) if tops else 1.0) * 1.22
        ax.set_ylim(0, top)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        if field == "peak" and capacity_gb:
            ax.axhline(capacity_gb, color=INK2, ls="--", lw=1)
            ax.text(min(ks), capacity_gb, f" GPU capacity {capacity_gb:.1f} GiB", va="bottom",
                    ha="left", fontsize=7.5, color=INK2)
        for method, (colour, marker) in STYLE.items():
            series = sorted((r for r in main_rows if r["method"] == method), key=lambda r: r["K"])
            if not series:
                continue
            good = [r for r in series if r[field]["n"]]
            # NaN at failed K breaks the line there instead of interpolating across it
            ax.plot([r["K"] + offsets[method] for r in series],
                    [r[field]["mean"] if r[field]["n"] else np.nan for r in series],
                    color=colour, lw=2, zorder=2, label=method)
            x = np.array([r["K"] + offsets[method] for r in good])
            y = np.array([r[field]["mean"] for r in good])
            e = np.array([r[field]["std"] for r in good])
            if len(good):
                ax.errorbar(x, y, yerr=e, fmt="none", ecolor=colour, elinewidth=1.2, capsize=3, zorder=2)
                for r, xi, yi in zip(good, x, y):
                    hollow = method == "PartCrafter" and r.get("num_parts_mode") == "tensor"
                    ax.plot(xi, yi, marker=marker, ms=7, color=colour, mec=SURFACE if not hollow else colour,
                            mfc="none" if hollow else colour, mew=1.5, zorder=3)
                    if field == "latency" and r["n_ok"] < r["n_total"]:
                        ax.annotate(f"n={r['n_ok']}/{r['n_total']}", (xi, yi), xytext=(4, -11),
                                    textcoords="offset points", fontsize=7, color=INK2)
                ax.annotate(method, (x[-1], y[-1]), xytext=(7, 0), textcoords="offset points",
                            va="center", fontsize=8, color=INK)
            # one row per method so two methods failing at the same K don't overprint
            fail_y = top * (0.95 - 0.08 * list(STYLE).index(method))
            for r in series:
                if not r[field]["n"]:
                    xi = r["K"] + offsets[method]
                    ax.plot(xi, fail_y, marker="x", ms=8, mew=2, color=colour, zorder=3, clip_on=False)
                    ax.annotate(f"{failure_tag(r['status_counts'])}", (xi, fail_y), xytext=(7, 0),
                                textcoords="offset points", ha="left", va="center", fontsize=7, color=INK)
        ax.set(xlabel="Number of parts K", ylabel=ylabel, title=title, xticks=ks,
               xlim=(min(ks) - 0.06 * span, max(ks) + 0.16 * span))
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        axes[0].legend(handles, labels, loc="upper left", fontsize=8)
    note = (f"{gpu}. Error bars: std over test assets. x at the top: no asset succeeded at that K. "
            "PartCrafter's released inference supports at most 16 parts.")
    fig.text(0.5, -0.02, note, ha="center", va="top", fontsize=7.5, color=INK2, wrap=True)
    fig.tight_layout()
    paths = []
    for suffix in ("pdf", "png"):
        path = out / f"cost_vs_k.{suffix}"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--repeats", type=Path, nargs="+", default=None,
                        help="roots of repeated runs (each with units/): every image is reduced to its per-component "
                             "median over the repeats and must have succeeded in all of them; written to --output-root")
    parser.add_argument("--stat", choices=("mean", "median"), default="mean",
                        help="cumulative plot: mean +- std band, or median with an interquartile band")
    args = parser.parse_args()
    root = args.output_root
    if args.repeats:
        repeats = [load_units(r) for r in args.repeats]
        for path, rep in zip(args.repeats, repeats):
            if not rep:
                raise SystemExit(f"no unit results under {path / 'units'}")
        units = merge_repeats(repeats)
        root.mkdir(parents=True, exist_ok=True)
    else:
        units = load_units(root)
    if not units:
        raise SystemExit(f"no unit results under {root / 'units'}")

    rows, points = collect(units)
    gpu = gpu_label(units)
    capacities = [(u.get("cuda") or {}).get("device_total_gb") for u in units.values()]
    capacity = max([c for c in capacities if c] or [0]) or None
    fits = {m: slope_fit(p) for m, p in points.items()}
    all_k = {}
    for method, pts in points.items():
        ks = sorted({k for by_k in pts.values() for k in by_k})
        complete = [img for img, by_k in pts.items() if ks and all(k in by_k for k in ks)]
        if method == "Ours":
            good = [r for r in (units.get("ours") or {}).get("images", []) if ok(r)]
            all_k["Ours (one generation + one tree + every cut)"] = stats(
                r["latency_seconds"]["generation"] + r["latency_seconds"]["readout_tree"]
                + sum(r["cut_seconds"].values()) for r in good)
        elif complete:
            all_k[f"{method} (one run per K, images that succeeded at every K)"] = stats(
                sum(pts[img].values()) for img in complete)
    ours = units.get("ours") or {}
    good_ours = [r for r in ours.get("images", []) if ok(r)]
    summary = {
        "generated_at": now(), "output_root": str(root.resolve()), "gpu": gpu, "gpu_capacity_gib": capacity,
        "rows": rows, "fits_t_eq_a_plus_bK": fits, "all_requested_K_seconds": all_k,
        "ours_breakdown_seconds": {s: stats(r["stages_seconds"].get(s) for r in good_ours)
                                   for s in GEN_STAGES + ("readout_tree",)},
        "ours_reproduction_of_paper_run": {
            "n": len(good_ours),
            "n_sparse_voxels_equal": sum(r.get("n_sparse_voxels") == r.get("paper_raw_n_sparse_voxels")
                                         for r in good_ours),
            "n_raw_vertices_equal": sum(r.get("n_raw_vertices") == r.get("paper_raw_n_vertices") for r in good_ours),
        },
        "units": {name: {"status": u.get("status"), "launches": len(u.get("launches", [])),
                         "cuda": u.get("cuda"), "settings": u.get("settings")} for name, u in units.items()},
    }
    cum = cumulative(units)
    if cum:
        totals = {m: np.cumsum(inc, axis=1) for m, inc in cum["increments"].items()}
        summary["cumulative_seconds"] = {
            "ks_in_request_order": cum["ks"], "assets": cum["ids"],
            **{m: {"mean": t.mean(axis=0).tolist(),
                   "std": (t.std(axis=0, ddof=1) if len(t) > 1 else np.zeros(t.shape[1])).tolist(),
                   "median": np.median(t, axis=0).tolist(),
                   "q25": np.percentile(t, 25, axis=0).tolist(), "q75": np.percentile(t, 75, axis=0).tolist()}
               for m, t in totals.items()}}
    plots = [] if args.no_plot else (plot_cumulative(cum, root, args.stat) if cum else []) + plot(rows, gpu, capacity, root)

    lines = ["# Inference cost vs number of parts K", "",
             f"Generated {summary['generated_at']} from " + (
             f"the per-component median over {len(args.repeats)} repeats ({', '.join(f'`{r}`' for r in args.repeats)})"
             if args.repeats else f"`{root / 'units'}`") + f". GPU: **{gpu}**. Seconds per asset = "
             "mean ± sample std over the test assets that succeeded (warm-up excluded); model loading and all "
             "mesh/label file I/O excluded; every stage `torch.cuda.synchronize()`-bracketed. Peak GPU memory = "
             "`torch.cuda.max_memory_allocated` per asset (resident weights included), max over assets.", "",
             "| Method | K | Seconds / asset | Peak GPU mem (GiB) | ok / N | OOM | timeout | other failures |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        c = r["status_counts"]
        other = sum(v for s, v in c.items() if s not in ("success", "oom", "timeout"))
        label = r["method"]
        if r["method"] == "PartCrafter":
            label += " (control: tensor path)" if r.get("control") else (
                " (per-branch num_parts)" if r.get("num_parts_mode") == "tensor" else "")
        peak = "-" if not r["peak"]["n"] else f"{r['peak']['max']:.1f}"
        lines.append(f"| {label} | {r['K']} | {fmt(r['latency'])} | {peak} | {r['n_ok']} / {r['n_total']} | "
                     f"{c.get('oom', 0)} | {c.get('timeout', 0)} | {other} |")
    ours_rows = [r for r in rows if r["method"] == "Ours"]
    if ours_rows:
        lines += ["", "## Ours: components (seconds per asset)", "",
                  "| K | generation (never sees K) | Ward tree (once) | cut at K (+vote, cleanup) | total |",
                  "|---|---|---|---|---|"]
        lines += [f"| {r['K']} | {fmt(r['components']['generation'])} | {fmt(r['components']['ward_tree'])} | "
                  f"{fmt(r['components']['cut'], 3)} | {fmt(r['latency'])} |" for r in ours_rows]
        lines += ["", "Generation stages: " + ", ".join(
            f"{s} {fmt(v, 3)}" for s, v in summary["ours_breakdown_seconds"].items())]
        if any(r.get("paper_raw_n_sparse_voxels") is not None for r in good_ours):
            rep = summary["ours_reproduction_of_paper_run"]
            lines += [f"Reproduction of the paper run on these assets: sparse-voxel count identical "
                      f"{rep['n_sparse_voxels_equal']}/{rep['n']}, raw decoder vertex count identical "
                      f"{rep['n_raw_vertices_equal']}/{rep['n']}."]
    produced = [r for r in rows if r["method"] != "Ours" and r["produced"]["n"]]
    if produced:
        lines += ["", "## Produced part counts (baselines)", ""]
        for r in produced:
            extra = ""
            if r["method"] == "OmniPart":
                extra = (f"; mask regions reaching the model {fmt(r['mask_regions'], 1)}; "
                         f"bboxes {fmt(r['bboxes'], 1)}")
            lines.append(f"- {r['method']} K={r['K']}{' (tensor control)' if r.get('control') else ''}: "
                         f"produced {fmt(r['produced'], 1)}{extra}")
    lines += ["", "## Per-part slope (t = a + b·K over successful assets, 95% asset-bootstrap CI)", "",
              "| Method | a (s) | b (s / part) | 95% CI of b | assets |", "|---|---|---|---|---|"]
    for method, fit in fits.items():
        if fit:
            lines.append(f"| {method} | {fit['intercept_s']:.2f} | {fit['slope_s_per_part']:.3f} | "
                         f"[{fit['slope_ci95'][0]:.3f}, {fit['slope_ci95'][1]:.3f}] | {fit['n_images']} |")
    if all_k:
        lines += ["", "## Cost of obtaining every requested K", "", "| Method | Seconds / asset |", "|---|---|"]
        lines += [f"| {name} | {fmt(s)} |" for name, s in all_k.items()]
    if cum:
        methods = list(cum["increments"])
        lines += ["", "## Cumulative cost of requesting K one after another (cumulative_cost.pdf)", "",
                  f"Requests in ascending K over the {len(cum['ids'])} assets that every method completed at "
                  "every K; cells are mean ± std; median [IQR]. Extra K is charged only what it invalidates: ours one Ward cut; PartCrafter its "
                  "part_generation (image preprocessing reused); OmniPart everything but sparse_structure "
                  "(image-only coarse voxels reused; a new 2D mask per K is not charged).", "",
                  "| Requests | up to K | " + " | ".join(methods) + " |", "|---|---|" + "---|" * len(methods)]
        cum_stats = summary["cumulative_seconds"]
        for i, k in enumerate(cum["ks"]):
            lines.append(f"| {i + 1} | {k} | " + " | ".join(
                f"{cum_stats[m]['mean'][i]:.1f} ± {cum_stats[m]['std'][i]:.1f}; median {cum_stats[m]['median'][i]:.1f} "
                f"[{cum_stats[m]['q25'][i]:.1f}, {cum_stats[m]['q75'][i]:.1f}]" for m in methods) + " |")
    lines += ["", "## Device-wide peak memory (GiB, sampled total-free; adds context, cache, non-torch)", ""]
    lines += [f"- {r['unit']} K={r['K']}: " + ("-" if not r["device_peak"]["n"] else f"{r['device_peak']['max']:.1f}")
              for r in rows]
    lines += ["", "## Units", ""]
    for name, info in summary["units"].items():
        cuda = info.get("cuda") or {}
        lines.append(f"- {name}: {info['status']}, {info['launches']} launch(es), {cuda.get('device_name')} "
                     f"({cuda.get('device_uuid')}), torch {cuda.get('torch')}")
    if plots:
        lines += ["", "Plot: " + ", ".join(f"`{p.name}`" for p in plots)]
    (root / "summary.md").write_text("\n".join(lines) + "\n")
    summary["plots"] = [str(p) for p in plots]
    atomic_json(root / "summary.json", summary)
    print("\n".join(lines[:len(rows) + 6]))
    print(f"\nwrote {root / 'summary.md'}, summary.json" + (f", {', '.join(p.name for p in plots)}" if plots else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
