#!/usr/bin/env python
"""GENERALIZATION test: a novel image -> mesh + PARTS, using the finetuned part-aware flow.
"""
import glob
import json
import os
import sys
from pathlib import Path
_REPO = str(Path(__file__).resolve().parents[1])
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# same rationale as infer_partflow: ward_tree is sequential, the OpenMP pool just spins
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import argparse

import numpy as np
import torch
from PIL import Image

from trellis2.modules.sparse import SparseTensor
from trellis2.representations import Mesh
from trellis2.trainers.vae.shape_vae_part import _part_id_to_rgb

# infer_partflow owns the pieces we want to reuse verbatim so the two scripts cannot drift:
# build() (rebuilds the flow trainer + the part-aware decoder), decode_and_colour() (decode ->
# blind cluster -> size-ranked palette, the whole stage-3 body), and write_pair_glb()/_tri()
# (the condition|oracle|generated glb).
from inference import infer_partflow as ipf


def _resolve_ss_ckpt(path):
    """Accept either a denoiser_step*.pt or a RUN DIR (-> its newest denoiser checkpoint).

    Resolved before any model loads so a typo fails in a second instead of after the 4B pipeline
    has come up.
    """
    if os.path.isdir(path):
        d = os.path.join(path, "ckpts")
        if not os.path.isdir(d):
            d = path
        cands = sorted(glob.glob(os.path.join(d, "denoiser_step*.pt")))
        if not cands:
            raise SystemExit(f"--ss_ckpt: no denoiser_step*.pt under {d}")
        path = cands[-1]
    if not os.path.isfile(path):
        raise SystemExit(f"--ss_ckpt: not a file: {path}")
    return path


def _load_ss_ckpt(pipe, path):
    """Swap YOUR finetuned weights into the pipeline's sparse-structure denoiser.

    The ss-flow finetunes here all start from ss_flow_img_dit_1_3B_64_bf16 with an UNCHANGED
    SparseStructureFlowModel config, so this is a pure state_dict swap and missing/unexpected
    should both be 0. They are printed rather than asserted because a partially-matching
    checkpoint is worth SEEING -- a silent no-op would be indistinguishable from the stock model
    in the output. A checkpoint that matches NOTHING is a hard error for the same reason.
    """
    sd = torch.load(path, map_location="cpu", weights_only=True)
    m = pipe.models["sparse_structure_flow_model"]
    missing, unexpected = m.load_state_dict(sd, strict=False)
    print(f"[ss] FINETUNED sparse-structure weights: {path}", flush=True)
    print(f"[ss]   missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    if len(missing) == len(m.state_dict()):
        raise SystemExit(f"[ss] ABORT: no key in {path} matched the model -- nothing was loaded")
    if missing or unexpected:
        print(f"[ss]   missing e.g. {list(missing)[:3]}  unexpected e.g. {list(unexpected)[:3]}")


def coords_from_stock_ss(image, seed, ss_steps, ss_cfg, keep_pipe=False, ss_ckpt=None):
    """Stage 1: the sparse-structure flow decides WHICH voxels exist.

    STOCK by default -- Microsoft's model, which never saw your data. `ss_ckpt` (a path already
    through _resolve_ss_ckpt) swaps in your own finetuned SparseStructureFlowModel weights;
    nothing else in the script changes, so the coords are the ONLY difference.

    Normally loaded, used, and freed before the finetuned models come up -- the 4B pipeline plus a
    1.3B denoiser plus the part VAE will not comfortably co-reside on one 48 GB card. `--stock`
    passes keep_pipe=True because it needs the pipeline's OWN slat flow and shape decoder
    afterwards, and in that mode the finetuned models are never loaded, so nothing competes.

    Returns (coords [N,4] int on a 32^3 grid, preprocessed PIL image, cond, pipe-or-None). The 32
    matches the latent grid the part-VAE encodes to (512/2^4), which is why pipeline_type '512' is
    the right one.
    """
    from trellis2.pipelines import Trellis2ImageTo3DPipeline
    pipe = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
    if ss_ckpt:
        _load_ss_ckpt(pipe, ss_ckpt)
    pipe.cuda()
    # Same preprocessing the deployed pipeline uses: alpha (or rembg) -> square crop -> RGB*alpha,
    # i.e. composited on BLACK, which is what the training dataloader also does
    # (components.py:127). Keep the result: stage 2 conditions on this exact image.
    image = pipe.preprocess_image(image)
    torch.manual_seed(seed)
    cond = pipe.get_cond([image], 512)
    params = {}
    if ss_steps:
        params["steps"] = ss_steps
    if ss_cfg is not None:
        params["guidance_strength"] = ss_cfg      # the sampler's kwarg name (flow_euler.py:142)
    coords = pipe.sample_sparse_structure(cond, 32, 1, params)
    if keep_pipe:
        return coords, image, cond, pipe
    del pipe, cond
    torch.cuda.empty_cache()
    return coords, image, None, None


def write_obj(path, V, F, lab, rank, palette):
    """One .obj (+ .mtl) with a named GROUP and material per part.

    Materials rather than the `v x y z r g b` vertex-colour extension: Blender's OBJ importer
    ignores vertex colours, so a vertex-coloured obj would open flat grey there -- which defeats
    the point. With groups you also get one selectable object per part in the outliner. The .mtl
    is not an extra deliverable; it is how obj carries colour at all. (If you want colour in a
    SINGLE file, that format is glb, not obj.)

    Faces are assigned to a part by MAJORITY vote of their 3 vertices, so boundary triangles pick
    a side instead of being dropped. Faces are also emitted REVERSED as well as forward: ~50% of
    dual-grid triangles are wound backwards (the intersection flags are unsigned, so orientation
    is not recoverable) and a single-sided obj shows culling holes.
    """
    base = os.path.splitext(os.path.basename(path))[0]
    # Majority of the 3 vertex labels, vectorised. The previous form was a Python loop over every
    # face that recomputed `lab.max()` on each iteration -- O(faces x verts), which on a 1.2M-vertex
    # / 2.3M-face mesh took longer than the entire model pipeline. Same rule as
    # view_trainset_parts.py; the only behavioural difference is the tie-break when all three
    # vertices disagree (this picks l1, bincount picked the lowest id), and that case is an
    # arbitrary 3-way tie either way.
    l = lab[F]
    face_lab = np.where(l[:, 0] == l[:, 1], l[:, 0],
                        np.where(l[:, 0] == l[:, 2], l[:, 0], l[:, 1]))
    parts = np.unique(face_lab)
    with open(os.path.join(os.path.dirname(path), base + ".mtl"), "w") as fp:
        for p in parts:
            r, g, b = [float(c) for c in palette[rank[p] % len(palette)]]
            fp.write(f"newmtl part{int(p)}\nKd {r:.4f} {g:.4f} {b:.4f}\nKa 0 0 0\nd 1\nillum 1\n\n")
    with open(path, "w") as fp:
        fp.write(f"# {len(V)} vertices, {len(F)} faces, {len(parts)} parts\n")
        fp.write(f"mtllib {base}.mtl\n")
        np.savetxt(fp, V, fmt="v %.6f %.6f %.6f")
        for p in parts:
            sel = F[face_lab == p] + 1                      # obj is 1-indexed
            fp.write(f"g part{int(p)}\nusemtl part{int(p)}\n")
            np.savetxt(fp, sel, fmt="f %d %d %d")
            np.savetxt(fp, sel[:, ::-1], fmt="f %d %d %d")  # double-sided


def cond_from_image(image, image_size):
    """The conditioning tensor in the DATASET's format: [1,3,S,S] float in [0,1], black background.

    pipe.preprocess_image already cropped and multiplied by alpha, so this only resizes. Matching
    the dataset matters because the finetuned denoiser's DINOv3 encoder saw that distribution for
    ~370 epochs.
    """
    im = image.convert("RGB").resize((image_size, image_size), Image.Resampling.LANCZOS)
    t = torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255.0
    return t[None].cuda()


def decode_flat(dataset, z):
    """Decode without clustering: (flat-grey Mesh, all-zero labels, single rank).

    `--no_parts` exists because Ward dominates this script's runtime -- it is single-threaded and
    scales ~N^1.32, so on a 1.2M-vertex asset it costs ~30 minutes against ~1 minute for the flow
    and the decoder combined. When the question is about GEOMETRY, that is 95% of the wall clock
    spent on something the answer does not depend on.

    The return signature matches what the clustered path produces so write_obj / write_pair_glb
    need no special-casing: labels are all 0, so every face lands in one group, and the vertex
    colour is a flat grey rather than a palette entry -- deliberately, since a palette colour
    would imply a part that was never computed.
    """
    meshes, _ = ipf.decode_keep_coords(dataset, z)
    m = meshes[0]
    grey = torch.full((len(m.vertices), 3), 0.72, device=m.vertices.device)
    return (Mesh(m.vertices, m.faces, vertex_attrs=grey),
            np.zeros(len(m.vertices), np.int64), np.zeros(1, np.int64))


def resolve_gt(image_path, run_dir, part_labels):
    """Is this image a dataset render? If so, return its sha + what GT is on disk for it.

    Renders live at `<render_cond>/<sha>/<view>.png`, so the sha is the PARENT DIRECTORY name
    (the filename is a view index like `000.png` and says nothing). The filename stem is tried
    too, so a loose copy named `<sha>.png` still resolves. A candidate must be 64 hex chars,
    which is what stops an ordinary image in a folder called "chairs" from probing the dataset.

    Roots come from the RUN'S OWN `config.data_dir` -- a JSON string mapping root name ->
    {base, shape_latent, render_cond}. Nothing is hardcoded, so pointing --run at a different
    training run looks up that run's datasets and its encoder's latents, which is the only way
    the oracle panel can be trusted: a latent encoded by a different VAE would decode to garbage
    through this decoder.
    """
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    roots = cfg.get("data_dir")
    roots = json.loads(roots) if isinstance(roots, str) else (roots or {})
    ap_ = os.path.abspath(image_path)
    cands = [os.path.basename(os.path.dirname(ap_)),
             os.path.splitext(os.path.basename(ap_))[0]]
    cands = [c for c in cands if len(c) == 64 and all(ch in "0123456789abcdef" for ch in c)]
    for sha in cands:
        for name, r in roots.items():
            part = os.path.join(r.get("base", ""), part_labels, f"{sha}.npz")
            lat = os.path.join(r.get("shape_latent", ""), f"{sha}.npz")
            has_part, has_lat = os.path.exists(part), os.path.exists(lat)
            if not (has_part or has_lat):
                continue
            # k = DISTINCT part ids, not max+1: a starved middle part leaves a hole in the id
            # range, and max+1 would silently count it (Articraft.py's num_parts has that bug).
            k = int(np.unique(np.load(part)["part_id"]).size) if has_part else None
            return dict(sha=sha, root=name, k=k,
                        part_path=part if has_part else None,
                        latent_path=lat if has_lat else None)
    return None


def oracle_latent(path, dataset):
    """The asset's TRUE encoded latent, normalised exactly as the dataset would deliver it.

    `SLat.get_instance` returns `(feats - mean) / std` and `decode_keep_coords` undoes that on
    the way out, so a latent read straight off disk must be normalised here or it gets decoded
    as if it were already in normalised space. The round trip is deliberate: it keeps this path
    byte-identical to the oracle panel infer_partflow builds from `data['x_0']`.
    """
    d = np.load(path)
    feats = torch.tensor(d["feats"]).float()
    if dataset.normalization is not None:
        feats = (feats - dataset.mean) / dataset.std
    coords = torch.tensor(d["coords"]).int()
    # collate_fn prepends the batch index; there is one sample here, so it is 0 throughout.
    coords = torch.cat([torch.zeros(len(coords), 1, dtype=torch.int32), coords], dim=-1)
    return SparseTensor(feats=feats.cuda(), coords=coords.cuda())


def coord_agreement(z, x0):
    """(voxel IoU, latent MSE over the SHARED voxels) between the generated and true latents.

    NOT comparable to infer_partflow's `latent_mse`, and the difference is the whole point of
    this script: there the flow is HANDED the encoder's coords, so the two latents live on the
    same voxels and the MSE is over all of them. Here stage 1 is the stock sparse-structure
    model, which picks its own voxel set, so the two only partly overlap -- the MSE is over the
    intersection and is therefore OPTIMISTIC (it is measured exactly where the geometry already
    agreed). Read it together with the IoU, which is what says how good the stock coords were.
    """
    a, b = z.coords[:, 1:].cpu().numpy(), x0.coords[:, 1:].cpu().numpy()
    base = int(max(a.max(), b.max())) + 1
    key = lambda c: (c[:, 0].astype(np.int64) * base + c[:, 1]) * base + c[:, 2]
    ka, kb = key(a), key(b)
    common, ia, ib = np.intersect1d(ka, kb, return_indices=True)
    iou = len(common) / max(len(np.union1d(ka, kb)), 1)
    mse = (float((z.feats[ia].float() - x0.feats[ib].float()).pow(2).mean())
           if len(common) else float("nan"))
    return iou, mse


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--run", default="results/artiverse_articraft_generative_training")
    ap.add_argument("--step", type=int, default=None, help="checkpoint step (default: latest)")
    ap.add_argument("--k", type=int, default=None,
                    help="number of parts. DEFAULT: the GT count from --part_labels when the "
                         "image resolves to a dataset asset, else 6. Passing it explicitly wins.")
    ap.add_argument("--part_labels", default="part_labels_new_512",
                    help="part-label dir under each root's base, read ONLY for k "
                         "(part_labels_new_512 is the exact-assignment rebuild the VAE trains on; "
                         "pass part_labels_512 for the older sampled labels)")
    ap.add_argument("--use_coords", action="store_true",
                    help="start the noise on the ASSET'S OWN active voxels (from its encoded "
                         "latent) instead of the ones the stock sparse-structure flow invents. "
                         "This is exactly what infer_partflow.py does, so it isolates the "
                         "splice: everything else -- image, preprocessing, conditioning, seed, "
                         "cfg, steps, decoder, clustering -- is unchanged. Requires the asset to "
                         "have been encoded. With it set the two latents share coords, so the "
                         "reported latent MSE is over ALL voxels and IS infer_partflow's metric.")
    ap.add_argument("--all3", action="store_true",
                    help="run BOTH sampling paths in one pass and emit three meshes: "
                         "oracle | gen_use_coords | gen_stock_ss. One model load, one "
                         "conditioning tensor, one seed -- so the only difference between the "
                         "two generated meshes is which coords the noise started on. Requires "
                         "the asset to be encoded. Costs 3 decodes + 3 clusterings.")
    ap.add_argument("--stock", action="store_true",
                    help="CONTROL: run MICROSOFT'S shape_slat_flow_model_512 + shape_slat_decoder "
                         "instead of your finetuned denoiser + part VAE. Everything else is held "
                         "constant -- same image, preprocessing, seed, stock SS coords, 512 "
                         "resolution, same raw write_obj -- so a difference is attributable to "
                         "the weights alone. There are no parts in this mode (the stock decoder "
                         "has no part head), so k/--cluster/--use_coords/--all3 do not apply. "
                         "A PARTIAL swap is impossible: the part VAE was finetuned with "
                         "freeze_backbone=false, so your encoder moved and your latents are not "
                         "in Microsoft's space -- both halves must move together."
                    )
    ap.add_argument("--no_gt", action="store_true",
                    help="do not look the image up in the dataset: no GT k, no oracle panel")
    ap.add_argument("--sampler", default="shipped", choices=("shipped", "plain"),
                    help="'shipped' = FlowEulerGuidanceIntervalSampler with the pipeline's own "
                         "guidance_rescale 0.5 / guidance_interval [0.6,1.0] / rescale_t 3.0, "
                         "i.e. what example.py uses. 'plain' = trainer.get_sampler()'s bare "
                         "FlowEulerSampler, which applies guidance at FULL strength on EVERY "
                         "step. Those knobs exist because naive high guidance degrades samples, "
                         "so running the finetuned model 'plain' at cfg 7.5 while comparing it "
                         "against a --stock run (which always uses the shipped sampler) biases "
                         "the comparison AGAINST the finetune. Only 'plain' is comparable to "
                         "infer_partflow, which samples that way at cfg 1.0 where it makes no "
                         "difference (s=1 short-circuits guidance entirely).")
    ap.add_argument("--no_parts", action="store_true",
                    help="GEOMETRY ONLY: decode but skip clustering. Ward is ~95%% of this "
                         "script's runtime -- single-threaded and ~N^1.32, so a 1.2M-vertex asset "
                         "spends ~30 min clustering after ~1 min of actual model work. Use it "
                         "whenever the question is about SHAPE (does the finetune still produce "
                         "good geometry?) rather than parts. Meshes come out flat grey and `k` is "
                         "unused. Orthogonal to --stock, which has no part head to cluster.")
    ap.add_argument("--no_oracle", action="store_true",
                    help="skip decoding the true latent; halves runtime by clustering once")
    ap.add_argument("--max_verts", type=int, default=0, metavar="N",
                    help="abort if a decoded mesh exceeds N vertices (0 = no cap). Ward scales "
                         "~N^1.32, so a 1.2M-vertex asset is ~hours under --cluster tree")
    ap.add_argument("--cluster", default="tree", choices=("tree", "kmeans"),
                    help="'tree' is the quality readout but MINUTES per asset; kmeans is seconds")
    ap.add_argument("--steps", type=int, default=None,
                    help="Euler steps for the SLat flow. Unset = the SHIPPED pipeline value (12), "
                         "for both the finetuned and --stock paths.")
    ap.add_argument("--cfg", type=float, default=None,
                    help="guidance for the SLat flow. Unset = the SHIPPED pipeline value (7.5). "
                         "This deliberately differs from infer_partflow's 1.0: there, guidance "
                         "fights the agreement metric it reports; here there is no target to "
                         "agree with and guidance is what the released model is tuned for.")
    ap.add_argument("--ss_steps", type=int, default=None, help="steps for the sparse-structure flow")
    ap.add_argument("--ss_cfg", type=float, default=None, help="guidance for the sparse-structure flow")
    ap.add_argument("--ss_ckpt", default=None, metavar="PATH",
                    help="stage 1 uses YOUR finetuned sparse-structure flow instead of "
                         "Microsoft's. PATH is a denoiser_step*.pt, or a run dir (the newest "
                         "denoiser checkpoint under <dir>/ckpts is taken). Every ss-flow "
                         "finetune here keeps the SparseStructureFlowModel config, so this is a "
                         "plain state_dict swap: preprocessing, conditioning, the SLat flow, the "
                         "part VAE, clustering and the seed are all untouched and the ONLY "
                         "difference is which model made the coords. The output is still named "
                         "mesh_stock_ss.obj -- that name means the SS STAGE, not Microsoft, and "
                         "keeping it keeps combine_pairs.py and the run scripts working; "
                         "info.json records ss_ckpt. WARNING: this stage disagrees with ITSELF "
                         "across seeds at ~0.265 IoU, so a single run against a single stock run "
                         "measures noise -- always include a same-model-different-seed control.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/generalization")
    ap.add_argument("--name", default=None,
                    help="name of the output subfolder (default: the image filename stem). Use "
                         "this when the image is a view index like 000.png, whose stem says "
                         "nothing about which asset it came from.")
    args = ap.parse_args()
    # resolve before anything heavy loads, so a bad path costs a second and not a pipeline init
    if args.ss_ckpt:
        args.ss_ckpt = _resolve_ss_ckpt(args.ss_ckpt)
    # --stock with neither flag set must use the SHIPPED sampler params (guidance_strength 7.5,
    # 12 steps, FlowEulerGuidanceIntervalSampler with rescale 0.5 / interval [0.6,1.0]). Passing
    # cfg 1.0 there disables guidance entirely, which is NOT what example.py does and makes the
    # control look far worse than the stock model really is.
    _stock_defaults = args.stock and args.cfg is None and args.steps is None
    if not args.stock:
        # DEFAULTS MATCH THE SHIPPED PIPELINE (pipeline.json shape_slat_sampler.params):
        # guidance_strength 7.5, steps 12. They used to be 1.0/50, inherited from
        # infer_partflow.py -- but that script measures AGREEMENT with a known latent, where
        # guidance actively hurts, and this one generates, where it is what the released model
        # is tuned for. Measured on the crown with Microsoft's weights, identical coords and
        # seed: cfg 1.0 -> 1,164,110 verts, shipped params -> 1,428,475 (+23%).
        #
        # NOT a full match: the shipped stage also uses FlowEulerGuidanceIntervalSampler with
        # guidance_rescale 0.5, guidance_interval [0.6,1.0], rescale_t 3.0, whereas
        # trainer.get_sampler() returns a PLAIN FlowEulerSampler. High guidance without rescale
        # behaves differently, so treat 7.5 here as "the codebase's number", not "the codebase's
        # sampler".
        args.cfg = 7.5 if args.cfg is None else args.cfg
        args.steps = 12 if args.steps is None else args.steps

    # Resolve GT FIRST -- it is one json + one npz read, and doing it before the 4B pipeline
    # load means a bad --part_labels or an unresolvable image fails in a second rather than
    # after stage 1. It also fixes `k`, which stage 3 needs.
    gt = None if args.no_gt else resolve_gt(args.image, args.run, args.part_labels)
    if gt is None:
        k = args.k or 6
        print(f"[gt] no dataset asset for this image -> k={k}"
              + ("" if args.k else " (fallback; pass --k)"))
    else:
        k = args.k or gt["k"] or 6
        src = ("--k (overriding GT)" if args.k else
               "GT part labels" if gt["k"] else "fallback, GT labels missing")
        print(f"[gt] {gt['root']}/{gt['sha'][:8]}  k={k} from {src}"
              f"  oracle latent: {'yes' if gt['latent_path'] else 'NOT ENCODED'}")

    if (args.use_coords or args.all3) and not (gt and gt["latent_path"]):
        raise SystemExit(
            f"{'--all3' if args.all3 else '--use_coords'} needs this asset's encoded latent, "
            "which is not on disk"
            + (f" ({gt['root']}/{gt['sha'][:8]} is not in the VAE's encoded set)" if gt else
               " (this image does not resolve to a dataset asset)")
            + ".\nEncode it first with encode_shape_latent.py, or drop --use_coords.")

    # ...the image stem is a view index like `000.png` for a dataset render, which would
    # collide across assets, so prefer the sha when we have one.
    tag = args.name or (gt["sha"] if gt else None) or os.path.splitext(os.path.basename(args.image))[0]
    # one directory per input image, so repeated runs on different images cannot collide and
    # the mesh/mtl/cond triplet stays together
    out_dir = os.path.join(args.out, tag)
    os.makedirs(out_dir, exist_ok=True)

    # ---- stage 1: coords from the stock sparse-structure model ----
    raw = Image.open(args.image)
    coords, image, ss_cond, pipe = coords_from_stock_ss(
        raw, args.seed, args.ss_steps, args.ss_cfg, keep_pipe=args.stock,
        ss_ckpt=args.ss_ckpt)
    print(f"[ss] {coords.shape[0]} voxels @32^3")

    # ---- CONTROL PATH: Microsoft's slat flow + shape decoder on the SAME coords ----
    # Short-circuits stages 2-3 entirely. `sample_shape_slat` applies the STOCK normalisation
    # internally and returns a denormalised latent, so none of that has to be replicated here --
    # which also means this cannot be mixed with the finetuned path, whose stats differ.
    if args.stock:
        torch.manual_seed(args.seed)          # same re-seed the finetuned path does before noise
        # Empty dict -> sample_shape_slat merges in self.shape_slat_sampler_params, i.e. exactly
        # what example.py runs. Only override the keys the user explicitly passed.
        sp = {}
        if args.steps is not None:
            sp["steps"] = args.steps
        if args.cfg is not None:
            sp["guidance_strength"] = args.cfg
        print(f"[slat:stock] sampler params: {sp if sp else 'SHIPPED defaults (cfg 7.5, 12 steps)'}")
        slat = pipe.sample_shape_slat(cond=ss_cond,
                                      flow_model=pipe.models["shape_slat_flow_model_512"],
                                      coords=coords, sampler_params=sp)
        print(f"[slat:stock] sampled {tuple(slat.feats.shape)}")
        meshes, _ = pipe.decode_shape_slat(slat, 512)
        m = meshes[0]
        v = m.vertices.detach().cpu().numpy()
        f = m.faces.detach().cpu().numpy().astype(np.int64)
        print(f"[decode:stock] {len(v):,} vertices, {len(f):,} faces")
        # one group: the stock decoder has no part head, and a single group is what makes the
        # geometry directly comparable to mesh_stock_ss.obj from the finetuned run
        write_obj(os.path.join(out_dir, "mesh_stock_ref.obj"), v, f,
                  np.zeros(len(v), np.int64), np.zeros(1, np.int64),
                  _part_id_to_rgb(torch.arange(1)))
        image.save(os.path.join(out_dir, "cond.jpg"), quality=92)
        with open(os.path.join(out_dir, "info_stock_ref.json"), "w") as fh:
            json.dump(dict(image=os.path.abspath(args.image), stock=True,
                           ss_ckpt=args.ss_ckpt,
                           n_voxels_ss=int(coords.shape[0]), n_verts=int(len(v)),
                           cfg=args.cfg, steps=args.steps, seed=args.seed,
                           shipped_sampler_defaults=_stock_defaults), fh, indent=2)
        print(f"\n-> {out_dir}/mesh_stock_ref.obj   ({len(v):,} verts, MICROSOFT'S weights)")
        raise SystemExit(0)

    # ---- stage 2: features from the finetuned SLat flow ----
    trainer, cfg, dataset = ipf.build(args.run, args.step)
    # The trainer hardcodes a bare FlowEulerSampler (flow_matching.py:112); the released pipeline
    # samples this stage with rescale + a guidance interval. Those extra kwargs are accepted only
    # by the shipped sampler, so they are attached here rather than at the call site.
    if args.sampler == "shipped":
        from trellis2.pipelines import samplers
        sampler = samplers.FlowEulerGuidanceIntervalSampler(trainer.sigma_min)
        sampler_extra = dict(guidance_rescale=0.5, guidance_interval=(0.6, 1.0), rescale_t=3.0)
    else:
        sampler = trainer.get_sampler()
        sampler_extra = {}
    print(f"[sampler] {type(sampler).__name__}"
          + (f"  {sampler_extra}" if sampler_extra else ""))

    # The true latent is loaded here rather than in stage 3 because --use_coords needs its
    # coords BEFORE sampling. It is the same object the oracle panel uses either way.
    # Loaded whenever it exists, NOT gated on --no_oracle: this is one npz read, while
    # --no_oracle exists to skip the DECODE. Gating the load here would throw away latent_mse
    # -- the only number comparable to infer_partflow -- on every fast run.
    x0 = oracle_latent(gt["latent_path"], dataset) if (gt and gt["latent_path"]) else None 
    # oracle is loading the shape latent straight from directory
    amp = (torch.autocast(device_type="cuda", dtype=trainer.mix_precision_dtype)
           if trainer.mix_precision_mode == "amp" else torch.autocast("cuda", enabled=False))
    # Built ONCE and shared by every sampling path, so the paths cannot differ by conditioning.
    with amp:
        cond = trainer.get_inference_cond(cond=cond_from_image(image, cfg.dataset.args.image_size))

    def make_noise(which):
        """Fresh noise for one path. Re-seeded per path so both start from the SAME draw --
        otherwise the second path would continue the RNG stream and differ by noise as well as
        by coords, which is the one thing this comparison must not confound."""
        torch.manual_seed(args.seed)
        if which == "use_coords":
            # infer_partflow's line verbatim: keep the real latent's coords and spatial
            # metadata, swap only the features for noise. This is what training looked like.
            assert x0.feats.shape[1] == trainer.models["denoiser"].in_channels
            return x0.replace(torch.randn_like(x0.feats))
        return SparseTensor(
            feats=torch.randn(coords.shape[0], trainer.models["denoiser"].in_channels).cuda(),
            coords=coords,
        )

    # oracle | gen_use_coords | gen_stock_ss is the reading order in the glb, so generate in it
    paths = []
    if args.all3 or args.use_coords:
        paths.append("use_coords")
    if args.all3 or not args.use_coords:
        paths.append("stock_ss")

    palette = _part_id_to_rgb(torch.arange(k))
    gen = {}                    # label -> dict(mesh, lab, rank, coord_iou, mse, n_verts)
    for which in paths:
        noise = make_noise(which)
        if which == "use_coords":
            print(f"[coords] using the asset's own {x0.feats.shape[0]} voxels "
                  f"(stock SS proposed {coords.shape[0]}) -- in-distribution for the flow")
        with amp:
            z = sampler.sample(trainer.models["denoiser"], noise=noise, **cond,
                               steps=args.steps, guidance_strength=args.cfg,
                               **sampler_extra, verbose=False).samples
        print(f"[slat:{which}] sampled {tuple(z.feats.shape)} (cfg {args.cfg}, {args.steps} steps)")

        ci, mse = (None, float("nan"))
        if x0 is not None:
            ci, mse = coord_agreement(z, x0)
            scope = ("ALL voxels, == infer_partflow's latent_mse" if ci == 1.0
                     else "shared voxels only, so OPTIMISTIC")
            print(f"[mse:{which}] coord IoU {ci:.3f}  latent MSE {mse:.4f}  ({scope})")

        if args.no_parts:
            print(f"[decode:{which}] decoding (clustering SKIPPED, --no_parts) ...")
            m, lab, rank = decode_flat(dataset, z)
            n_v = len(m.vertices)
        else:
            print(f"[decode:{which}] clustering with {args.cluster} k={k} ...")
            m, n_v, bad, lab = ipf.decode_and_colour(dataset, z, k, args, palette)
            if m is None:
                raise SystemExit(f"{which}: {n_v} verts exceeds --max_verts {args.max_verts}"
                                 if bad == -1 else f"{which}: {n_v} embeddings vs {bad} vertices")
            order = np.argsort(-np.bincount(lab, minlength=lab.max() + 1))
            rank = np.empty_like(order)
            rank[order] = np.arange(len(order))
        gen[which] = dict(mesh=m, lab=lab, rank=rank, coord_iou=ci, mse=mse, n_verts=int(n_v))

    # ---- the ORACLE: the asset's true latent through the same decoder + clustering ----
    # NOT ground-truth part labels -- the real latent, blind-clustered exactly like the samples,
    # so any difference between panels is the flow's doing and nothing else.
    or_mesh = None
    if x0 is not None and not args.no_oracle:
        if args.no_parts:
            print("[decode:oracle] decoding (clustering SKIPPED, --no_parts) ...")
            or_mesh, or_lab, or_rank_ = decode_flat(dataset, x0)
            n_or, bad = len(or_mesh.vertices), None
        else:
            print(f"[decode:oracle] clustering with {args.cluster} k={k} ...")
            or_mesh, n_or, bad, or_lab = ipf.decode_and_colour(dataset, x0, k, args, palette)
        if or_mesh is None:
            print("  [warn] oracle skipped: " +
                  (f"{n_or} verts exceeds --max_verts {args.max_verts}" if bad == -1
                   else f"{n_or} embeddings vs {bad} vertices"))
        else:
            o = np.argsort(-np.bincount(or_lab, minlength=or_lab.max() + 1))
            or_rank = np.empty_like(o)
            or_rank[o] = np.arange(len(o))
            write_obj(os.path.join(out_dir, "mesh_oracle.obj"),
                      or_mesh.vertices.detach().cpu().numpy(),
                      or_mesh.faces.detach().cpu().numpy().astype(np.int64),
                      or_lab, or_rank, palette)

    # one .obj per generated path; the oracle's was already written above
    for which, g in gen.items():
        write_obj(os.path.join(out_dir, f"mesh_{which}.obj"),
                  g["mesh"].vertices.detach().cpu().numpy(),
                  g["mesh"].faces.detach().cpu().numpy().astype(np.int64),
                  g["lab"], g["rank"], palette)
    image.save(os.path.join(out_dir, "cond.jpg"), quality=92)

    # `image` is the exact tensor the model conditioned on, so the glb's condition panel
    # cannot drift from what was actually consumed.
    nodes = ([("oracle", or_mesh)] if or_mesh is not None else []) + \
            [(f"gen_{w}", gen[w]["mesh"]) for w in paths]
    ipf.write_pair_glb(out_dir, 0, tag, gen[paths[-1]]["mse"], None, None, image,
                       stem="pair", meshes=nodes)

    with open(os.path.join(out_dir, "info.json"), "w") as fh:
        json.dump(dict(
            image=os.path.abspath(args.image), sha=gt["sha"] if gt else None,
            root=gt["root"] if gt else None, k=k, k_from_gt=bool(gt and gt["k"]),
            cluster=args.cluster, cfg=args.cfg, steps=args.steps, seed=args.seed,
            sampler=type(sampler).__name__,
            all3=args.all3, use_coords=args.use_coords,
            ss_ckpt=args.ss_ckpt,
            n_voxels_ss=int(coords.shape[0]),
            n_voxels_true=int(x0.feats.shape[0]) if x0 is not None else None,
            has_oracle=or_mesh is not None,
            n_verts_oracle=int(len(or_mesh.vertices)) if or_mesh is not None else None,
            paths={w: dict(n_verts=g["n_verts"], n_parts=int(len(np.unique(g["lab"]))),
                           coord_iou=g["coord_iou"],
                           latent_mse=None if np.isnan(g["mse"]) else g["mse"])
                   for w, g in gen.items()},
        ), fh, indent=2)

    print("\n-> " + out_dir)
    for w in paths:
        g = gen[w]
        print(f"   mesh_{w}.obj  {g['n_verts']:>9,} verts  "
              f"{len(np.unique(g['lab']))} parts  "
              f"coordIoU {g['coord_iou'] if g['coord_iou'] is not None else float('nan'):.3f}  "
              f"mse {g['mse']:.4f}")
    if or_mesh is not None:
        print(f"   mesh_oracle.obj  {len(or_mesh.vertices):>9,} verts")
    print(f"   pair.glb  (condition|" + "|".join(n for n, _ in nodes) + ")")
