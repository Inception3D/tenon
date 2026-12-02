#!/usr/bin/env python
"""
GENERATION-side part inference: image -> SLat flow -> part-aware decoder -> mesh + parts,
compared against the ORACLE (the true latent through the same decoder).

This is the generative sibling of `infer_parts.py`. That script runs the VAE (encoder ->
decoder) on a dual grid it is GIVEN; this one throws the dual grid's FEATURES away, samples
them back from pure noise conditioned on the asset's rendered image, and asks how much of the
part structure survives the round trip.

  infer_parts.py   :  dual grid -> encoder -> z -> decoder -> parts        (reconstruction)
  infer_partflow.py:  image     -> flow    -> z -> decoder -> parts        (generation)

WHAT IS COMPARED. Both panels are DECODED LATENTS -- left = x_0 (the true latent, the flow's
ceiling), right = z (what the flow produced from noise + image). Same decoder, same clustering,
same size-ranked palette; the ONLY difference is the latent. Scoring against the true GT mesh
instead would charge the flow for the VAE's own reconstruction error.

The one number is `latent_mse` = mean((z - x_0)^2) on the shared latent coords, computed BEFORE
any decoding. Latents are unit-variance per channel: ~2.0 uncorrelated, ~1.0 predicting the mean
(what an untrained or conditioning-blind model gives), ->0 memorised. A single-asset overfit hit
0.0012, so the pipeline is capable; the 10624-asset run sat at ~1.14.

There is deliberately NO part-IoU. The decoder predicts its own subdivision, so the voxel set is
a function of z and never aligns with GT (256737 vs 254645 on the faucet; even the oracle gives
253493). Any per-voxel part score has to be computed over a matched subset and moves with
geometry drift rather than part quality. Read the panels for that instead: boundaries and region
coherence, not hue -- cluster ids are size-ranked, so colours do not correspond between panels.

MODE A -- WHAT IS AND IS NOT GENERATED.
The SLat flow generates 32-d FEATURES on a sparse voxel set; it does not generate the voxel
set. `noise = x_0.replace(randn_like(feats))` keeps the GT COORDS and randomises only the
features -- exactly what the training snapshot does. So this measures "given the right shape
structure, does the flow produce a latent whose decoded parts match GT", which is the only
question with a well-defined part-IoU: the generated and GT voxel sets refer to the same
object, so labels can be compared voxel-by-voxel.

Full end-to-end generation (image -> SS flow -> coords -> SLat flow) would invent its own
voxel set, and a part-IoU against GT would then be comparing labels on two DIFFERENT shapes.
That is a different script and needs the stock pretrained SS flow, which this run never
finetuned.

WHY --cfg DEFAULTS TO 1.0 HERE (and 3.0 in the trainer snapshot).
Classifier-free guidance deliberately pushes samples away from the conditional mean to buy
perceptual sharpness. When the question is "does the sample agree with THIS specific target",
guidance works directly against you and inflates every agreement metric. The trainer's
`snapshot/latent_mse` is measured at guidance 3.0 with only 12 Euler steps, which is why its
absolute level (~1.0) is not interpretable. Here: 50 steps, guidance 1.0, so the numbers mean
something. `--cfg_sweep` reports the metrics across several guidance values in one pass.

Usage:
  python inference/infer_partflow.py --run checkpoints/shape_flow_image --max 50
  python inference/infer_partflow.py --run <run> --cfg_sweep 1.0,2.0,3.0 --max 20
  CUDA_VISIBLE_DEVICES=0 python inference/infer_partflow.py --run <run> --rank 0 --world_size 3
  CUDA_VISIBLE_DEVICES=0 python inference/infer_partflow.py \
  --run checkpoints/shape_flow_image \
  --sha 00378873 --cluster tree --steps 12 --cfg 7.5 \
  --out /tmp/partflow_demo

"""
import os
import sys

# Running this file directly makes ``inference/`` Python's import root. Add the
# repository root so local packages and the root-level ``train.py`` still resolve.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# ---- env (set before torch / HF import), mirroring infer_parts.py ----
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
# ---- THREAD CAP: must be set BEFORE numpy/sklearn/torch import to take effect ----
# sklearn's ward_tree is a SEQUENTIAL merge loop -- one thread does all the real work. But the
# surrounding OpenMP pool still spins: measured on this box, the main thread ran at 99.9% while
# ~60 workers burned 40.3% EACH waiting on it, i.e. ~2500% CPU of which almost all was spin.
# On a shared 192-core machine that steals cores from whatever else is running (a training job,
# another user) and slows the merge loop itself through contention. Capping does NOT make Ward
# faster in isolation (measured: 9.55 s at 64 threads vs 9.77 s at 1) -- it stops the waste.
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")     # sleep instead of spin when idle
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

import csv
import json
import argparse

import numpy as np
import torch
import torch.utils.data as _tud
from easydict import EasyDict as edict
from tqdm import tqdm
from torchvision.utils import save_image

import train
from trellis2 import models, datasets, trainers
from trellis2.representations import Mesh
from trellis2.renderers import MeshRenderer
from trellis2.utils.data_utils import recursive_to_device
from trellis2.utils.render_utils import yaw_pitch_r_fov_to_extrinsics_intrinsics
from trellis2.trainers.vae.shape_vae_part import (
    _part_id_to_rgb,
    blind_tree_labels,
)



# DataLoader workers would re-import CUDA per worker for no benefit here; force in-process so
# breakpoints work and memory stays predictable (same trick infer_parts.py uses).
_orig_dl_init = _tud.DataLoader.__init__


def _dl_init(self, *a, **k):
    k["num_workers"] = 0
    k.pop("persistent_workers", None)
    k.pop("prefetch_factor", None)
    return _orig_dl_init(self, *a, **k)


_tud.DataLoader.__init__ = _dl_init


class _InferenceSLatDataset:
    """Lightweight inference holder providing normalization stats and VAE decoding
    without instantiating the training dataset."""

    def __init__(self, dataset_args: dict, vae_run: str | None = None, vae_decoder_weights: str = "ema"):
        self.normalization = dataset_args.get("normalization")
        if self.normalization is not None:
            self.mean = torch.tensor(self.normalization["mean"]).reshape(1, -1)
            self.std = torch.tensor(self.normalization["std"]).reshape(1, -1)
        else:
            self.mean = None
            self.std = None
        self.slat_dec = None
        self.pretrained_slat_dec = dataset_args.get(
            "pretrained_slat_dec",
            "microsoft/TRELLIS.2-4B/ckpts/shape_dec_next_dc_f16c32_fp16",
        )
        self.slat_dec_path = vae_run or os.environ.get("TENON_VAE_RUN") or dataset_args.get("slat_dec_path")
        self.slat_dec_ckpt = dataset_args.get("slat_dec_ckpt")
        self._inference_vae_decoder_weights = vae_decoder_weights

    def _loading_slat_dec(self):
        if self.slat_dec is not None:
            return
        if self.slat_dec_path is not None:
            cfg = json.load(open(os.path.join(self.slat_dec_path, "config.json"), "r"))
            decoder = getattr(models, cfg["models"]["decoder"]["name"])(**cfg["models"]["decoder"]["args"])
            ckpt_path = os.path.join(self.slat_dec_path, "ckpts", f"decoder_{self.slat_dec_ckpt}.pt")
            decoder.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        else:
            decoder = models.from_pretrained(self.pretrained_slat_dec)
        self.slat_dec = decoder.cuda().eval()


class _InferenceFlowTrainer:
    """Lightweight inference wrapper exposing the exact conditioning and sampler
    interface of ImageConditionedSparseFlowMatchingCFGTrainer without training state."""

    def __init__(self, denoiser, trainer_args: dict):
        self.models = {"denoiser": denoiser}
        self.sigma_min = float(trainer_args.get("sigma_min", 1e-5))
        self.mix_precision_mode = trainer_args.get("mix_precision_mode")
        dtype_name = str(trainer_args.get("mix_precision_dtype", "bfloat16"))
        self.mix_precision_dtype = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }.get(dtype_name, torch.bfloat16)
        self.image_cond_model_config = trainer_args.get("image_cond_model")
        self.image_cond_model = None

    def _init_image_cond_model(self):
        if self.image_cond_model is None:
            from trellis2.trainers.flow_matching.mixins import image_conditioned as _ic
            cls = getattr(_ic, self.image_cond_model_config["name"])
            self.image_cond_model = cls(**self.image_cond_model_config.get("args", {}))
            self.image_cond_model.cuda()

    @torch.no_grad()
    def get_inference_cond(self, cond, **kwargs):
        self._init_image_cond_model()
        feat = self.image_cond_model(cond)
        return {"cond": feat, "neg_cond": torch.zeros_like(feat)}

    def get_sampler(self):
        from trellis2.pipelines import samplers
        return samplers.FlowEulerCfgSampler(self.sigma_min)


def _resolve_denoiser_ckpt(run_dir: str, step, weights: str) -> tuple[str, int]:
    ckpts_dir = os.path.join(run_dir, "ckpts")
    prefix = "denoiser_ema0.9999_step" if weights == "ema" else "denoiser_step"
    if step is None or str(step) == "latest":
        import glob as _glob
        files = sorted(_glob.glob(os.path.join(ckpts_dir, f"{prefix}*.pt")))
        if not files:
            raise FileNotFoundError(f"No {prefix}*.pt checkpoints found under {ckpts_dir}")
        best_step = max(int(os.path.basename(f).split("step")[-1].split(".")[0]) for f in files)
        return os.path.join(ckpts_dir, f"{prefix}{best_step:07d}.pt"), best_step
    step_int = int(step)
    path = os.path.join(ckpts_dir, f"{prefix}{step_int:07d}.pt")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"PartFlow {weights} checkpoint does not exist: {path}")
    return path, step_int


def build(run_dir, step, weights="raw", vae_decoder_weights="raw", vae_run=None):
    """Load the PartFlow denoiser, image encoder, and VAE decoder from <run_dir>/config.json.

    Works directly from model checkpoints alone (no training dataset or optimizer
    ``misc_*.pt`` files are required).
    """
    if weights not in {"raw", "ema"}:
        raise ValueError(f"Unknown PartFlow weight type: {weights!r}")
    if vae_decoder_weights not in {"raw", "ema"}:
        raise ValueError(f"Unknown VAE decoder weight type: {vae_decoder_weights!r}")

    cfg = edict(json.load(open(os.path.join(run_dir, "config.json"))))
    ckpt_path, resolved_step = _resolve_denoiser_ckpt(str(run_dir), step, weights)
    cfg.load_ckpt = resolved_step

    denoiser_cfg = cfg.models["denoiser"]
    denoiser = getattr(models, denoiser_cfg.name)(**denoiser_cfg.args).cuda()
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    denoiser.load_state_dict(state, strict=True)
    del state
    denoiser.eval()
    print(f"[PartFlow] {weights.upper()} inference weights: {ckpt_path}", flush=True)

    dataset = _InferenceSLatDataset(
        dict(cfg.dataset.args),
        vae_run=vae_run,
        vae_decoder_weights=vae_decoder_weights,
    )
    trainer = _InferenceFlowTrainer(denoiser, dict(cfg.trainer.args))
    return trainer, cfg, dataset


def gt_part_count(root, sha, part_dir):
    """#parts for this asset, used ONLY to pick k for clustering. Nothing else reads GT."""
    p = os.path.join(root["base"], part_dir, f"{sha}.npz")
    if not os.path.exists(p):
        return None
    return int(np.unique(np.load(p)["part_id"]).size)


@torch.no_grad()
def decode_keep_coords(dataset, z):
    """Denormalise z and decode -> (meshes, pred_part SparseTensor).

    `SLatShapePartVisMixin.decode_latent` splits the part tensor per sample and DROPS coords,
    but coords are exactly what the GT join needs -- so this keeps the raw SparseTensor. The
    decoder is left loaded across the sweep (decode_latent reloads it per call, which would
    dominate runtime here).

    NOTE, and it is not fixable from here: the output VOXEL SET is a function of z. The decoder
    predicts which voxels to subdivide on the way up (sparse_unet_vae.py:92-96), so a different
    latent gives a different voxel count -- 256737 from a generated latent vs 254645 in GT on the
    faucet. Feeding GT occupancy does NOT pin it: `gt_intersected` is only read at mesh
    construction (fdg_vae.py:148), by which point the count is already decided, and `guide_subs`
    is rejected for this decoder. VAE training gets an exact match only because the ENCODER
    registers the true subdivision in a spatial cache on the way down
    (sparse/spatial/basic.py:66) and the decoder replays it -- a cache that exists only within
    one encoder->decoder pass and is NOT stored in the latent .npz. So a latent loaded from disk
    can never reproduce GT geometry exactly, oracle or generated. `coverage` is what surfaces
    this; latent_mse is the metric that avoids it entirely.
    """
    # PartFlow's saved training config names the raw VAE decoder checkpoint
    # (for example, ``step0060000``). Canonical evaluation uses the matching
    # EMA checkpoint, while targeted ablations may explicitly request raw.
    if dataset.slat_dec_path is not None:
        checkpoint = str(dataset.slat_dec_ckpt)
        decoder_weights = getattr(dataset, "_inference_vae_decoder_weights", "raw")
        checkpoint = checkpoint.removeprefix("ema0.9999_")
        if decoder_weights == "ema":
            checkpoint = f"ema0.9999_{checkpoint}"
        checkpoint_path = os.path.join(
            dataset.slat_dec_path, "ckpts", f"decoder_{checkpoint}.pt"
        )
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(
                f"PartFlow {decoder_weights} VAE decoder checkpoint does not exist: "
                f"{checkpoint_path}"
            )
        dataset.slat_dec_ckpt = checkpoint
        print(
            f"[PartFlow] {decoder_weights.upper()} VAE decoder: {checkpoint_path}",
            flush=True,
        )
    dataset._loading_slat_dec()
    if dataset.normalization is not None:
        z = z * dataset.std.to(z.device) + dataset.mean.to(z.device)
    out = dataset.slat_dec(z)
    assert isinstance(out, (tuple, list)) and len(out) == 2, (
        "expected a part-aware decoder returning (mesh_list, pred_part); check "
        "config.dataset.args.slat_dec_path points at a part-VAE run"
    )
    return out


def cond_image(data):
    """The EXACT conditioning image the model consumed, as PIL.

    Taken from `data['cond']` rather than re-read from renders_cond: that tensor has already been
    through the dataset's alpha-bbox crop, resize and alpha-multiply (components.py:100-131), and
    -- crucially -- it is the view that was actually DRAWN for this asset. The draw is random
    (`np.random.randint(n_views)`), so re-reading a file from disk cannot reproduce it.
    """
    from PIL import Image
    t = data["cond"][0].detach().cpu().float().clamp(0, 1)          # [3,H,W] in [0,1]
    return Image.fromarray((t.permute(1, 2, 0).numpy() * 255).astype(np.uint8))


def _tri(mesh, double_sided=True):
    """trellis Mesh (with vertex_attrs colours) -> trimesh, coloured and glTF-ready."""
    import trimesh
    V = mesh.vertices.detach().cpu().numpy().astype(np.float32)
    F = mesh.faces.detach().cpu().numpy().astype(np.int64)
    if double_sided:
        # ~50% of dual-grid triangles are wound backwards (unsigned flags carry no orientation);
        # glTF materials are single-sided by default, so Blender would cull half the surface.
        F = np.concatenate([F, F[:, ::-1]], axis=0)
    rgb = (mesh.vertex_attrs.detach().cpu().clamp(0, 1) * 255).to(torch.uint8).numpy()
    rgba = np.concatenate([rgb, np.full((len(rgb), 1), 255, np.uint8)], axis=1)
    m = trimesh.Trimesh(V, F, vertex_colors=rgba, process=False)
    # Without an explicit material the primitive exports as COLOR_0 with `material: null`, and
    # Blender's glTF importer builds a shader that IGNORES the colour attribute -> grey mesh.
    # White baseColorFactor is a spec no-op (COLOR_0 multiplies it) but gives it something to bind.
    m.visual.material = trimesh.visual.material.PBRMaterial(
        baseColorFactor=[255, 255, 255, 255], doubleSided=True, metallicFactor=0.0)
    return m


def write_pair_glb(pairs_dir, gidx, sha, mse, or_mesh, gen_mesh, cond_pil, overlay=1.2, stem=None,
                   meshes=None):
    """One self-contained .glb per asset: condition | oracle | generated as NAMED nodes.

    glb rather than a paired ply because ply is a flat vertex+face list with no object concept --
    a pair would fuse into one blob. glb carries named nodes, which Blender imports as separate
    objects you can isolate. The jpeg is embedded in the binary chunk, so the file travels alone.

    `stem` overrides the filename. This sweep writes every asset into ONE flat dir, so the
    default carries gidx/sha/mse to keep them apart and sortable; example_parts.py already has a
    directory per image and no comparable mse, so it passes stem="pair". It is NOT called `name`
    because the node loop below binds that, and a parameter of the same name would be silently
    overwritten with "generated" before it is ever read.
    """
    import trimesh
    os.makedirs(pairs_dir, exist_ok=True)
    scene = trimesh.Scene()
    if cond_pil is not None:
        h = 0.5
        quad = trimesh.Trimesh(
            vertices=np.array([[0, -h, -h], [0, h, -h], [0, h, h], [0, -h, h]], dtype=np.float64),
            faces=np.array([[0, 1, 2], [0, 2, 3]]), process=False)
        quad.visual = trimesh.visual.TextureVisuals(
            uv=np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64),
            material=trimesh.visual.material.PBRMaterial(
                baseColorTexture=cond_pil, doubleSided=True, metallicFactor=0.0))
        scene.add_geometry(quad, node_name="condition",
                           transform=trimesh.transformations.translation_matrix([-overlay, 0, 0]))
    # `meshes` generalises the default oracle|generated pair to any ordered list of
    # (node_name, mesh). example_parts.py uses it for oracle | gen_use_coords | gen_stock_ss.
    # The default list reproduces the previous layout exactly (oracle 0, generated +overlay).
    for i, (name, mesh) in enumerate(meshes if meshes is not None
                                     else (("oracle", or_mesh), ("generated", gen_mesh))):
        if mesh is not None:
            scene.add_geometry(_tri(mesh), node_name=name,
                               transform=trimesh.transformations.translation_matrix(
                                   [i * overlay, 0, 0]))
    scene.export(os.path.join(
        pairs_dir, f"{stem or f'{gidx:05d}_{sha}_mse{mse:.4f}_pair'}.glb"))


def write_bundle(bundles_dir, gidx, sha, which, mesh, lab, method, mse, write_ply=False):
    """One viewer bundle per MESH, in infer_parts.py's `part_bundle.npz` format.

    TWO files per asset (oracle + gen), not one: the two decodes have DIFFERENT voxel sets
    (1263075 vs 1081862 on the cabinet), so they cannot share a bundle's `vertices`/`faces`.
    Open them side by side in the viewer instead.

    The labels are written twice on purpose. `viewer_explode_viser.build_asset` indexes
    `src_parts["gt"]` unconditionally for its face count, so a bundle with no `gt` key raises
    KeyError in the default (exploded) path; and `pred_blind_<method>` is what makes the source
    dropdown name the clustering. There is no real GT here -- generated and GT voxel sets never
    align (see run_one's docstring) -- so `gt` is this mesh's OWN clustering, not ground truth.
    """
    os.makedirs(bundles_dir, exist_ok=True)
    lab = lab.astype(np.int32)
    V = mesh.vertices.detach().cpu().numpy().astype(np.float32)
    F = mesh.faces.detach().cpu().numpy().astype(np.int32)
    base = os.path.join(bundles_dir, f"{gidx:05d}_{sha}_{which}_mse{mse:.4f}")
    np.savez(base + ".npz", vertices=V, faces=F, gt=lab, **{f"pred_blind_{method}": lab})
    if write_ply:
        import trimesh
        # Colour from the MESH's own vertex_attrs, not by re-deriving from `lab`: those are the
        # size-ranked colours already used for the jpg panels, so ply and jpg agree exactly.
        rgb = (mesh.vertex_attrs.detach().cpu().clamp(0, 1) * 255).to(torch.uint8).numpy()
        rgba = np.concatenate([rgb, np.full((len(rgb), 1), 255, np.uint8)], axis=1)
        # Faces are duplicated REVERSED, same as viewer_explode_viser.build_asset: ~50% of
        # dual-grid triangles are wound backwards (the flags are unsigned, so orientation is not
        # recoverable), and a single-sided ply shows culling holes in MeshLab/Blender.
        F2 = np.concatenate([F, F[:, ::-1]], axis=0)
        trimesh.Trimesh(V, F2, vertex_colors=rgba, process=False).export(base + ".ply")


def render_pair(meshes, out_res=512):
    """4-yaw 2x2 montage per mesh, matching the trainer snapshot's camera so panels are
    visually comparable with samples/ jpgs."""
    yaw = [y - 16 / 180 * np.pi for y in (0, np.pi / 2, np.pi, 3 * np.pi / 2)]
    pitch = [20 / 180 * np.pi] * 4
    exts, ints = yaw_pitch_r_fov_to_extrinsics_intrinsics(yaw, pitch, 2, 30)
    renderer = MeshRenderer({"near": 1, "far": 3, "resolution": out_res}, device="cuda")
    imgs = []
    for m in meshes:
        img = torch.zeros(3, out_res * 2, out_res * 2).cuda()
        for j, (ext, intr) in enumerate(zip(exts, ints)):
            r = renderer.render(m, ext, intr, return_types=["attr"])["attr"]
            img[:, out_res * (j // 2):out_res * (j // 2 + 1),
                out_res * (j % 2):out_res * (j % 2 + 1)] = r
        imgs.append(img)
    return imgs


def cluster(verts, faces, emb, k, method):
    """Blind (GT-free) grouping of the generated embedding into k parts.

    "tree"   -- connectivity-constrained Ward over every vertex. The quality readout, and the
                same algorithm the VAE eval uses, so numbers are comparable. COST: scales
                ~N^1.32 and is single-threaded; on this data (median asset ~1.1M voxels) that
                is minutes per asset, and `_fix_connected_components` adds an O(C^2) pass
                because the decoder's mesh has many components (~200 seen in practice).
    "kmeans" -- no connectivity constraint, so it speckles and is a worse segmentation, but it
                is seconds instead of minutes. Use it to sweep many assets or to validate the
                pipeline; do not quote its IoU against tree-based numbers.
    """
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=8):
        if method == "kmeans":
            from sklearn.cluster import KMeans
            sub = emb[np.random.default_rng(0).choice(
                len(emb), min(50000, len(emb)), replace=False)]   # TODO: check this?
            return KMeans(n_clusters=k, random_state=0).fit(sub).predict(emb)
        return blind_tree_labels(verts, faces, emb, k=k)


@torch.no_grad()
def _prepare_decoded(dataset, z, args):
    """Decode and apply the vertex cost gate, but deliberately do not cluster yet.

    Returning a prepared mesh lets :func:`run_one` check both generated and
    oracle mesh sizes before either expensive Ward fit begins.
    """
    meshes, pred_part = decode_keep_coords(dataset, z)
    mesh = meshes[0]
    selected = pred_part.coords[:, 0] == 0
    embedding = pred_part.feats[selected]
    if len(embedding) != len(mesh.vertices):
        return None, len(embedding), len(mesh.vertices)

    vertices = mesh.vertices.detach().cpu().numpy()
    faces = mesh.faces.detach().cpu().numpy().astype(np.int64)
    if args.max_verts and len(vertices) > args.max_verts:
        return None, len(vertices), -1

    normalized_embedding = (
        torch.nn.functional.normalize(embedding.float(), dim=-1).detach().cpu().numpy()
    )
    return {
        "mesh": mesh,
        "vertices": vertices,
        "faces": faces,
        "embedding": normalized_embedding,
        "embedding_device": embedding.device,
    }, len(vertices), None


def _colour_prepared(prepared, k, args, palette):
    """Cluster one already decoded/cost-checked mesh and attach part colors."""
    lab = cluster(
        prepared["vertices"], prepared["faces"], prepared["embedding"], k, args.cluster
    )
    order = np.argsort(-np.bincount(lab, minlength=lab.max() + 1))
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    rgb = palette[rank[lab] % len(palette)].to(prepared["embedding_device"])
    mesh = prepared["mesh"]
    return Mesh(mesh.vertices, mesh.faces, vertex_attrs=rgb), lab


@torch.no_grad()
def decode_and_colour(dataset, z, k, args, palette):
    """Decode one latent, apply the vertex gate, cluster it, and attach colors.

    The four-item return stays compatible with ``example_parts.py`` and
    ``example_pc_parts.py``. ``bad`` is -1 for the vertex cap or the decoded
    vertex count for an embedding/mesh row mismatch.
    """
    prepared, n_vertices, bad = _prepare_decoded(dataset, z, args)
    if prepared is None:
        return None, n_vertices, bad, None
    mesh, lab = _colour_prepared(prepared, k, args, palette)
    return mesh, n_vertices, None, lab


def _decode_failure(label, n_vertices, bad, args):
    if bad == -1:
        return f"{label}: verts {n_vertices} > --max_verts {args.max_verts}"
    return f"{label}: {n_vertices} embeddings vs {bad} vertices"


@torch.no_grad()
def run_one(trainer, dataset, data, sha, root, args, cfg_val, res, sampler):
    """One asset/config -> (successful result or None, skip reason or None).

    WHAT IS COMPARED, and why it is NOT the ground truth. The flow's job is to reproduce `x_0`,
    so `x_0` IS its ceiling -- anything between decoded-x_0 and the true GT mesh is VAE error,
    and scoring the flow against GT charges it for that. So both panels are DECODED LATENTS
    through the same decoder and the same clustering; the only difference is which latent.
    That is the same comparison the training snapshot makes (sample_gt vs sample).

    An earlier version scored part-IoU against `part_labels_512` via a coordinate join. That was
    a mistake: the decoder's voxel set is a function of z (it predicts subdivision on the way up,
    sparse_unet_vae.py:92-96), so generated and GT voxel sets never align -- 256737 vs 254645 on
    the faucet, and even the ORACLE latent gives 253493, because the encoder's exact subdivision
    lives in a spatial cache that is not stored in the latent .npz. Every part number was
    therefore computed over a biased matched subset and moved with geometry drift. `latent_mse`
    -- measured on the shared latent coords, before any decoding -- has none of that.
    """
    x0 = data["x_0"]
    cond_in = {k: v for k, v in data.items() if k != "x_0"}

    # ---- generate: GT coords, features from pure noise conditioned on the image ----
    # The denoiser must run under autocast: flash_attn only accepts fp16/bf16, and the weights
    # are fp32 master params. BasicTrainer.snapshot wraps run_snapshot the same way
    # (basic.py:582), so this reproduces the training-time numerics rather than inventing new
    # ones. Decoding stays OUTSIDE the context, also matching the trainer.
    amp = (torch.autocast(device_type="cuda", dtype=trainer.mix_precision_dtype)
           if trainer.mix_precision_mode == "amp" else torch.autocast("cuda", enabled=False))
    noise = x0.replace(torch.randn_like(x0.feats))
    with amp:
        cond = trainer.get_inference_cond(**cond_in)
        res_s = sampler.sample(trainer.models["denoiser"], noise=noise, **cond,
                               steps=args.steps, guidance_strength=cfg_val, verbose=False)
    z = res_s.samples

    # THE metric. No decode, no join, no clustering -- just the generated latent against the true
    # one on identical coords. Latents are unit-variance per channel, so ~1.0 means "no better
    # than predicting the mean", ~2.0 means uncorrelated, and ->0 means memorised.
    latent_mse = (z.feats.float() - x0.feats.float()).pow(2).mean().item()

    k = gt_part_count(root, sha, args.part_labels) #always use the gt number of parts for each asset
    if k is None:
        reason = f"no {args.part_labels}/{sha}.npz for k (pass --k)"
        print(f"  [skip] {sha[:8]}: {reason}")
        return None, reason
    palette = _part_id_to_rgb(torch.arange(k))

    # Decode and size-check BOTH panels before either Ward fit. Generated comes first because
    # rejecting an oversized generated mesh must not waste an oracle clustering.
    gen_prepared, n_gen, bad = _prepare_decoded(dataset, z, args)
    if gen_prepared is None:
        reason = _decode_failure("generated", n_gen, bad, args)
        print(f"  [skip] {sha[:8]}: {reason}")
        return None, reason

    or_prepared = None
    n_or = None
    if not args.no_oracle:
        # The oracle is x_0 through the same free-running decoder (no encoder spatial cache), so
        # it needs its own size gate: oracle and generated meshes can have different counts.
        or_prepared, n_or, bad = _prepare_decoded(dataset, x0, args)
        if or_prepared is None:
            reason = _decode_failure("oracle", n_or, bad, args)
            print(f"  [skip] {sha[:8]}: {reason}")
            return None, reason

    print(f"  [cluster] generated: {n_gen:,} verts", flush=True)
    gen_mesh, gen_lab = _colour_prepared(gen_prepared, k, args, palette)
    or_mesh = or_lab = None
    if or_prepared is not None:
        print(f"  [cluster] oracle: {n_or:,} verts", flush=True)
        or_mesh, or_lab = _colour_prepared(or_prepared, k, args, palette)

    metrics = dict(sha=sha, cfg=cfg_val, latent_mse=latent_mse, k=k,
                   n_oracle=n_or, n_gen=n_gen)
    return (metrics, (or_mesh, gen_mesh), (or_lab, gen_lab)), None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run dir (config.json + ckpts/)")
    ap.add_argument("--step", type=int, default=None, help="checkpoint step (default: latest)")
    ap.add_argument("--out", default=None, help="output dir (default <run>/inference_flow/step<N>)")
    ap.add_argument("--steps", type=int, default=50,
                    help="Euler steps for the flow ODE (default 50; the trainer snapshot uses "
                         "12, which is coarse enough to inflate every agreement metric)")
    ap.add_argument("--cfg", type=float, default=1.0,
                    help="classifier-free guidance (default 1.0 = none; guidance pushes samples "
                         "off the conditional mean and inflates agreement metrics)")
    ap.add_argument("--cfg_sweep", default=None,
                    help="comma list of guidance values to evaluate per asset, e.g. 1.0,2.0,3.0")
    ap.add_argument("--k", type=int, default=None,
                    help="clusters per mesh (default: the asset's GT part count, read from "
                         "part_labels only to pick k -- no GT is used for scoring)")
    ap.add_argument("--max_verts", type=int, default=400000, metavar="N",
                    help="SKIP any asset whose decoded mesh has more than N vertices, before "
                         "clustering. Ward is ~N^1.32 and single-threaded, so the big assets "
                         "dominate: at 1.26M verts one asset is ~75 min, at 300k it is ~6. "
                         "600000 (~the dataset median) keeps most assets and drops the tail. "
                         "The wasted decode is seconds; the clustering it avoids is tens of minutes.")
    ap.add_argument("--ply", action="store_true",
                    help="with --export: also write a vertex-coloured .ply per mesh, openable in "
                         "MeshLab/Blender. Colours are the same size-ranked ones as the jpg panel. "
                         "Faces are duplicated REVERSED so it renders double-sided -- dual-grid "
                         "winding is inconsistent (unsigned flags carry no orientation), and a "
                         "single-sided ply shows culling holes.")
    ap.add_argument("--export", action="store_true",
                    help="also write per-mesh viewer bundles to <out>/bundles/ "
                         "(TWO .npz per asset: _oracle and _gen, since the two decodes have "
                         "different voxel sets). View with "
                         "viewer_explode_viser.py --bundle <out>/bundles/<file>.npz")
    ap.add_argument("--no_oracle", action="store_true",
                    help="skip decoding+clustering x_0. Roughly HALVES runtime (the clustering, "
                         "which dominates, runs once instead of twice) but drops the ceiling "
                         "panel and n_oracle. Note infer_parts.py is NOT a substitute: it decodes "
                         "WITH the encoder's spatial cache, so its voxel set is exact and its mesh "
                         "far less fragmented than this free-running one.")
    ap.add_argument("--cluster", default="tree", choices=("tree", "kmeans"),
                    help="blind grouping of the generated embedding. 'tree' = connectivity-"
                         "constrained Ward (quality readout, comparable to the VAE eval, but "
                         "MINUTES per asset and single-threaded); 'kmeans' = seconds, speckles, "
                         "not comparable to tree numbers. Use kmeans to sweep, tree to report.")
    ap.add_argument("--part_labels", default="part_labels_new_512",
                    help="labels dir under each root's base (default part_labels_new_512, the "
                         "EXACT nearest-triangle labels the VAE is trained on). Read ONLY to pick "
                         "k. Pass part_labels_512 to reproduce a run made before the swap.")
    ap.add_argument("--sha", default=None,
                    help="comma list of sha256s (PREFIXES ok, e.g. 00378873) to run. Overrides "
                         "--max/--sample. Use this instead of '--max 2' to reach one asset: --max "
                         "also runs index 0, which is a 1.26M-voxel object costing minutes of tree "
                         "clustering. An unmatched or ambiguous prefix is a hard error.")
    ap.add_argument("--max", type=int, default=None, help="only the first N assets")
    ap.add_argument("--sample", type=int, default=None, help="evenly sample N across the set")
    ap.add_argument("--seed", type=int, default=0, help="noise seed (fixed -> reproducible)")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world_size", type=int, default=1)
    args = ap.parse_args()

    cfgs = ([float(x) for x in args.cfg_sweep.split(",")] if args.cfg_sweep else [args.cfg])

    trainer, cfg, dataset = build(args.run, args.step)
    res = int(cfg.dataset.args.resolution)
    out_dir = args.out or os.path.join(args.run, "inference_flow", f"step{trainer.step:07d}")
    os.makedirs(out_dir, exist_ok=True)

    trainer.models["denoiser"].eval()
    sampler = trainer.get_sampler()
    instances = getattr(dataset, "instances", None)
    assert instances is not None, "dataset has no .instances -- cannot resolve shas"

    order = list(range(len(dataset)))
    if args.sha:
        # Explicit asset selection. Takes precedence over --max/--sample: reaching one asset via
        # `--max 2` also runs index 0, which on this dataset is a 1.26M-voxel object costing
        # minutes of tree clustering you did not ask for. Prefixes are accepted because nobody
        # types a full sha256; an unmatched or ambiguous prefix is an error, not a silent skip.
        want = [s.strip() for s in args.sha.split(",") if s.strip()]
        hits = {w: [i for i in order if instances[i][1].startswith(w)] for w in want}
        bad = [w for w, v in hits.items() if len(v) != 1]
        if bad:
            raise SystemExit("\n".join(
                f"--sha {w!r}: {'no match' if not hits[w] else f'ambiguous, matches {len(hits[w])} assets'}"
                for w in bad))
        order = sorted(i for v in hits.values() for i in v)
    elif args.max is not None:
        order = order[:args.max]
    if args.sample is not None and not args.sha and args.sample < len(order):
        pick = np.linspace(0, len(order) - 1, args.sample).round().astype(int)
        order = sorted(set(order[i] for i in pick))
    if args.world_size > 1:
        # STRIDE, not block: dataset.instances is root-concatenated, so a block split would give
        # rank 0 only artiverse. Global indices keep filenames comparable across ranks.
        order = order[args.rank::args.world_size]

    print(f"loaded step {trainer.step} from {args.run}; {len(order)} of {len(dataset)} assets")
    print(f"  steps={args.steps} cfg={cfgs} resolution={res} labels={args.part_labels}")
    print(f"  cost gate: max_verts={args.max_verts}")
    print(f"  -> {out_dir}")

    loader = _tud.DataLoader(dataset, batch_size=1, shuffle=False, sampler=order,
                             collate_fn=getattr(dataset, "collate_fn", None))
    rows, skipped = [], []
    for pos, data in enumerate(tqdm(loader, desc="assets")):
        gidx = order[pos]
        root, sha = instances[gidx]
        # Which conditioning view the dataset just drew (components.py records it on fetch).
        # Read HERE, immediately after the loader yielded this asset and before anything else can
        # fetch: the value is overwritten by the next __getitem__.
        cond_view = getattr(dataset, "last_cond_view", None)
        cond_path = getattr(dataset, "last_cond_path", None)
        data = recursive_to_device(data, trainer.device)
        for cfg_val in cfgs: #loop over each classifier-free guidance
            torch.manual_seed(args.seed)     # same noise for every cfg -> differences are cfg's
            got, skip_reason = run_one(
                trainer, dataset, data, sha, root, args, cfg_val, res, sampler
            )
            if got is None:
                skipped.append((gidx, sha, cfg_val, skip_reason))
                continue
            metrics, (or_mesh, gen_mesh), (or_lab, gen_lab) = got
            metrics["cond_view"] = cond_view          # so the cond image can be matched later
            metrics["cond_path"] = cond_path
            rows.append(metrics)

            if args.export:
                bundles_dir = os.path.join(out_dir, "bundles")
                for which, mesh, lab in (("oracle", or_mesh, or_lab), ("gen", gen_mesh, gen_lab)):
                    if mesh is not None:      # oracle is absent under --no_oracle
                        write_bundle(bundles_dir, gidx, sha, which, mesh, lab,
                                     args.cluster, metrics["latent_mse"], write_ply=args.ply)
                # the conditioning image the model ACTUALLY used, + one glb carrying all three
                cond_pil = cond_image(data)
                cond_dir = os.path.join(out_dir, "cond")
                os.makedirs(cond_dir, exist_ok=True)
                cond_pil.save(os.path.join(cond_dir, f"{gidx:05d}_{sha}_cond.jpg"), quality=92)
                write_pair_glb(os.path.join(out_dir, "pairs"), gidx, sha,
                               metrics["latent_mse"], or_mesh, gen_mesh, cond_pil)

            panels = [m for m in (or_mesh, gen_mesh) if m is not None]
            imgs = render_pair(panels)
            tag = f"_cfg{cfg_val:g}" if len(cfgs) > 1 else ""
            save_image(torch.stack(imgs),
                       os.path.join(out_dir, f"{gidx:05d}_{sha}_mse{metrics['latent_mse']:.4f}{tag}.jpg"),
                       nrow=len(panels), normalize=True,
                       value_range=tuple(getattr(dataset, "value_range", (0, 1))))

            with open(os.path.join(out_dir, "metrics.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    if skipped:
        skip_name = "skipped.csv" if args.world_size == 1 else f"skipped_rank{args.rank}.csv"
        skip_path = os.path.join(out_dir, skip_name)
        with open(skip_path, "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["index", "sha256", "cfg", "reason"])
            writer.writerows(skipped)
        print(
            f"\nSKIPPED {len(skipped)} of {len(rows) + len(skipped)} (asset, cfg) pairs "
            f"by validation/cost gates -> {skip_path}"
        )
        if any("max_verts" in str(row[3]) for row in skipped):
            print("  Aggregate metrics cover the surviving subset and are optimistically biased.")

    if not rows:
        print("no assets scored")
        return
    print(f"\nscored {len(rows)} (asset, cfg) pairs -> {os.path.join(out_dir, 'metrics.csv')}")
    for c in cfgs:
        sub = [r for r in rows if r["cfg"] == c]
        if not sub:
            continue
        print(f"  cfg={c:g}  latent-MSE {np.mean([r['latent_mse'] for r in sub]):.4f}"
              f"  (n={len(sub)})")


if __name__ == "__main__":
    main()
