#!/usr/bin/env python
"""Novel image -> HIGH-RES mesh + parts, for figures. Training-free cascade:

    image -> our img2coords SS flow           -> 32^3 coords
          -> our PartFlow SLat flow (512)     -> z512 (part-VAE latent space)
          -> our part decoder                 -> 512 mesh + per-vertex part embeddings
                                                 + upsample(z512): the 512^3 voxels it keeps
          -> STOCK shape_slat_flow_model_1024 on those voxels, pooled to the hr token grid
          -> STOCK shape decoder at hr_res    -> hr mesh -> example.py remesh at hr_res
          -> project the 512 part embeddings onto the hr remesh faces (k=3), Ward at each K

Geometry detail is Microsoft's 1024 model; the parts are ours. The stock 1024 latent is NOT in
the part-VAE's latent space (joint finetune), so it is never fed to our decoder. The shipped
512 result (remesh at 512, same projection + Ward) is written alongside for comparison.

hr_res follows the stock 1536_cascade rule: start at --hr-resolution and step down by 128 while
the hr token count is >= --max-tokens, never below 1024.
"""
import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np
import torch
from PIL import Image

PARTFLOW_RUN = REPO / "checkpoints/shape_flow_image"
SS_CKPT = REPO / "checkpoints/ss_flow_image_stage2/ckpts/denoiser_ema0.9999_step0050000.pt"


def stage_coords(image_path, seed):
    """Stock pipeline with our SS weights: preprocess, 32^3 coords, and both conditionings.

    Same calls and seed order as infer_partflow_testset.generate_coordinate_caches, so the coords
    match the benchmark pipeline. The pipeline is returned on the CPU for the hr stage.
    """
    from inference import example_parts
    from trellis2.pipelines import Trellis2ImageTo3DPipeline

    pipe = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
    example_parts._load_ss_ckpt(pipe, str(SS_CKPT))
    pipe.cuda()
    with Image.open(image_path) as source:
        source = source.copy()
    with torch.inference_mode():
        # BiRefNet is fp16 but its wrapper builds an fp32 tensor; RGB inputs need autocast.
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            processed = pipe.preprocess_image(source)
        torch.manual_seed(seed)
        cond_512 = pipe.get_cond([processed], 512)
        coords = pipe.sample_sparse_structure(cond_512, 32, 1, {})
        cond_1024 = pipe.get_cond([processed], 1024)
    cond_1024 = {k: v.cpu() for k, v in cond_1024.items()}
    del cond_512
    pipe.cpu()
    gc.collect()
    torch.cuda.empty_cache()
    return pipe, processed, coords, cond_1024


def stage_parts512(processed, coords, seed):
    """Our shipped generation: PartFlow 250k EMA + part decoder EMA, shipped sampler 12 / 7.5."""
    from inference import example_parts, infer_partflow
    from trellis2.modules.sparse import SparseTensor
    from trellis2.pipelines import samplers

    trainer, config, dataset = infer_partflow.build(
        str(PARTFLOW_RUN), 250000, weights="ema", vae_decoder_weights="ema"
    )
    sampler = samplers.FlowEulerGuidanceIntervalSampler(trainer.sigma_min)
    sampler_extra = {"guidance_rescale": 0.5, "guidance_interval": (0.6, 1.0), "rescale_t": 3.0}
    autocast = (torch.autocast(device_type="cuda", dtype=trainer.mix_precision_dtype)
                if trainer.mix_precision_mode == "amp" else torch.autocast("cuda", enabled=False))
    with torch.inference_mode():
        with autocast:
            condition = trainer.get_inference_cond(
                cond=example_parts.cond_from_image(processed, config.dataset.args.image_size))
            torch.manual_seed(seed)
            noise = SparseTensor(
                feats=torch.randn(coords.shape[0], trainer.models["denoiser"].in_channels, device="cuda"),
                coords=coords)
            latent = sampler.sample(trainer.models["denoiser"], noise=noise, **condition, steps=12,
                                    guidance_strength=7.5, **sampler_extra, verbose=False).samples
        meshes, part_embedding = infer_partflow.decode_keep_coords(dataset, latent)
        selected = part_embedding.coords[:, 0] == 0
        selected_rows = torch.nonzero(selected, as_tuple=True)[0]
        embedding = np.empty((len(selected_rows), part_embedding.feats.shape[1]), dtype=np.float32)
        for start in range(0, len(selected_rows), 262144):
            stop = min(start + 262144, len(selected_rows))
            values = part_embedding.feats[selected_rows[start:stop]].float()
            embedding[start:stop] = torch.nn.functional.normalize(values, dim=-1).cpu().numpy()
            del values
        raw_vertices = meshes[0].vertices.detach().cpu().numpy().astype(np.float32)
        raw_faces = meshes[0].faces.detach().cpu().numpy().astype(np.int64)
        del meshes, part_embedding
        # the voxels our decoder keeps at 512^3: the cascade's hr token layout comes from these
        z = latent * dataset.std.to(latent.device) + dataset.mean.to(latent.device)
        hr_coords = dataset.slat_dec.upsample(z, upsample_times=4)
    if len(embedding) != len(raw_vertices):
        raise ValueError(f"{len(embedding)} part embeddings for {len(raw_vertices)} vertices")
    del trainer, dataset, sampler, latent, z, noise, condition
    gc.collect()
    torch.cuda.empty_cache()
    return raw_vertices, raw_faces, embedding, hr_coords


def stage_hires(pipe, hr_coords, cond_1024, hr_resolution, max_tokens, seed):
    """sample_shape_slat_cascade's hr half, fed our decoder's voxels instead of the stock 512 latent's."""
    from trellis2.modules.sparse import SparseTensor

    if int(hr_coords[:, 1:].max()) >= 512:
        raise ValueError("upsample(4) did not return 512^3 coords")
    res = hr_resolution
    while True:
        quant = torch.cat([hr_coords[:, :1], ((hr_coords[:, 1:] + 0.5) / 512 * (res // 16)).int()], 1)
        tokens = quant.unique(dim=0)
        if len(tokens) < max_tokens or res <= 1024:
            break
        res -= 128
    print(f"[hr] resolution {res} ({len(tokens):,} tokens on a {res // 16}^3 grid)", flush=True)
    # The shipped pipeline is low_vram: models live on the CPU and decode_shape_slat moves the
    # decoder to pipe.device itself, so pipe.device must be cuda here.
    pipe.cuda()
    flow = pipe.models["shape_slat_flow_model_1024"].cuda()
    cond = {k: v.cuda() for k, v in cond_1024.items()}
    torch.manual_seed(seed)
    noise = SparseTensor(feats=torch.randn(len(tokens), flow.in_channels, device="cuda"), coords=tokens)
    with torch.inference_mode():
        slat = pipe.shape_slat_sampler.sample(flow, noise, **cond, **pipe.shape_slat_sampler_params,
                                              verbose=True, tqdm_desc="Sampling hr shape SLat").samples
        flow.cpu()
        torch.cuda.empty_cache()
        std = torch.tensor(pipe.shape_slat_normalization["std"])[None].to(slat.device)
        mean = torch.tensor(pipe.shape_slat_normalization["mean"])[None].to(slat.device)
        slat = slat * std + mean
        meshes, _ = pipe.decode_shape_slat(slat, res)
        mesh = meshes[0]
        mesh.fill_holes()                 # decode_latent's own post-step
        vertices = mesh.vertices.detach().cpu().numpy().astype(np.float32)
        faces = mesh.faces.detach().cpu().numpy().astype(np.int64)
    del flow, cond, noise, slat, meshes, mesh
    gc.collect()
    torch.cuda.empty_cache()
    return vertices, faces, res, len(tokens)


def remesh(vertices, faces, resolution, decimation_target):
    """example.py's geometry post-process (fill holes, nvdiffrast cap, narrow-band DC, simplify)."""
    from inference.remesh import prepare_decoded_mesh_like_example, remesh_like_example

    v, f = prepare_decoded_mesh_like_example(vertices, faces)
    v, f = remesh_like_example(v, f, resolution=resolution, band=1.0, project=0.0,
                               decimation_target=decimation_target)
    torch.cuda.empty_cache()
    return v, f                           # exported Y-up


def spatial_adjacency(faces, centroids, k=32, per_piece=5000, seed=0):
    """Shared-edge face adjacency whose detached pieces are linked SPATIALLY.

    The remesh detaches thin and enclosed geometry into separate pieces. The extractor's repair
    (_repaired_face_adjacency) chains them in piece-index order, so a floating fragment's only graph
    neighbours are arbitrary pieces, often across the object, and Ward hands it to a far part. Here
    the pieces are joined by a Euclidean minimum spanning tree (each edge = the closest face pair,
    from a k-NN search), so a fragment can only merge into a part it is next to. Groups the k-NN
    search leaves apart are joined at their closest face pair.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
    from scipy.spatial import cKDTree

    n = len(faces)
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    own = np.tile(np.arange(n), 3)
    o = np.lexsort((e[:, 1], e[:, 0])); e, own = e[o], own[o]
    same = np.all(e[1:] == e[:-1], 1)
    a, b = own[:-1][same], own[1:][same]
    graph = coo_matrix((np.ones(2 * len(a), np.int8), (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    n_pieces, piece = connected_components(graph, directed=False)
    if n_pieces == 1:
        return graph, 1
    rng = np.random.default_rng(seed); tree = cKDTree(centroids); rows = []
    for p in range(n_pieces):
        idx = np.flatnonzero(piece == p)
        q = idx if len(idx) <= per_piece else rng.choice(idx, per_piece, replace=False)
        d, j = tree.query(centroids[q], k=min(k, n), workers=8)
        other = piece[j] != p
        rows.append(np.c_[np.minimum(p, piece[j][other]), np.maximum(p, piece[j][other]), d[other],
                          np.repeat(q, d.shape[1]).reshape(d.shape)[other], j[other]])
    R = np.concatenate(rows); R = R[np.lexsort((R[:, 2], R[:, 1], R[:, 0]))]
    R = R[np.r_[True, np.any(R[1:, :2] != R[:-1, :2], 1)]]                # closest pair per piece pair
    closest = {(int(r[0]), int(r[1])): (int(r[3]), int(r[4])) for r in R}
    mst = minimum_spanning_tree(coo_matrix((R[:, 2] + 1e-9, (R[:, 0].astype(int), R[:, 1].astype(int))),
                                           shape=(n_pieces, n_pieces))).tocoo()
    pairs = [closest[(min(i, j), max(i, j))] for i, j in zip(mst.row, mst.col)]
    union = coo_matrix((np.ones(len(mst.row)), (mst.row, mst.col)), shape=(n_pieces, n_pieces))
    n_groups, group = connected_components(union, directed=False)
    face_group = group[piece]
    while n_groups > 1:                                                     # join the leftover groups
        inside = np.flatnonzero(face_group == face_group[0]); outside = np.flatnonzero(face_group != face_group[0])
        d, j = cKDTree(centroids[outside]).query(centroids[inside], workers=8)
        i = int(np.argmin(d)); pairs.append((int(inside[i]), int(outside[j[i]])))
        face_group[face_group == face_group[outside[j[i]]]] = face_group[0]
        n_groups -= 1
    pa, pb = np.array(pairs).T
    graph = graph + coo_matrix((np.ones(2 * len(pa), np.int8), (np.r_[pa, pb], np.r_[pb, pa])), shape=(n, n)).tocsr()
    return graph, n_pieces


def ward_cuts(vertices_yup, faces, raw_vertices, embedding, ks, repair="spatial", tree_out=None):
    """k=3 projection onto remesh faces, connectivity Ward, cut at each K. Returns the merge costs too."""
    from agglo_cluster_custom import hc_cut, ward_tree
    from inference.readout import project_to_faces
    from inference.remesh import exported_y_up_to_internal_z_up

    centroids = exported_y_up_to_internal_z_up(vertices_yup)[faces].mean(1)
    feature, stats = project_to_faces(raw_vertices, embedding, centroids, 3)
    connectivity, components = spatial_adjacency(faces, centroids)
    started = time.time()
    children, distances = ward_tree(feature, connectivity, return_distance=True)
    if tree_out is not None:
        np.save(tree_out, children)
    print(f"[ward] {len(faces):,} faces, {components} pieces ({repair} repair), tree {time.time() - started:.1f}s", flush=True)
    stats = {k: v * 512 for k, v in stats.items()}     # in 512-voxel units
    cuts = {k: hc_cut(k, children, len(faces)).astype(np.int32) for k in ks}
    return cuts, stats, components, distances[-64:]


def write_parts_obj(path, vertices, faces, labels):
    """One OBJ (+ MTL) with a group and material per part, largest part first in the palette."""
    from inference.readout import part_id_to_rgba

    tri = vertices[faces]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    order = np.argsort(-np.bincount(labels, weights=area))
    rank = np.empty_like(order); rank[order] = np.arange(len(order))
    display = rank[labels]
    with open(path.with_suffix(".mtl"), "w") as fp:
        for d in range(len(order)):
            r, g, b = part_id_to_rgba(np.asarray([d]))[0, :3] / 255.0
            fp.write(f"newmtl part_{d:03d}\nKa {0.2 * r:.6f} {0.2 * g:.6f} {0.2 * b:.6f}\n"
                     f"Kd {r:.6f} {g:.6f} {b:.6f}\nKs 0 0 0\nd 1\nillum 1\n\n")
    with open(path, "w") as fp:
        fp.write(f"mtllib {path.with_suffix('.mtl').name}\n")
        np.savetxt(fp, vertices, fmt="v %.6f %.6f %.6f")
        for d in range(len(order)):
            fp.write(f"g part_{d:03d}\nusemtl part_{d:03d}\n")
            np.savetxt(fp, faces[display == d] + 1, fmt="f %d %d %d")


def write_outputs(out, vertices, faces, cuts, meta, part_objs=True):
    from inference.remesh import export_obj_atomic

    out.mkdir(parents=True, exist_ok=True)
    export_obj_atomic(out / "mesh.obj", vertices, faces)
    for k, labels in cuts.items():
        np.save(out / f"face_labels_k{k:02d}.npy", labels)
        if part_objs:
            write_parts_obj(out / f"parts_k{k:02d}.obj", vertices, faces, labels)
    (out / "info.json").write_text(json.dumps(meta, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=None, help="default: outputs/hires/<stem>")
    parser.add_argument("--ks", default="2,4,6,8,10,12,16")
    parser.add_argument("--hr-resolution", type=int, default=1536)
    parser.add_argument("--max-tokens", type=int, default=49152)
    parser.add_argument("--decimation-target", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-512", action="store_true", help="do not write the shipped 512 comparison")
    parser.add_argument("--no-hires", action="store_true", help="stop after the shipped 512 result")
    parser.add_argument("--no-part-objs", action="store_true",
                        help="write only face_labels_kXX.npy, not a ~40 MB parts_kXX.obj per K")
    parser.add_argument("--repair", choices=("spatial",), default="spatial")
    args = parser.parse_args()
    ks = sorted({int(k) for k in args.ks.split(",")})
    out = args.out or REPO / "outputs/hires" / args.image.stem
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); timings = {}; peak = {}

    # stages 1-2 are cached so a failure in the hr stage (OOM, a lower --hr-resolution) resumes
    cache = out / "stage12_cache.pt"
    if cache.is_file():
        from trellis2.pipelines import Trellis2ImageTo3DPipeline

        state = torch.load(cache, weights_only=False)
        coords, hr_coords, cond_1024 = state["coords"].cuda(), state["hr_coords"].cuda(), state["cond_1024"]
        raw_vertices, raw_faces, embedding = state["raw_vertices"], state["raw_faces"], state["embedding"]
        pipe = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
        print(f"[resume] stages 1-2 from {cache}", flush=True)
    else:
        pipe, processed, coords, cond_1024 = stage_coords(args.image, args.seed)
        processed.save(out / "cond.png")
        timings["coords"] = time.time() - t0
        peak["coords"] = torch.cuda.max_memory_allocated() / 2**30
        print(f"[coords] {len(coords):,} voxels", flush=True)

        t = time.time()
        raw_vertices, raw_faces, embedding, hr_coords = stage_parts512(processed, coords, args.seed)
        timings["partflow_512"] = time.time() - t
        peak["partflow_512_decode"] = torch.cuda.max_memory_allocated() / 2**30
        print(f"[512] raw mesh {len(raw_vertices):,} verts / {len(raw_faces):,} faces; "
              f"{len(hr_coords):,} voxels kept at 512^3", flush=True)
        # the embedding alone is several GB: pickle protocol 4, and atomic so a crash can't leave
        # a truncated cache for the resume path to load
        torch.save(dict(coords=coords.cpu(), hr_coords=hr_coords.cpu(), cond_1024=cond_1024,
                        raw_vertices=raw_vertices, raw_faces=raw_faces, embedding=embedding),
                   cache.with_suffix(".tmp"), pickle_protocol=4)
        cache.with_suffix(".tmp").replace(cache)

    common = dict(image=str(args.image.resolve()), seed=args.seed, partflow_run=str(PARTFLOW_RUN),
                  partflow_step=250000, weights="ema", ss_checkpoint=str(SS_CKPT), slat_steps=12,
                  slat_cfg=7.5, n_coords=int(len(coords)), projection_k=3, ks=ks,
                  decimation_target=args.decimation_target)
    if not args.skip_512 and not (out / "res512/info.json").is_file():
        t = time.time()
        v, f = remesh(raw_vertices, raw_faces, 512, args.decimation_target)
        peak["remesh_512"] = torch.cuda.max_memory_allocated() / 2**30
        cuts, stats, comps, costs = ward_cuts(v, f, raw_vertices, embedding, ks, args.repair)
        write_outputs(out / "res512", v, f, cuts, {**common, "resolution": 512, "faces": int(len(f)),
                      "repair": args.repair, "components": comps, "projection_distance_vox512": stats},
                      part_objs=not args.no_part_objs)
        np.save(out / "res512/ward_merge_costs.npy", costs)
        timings["res512_remesh_parts"] = time.time() - t
    print(f"[peak GPU GB, cumulative] {json.dumps({k: round(v, 1) for k, v in peak.items()})}", flush=True)
    if args.no_hires:
        return

    t = time.time()
    hv, hf, res, n_tokens = stage_hires(pipe, hr_coords, cond_1024, args.hr_resolution, args.max_tokens, args.seed)
    del pipe
    gc.collect()
    timings["hr_flow_decode"] = time.time() - t
    print(f"[hr] raw mesh {len(hv):,} verts / {len(hf):,} faces at {res}", flush=True)
    t = time.time()
    v, f = remesh(hv, hf, res, args.decimation_target)
    del hv, hf
    cuts, stats, comps, costs = ward_cuts(v, f, raw_vertices, embedding, ks, args.repair)
    timings["hr_remesh_parts"] = time.time() - t
    timings["total"] = time.time() - t0
    write_outputs(out / f"res{res}", v, f, cuts, {**common, "resolution": res, "hr_tokens": n_tokens,
                  "faces": int(len(f)), "repair": args.repair, "components": comps,
                  "projection_distance_vox512": stats, "timings_s": timings,
                  "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2**30})
    np.save(out / f"res{res}/ward_merge_costs.npy", costs)
    print(f"[done] {out}  timings {json.dumps({k: round(v, 1) for k, v in timings.items()})}  "
          f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
