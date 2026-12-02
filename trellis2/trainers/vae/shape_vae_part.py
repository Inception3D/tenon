from typing import *
import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from easydict import EasyDict as edict

from .shape_vae import ShapeVaeTrainer
from ...modules import sparse as sp
from ...representations import Mesh
from ...utils.data_utils import recursive_to_device
from ...utils.loss_utils import l1_loss, ssim, lpips

from o_voxel.convert import flexible_dual_grid_to_mesh


def _vertex_adjacency(faces: np.ndarray, n_verts: int):
    """Undirected mesh vertex graph as a sparse [V, V] connectivity matrix.

    `flexible_dual_grid_to_mesh` emits exactly ONE vertex per voxel (vertex i <-> voxel i), so this
    vertex graph IS the voxel graph and its labels come out row-aligned with `part_id` -- no
    face->vertex transfer. A triangle (a,b,c) already states the edges a-b, b-c, c-a; sorting each
    pair makes it winding-agnostic, which matters because ~50% of dual-grid triangles are wound
    backwards.
    """
    from scipy.sparse import coo_matrix
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    e = np.unique(np.sort(e, axis=1), axis=0)
    A = coo_matrix((np.ones(len(e), np.int8), (e[:, 0], e[:, 1])), shape=(n_verts, n_verts))
    return (A + A.T).tocsr()


def _match_to_gt_ids(pred_lab: torch.Tensor, gt_lab: torch.Tensor) -> torch.Tensor:
    """Hungarian-match arbitrary cluster ids to GT part ids so both panels share one palette.

    Returns per-voxel MATCHED GT ids. This is a permutation of labels only -- it runs after the
    grouping is decided and cannot move a voxel between clusters.
    """
    from scipy.optimize import linear_sum_assignment
    gt_ids = torch.unique(gt_lab)
    K = gt_ids.numel()
    gt_idx = torch.searchsorted(gt_ids, gt_lab)
    P = int(pred_lab.max().item()) + 1
    M = torch.bincount(pred_lab.long() * K + gt_idx, minlength=P * K).reshape(P, K).float()
    row, col = linear_sum_assignment(-M.numpy())                  # maximize total overlap
    c2g = torch.zeros(P, dtype=torch.long)
    c2g[torch.as_tensor(row)] = torch.as_tensor(col)
    return gt_ids[c2g[pred_lab.long()]]


def _cut_tree(children, n, k):
    """Flat labels at `k` clusters from a FULL dendrogram (`AgglomerativeClustering.children_`).

    Replays the first n-k merges with union-find; sklearn numbers the merge joining a and b as
    node n+i. Cutting is ~3 s, so one fit answers every k.
    """
    parent = np.arange(2 * n - 1)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]                      # path compression
            x = parent[x]
        return x

    for i, (a, b) in enumerate(children[:n - k]):
        parent[find(a)] = n + i
        parent[find(b)] = n + i
    roots = np.array([find(i) for i in range(n)])
    return np.unique(roots, return_inverse=True)[1]


def blind_tree_labels(verts, faces, emb, k):
    """Connectivity-constrained Ward over EVERY voxel -- no pooling -- cut at `k`.

    The pooled variant (Dijkstra patches -> Ward on patch means) was REMOVED; this is what is left.
    The approximation it made was expensive: measured on a 1.26M-voxel asset, tree 0.9299 vs
    pooled-at-30k 0.6712, because 42-voxel patches cap ANY per-patch labeling at 0.7668.
    Only `k` comes from outside.

    COST, measured, and the reason this is a knob rather than the default everywhere:
      ~222 s and up to ~9 GB for a 1.26M-voxel asset in isolation; concurrent runs on the sweep
      hit 80-128 GB RSS. Inside a TRAINING process -- which is already holding model, optimizer
      and activations -- that is enough to get the run OOM-killed. Prefer `agglo` for snapshots on
      big assets, or raise i_sample so it fires rarely.
    """
    from sklearn.cluster import AgglomerativeClustering
    N = len(verts)
    k = int(max(1, min(k, N)))
    if k == 1:
        return np.zeros(N, dtype=np.int64)
    cl = AgglomerativeClustering(connectivity=_vertex_adjacency(faces, N),
                                 n_clusters=1, linkage="ward").fit(emb)
    return _cut_tree(cl.children_, N, k)



# matplotlib "tab20" qualitative palette (RGB, 0-255). This is the same palette
# PartField uses to color its clustered part meshes (see PartField's
# run_part_clustering.py::export_colored_mesh_ply, which does plt.cm.get_cmap("tab20")).
# Hardcoded here so we can color by tab20 without a matplotlib dependency.
_TAB20 = [
    (31, 119, 180),  (174, 199, 232), (255, 127, 14),  (255, 187, 120),
    (44, 160, 44),   (152, 223, 138), (214, 39, 40),   (255, 152, 150),
    (148, 103, 189), (197, 176, 213), (140, 86, 75),   (196, 156, 148),
    (227, 119, 194), (247, 182, 210), (127, 127, 127), (199, 199, 199),
    (188, 189, 34),  (219, 219, 141), (23, 190, 207),  (158, 218, 229),
]


def _part_id_to_rgb(part_id: torch.Tensor, palette: str = "golden") -> torch.Tensor:
    """
    Map integer part ids -> distinct RGB colors in [0, 1], returned as [N, 3] float.
    Negative ids (unlabeled) always render as mid-gray. Each voxel gets one hard color;
    the ids themselves are never interpolated -- only the renderer blends colors *within*
    a triangle.

    palette:
      - "golden": deterministic golden-ratio hue hashing. Consecutive ids get
        well-separated hues (fixed saturation/value for readability). Color is a stable
        function of the id value, so a given id looks the same across objects; unbounded
        number of distinct colors. Matches view_artiverse.py::part_color.
      - "tab20": matplotlib's tab20 qualitative palette, indexed by (id % 20). This is the
        palette PartField uses (run_part_clustering.py), so it matches PartField's exported
        part colorings for objects with <= 20 parts in the same id order.
    """
    if palette == "tab20":
        pid = part_id.reshape(-1).long()
        table = torch.tensor(_TAB20, dtype=torch.float32, device=pid.device) / 255.0  # [20, 3]
        rgb = table[pid % len(_TAB20)]                          # [N, 3]; (-k)%20 is >=0 in torch
        rgb[pid < 0] = 0.5                                       # unlabeled -> gray
        return rgb.contiguous()

    pid = part_id.reshape(-1).long()
    hue = (pid.float() * 0.6180339887498949) % 1.0          # golden-ratio spacing
    sat = torch.full_like(hue, 0.65)
    val = torch.full_like(hue, 0.95)

    h6 = hue * 6.0
    i = torch.floor(h6).long() % 6
    f = h6 - torch.floor(h6)
    p = val * (1.0 - sat)
    q = val * (1.0 - f * sat)
    t = val * (1.0 - (1.0 - f) * sat)

    # per-hue-sector RGB (standard HSV->RGB), gathered by sector index i
    cases = torch.stack([
        torch.stack([val, t, p], dim=-1),   # 0
        torch.stack([q, val, p], dim=-1),   # 1
        torch.stack([p, val, t], dim=-1),   # 2
        torch.stack([p, q, val], dim=-1),   # 3
        torch.stack([t, p, val], dim=-1),   # 4
        torch.stack([val, p, q], dim=-1),   # 5
    ], dim=0)                                                # [6, N, 3]
    rgb = cases[i, torch.arange(pid.shape[0], device=pid.device)]   # [N, 3]
    rgb[pid < 0] = 0.5                                       # unlabeled -> gray
    return rgb.contiguous()

def part_supcon_loss(feats, labels, batch_idx, temperature, sample_size, inverse_coverage=False):
    """
    Args:
        feats: SparseTensor of shape (N, 64), unnormalized pred_part embeddings
        labels: SparseTensor of shape (N, 1), per vertex part.
        batch_idx: tensor of shape (N), per vertex batch idx
        temperature: float, temperature
        sample_size: int, sample_size
        inverse_coverage: if True, sample voxels weighted by 1/part_size (every part gets
            equal expected representation) instead of uniformly -- rescues small parts that
            uniform sampling starves (e.g. keyboard keys). See sim_part_sampling.py.

    Returns:
        loss: the raw loss value
    """
    loss_per_batch = []
    unique_batch_idx = batch_idx.unique()
    for b_idx in unique_batch_idx:
        #compute the indices of all those belonging to batch b_idx
        mask = (batch_idx == b_idx)
        feats_b = feats[mask] #(N', 64)
        labels_b = labels[mask] #(N', 1)
        if len(labels_b.unique()) < 2: #can't supervise on a mesh with only 1 part
            continue
        if inverse_coverage:
            # weight each voxel by 1/size(its part): every part gets EQUAL expected
            # representation regardless of size, so small parts stop being starved by the
            # big ones. multinomial(replacement=False) -> a balanced subsample.
            _, inv, cnt = torch.unique(labels_b.reshape(-1), return_inverse=True, return_counts=True)
            w = 1.0 / cnt[inv].float()                                              # per-voxel weight
            keep = torch.multinomial(w, min(sample_size, feats_b.shape[0]), replacement=False)
        else:
            keep = torch.randperm(feats_b.shape[0], device=feats.device)[:sample_size]  # uniform
        sampled_feats = feats_b[keep] #(S, 64)
        sampled_labels = labels_b[keep] #(S, 1)
        sampled_feats = F.normalize(sampled_feats, dim=-1)  # L2-normalize (eps-safe) for cosine sim
        similarity_logits = torch.einsum("if,jf->ij", sampled_feats, sampled_feats)/temperature #(S,S) cosine sim
        # similarity_logits.fill_diagonal_(-float("inf")) #remove self comparisons
        logits_mask = 1 - torch.eye(similarity_logits.shape[0], device=similarity_logits.device)
        pos = (sampled_labels[:, None] == sampled_labels[None, :]).squeeze() * logits_mask #(pos[i,j]: labels[i] == labels[j]

        #computes logsumexp
        similarity_logits = similarity_logits - similarity_logits.max(dim=1, keepdim=True).values.detach()
        exp_logits = torch.exp(similarity_logits) * logits_mask #mask out the diagonal
        log_prob = similarity_logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-12)

        pos_count = pos.sum(1)
        anchor_loss = -(pos * log_prob).sum(1) / pos_count.clamp(min=1)
        valid = pos_count > 0
        if valid.any():   # skip objects whose sampled parts are all singletons (no positives)
            loss_per_batch.append(anchor_loss[valid].mean())
    if len(loss_per_batch) == 0:
        return feats.sum() * 0.0   # graph-safe zero (feats always defined; sampled_feats may not be)
    return sum(loss_per_batch) / len(loss_per_batch)
        

class ShapePartVaeTrainer(ShapeVaeTrainer):
    """
    Shape VAE trainer with an additional per-voxel PART ID objective.

    Inherits the entire shape-VAE recipe from `ShapeVaeTrainer` (encoder/decoder
    forward, reconstruction losses -- vertice / intersected / subdiv / render / KL --,
    camera randomization, snapshots). The ONLY thing this subclass changes is
    `training_losses`, which additionally receives the per-voxel `part_id`
    SparseTensor emitted by `FlexiDualGridPartDataset`.

    NOTE: `part_id` is a PER-OBJECT link index (part k in asset A ≠ part k in
    asset B), so a fixed K-way softmax is meaningless across assets -- prefer a
    within-object objective. `lambda_part` is plumbed here now (unused in phase 1)
    so the phase-2 loss weight can be set from config without further wiring.
    """

    def __init__(self, *args, lambda_part: float = 0.0, part_temperature:float =0.1, part_sample_size:int=256, part_inverse_coverage: bool = False, snapshot_seed: int = None, freeze_backbone: bool = False, part_grad_clip: float = None, part_snapshot_blind: bool = True, part_snapshot_max_nodes: int = 30000, part_snapshot_cluster: str = "tree", part_snapshot_max_verts: int = 800_000, part_snapshot_max_components: int = 1, **kwargs):

        if freeze_backbone:
            model_dict = args[0] if args else kwargs['models']
            for m in model_dict.values():
                for n, p in m.named_parameters():
                    p.requires_grad_('part_head' in n)   # only decoder.part_head stays trainable
            n_train = sum(p.numel() for m in model_dict.values() for p in m.parameters() if p.requires_grad)
            n_total = sum(p.numel() for m in model_dict.values() for p in m.parameters())
            print(f"[freeze_backbone] trainable params: {n_train:,} / {n_total:,} "
                  f"({100*n_train/max(n_total,1):.4f}%) — only decoder.part_head")

        super().__init__(*args, **kwargs)
        self.lambda_part = lambda_part
        self.part_temperature = part_temperature
        self.part_sample_size = part_sample_size
        self.part_inverse_coverage = part_inverse_coverage
        self.part_snapshot_blind = part_snapshot_blind
        self.part_snapshot_max_nodes = part_snapshot_max_nodes
        self.part_snapshot_cluster = part_snapshot_cluster
        self.part_snapshot_max_verts = part_snapshot_max_verts
        self.part_snapshot_max_components = part_snapshot_max_components
        self.snapshot_seed = snapshot_seed
        self.freeze_backbone = freeze_backbone
        self.part_grad_clip = part_grad_clip

    def snapshot(self, *args, **kwargs):
        # Snapshots render the ground-truth meshes, so skip them when the dataset does not load
        # meshes (load_mesh=False). Every rank sees the same flag, so all ranks skip together.
        if not getattr(self.dataset, 'load_mesh', True):
            return
        return super().snapshot(*args, **kwargs)

    def training_losses(
        self,
        vertices: sp.SparseTensor,
        intersected: sp.SparseTensor,
        part_id: sp.SparseTensor,
        mesh: List[Mesh] = None,
    ) -> Tuple[Dict, Dict]:
        """
        Args:
            vertices (SparseTensor): dual vertices of each active voxel.
            intersected (SparseTensor): intersected flag of each active voxel.
            mesh (List[Mesh]): meshes to render for the render loss. Not needed with
                freeze_backbone, which skips the geometry terms (they train nothing then).
            part_id (SparseTensor): per-voxel GT part id, sharing `vertices`' coords.

        Returns:
            (terms, extra): loss dict (with scalar key "loss") and status dict.
        """
        z, mean, logvar = self.training_models['encoder'](vertices, intersected, sample_posterior=True, return_raw=True)
        recon, pred_vertice, pred_intersected, subs_gt, subs, pred_part = self.training_models['decoder'](z, intersected)

        terms = edict(loss = 0.0)

        # With freeze_backbone only the part head trains, so the geometry terms below have no
        # gradient: skip them (and the meshes they render) instead of computing constants.
        if not self.freeze_backbone:
            # ── reconstruction terms (inlined from ShapeVaeTrainer.training_losses) ──
            # direct regression
            if self.lambda_intersected > 0:
                terms["direct/intersected"] = F.binary_cross_entropy_with_logits(pred_intersected.feats.flatten(), intersected.feats.flatten().float())
                terms["loss"] = terms["loss"] + self.lambda_intersected * terms["direct/intersected"]
            if self.lambda_vertice > 0:
                terms["direct/vertice"] = F.mse_loss(pred_vertice.feats, vertices.feats)
                terms["loss"] = terms["loss"] + self.lambda_vertice * terms["direct/vertice"]

            # subdivision prediction loss
            for i, (sub_gt, sub) in enumerate(zip(subs_gt, subs)):
                terms[f"bce_sub{i}"] = F.binary_cross_entropy_with_logits(sub.feats, sub_gt.float())
                terms["loss"] = terms["loss"] + self.lambda_subdiv * terms[f"bce_sub{i}"]

            # rendering loss
            cameras = self._randomize_camera(len(mesh))
            gt_renders = self._render_batch(mesh, **cameras, return_types=['mask', 'normal', 'depth'])
            pred_renders = self._render_batch(recon, **cameras, return_types=['mask', 'normal', 'depth'])
            terms['render/mask'] = l1_loss(pred_renders['mask'], gt_renders['mask'])
            terms['render/depth'] = l1_loss(pred_renders['depth'], gt_renders['depth'])
            terms['render/normal/l1'] = l1_loss(pred_renders['normal'], gt_renders['normal'])
            terms['render/normal/ssim'] = 1 - ssim(pred_renders['normal'], gt_renders['normal'])
            terms['render/normal/lpips'] = lpips(pred_renders['normal'], gt_renders['normal'])
            terms['loss'] = terms['loss'] + \
                            self.lambda_mask * terms['render/mask'] + \
                            self.lambda_depth * terms['render/depth'] + \
                            self.lambda_normal * (terms['render/normal/l1'] + self.lambda_ssim * terms['render/normal/ssim'] + self.lambda_lpips * terms['render/normal/lpips'])

            # KL regularization
            terms["kl"] = 0.5 * torch.mean(mean.pow(2) + logvar.exp() - logvar - 1)
            terms["loss"] = terms["loss"] + self.lambda_kl * terms["kl"]

        # ── part contrastive term (SupCon on pred_part vs GT part_id, per object) ──
        # Default (part_grad_clip=None) is EXACTLY the original path: fp16 feats, no hook.
        part_feats = pred_part.feats

        # inflat_all fp16 the loss is pre-scaled by 2**log_scale (basic.py:741), so the grad arriving
        # here is (2**log_scale * raw): we UNSCALE it, clip the RAW grad norm to C, then RE-SCALE so
        # the downstream unscale/step machinery is unchanged. Bounding the raw gradient keeps the
        # fp16 param grads finite -> log_scale settles instead of eroding to 0.
        if self.part_grad_clip is not None:
            part_feats = part_feats.float()
            if part_feats.requires_grad:
                C = self.part_grad_clip
                def _clip_part_grad(grad):
                    scale = 2.0 ** getattr(self, 'log_scale', 0.0)   # inflat_all loss scale (1.0 if absent)
                    raw = torch.nan_to_num(grad / scale)             # -> unscaled fp32 gradient
                    norm = raw.norm()
                    if norm > C:
                        raw = raw * (C / (norm + 1e-12))             # clip the RAW grad norm to C
                    return raw * scale                               # back to the scaled convention
                part_feats.register_hook(_clip_part_grad)

        terms["part/contrastive"] = part_supcon_loss(
            part_feats, part_id.feats[:, 0], pred_part.coords[:, 0],
            self.part_temperature, self.part_sample_size, self.part_inverse_coverage,
        )
        terms["loss"] = terms["loss"] + self.lambda_part * terms["part/contrastive"]

        # ── diagnostic (detached, no training impact): watch the part-embedding norms ──
        # The NaN-gradient bug is F.normalize(sampled_feats) in part_supcon_loss dividing by a row
        # norm that collapses toward 0 -> the DENOMINATOR's backward (-x/‖x‖^2) goes NaN. The forward
        # stays finite, so ONLY the norm predicts it. Log the norm distribution to wandb so you can
        # watch it slide toward 0 before log_scale aborts. Computed in fp32 (fp16 norms underflow to
        # 0) over the FULL per-voxel embeddings; keys land under `status/...` in wandb / tensorboard.
        with torch.no_grad():
            _n = pred_part.feats.detach().float().norm(dim=-1)          # [N] per-voxel L2 norm = the divisor
            status = {
                "part_norm_min":     _n.min().item(),                   # THE metric -- watch it -> 0
                "part_norm_mean":    _n.mean().item(),
                "part_norm_max":     _n.max().item(),
                "part_n_norm_lt1e2": float((_n < 1e-2).sum().item()),   # rows heading toward collapse
                "part_n_norm_lt1e4": float((_n < 1e-4).sum().item()),   # rows that will NaN the backward
                "part_feats_finite": float(torch.isfinite(pred_part.feats).all().item()),  # 0.0 => decoder itself went bad
            }
        # merge the split-weight (quad_lerp) diagnostic the decoder stashed during this forward
        status.update(getattr(self.models['decoder'], "last_quad_lerp_diag", {}))

        return terms, status

    def _gt_part_meshes(
        self,
        vertices: sp.SparseTensor,
        intersected: sp.SparseTensor,
        part_id: sp.SparseTensor,
        batch: int,
    ) -> List[Mesh]:
        """
        Build one part-colored mesh per sample directly from the INPUT dual grid.

        `flexible_dual_grid_to_mesh` emits one mesh vertex per voxel (vertex i <-> voxel i),
        so the per-voxel `part_id` maps to vertex colors with no quantization / no lookup.
        Uses the same aabb + resolution frame as the decoder (fdg_vae.py) so the views line
        up with the normal renders. `vertices` / `intersected` / `part_id` share coords by
        construction (the dataset builds the latter two via `vertices.replace(...)`), so a
        single per-sample batch-mask indexes all three consistently.
        """
        res = self.models['decoder'].resolution
        meshes = []
        for j in range(batch):
            m = vertices.coords[:, 0] == j
            coords_j = vertices.coords[m][:, 1:].contiguous()    # [Nj, 3] voxel coords
            dual_v_j = vertices.feats[m].contiguous()            # [Nj, 3] in-voxel offset (0..1)
            inter_j  = intersected.feats[m].contiguous()         # [Nj, 3] bool
            pid_j    = part_id.feats[m].contiguous()             # [Nj, 1] int
            verts, faces = flexible_dual_grid_to_mesh(
                coords_j, dual_v_j, inter_j, None,
                aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                grid_size=res,
            )
            meshes.append(Mesh(verts, faces, vertex_attrs=_part_id_to_rgb(pid_j)))
        return meshes

    @staticmethod
    def _spherical_kmeans(emb: torch.Tensor, K: int, n_sample: int = 4096, iters: int = 20, seed: int = 0) -> torch.Tensor:
        """
        DETERMINISTIC spherical k-means on L2-normalized embeddings (cosine assignment,
        renormalized centroids). Returns per-point integer labels in [0, K).

        Determinism: ALL random draws use a fixed-seed LOCAL torch.Generator, so the result
        depends only on `emb` -- never on the ambient/global RNG state or on how many prior
        calls consumed the stream. Same embeddings in -> same partition out, every call. (The
        old version drew from the global stream via torch.randperm, so repeated calls on the
        SAME object -- e.g. one overfit sample rendered as several snapshot panels -- each got a
        different init and thus a different, artifact-y clustering. This fixes that.)

        Robustness vs. the old version: k-means++ init (spread seeds, no "two seeds in one part"
        splits), fits on ALL points (no random subsample that could starve a small part), and
        reseeds empty clusters. `n_sample` is retained for signature compatibility but unused.
        """
        N = emb.shape[0]
        if K <= 1 or N <= K:
            return torch.zeros(N, dtype=torch.long, device=emb.device)
        emb = F.normalize(emb, dim=-1)                                  # ensure unit vectors
        g = torch.Generator(device=emb.device).manual_seed(seed)       # local, fixed-seed RNG

        # ── k-means++ init (spherical: squared dist = 2(1-cos), so weight picks by (1-cos)) ──
        first = torch.randint(N, (1,), generator=g, device=emb.device) #randomly sample an index
        centroids = emb[first].clone()                                  # [1, D]
        closest = 1.0 - (emb @ centroids[0])                            # [N] dist to nearest seed
        for _ in range(1, K):
            probs = closest.clamp(min=0)
            if probs.sum() <= 0:                                        # all points coincide with a seed
                idx = torch.randint(N, (1,), generator=g, device=emb.device)
            else:
                idx = torch.multinomial(probs, 1, generator=g)
            centroids = torch.cat([centroids, emb[idx]], dim=0)
            closest = torch.minimum(closest, 1.0 - (emb @ emb[idx][0]))

        # ── Lloyd iterations over ALL points; renormalize centroids (true spherical) ──
        for _ in range(iters):
            assign = (emb @ centroids.T).argmax(1)                      # [N] cosine-nearest centroid
            for k in range(K):
                msk = assign == k
                if msk.any():
                    centroids[k] = F.normalize(emb[msk].mean(0), dim=0)
                else:                                                   # reseed a dead centroid
                    worst = (emb @ centroids.T).max(1).values.argmin()  # point least covered by any centroid
                    centroids[k] = emb[worst]
        return (emb @ centroids.T).argmax(1)          # assign every point to nearest centroid

    @staticmethod
    def _nearest_centroid_labels(emb: torch.Tensor, gt_labels: torch.Tensor) -> torch.Tensor:
        """Assign each voxel to the GT part whose MEAN pred embedding (centroid) it is closest to
        (cosine). Deterministic 'oracle clustering': returns GT-part ids (so the pred colors MATCH
        the gt_part panel), and -- unlike blind k-means at K=#parts -- it cannot shatter a part into
        homeless clusters. `emb` must already be L2-normalized. This is the same
        nearest-centroid assignment used by the inference-time part evaluator."""
        gt_ids = gt_labels.unique()
        cent = torch.stack([F.normalize(emb[gt_labels == p].mean(0), dim=0) for p in gt_ids])  # [P, D]
        return gt_ids[(emb @ cent.T).argmax(1)]                                                 # [N] GT-id per voxel

    def _pred_part_meshes(
        self,
        vertices: sp.SparseTensor,
        intersected: sp.SparseTensor,
        part_id: sp.SparseTensor,
        pred_part: sp.SparseTensor,
        batch: int,
        blind: bool = True,
    ) -> List[Mesh]:
        """
        Like `_gt_part_meshes`, but colors the input dual-grid mesh by the model's PREDICTED parts.

        `blind=False` -- NEAREST-GT-CENTROID: each voxel goes to the GT part whose mean
        `pred_part` embedding it is closest to (cosine). Deterministic (no k-means init noise) and
        it returns GT-part ids, so pred colors MATCH the `gt_part` panel. This is ORACLE clustering:
        the ceiling the embedding supports if grouping were perfect -- NOT a segmentation you could
        produce at inference, because the centroids are built from GT.

        `blind=True` (DEFAULT) -- connectivity-constrained Ward over the full mesh graph, no
        pooling (`blind_tree_labels`). GT supplies only the cluster COUNT; the grouping never sees
        it. This is what the model actually delivers, so it is the number worth watching -- the
        nearest-centroid path is a diagnostic, and not even an upper bound on it (measured: the
        blind labeling BEATS nearest-centroid on ~10% of assets, because it can use mesh
        connectivity to override a voxel whose embedding is noisy). Read the two panels together: the difference between
        them is clustering loss, not embedding loss.

        Hungarian-matching the blind labels to GT ids is palette alignment ONLY -- it runs after the
        grouping is fixed and cannot change which voxels were grouped together. Without it a perfect
        blind segmentation renders in unrelated colors and looks wrong next to `gt_part`.

        `pred_part` is row-aligned with the input voxels, so the batch-mask indexes it.
        """
        res = self.models['decoder'].resolution
        meshes = []
        for j in range(batch):
            m = vertices.coords[:, 0] == j
            coords_j = vertices.coords[m][:, 1:].contiguous()
            dual_v_j = vertices.feats[m].contiguous()
            inter_j  = intersected.feats[m].contiguous()
            emb_j    = F.normalize(pred_part.feats[m].float(), dim=-1)       # [Nj, D]
            pid_j    = part_id.feats[m][:, 0]                                # [Nj] GT part ids
            verts, faces = flexible_dual_grid_to_mesh(
                coords_j, dual_v_j, inter_j, None,
                aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                grid_size=res,
            )
            if blind:
                vnp = verts.detach().cpu().numpy()
                fnp = faces.detach().cpu().numpy().astype(np.int64)
                enp = emb_j.detach().cpu().numpy()
                kj = int(pid_j.unique().numel())
                lab = blind_tree_labels(vnp, fnp, enp, k=kj)           # no pooling; see cost note
                pred_lab = _match_to_gt_ids(torch.from_numpy(lab), pid_j.cpu()).to(pid_j.device)
            else:
                pred_lab = self._nearest_centroid_labels(emb_j, pid_j)      # GT-id labels
            meshes.append(Mesh(verts, faces, vertex_attrs=_part_id_to_rgb(pred_lab)))
        return meshes

    def _draw_snapshot_batch(self, dataloader, batch, max_tries: int = 12):
        """Draw a snapshot batch, redrawing past assets too expensive to cluster.

        `blind_tree_labels` is UNPOOLED Ward: single-threaded and ~N^1.32, so on this dataset a
        1.5M-voxel asset costs ~4.7 min of clustering against ~20 s for a 200k one -- and the
        snapshot runs on every rank at once. This is the same size gate as `infer_partflow.py`'s
        `--max_verts`, but it can be applied EARLIER and for free: the dual-grid mesh has one
        vertex per voxel (vertex i <-> voxel i), so the cluster cost is already known from the
        INPUT sparse tensor, whereas infer_partflow has to decode a latent before it can count.

        Redraws rather than skips, because a snapshot must still produce a panel. The cap is
        sized to keep most of the distribution (1.0M keeps ~82% of the 28,526 assets) -- too
        tight a cap would bias every snapshot back toward small objects, which is precisely what
        `snapshot_seed=None` exists to avoid. Falls through to the last draw after `max_tries`
        so this can never spin forever (cf. the empty-loader hang in `cycle()`).
        """
        data = next(iter(dataloader))
        if not self.part_snapshot_blind:
            return data                      # nearest-centroid path is O(N), no gate needed
        for _ in range(max_tries - 1):
            if self._snapshot_cost_ok(data, batch):
                return data
            data = next(iter(dataloader))
        return data

    def _snapshot_cost_ok(self, data, batch) -> bool:
        """Cheap predictor of `blind_tree_labels`' cost for a candidate snapshot batch.

        TWO gates, because SIZE ALONE DOES NOT PREDICT IT. Measured on hy3d
        (voxels / parts / mesh components -> Ward seconds):

            149,840 / 20 / 1 ->  10.6 s          600,010 / 28 / 1 ->  72.0 s
            299,986 /  2 / 1 ->  28.6 s          799,976 /  6 / 1 -> 116.9 s
            449,877 / 32 / 3 -> 360.8 s   <- 5x a LARGER single-component asset

        The outlier is the only multi-COMPONENT row, and the only one where sklearn's
        `_fix_connectivity` fires: AgglomerativeClustering wants a connected graph, and when it
        is not, sklearn splices in artificial edges before clustering. That repair -- not the
        clustering -- is the cost. Part count does not explain it (28 parts at 600k is fast).
        Components are mesh TOPOLOGY, unrelated to part labels: touching parts fuse into one
        surface, so a 20-part object is usually 1 component.

        Measured 92.5% of hy3d assets under 300k voxels are single-component, so
        `max_components=1` rejects ~1 draw in 13 rather than starving the sampler -- which is
        what lets the vertex cap stay generous (800k, ~2 min) instead of shrinking to 300k and
        biasing every snapshot toward small objects.

        Costs one `flexible_dual_grid_to_mesh` (~0.2 s, no model) per candidate. MUST run on
        CUDA: the CPU path of that function emits degenerate faces AND poisons the CUDA context
        for the rest of the process.
        """
        from scipy.sparse.csgraph import connected_components
        v, it, res = data['vertices'], data['intersected'], self.models['decoder'].resolution
        for j in range(batch):
            m = v.coords[:, 0] == j
            if int(m.sum()) > self.part_snapshot_max_verts:
                return False
            verts, faces = flexible_dual_grid_to_mesh(
                v.coords[m][:, 1:].contiguous().to(self.device),
                v.feats[m].contiguous().to(self.device),
                it.feats[m].contiguous().to(self.device), None,
                aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]], grid_size=res,
            )
            n_comp = connected_components(
                _vertex_adjacency(faces.detach().cpu().numpy().astype(np.int64), len(verts)),
                directed=False)[0]
            if n_comp > self.part_snapshot_max_components:
                return False
        return True

    @torch.no_grad()
    def run_snapshot(
        self,
        num_samples: int,
        batch_size: int,
        verbose: bool = False,
    ) -> Dict:
        # ── snapshot RNG ──
        # `snapshot_seed=None` (the default) draws from the LIVE global stream, so every
        # snapshot shows DIFFERENT objects and camera views. With 28k assets a fixed seed
        # re-renders the same handful forever, which says nothing about the other 99.97%.
        # Set snapshot_seed to an int to pin the same objects/views at every step instead
        # (comparable across steps, but blind to the rest of the set).
        # The save/restore below is kept either way: the snapshot must not perturb the
        # training RNG stream. Part coloring is deterministic, no RNG involved.
        _rng_cpu, _rng_np = torch.get_rng_state(), np.random.get_state()
        _rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        if self.snapshot_seed is not None:
            torch.manual_seed(self.snapshot_seed)
            np.random.seed(self.snapshot_seed)

        dataloader = DataLoader(
            copy.deepcopy(self.dataset),
            batch_size=batch_size,
            shuffle=True,
            num_workers=1,
            collate_fn=self.dataset.collate_fn if hasattr(self.dataset, 'collate_fn') else None,
        )

        # inference
        gts = []
        recons = []
        recons2 = []
        gt_parts = []   # part-colored GT meshes (built from the input dual grid, no model needed)
        pred_parts = []  # input mesh colored by the model's PREDICTED parts (clustered pred_part)
        pred_part_features = []
        self.models['encoder'].eval()
        for i in range(0, num_samples, batch_size):
            batch = min(batch_size, num_samples - i)
            data = self._draw_snapshot_batch(dataloader, batch)
            args = {k: v[:batch] for k, v in data.items()}
            args = recursive_to_device(args, self.device)
            z = self.models['encoder'](args['vertices'], args['intersected'])
            self.models['decoder'].train()
            out_train = self.models['decoder'](z, args['intersected'])
            y = out_train[0]              # mesh
            pred_part = out_train[-1]     # per-voxel embedding (6-tuple last elem), input-aligned
            z.clear_spatial_cache()
            self.models['decoder'].eval()
            out_eval = self.models['decoder'](z)
            y2 = out_eval[0] if isinstance(out_eval, tuple) else out_eval   # eval now returns (mesh, pred_part)
            gts.extend(args['mesh'])
            recons.extend(y)
            recons2.extend(y2)
            gt_parts.extend(self._gt_part_meshes(args['vertices'], args['intersected'], args['part_id'], batch))
            pred_parts.extend(self._pred_part_meshes(args['vertices'], args['intersected'], args['part_id'],
                                                     pred_part, batch, blind=self.part_snapshot_blind))
            pred_part_features.append(pred_part)
        self.models['encoder'].train()
        self.models['decoder'].train()

        cameras = self._randomize_camera(num_samples)
        gt_renders = self._render_batch(gts, **cameras, return_types=['normal'])
        recons_renders = self._render_batch(recons, **cameras, return_types=['normal'])
        recons2_renders = self._render_batch(recons2, **cameras, return_types=['normal'])
        gt_part_renders = self._render_batch(gt_parts, **cameras, return_types=['attr'])
        pred_part_renders = self._render_batch(pred_parts, **cameras, return_types=['attr'])

        sample_dict = {
            'gt': {'value': gt_renders['normal'], 'type': 'image'},
            'gt_part': {'value': gt_part_renders['attr'], 'type': 'image'},
            # key names the clustering, so a blind panel is never mistaken for the oracle ceiling
            ('pred_part_blind' if self.part_snapshot_blind else 'pred_part'):
                {'value': pred_part_renders['attr'], 'type': 'image'},
            'rec': {'value': recons_renders['normal'], 'type': 'image'},
            'rec2': {'value': recons2_renders['normal'], 'type': 'image'},
        }

        # restore RNG so the snapshot doesn't perturb the training stream
        torch.set_rng_state(_rng_cpu)
        np.random.set_state(_rng_np)
        if _rng_cuda is not None:
            torch.cuda.set_rng_state_all(_rng_cuda)
        return sample_dict
