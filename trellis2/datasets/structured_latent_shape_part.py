from typing import *
import numpy as np
import torch
import torch.nn.functional as F

from ..modules.sparse.basic import SparseTensor
from ..renderers import MeshRenderer
from ..representations import Mesh
from ..utils.render_utils import yaw_pitch_r_fov_to_extrinsics_intrinsics
from .structured_latent_shape import SLatShape
from .components import ImageConditionedMixin, PointCloudConditionedMixin


class SLatShapePartVisMixin:
    """
    Snapshot visualization for a PART-AWARE shape decoder.

    Differences from SLatShapeVisMixin:

      * the decoder returns `(mesh_list, pred_part)` instead of a bare mesh list, because
        FlexiDualGridVaeDecoder appends the part embedding when `part_channels > 0`
        (fdg_vae.py:170-173). The stock `decode_latent` does `sum(reps, [])`, which cannot
        concatenate tuples -> TypeError. We unpack explicitly.

      * meshes are colored by CLUSTERING the part embedding, not by its raw value. There is no
        ground truth for a GENERATED sample, so neither nearest-centroid (the training-time
        oracle) nor a GT-matched palette is available. Instead: connectivity-constrained Ward over
        the mesh graph at a FIXED k, then a palette assigned by cluster SIZE RANK (largest part ->
        colour 0). That makes the `sample_gt` and `sample` panels directly comparable -- same
        decoder, same k, same deterministic colour rule -- so "did this part survive generation"
        is a yes/no rather than a judgement about a colour gradient.

        The superseded PCA->RGB path is kept as `_emb_to_rgb` and selectable with
        part_vis_mode="pca". It fits its basis PER ASSET, so its colours are meaningless across
        panels or across steps -- which is exactly why it was hard to read.
    """

    # snapshot part visualization:
    #   "kmeans" (default) -- plain KMeans on the embedding. No mesh graph, no connectivity, so
    #                        it is fast and simple; two lookalike regions on opposite sides of the
    #                        object can share a colour. Fitted on a subsample, then assigns all.
    #   "tree"            -- unpooled Ward. Better only on high-boundary assets; far slower, and on
    #                        the DECODER's mesh (multiple connected components) slower still.
    #   "pca"             -- the old PCA->RGB. Instant, but a smooth gradient with a per-asset
    #                        basis: unreadable as a segmentation and incomparable between panels.
    part_vis_mode: str = "tree" #use kmeans since it's faster during training
    part_vis_k: int = 8                  # no GT part count exists for a generated sample

    @staticmethod
    def _cluster_to_rgb(verts, faces, emb, k, palette, mode="tree"):
        """Ward over the mesh graph at fixed `k` -> flat colour per part, ranked by cluster size.

        Size ranking is what makes panels comparable: cluster ids out of Ward are arbitrary, but
        "the biggest region" is stable between a real latent and a generated one of the same
        object, so the body keeps one colour and a drawer keeps another.
        """
        e = F.normalize(emb.float(), dim=-1).detach().cpu().numpy()
        k = min(k, len(e))
        if mode == "kmeans":
            from sklearn.cluster import KMeans
            try:
                from threadpoolctl import threadpool_limits
            except ImportError:                                   # noqa: BLE001
                import contextlib
                threadpool_limits = lambda limits: contextlib.nullcontext()   # noqa: E731
            rng = np.random.default_rng(0)
            sub = e[rng.choice(len(e), min(50000, len(e)), replace=False)]   # fit small, assign all
            # BLAS must be capped: sklearn's KMeans oversubscribes on this 192-core box and
            # OpenBLAS aborts the process ("built to support a maximum of 128 threads").
            with threadpool_limits(limits=16):
                km = KMeans(n_clusters=k, random_state=0).fit(sub)
                lab = km.predict(e)
        else:
            from trellis2.trainers.vae.shape_vae_part import blind_tree_labels
            v = verts.detach().cpu().numpy()
            f = faces.detach().cpu().numpy().astype(np.int64)
            lab = blind_tree_labels(v, f, e, k=k)

        order = np.argsort(-np.bincount(lab, minlength=lab.max() + 1))   # largest cluster first
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        return palette[rank[lab] % len(palette)].to(emb.device)

    @torch.no_grad()
    def decode_latent(self, z, batch_size=4):
        """Decode to (meshes, part_embeddings). Mirrors SLat.decode_latent, tuple-aware."""
        self._loading_slat_dec()
        if self.normalization is not None:
            z = z * self.std.to(z.device) + self.mean.to(z.device)
        meshes, parts = [], []
        for i in range(0, z.shape[0], batch_size):
            out = self.slat_dec(z[i:i + batch_size])
            if isinstance(out, (tuple, list)) and len(out) == 2 and not isinstance(out[0], Mesh):
                m, p = out                      # part-aware decoder: (mesh_list, pred_part)
            else:
                m, p = out, None                # stock decoder: bare mesh list
            meshes.extend(m)
            # pred_part is a SparseTensor over the batch; split per sample by batch index
            if p is not None:
                bidx = p.coords[:, 0]
                for j in range(len(m)):
                    parts.append(p.feats[bidx == j])
        self._delete_slat_dec()
        return meshes, (parts if parts else None)

    @staticmethod
    def _emb_to_rgb(emb: torch.Tensor) -> torch.Tensor:
        """256-d part embedding -> RGB in [0,1] via the top-3 principal components.

        Per-asset PCA on L2-normalized embeddings, then each component percentile-stretched to
        [0,1] so the result uses the full color range regardless of the eigenvalue spread.
        """
        x = F.normalize(emb.float(), dim=-1)
        x = x - x.mean(0, keepdim=True)
        try:
            # low-rank SVD is enough for 3 components and far cheaper than full on ~1e6 rows
            _, _, v = torch.pca_lowrank(x, q=3, center=False)
            rgb = x @ v[:, :3]
        except Exception:                                    # degenerate/collapsed embedding
            return torch.full((emb.shape[0], 3), 0.5, device=emb.device)
        lo = torch.quantile(rgb, 0.02, dim=0, keepdim=True)  # robust to outliers
        hi = torch.quantile(rgb, 0.98, dim=0, keepdim=True)
        return ((rgb - lo) / (hi - lo).clamp(min=1e-6)).clamp(0, 1)

    @torch.no_grad()
    def visualize_sample(self, x_0: Union[SparseTensor, dict]):
        # PER-ASSET k. The batch dict carries `num_parts` from SLat.get_instance, so each mesh can
        # be clustered at its OWN GT part count instead of one fixed part_vis_k for the whole
        # batch. That mattered: a 2-part object forced into 8 clusters comes out speckled and
        # reads as a model failure when it is only a viewer setting. 0 = unknown (labels missing)
        # -> fall back to part_vis_k. When `x_0` arrives as a bare SparseTensor there is no batch
        # dict to read, so the fixed value is used for everything.
        npart = None
        if not isinstance(x_0, SparseTensor):
            npart = x_0.get('num_parts', None)
            x_0 = x_0['x_0']
        meshes, parts = self.decode_latent(x_0.cuda())

        def _k_for(j):
            if npart is None or j >= len(npart):
                return self.part_vis_k
            n = int(npart[j])
            return n if n > 0 else self.part_vis_k

        # color each mesh by its part embedding (one mesh vertex per voxel, so they align 1:1)
        if parts is not None:
            from trellis2.trainers.vae.shape_vae_part import _part_id_to_rgb
            for k, (m, p) in enumerate(zip(meshes, parts)):
                kj = _k_for(k)
                # palette is per-mesh now that k varies; still deterministic in the part id, so a
                # given cluster rank keeps its colour across panels and across steps.
                palette = _part_id_to_rgb(torch.arange(kj))
                if len(p) == len(m.vertices):
                    if self.part_vis_mode in ("kmeans", "tree"):
                        try:
                            m.vertex_attrs = self._cluster_to_rgb(
                                m.vertices, m.faces, p, kj, palette,
                                mode=self.part_vis_mode)
                        except Exception as ex:                          # never kill a snapshot
                            print(f"[part vis] clustering failed on sample {k}: {ex} -- PCA fallback")
                            m.vertex_attrs = self._emb_to_rgb(p)
                    else:
                        m.vertex_attrs = self._emb_to_rgb(p)
                else:                                        # shouldn't happen; fail visibly, not silently
                    print(f"[part vis] size mismatch on sample {k}: "
                          f"{len(p)} embeddings vs {len(m.vertices)} vertices -- rendering flat")
                    m.vertex_attrs = torch.full((len(m.vertices), 3), 0.5, device=m.vertices.device)

        yaw = [0, np.pi / 2, np.pi, 3 * np.pi / 2]
        yaw = [y - 16 / 180 * np.pi for y in yaw]
        pitch = [20 / 180 * np.pi] * 4
        exts, ints = yaw_pitch_r_fov_to_extrinsics_intrinsics(yaw, pitch, 2, 30)

        renderer = MeshRenderer({'near': 1, 'far': 3, 'resolution': 512}, device='cuda')
        want = 'attr' if parts is not None else 'normal'
        images = []
        for m in meshes:
            image = torch.zeros(3, 1024, 1024).cuda()
            for j, (ext, intr) in enumerate(zip(exts, ints)):
                res = renderer.render(m, ext, intr, return_types=[want])
                image[:, 512 * (j // 2):512 * (j // 2 + 1), 512 * (j % 2):512 * (j % 2 + 1)] = res[want]
            images.append(image)
        return torch.stack(images)


class SLatShapePart(SLatShapePartVisMixin, SLatShape):
    """SLatShape whose snapshots are rendered with a PART-AWARE decoder.

    Point `slat_dec_path` at a part-VAE run directory and `slat_dec_ckpt` at its step, e.g.
        "slat_dec_path": "results/baseline_2156_more_sample",
        "slat_dec_ckpt": "step0030000"
    `_loading_slat_dec` (structured_latent.py:32-37) already knows how to build a decoder from a
    run's config.json + ckpts/decoder_<ckpt>.pt, so no extra loading code is needed.

    The part_vis_* knobs are accepted here so they can be set from a config's dataset.args (which
    also records them in the run's config.json). They are CLASS attributes on the vis mixin, and
    SLatShape.__init__ is keyword-only with no **kwargs, so passing them through without this
    __init__ raises "unexpected keyword argument 'part_vis_mode'". Omitting one keeps the class
    default.
    """
    _VIS_MODES = ("kmeans", "tree", "pca")      # "agglo" removed with blind_agglo_labels

    def __init__(self, roots, *, part_vis_mode=None, part_vis_k=None, **kwargs):
        super().__init__(roots, **kwargs)
        if part_vis_mode is not None:
            # validate: visualize_sample falls through to the PCA path for anything it does not
            # recognise, so a typo would silently downgrade the snapshot instead of failing.
            if part_vis_mode not in self._VIS_MODES:
                raise ValueError(f"part_vis_mode={part_vis_mode!r}; choose from {self._VIS_MODES}")
            self.part_vis_mode = part_vis_mode
        if part_vis_k is not None:
            self.part_vis_k = int(part_vis_k)


class ImageConditionedSLatShapePart(ImageConditionedMixin, SLatShapePart):
    pass


class PointCloudConditionedSLatShapePart(PointCloudConditionedMixin, SLatShapePart):
    """Part-aware shape latents conditioned on a canonical partial point cloud."""

    pass
