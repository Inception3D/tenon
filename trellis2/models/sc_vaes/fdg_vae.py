from typing import *
import torch
import torch.nn as nn
import torch.nn.functional as F
from ...modules import sparse as sp
from .sparse_unet_vae import (
    SparseResBlock3d,
    SparseConvNeXtBlock3d,
    
    SparseResBlockDownsample3d,
    SparseResBlockUpsample3d,
    SparseResBlockS2C3d,
    SparseResBlockC2S3d,
)
from .sparse_unet_vae import (
    SparseUnetVaeEncoder,
    SparseUnetVaeDecoder,
)
from ...representations import Mesh
from o_voxel.convert import flexible_dual_grid_to_mesh


class FlexiDualGridVaeEncoder(SparseUnetVaeEncoder):
    def __init__(
        self,
        model_channels: List[int],
        latent_channels: int,
        num_blocks: List[int],
        block_type: List[str],
        down_block_type: List[str],
        block_args: List[Dict[str, Any]],
        use_fp16: bool = False,
    ):
        super().__init__(
            6,
            model_channels,
            latent_channels,
            num_blocks,
            block_type,
            down_block_type,
            block_args,
            use_fp16,
        )
        
    def forward(self, vertices: sp.SparseTensor, intersected: sp.SparseTensor, sample_posterior=False, return_raw=False):
        x = vertices.replace(torch.cat([
            vertices.feats - 0.5,
            intersected.feats.float() - 0.5,
        ], dim=1))
        return super().forward(x, sample_posterior, return_raw)
    
    
class FlexiDualGridVaeDecoder(SparseUnetVaeDecoder):
    def __init__(
        self,
        resolution: int,
        model_channels: List[int],
        latent_channels: int,
        num_blocks: List[int],
        block_type: List[str],
        up_block_type: List[str],
        block_args: List[Dict[str, Any]],
        voxel_margin: float = 0.5,
        use_fp16: bool = False,
        part_channels: int = 0,
        part_pos_encoding: bool = False,   # Fix 2: inject Fourier position + MLP head (off = byte-identical)
        part_pos_bands: int = 6,           # #frequency bands for the Fourier encoding
        part_head_hidden: int = 128,       # hidden width of the MLP head when pos-encoding is on
        part_head_layers: int = 1,         # 1 = single linear head; >=2 builds an MLP (DECOUPLED from pos-encoding)
    ):
        self.resolution = resolution
        self.voxel_margin = voxel_margin
        self.part_channels = part_channels
        self.part_pos_encoding = part_pos_encoding
        self.part_pos_bands = part_pos_bands

        super().__init__(
            7,
            model_channels,
            latent_channels,
            num_blocks,
            block_type,
            up_block_type,
            block_args,
            use_fp16,
        )

        if self.part_channels > 0:
            self.part_use_mlp = self.part_pos_encoding or part_head_layers > 1            # MLP if deep OR position-augmented
            if not self.part_use_mlp:
                self.part_head = sp.SparseLinear(model_channels[-1], part_channels)       # single linear (baseline, byte-identical)
            else:
                n_layers = max(part_head_layers, 2)
                pos_dim = 2 * 3 * self.part_pos_bands if self.part_pos_encoding else 0     # 0 -> no Fourier position (pure-capacity head)
                self.part_head_in = sp.SparseLinear(model_channels[-1] + pos_dim, part_head_hidden)
                self.part_head_mid = nn.ModuleList([sp.SparseLinear(part_head_hidden, part_head_hidden) for _ in range(n_layers - 2)])
                self.part_head_out = sp.SparseLinear(part_head_hidden, part_channels)

    def set_resolution(self, resolution: int) -> None:
        self.resolution = resolution

    def _apply_part_head(self, penult: sp.SparseTensor) -> sp.SparseTensor:
        """Per-voxel part embedding. Single SparseLinear when shallow with no position
        (part_head_layers<=1 and part_pos_encoding off) -- byte-identical to the original. Else a
        `part_head_layers`-deep, `part_head_hidden`-wide GELU MLP; DEPTH and POSITION are decoupled,
        so you can run a deep MLP with NO Fourier position (pure-capacity test) or with it. When on,
        a Fourier encoding of the voxel's (object-normalized) position is concatenated to the 64-dim
        penultimate as extra input. The penultimate itself is never modified -- only the head grows."""
        if not self.part_use_mlp:
            return self.part_head(penult)
        feats = penult.feats
        if self.part_pos_encoding:                                                        # optional Fourier position
            p = penult.coords[:, 1:].float() / self.resolution - 0.5                      # [N,3] -> [-0.5,0.5)
            freqs = (2.0 ** torch.arange(self.part_pos_bands, device=p.device, dtype=torch.float32)) * torch.pi
            ang = p[:, :, None] * freqs[None, None, :]                                    # [N,3,B]
            pe = torch.cat([ang.sin(), ang.cos()], dim=-1).reshape(p.shape[0], -1)        # [N, 6B]
            feats = torch.cat([feats, pe.to(feats.dtype)], dim=-1)
        h = penult.replace(feats)
        h = self.part_head_in(h)
        h = h.replace(F.gelu(h.feats))
        for lin in self.part_head_mid:                                                    # (part_head_layers - 2) hidden layers
            h = lin(h)
            h = h.replace(F.gelu(h.feats))
        return self.part_head_out(h)

    def forward(self, x: sp.SparseTensor, gt_intersected: sp.SparseTensor = None, **kwargs):
        want_part = self.part_channels > 0
        decoded = super().forward(x, return_penultimate=want_part, **kwargs)
        pred_part = None
        if want_part:
            *rest, penult = decoded                              # peel penult off the end
            decoded = tuple(rest) if len(rest) > 1 else rest[0]  # restore original decoded shape
            pred_part = self._apply_part_head(penult)            # per-voxel embedding [N, part_channels]
        if self.training:
            h, subs_gt, subs = decoded
            vertices = h.replace((1 + 2 * self.voxel_margin) * F.sigmoid(h.feats[..., 0:3]) - self.voxel_margin)
            intersected_logits = h.replace(h.feats[..., 3:6])
            quad_lerp = h.replace(F.softplus(h.feats[..., 6:7]))
            with torch.no_grad():   # diagnostic: watch the split weight (source of the mesh-div denominator) collapse
                _q = quad_lerp.feats
                self.last_quad_lerp_diag = {
                    "quad_lerp_min":     _q.min().item(),                   # THE metric -- slides to 0 at the failure
                    "quad_lerp_mean":    _q.mean().item(),
                    "quad_lerp_max":     _q.max().item(),
                    "quad_lerp_n_lt1e2": float((_q < 1e-2).sum().item()),   # weights heading to 0
                    "quad_lerp_n_lt1e4": float((_q < 1e-4).sum().item()),   # weights that will 0/0 the mesh division
                }
            mesh = [Mesh(*flexible_dual_grid_to_mesh(
                v.coords[:, 1:], v.feats, i.feats, q.feats.clamp(min=0.1),   # FIX: floor split weight so the mesh-split denominator (o_voxel:278) can't collapse to 0 -> no DivBackward NaN
                aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                grid_size=self.resolution,
                train=True
            )) for v, i, q in zip(vertices, gt_intersected, quad_lerp)]
            out = [mesh, vertices, intersected_logits, subs_gt, subs]
            if want_part:
                out.append(pred_part)                            # 6-tuple only when the part head is on
            return tuple(out)
        else:
            out_list = list(decoded) if isinstance(decoded, tuple) else [decoded]
            h = out_list[0]
            vertices = h.replace((1 + 2 * self.voxel_margin) * F.sigmoid(h.feats[..., 0:3]) - self.voxel_margin)
            intersected = h.replace(h.feats[..., 3:6] > 0)
            quad_lerp = h.replace(F.softplus(h.feats[..., 6:7]))
            mesh = [Mesh(*flexible_dual_grid_to_mesh(
                v.coords[:, 1:], v.feats, i.feats, q.feats,
                aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                grid_size=self.resolution,
                train=False
            )) for v, i, q in zip(vertices, intersected, quad_lerp)]
            out_list[0] = mesh
            if want_part:
                out_list.append(pred_part)
            return out_list[0] if len(out_list) == 1 else tuple(out_list)
