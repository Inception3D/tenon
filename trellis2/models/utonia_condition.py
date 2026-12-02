"""Utonia point-cloud conditioning adapter for TRELLIS.2 flow models."""

from contextlib import nullcontext
import importlib.util
import math
from pathlib import Path
import sys
import types
from typing import Dict, List, Mapping, Sequence

import torch
import torch.nn as nn


def _load_point_transformer():
    """Import the vendored Utonia while keeping its checkout unmodified."""
    if importlib.util.find_spec("utonia") is None:
        local_root = Path(__file__).resolve().parents[2] / "Utonia"
        if not (local_root / "utonia" / "model.py").is_file():
            raise ImportError(
                "Utonia is neither installed nor available at "
                f"{local_root}. Clone the Utonia repository there first."
            )
        sys.path.insert(0, str(local_root))

    if "torch_scatter" not in sys.modules and importlib.util.find_spec("torch_scatter") is None:
        # Utonia only calls this one operation. PyTorch 2.6 provides the same
        # differentiable CSR reduction natively, so no custom CUDA wheel is
        # required when torch-scatter is unavailable.
        fallback = types.ModuleType("torch_scatter")

        def segment_csr(src, indptr, reduce="sum"):
            lengths = indptr[1:] - indptr[:-1]
            return torch.segment_reduce(
                src, reduce=reduce, lengths=lengths, axis=0
            )

        fallback.segment_csr = segment_csr
        sys.modules["torch_scatter"] = fallback

    from utonia.model import PointTransformerV3

    return PointTransformerV3


class UtoniaConditionEncoder(nn.Module):
    """Encode partial point clouds as variable-length 1024-D context tokens.

    Utonia is kept as a frozen feature extractor by default.  The lightweight
    projection remains trainable and is registered with TRELLIS, so DDP, EMA,
    checkpointing, and resume all handle it normally.
    """

    def __init__(
        self,
        checkpoint_path: str,
        *,
        out_channels: int = 1024,
        upcast_levels: int = 2,
        freeze_backbone: bool = True,
        enable_flash: bool = True,
        shuffle_orders: bool = False,
        checkpoint_backbone: bool = False,
        pos_embed_freqs: int = 0,
    ):
        super().__init__()
        try:
            PointTransformerV3 = _load_point_transformer()
        except ImportError as exc:
            raise ImportError(
                "UtoniaConditionEncoder requires Utonia plus addict and spconv-cu124. "
                "Run `bash setup.sh --utonia`."
            ) from exc

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if not {"config", "state_dict"}.issubset(checkpoint):
            raise ValueError(f"Invalid Utonia checkpoint: {checkpoint_path}")
        config = dict(checkpoint["config"])
        config["enable_flash"] = bool(enable_flash)
        config["shuffle_orders"] = bool(shuffle_orders)
        if not config.get("enc_mode", False) or not config.get("traceable", False):
            raise ValueError("Utonia conditioning requires an encoder-only, traceable checkpoint")

        channels = tuple(int(c) for c in config["enc_channels"])
        self.upcast_levels = int(upcast_levels)
        if not 0 <= self.upcast_levels < len(channels):
            raise ValueError(
                f"upcast_levels must be in [0, {len(channels) - 1}], got {upcast_levels}"
            )
        self.in_channels = int(config["in_channels"])
        self.feature_channels = sum(channels[-(self.upcast_levels + 1):])
        self.out_channels = int(out_channels)
        self.freeze_backbone = bool(freeze_backbone)
        self.checkpoint_backbone = bool(checkpoint_backbone)
        self.checkpoint_path = checkpoint_path

        self.backbone = PointTransformerV3(**config)
        self.backbone.load_state_dict(checkpoint["state_dict"], strict=True)
        self.adapter = nn.Sequential(
            nn.LayerNorm(self.feature_channels),
            nn.Linear(self.feature_channels, self.out_channels),
        )
        # Utonia attends with RoPE on relative coordinates only, so its tokens
        # barely encode WHERE they are (probe: x/y not decodable).  Optionally
        # add a Fourier embedding of each token's coordinate in the latent
        # frame.  The last layer starts at zero, so enabling it leaves the
        # initial conditioning unchanged.
        self.pos_embed_freqs = int(pos_embed_freqs)
        if self.pos_embed_freqs > 0:
            self.pos_embed = nn.Sequential(
                nn.Linear(3 * (2 * self.pos_embed_freqs + 1), self.out_channels),
                nn.SiLU(),
                nn.Linear(self.out_channels, self.out_channels),
            )
            nn.init.zeros_(self.pos_embed[-1].weight)
            nn.init.zeros_(self.pos_embed[-1].bias)
        if self.freeze_backbone:
            self.backbone.requires_grad_(False)
            self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def _collate(self, clouds: Sequence[Mapping[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        if not clouds:
            raise ValueError("UtoniaConditionEncoder received an empty point-cloud batch")
        required = {"coord", "grid_coord", "feat"}
        for index, cloud in enumerate(clouds):
            missing = required - set(cloud)
            if missing:
                raise KeyError(f"Point cloud {index} is missing keys: {sorted(missing)}")
            n = cloud["coord"].shape[0]
            if cloud["coord"].shape != (n, 3) or cloud["grid_coord"].shape != (n, 3):
                raise ValueError(f"Invalid point-cloud shape at batch index {index}")
            if cloud["feat"].shape != (n, self.in_channels):
                raise ValueError(
                    f"Point cloud {index} feature shape is {tuple(cloud['feat'].shape)}; "
                    f"checkpoint expects [N, {self.in_channels}]"
                )

        device = clouds[0]["coord"].device
        lengths = torch.tensor(
            [cloud["coord"].shape[0] for cloud in clouds],
            dtype=torch.int32,
            device=device,
        )
        return {
            "coord": torch.cat([cloud["coord"] for cloud in clouds], dim=0),
            "grid_coord": torch.cat([cloud["grid_coord"] for cloud in clouds], dim=0),
            "feat": torch.cat([cloud["feat"] for cloud in clouds], dim=0),
            "offset": torch.cumsum(lengths, dim=0),
        }

    def _upcast(self, point):
        for _ in range(self.upcast_levels):
            if "pooling_parent" not in point or "pooling_inverse" not in point:
                raise RuntimeError("Utonia output does not contain the requested pooling trace")
            parent = point.pop("pooling_parent")
            inverse = point.pop("pooling_inverse")
            parent.feat = torch.cat([parent.feat, point.feat[inverse]], dim=-1)
            point = parent
        return point

    def _fourier(self, coord: torch.Tensor) -> torch.Tensor:
        freqs = math.pi * 2.0 ** torch.arange(
            self.pos_embed_freqs, device=coord.device, dtype=torch.float32
        )
        angles = (coord.float()[:, :, None] * freqs).flatten(1)
        return torch.cat([coord.float(), angles.sin(), angles.cos()], dim=-1)

    def forward(
        self, clouds: Sequence[Mapping[str, torch.Tensor]] | Mapping[str, torch.Tensor]
    ) -> List[torch.Tensor]:
        if isinstance(clouds, Mapping):
            clouds = [clouds]
        point_data = self._collate(clouds)
        backbone_context = torch.no_grad() if self.freeze_backbone else nullcontext()
        # Match Utonia's reference inference path: sparse convolutions and
        # normalization stay fp32, while its FlashAttention implementation
        # explicitly casts QKV to bf16 internally.  The surrounding TRELLIS
        # autocast resumes for the trainable adapter after this block.
        device_type = point_data["feat"].device.type
        autocast_context = (
            torch.autocast(device_type=device_type, enabled=False)
            if device_type in {"cpu", "cuda"}
            else nullcontext()
        )
        point_data["coord"] = point_data["coord"].float()
        point_data["feat"] = point_data["feat"].float()
        with backbone_context, autocast_context:
            point = self._upcast(self.backbone(point_data))
            features = point.feat
            batch = point.batch
            if self.pos_embed_freqs > 0:
                fourier = self._fourier(point.coord)
        context = self.adapter(features)
        if self.pos_embed_freqs > 0:
            context = context + self.pos_embed(fourier)
        if context.shape[-1] != self.out_channels:
            raise RuntimeError("Utonia produced an invalid conditioning width")
        return [context[batch == i] for i in range(len(clouds))]

    def state_dict(self, destination=None, prefix="", keep_vars=False):
        state = super().state_dict(
            destination=destination, prefix=prefix, keep_vars=keep_vars
        )
        if not self.checkpoint_backbone:
            for key in [k for k in state if k.startswith(f"{prefix}backbone.")]:
                del state[key]
        return state

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        incompatible = super().load_state_dict(state_dict, strict=False, assign=assign)
        missing = [k for k in incompatible.missing_keys if not k.startswith("backbone.")]
        unexpected = list(incompatible.unexpected_keys)
        if strict and (missing or unexpected):
            problems = []
            if missing:
                problems.append(f"missing keys: {missing}")
            if unexpected:
                problems.append(f"unexpected keys: {unexpected}")
            raise RuntimeError("Error loading UtoniaConditionEncoder: " + "; ".join(problems))
        return torch.nn.modules.module._IncompatibleKeys(missing, unexpected)
