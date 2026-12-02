"""Partial-point-cloud conditioning for sparse flow matching."""

from typing import Mapping, Sequence

import torch


class PointCloudConditionedMixin:
    """Encode partial point clouds and supply CFG-compatible context tokens."""

    @staticmethod
    def _negative_context(context):
        # Multiplication retains a zero-gradient graph edge to the adapter.  That
        # prevents a rare all-unconditional DDP batch from reporting its
        # trainable parameters as unused.
        return [tokens[:1] * 0.0 for tokens in context]

    @staticmethod
    def _format_context(context):
        return context

    def get_cond(self, cond, **kwargs):
        cond = self.training_models["condition_encoder"](cond)
        kwargs["neg_cond"] = self._format_context(self._negative_context(cond))
        cond = self._format_context(cond)
        return super().get_cond(cond, **kwargs)

    @torch.no_grad()
    def get_inference_cond(self, cond, **kwargs):
        cond = self.models["condition_encoder"](cond)
        kwargs["neg_cond"] = self._format_context(self._negative_context(cond))
        cond = self._format_context(cond)
        return super().get_inference_cond(cond, **kwargs)

    @staticmethod
    def _project_cloud(coord: torch.Tensor, tile_size: int = 256) -> torch.Tensor:
        """Make front/side/top snapshot tiles without requiring a renderer."""
        canvas = torch.zeros(
            (3, tile_size * 2, tile_size * 2), device=coord.device, dtype=torch.float32
        )
        projections = (
            ((0, 2), (0, 0), (0.25, 0.85, 1.0)),
            ((1, 2), (tile_size, 0), (1.0, 0.45, 0.75)),
            ((0, 1), (0, tile_size), (1.0, 0.85, 0.25)),
        )
        for axes, (x0, y0), color in projections:
            xy = (coord[:, axes] + 0.5).clamp(0, 1)
            u = (xy[:, 0] * (tile_size - 1)).long() + x0
            v = ((1.0 - xy[:, 1]) * (tile_size - 1)).long() + y0
            rgb = torch.tensor(color, device=coord.device).view(3, 1)
            for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
                canvas[:, (v + dv).clamp(max=tile_size * 2 - 1),
                       (u + du).clamp(max=tile_size * 2 - 1)] = rgb
        return canvas

    def vis_cond(self, cond: Sequence[Mapping[str, torch.Tensor]], **kwargs):
        images = torch.stack([self._project_cloud(cloud["coord"]) for cloud in cond])
        return {"partial_pcd": {"value": images, "type": "image"}}
