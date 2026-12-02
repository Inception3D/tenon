"""
Flexible Dual Grid dataset + a per-voxel ground-truth PART ID.

Subclass of `FlexiDualGridDataset` that additionally loads a discrete part id for
every dual-grid voxel (produced by `data_toolkit/assign_part_labels.py`, which writes
`part_labels_<res>/{sha}.npz` with `coords` + `part_id`, on the SAME voxels as the
dual grid). Everything else -- mesh read, dual-grid read, collate, visualization --
is inherited unchanged.

The loader stays agnostic to how the VAE uses the part id: it emits a RAW int part id
per voxel as a SparseTensor sharing the geometry voxels' coords. Whether that becomes
an encoder input channel (one-hot / embedding) or a decoder output head + loss is a
model/trainer decision, made later in `fdg_vae.py` / a part-aware shape trainer.

Wiring:
  * DATA roots json  -> add   "part_labels": "datasets/<ds>/part_labels_<res>"
  * config           -> dataset.name = "FlexiDualGridPartDataset"
  * part_labels_<res>/metadata.csv must exist with columns: sha256, part_labeled
"""
import os
import numpy as np
import torch

from .flexi_dual_grid import FlexiDualGridDataset
from ..modules import sparse as sp


class FlexiDualGridPartDataset(FlexiDualGridDataset):
    """
    Args (all inherited from FlexiDualGridDataset):
        roots (str): JSON string mapping dataset name -> {base, mesh_dump, dual_grid, part_labels}.
        resolution (int): dual-grid resolution (must match the part-label grid).
        max_active_voxels (int): drop assets with more active voxels than this.
        max_num_faces (int): optional face-count cap.
        min_aesthetic_score (float): filter threshold.
        min_num_parts (int): optional minimum number of labeled parts per asset.
        max_num_parts (int): optional maximum number of labeled parts per asset.
    """

    def __init__(
        self,
        roots,
        min_num_parts: int = None,
        max_num_parts: int = None,
        **kwargs,
    ):
        if min_num_parts is not None and max_num_parts is not None:
            if min_num_parts > max_num_parts:
                raise ValueError(
                    f'min_num_parts ({min_num_parts}) cannot exceed '
                    f'max_num_parts ({max_num_parts})'
                )
        self.min_num_parts = min_num_parts
        self.max_num_parts = max_num_parts
        super().__init__(roots, **kwargs)

    def filter_metadata(self, metadata):
        metadata, stats = super().filter_metadata(metadata)
        if 'part_labeled' in metadata.columns:
            metadata = metadata[metadata['part_labeled'] == True]
            stats['Part labeled'] = len(metadata)
        if self.min_num_parts is not None:
            if 'num_parts' not in metadata.columns:
                raise ValueError('min_num_parts requires a num_parts column in part-label metadata')
            metadata = metadata[metadata['num_parts'] >= self.min_num_parts]
            stats[f'Parts >= {self.min_num_parts}'] = len(metadata)
        if self.max_num_parts is not None:
            if 'num_parts' not in metadata.columns:
                raise ValueError('max_num_parts requires a num_parts column in part-label metadata')
            metadata = metadata[metadata['num_parts'] <= self.max_num_parts]
            stats[f'Parts <= {self.max_num_parts}'] = len(metadata)
        return metadata, stats

    def read_part_labels(self, root, instance, vertices: sp.SparseTensor) -> sp.SparseTensor:
        """
        Load the per-voxel part id and align it to the geometry voxels.

        Returns a SparseTensor sharing `vertices`' coords, feats = (N, 1) int64 part id.
        Alignment is by-construction (`vertices.replace`), guarded by an equality check on
        coords since both files derive from the same `.vxz` read.
        """
        data = np.load(os.path.join(root, f'{instance}.npz'))
        coords = data['coords'].astype(np.int64)                       # (N, 3)
        part_id = torch.from_numpy(data['part_id'].astype(np.int64)).reshape(-1, 1)  # (N, 1)

        vx_coords = vertices.coords[:, 1:].cpu().numpy().astype(np.int64)
        assert np.array_equal(coords, vx_coords), \
            f'{instance}: part-label coords misaligned with dual-grid voxels ' \
            f'({coords.shape[0]} vs {vx_coords.shape[0]} voxels)'

        return vertices.replace(part_id)

    def get_instance(self, root, instance):
        pack = super().get_instance(root, instance)  # {mesh, vertices, intersected}
        pack['part_id'] = self.read_part_labels(root['part_labels'], instance, pack['vertices'])
        return pack
