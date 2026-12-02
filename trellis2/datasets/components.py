from typing import *
import json
from abc import abstractmethod
import os
import json
import torch
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class StandardDatasetBase(Dataset):
    """
    Base class for standard datasets.

    Args:
        roots (str): paths to the dataset
    """

    def __init__(self,
        roots: str,
        only_instances: Optional[Union[str, Sequence[str]]] = None,
    ):
        super().__init__()
        try:
            self.roots = json.loads(roots)
            root_type = 'obj'
        except:
            self.roots = roots.split(',')
            root_type = 'list'
        self.instances = []
        self.metadata = pd.DataFrame()
        
        self._stats = {}
        if root_type == 'obj':
            for key, root in self.roots.items():
                self._stats[key] = {}
                metadata = pd.DataFrame(columns=['sha256']).set_index('sha256')
                for _, r in root.items():
                    metadata = metadata.combine_first(pd.read_csv(os.path.join(r, 'metadata.csv')).set_index('sha256'))
                self._stats[key]['Total'] = len(metadata)
                metadata, stats = self.filter_metadata(metadata)
                self._stats[key].update(stats)
                self.instances.extend([(root, sha256) for sha256 in metadata.index.values])
                self.metadata = pd.concat([self.metadata, metadata])
        else:
            for root in self.roots:
                key = os.path.basename(root)
                self._stats[key] = {}
                metadata = pd.read_csv(os.path.join(root, 'metadata.csv'))
                self._stats[key]['Total'] = len(metadata)
                metadata, stats = self.filter_metadata(metadata)
                self._stats[key].update(stats)
                self.instances.extend([(root, sha256) for sha256 in metadata['sha256'].values])
                metadata.set_index('sha256', inplace=True)
                self.metadata = pd.concat([self.metadata, metadata])

        if only_instances is not None:
            if isinstance(only_instances, str):
                if os.path.isfile(only_instances):
                    requested = []
                    with open(only_instances) as fp:
                        for line in fp:
                            line = line.strip()
                            if not line or line.startswith('#'):
                                continue
                            fields = line.split('\t')
                            requested.append(fields[1] if len(fields) > 1 and fields[0].isdigit() else fields[0])
                else:
                    requested = [x.strip() for x in only_instances.split(',') if x.strip()]
            else:
                requested = list(only_instances)

            if len(requested) != len(set(requested)):
                raise ValueError('only_instances contains duplicate asset identifiers')

            available = {}
            duplicate_available = set()
            for item in self.instances:
                sha256 = item[1]
                if sha256 in available:
                    duplicate_available.add(sha256)
                else:
                    available[sha256] = item
            if duplicate_available:
                examples = sorted(duplicate_available)[:5]
                raise ValueError(f'dataset roots contain duplicate asset identifiers: {examples}')

            missing = [sha256 for sha256 in requested if sha256 not in available]
            if missing:
                raise ValueError(
                    f'only_instances requested {len(missing)} unavailable assets; examples: {missing[:5]}'
                )

            before = len(self.instances)
            # Preserve the frozen manifest's order as well as its exact membership.
            self.instances = [available[sha256] for sha256 in requested]
            self._stats['Frozen manifest'] = {
                'Before manifest': before,
                'Requested and matched': len(self.instances),
            }
            
    @abstractmethod
    def filter_metadata(self, metadata: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
        pass
    
    @abstractmethod
    def get_instance(self, root, instance: str) -> Dict[str, Any]:
        pass
        
    def __len__(self):
        return len(self.instances)

    def __getitem__(self, index) -> Dict[str, Any]:
        try:
            root, instance = self.instances[index]
            return self.get_instance(root, instance)
        except Exception as e:
            print(f'Error loading {instance}: {e}')
            return self.__getitem__(np.random.randint(0, len(self)))
        
    def __str__(self):
        lines = []
        lines.append(self.__class__.__name__)
        lines.append(f'  - Total instances: {len(self)}')
        lines.append(f'  - Sources:')
        for key, stats in self._stats.items():
            lines.append(f'    - {key}:')
            for k, v in stats.items():
                lines.append(f'      - {k}: {v}')
        return '\n'.join(lines)


class ImageConditionedMixin:
    def __init__(self, roots, *, image_size=518, **kwargs):
        self.image_size = image_size
        super().__init__(roots, **kwargs)
    
    def filter_metadata(self, metadata):
        metadata, stats = super().filter_metadata(metadata)
        metadata = metadata[metadata['cond_rendered'].notna()]
        stats['Cond rendered'] = len(metadata)
        return metadata, stats
    
    def get_instance(self, root, instance):
        pack = super().get_instance(root, instance)
       
        image_root = os.path.join(root['render_cond'], instance)
        with open(os.path.join(image_root, 'transforms.json')) as f:
            metadata = json.load(f)
        n_views = len(metadata['frames'])
        view = np.random.randint(n_views)
        metadata = metadata['frames'][view]

        image_path = os.path.join(image_root, metadata['file_path'])
        # Record WHICH view was drawn. The draw is random and nothing else preserves it, so
        # inference cannot otherwise say which image it conditioned on -- and a different view
        # gives a different sample, so "the conditioning image" is not reconstructible after the
        # fact. Stashed on the DATASET (not in the returned pack) deliberately: the pack goes
        # through collate_fn and into get_inference_cond, and an extra key there would have to be
        # threaded through both. Training ignores this; only infer_partflow reads it, right after
        # fetching, which is safe because DataLoader workers are forced to 0 there.
        self.last_cond_view = view
        self.last_cond_path = image_path
        image = Image.open(image_path)

        alpha = np.array(image.getchannel(3))
        bbox = np.array(alpha).nonzero()
        bbox = [bbox[1].min(), bbox[0].min(), bbox[1].max(), bbox[0].max()]
        center = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]
        hsize = max(bbox[2] - bbox[0], bbox[3] - bbox[1]) / 2
        aug_hsize = hsize
        aug_center_offset = [0, 0]
        aug_center = [center[0] + aug_center_offset[0], center[1] + aug_center_offset[1]]
        aug_bbox = [int(aug_center[0] - aug_hsize), int(aug_center[1] - aug_hsize), int(aug_center[0] + aug_hsize), int(aug_center[1] + aug_hsize)]
        image = image.crop(aug_bbox)

        image = image.resize((self.image_size, self.image_size), Image.Resampling.LANCZOS)
        alpha = image.getchannel(3)
        image = image.convert('RGB')
        image = torch.tensor(np.array(image)).permute(2, 0, 1).float() / 255.0
        alpha = torch.tensor(np.array(alpha)).float() / 255.0
        image = image * alpha.unsqueeze(0)
        pack['cond'] = image
       
        return pack


class PointCloudConditionedMixin:
    """Load a view-aligned partial point cloud as a conditioning sample.

    The stored XYZ points already share the complete mesh's canonical TRELLIS
    frame.  This mixin deliberately performs no centering, normalization, or
    rotation; doing any of those per partial view would destroy that alignment.
    It only applies Utonia's 1 cm voxel sampling and constructs the expected
    nine-channel ``[xyz, rgb, normal]`` input.  RGB is read from the aligned
    render samples when enabled; normals remain zero until they are explicitly
    generated.
    """

    def __init__(
        self,
        roots,
        *,
        partial_pcd_key="partial_pcd",
        partial_pcd_num_views=8,
        partial_pcd_grid_size=0.01,
        partial_pcd_random_grid_sample=True,
        partial_pcd_use_rgb=False,
        **kwargs,
    ):
        self.partial_pcd_key = partial_pcd_key
        self.partial_pcd_num_views = int(partial_pcd_num_views)
        self.partial_pcd_grid_size = float(partial_pcd_grid_size)
        self.partial_pcd_random_grid_sample = bool(partial_pcd_random_grid_sample)
        self.partial_pcd_use_rgb = bool(partial_pcd_use_rgb)
        if self.partial_pcd_num_views <= 0:
            raise ValueError("partial_pcd_num_views must be positive")
        if self.partial_pcd_grid_size <= 0:
            raise ValueError("partial_pcd_grid_size must be positive")
        super().__init__(roots, **kwargs)

    def filter_metadata(self, metadata):
        metadata, stats = super().filter_metadata(metadata)
        if "partial_pcd_rendered" not in metadata.columns:
            raise KeyError(
                "Point-cloud conditioning requires partial_pcd_cond/metadata.csv "
                "with a partial_pcd_rendered column"
            )
        metadata = metadata[metadata["partial_pcd_rendered"].eq(True)]
        stats["Partial PCD rendered"] = len(metadata)
        return metadata, stats

    @staticmethod
    def _voxel_sample(coord, grid_size, random_sample):
        """Select one point per occupied voxel without changing raw XYZ."""
        grid_coord = np.floor(coord / grid_size).astype(np.int64)
        grid_coord -= grid_coord.min(axis=0, keepdims=True)
        _, inverse, counts = np.unique(
            grid_coord, axis=0, return_inverse=True, return_counts=True
        )
        order = np.argsort(inverse, kind="stable")
        starts = np.cumsum(np.insert(counts, 0, 0)[:-1])
        if random_sample:
            offsets = np.random.randint(0, counts.max(), counts.size) % counts
        else:
            offsets = np.zeros_like(counts)
        selected = order[starts + offsets]
        return coord[selected], grid_coord[selected], selected

    def get_instance(self, root, instance):
        pack = super().get_instance(root, instance)
        if not isinstance(root, dict) or self.partial_pcd_key not in root:
            raise KeyError(
                f"Dataset root must define {self.partial_pcd_key!r}, e.g. "
                "'partial_pcd': 'datasets/<name>/partial_pcd_cond'"
            )

        point_root = os.path.join(root[self.partial_pcd_key], instance)
        view = int(np.random.randint(self.partial_pcd_num_views))
        point_path = os.path.join(point_root, f"{view:03d}.npz")
        if not os.path.isfile(point_path):
            available = sorted(
                name for name in os.listdir(point_root) if name.endswith(".npz")
            )
            if not available:
                raise FileNotFoundError(f"No partial point-cloud views under {point_root}")
            point_path = os.path.join(point_root, available[np.random.randint(len(available))])
            view = int(os.path.splitext(os.path.basename(point_path))[0])

        with np.load(point_path) as data:
            if "points_xyz" not in data:
                raise KeyError(f"{point_path} has no points_xyz array")
            coord = np.asarray(data["points_xyz"], dtype=np.float32).copy()
            if self.partial_pcd_use_rgb:
                if "points_rgb" not in data:
                    raise KeyError(
                        f"{point_path} has no points_rgb array but partial_pcd_use_rgb=True"
                    )
                rgb = np.asarray(data["points_rgb"], dtype=np.float32).copy()
            else:
                rgb = np.zeros((len(coord), 3), dtype=np.float32)
        if coord.ndim != 2 or coord.shape[1] != 3 or len(coord) == 0:
            raise ValueError(f"Invalid points_xyz shape in {point_path}: {coord.shape}")
        if not np.isfinite(coord).all():
            raise ValueError(f"Non-finite points_xyz in {point_path}")
        if rgb.shape != coord.shape or not np.isfinite(rgb).all():
            raise ValueError(f"Invalid points_rgb shape/values in {point_path}: {rgb.shape}")
        if self.partial_pcd_use_rgb:
            if rgb.size and rgb.max() > 1.0:
                rgb /= 255.0
            if rgb.size and (rgb.min() < 0.0 or rgb.max() > 1.0):
                raise ValueError(f"points_rgb outside [0, 1] in {point_path}")

        coord, grid_coord, selected = self._voxel_sample(
            coord, self.partial_pcd_grid_size, self.partial_pcd_random_grid_sample
        )
        rgb = rgb[selected]
        coord_t = torch.from_numpy(np.ascontiguousarray(coord)).float()
        grid_t = torch.from_numpy(np.ascontiguousarray(grid_coord)).long()
        rgb_t = torch.from_numpy(np.ascontiguousarray(rgb)).float()
        normal_t = torch.zeros((len(coord_t), 3), dtype=coord_t.dtype)
        pack["cond"] = {
            "coord": coord_t,
            "grid_coord": grid_t,
            "feat": torch.cat([coord_t, rgb_t, normal_t], dim=-1),
        }

        # Kept off the returned pack so it cannot leak into the denoiser kwargs.
        self.last_cond_view = view
        self.last_cond_path = point_path
        return pack


class MultiImageConditionedMixin:
    def __init__(self, roots, *, image_size=518, max_image_cond_view = 4, **kwargs):
        self.image_size = image_size
        self.max_image_cond_view = max_image_cond_view
        super().__init__(roots, **kwargs)

    def filter_metadata(self, metadata):
        metadata, stats = super().filter_metadata(metadata)
        metadata = metadata[metadata['cond_rendered'].notna()]
        stats['Cond rendered'] = len(metadata)
        return metadata, stats
    
    def get_instance(self, root, instance):
        pack = super().get_instance(root, instance)
       
        image_root = os.path.join(root['render_cond'], instance)
        with open(os.path.join(image_root, 'transforms.json')) as f:
            metadata = json.load(f)

        n_views = len(metadata['frames'])
        n_sample_views = np.random.randint(1, self.max_image_cond_view+1)

        assert n_views >= n_sample_views, f'Not enough views to sample {n_sample_views} unique images.'

        sampled_views = np.random.choice(n_views, size=n_sample_views, replace=False)

        cond_images = []
        for v in sampled_views:
            frame_info = metadata['frames'][v]
            image_path = os.path.join(image_root, frame_info['file_path'])
            image = Image.open(image_path)

            alpha = np.array(image.getchannel(3))
            bbox = np.array(alpha).nonzero()
            bbox = [bbox[1].min(), bbox[0].min(), bbox[1].max(), bbox[0].max()]
            center = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]
            hsize = max(bbox[2] - bbox[0], bbox[3] - bbox[1]) / 2
            aug_hsize = hsize
            aug_center = center
            aug_bbox = [
                int(aug_center[0] - aug_hsize),
                int(aug_center[1] - aug_hsize),
                int(aug_center[0] + aug_hsize),
                int(aug_center[1] + aug_hsize),
            ]

            img = image.crop(aug_bbox)
            img = img.resize((self.image_size, self.image_size), Image.Resampling.LANCZOS)
            alpha = img.getchannel(3)
            img = img.convert('RGB')
            img = torch.tensor(np.array(img)).permute(2, 0, 1).float() / 255.0
            alpha = torch.tensor(np.array(alpha)).float() / 255.0
            img = img * alpha.unsqueeze(0)

            cond_images.append(img)

        pack['cond'] = [torch.stack(cond_images, dim=0)]  # (V,3,H,W)
        return pack
