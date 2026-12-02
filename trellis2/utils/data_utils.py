from typing import *
import math
import os
import torch
import numpy as np
from torch.utils.data import Sampler, Dataset, DataLoader, DistributedSampler
import torch.distributed as dist


def recursive_to_device(
    data: Any,
    device: torch.device,
    non_blocking: bool = False,
) -> Any:
    """
    Recursively move all tensors in a data structure to a device.
    """
    if hasattr(data, "to"):
        return data.to(device, non_blocking=non_blocking)
    elif isinstance(data, (list, tuple)):
        return type(data)(recursive_to_device(d, device, non_blocking) for d in data)
    elif isinstance(data, dict):
        return {k: recursive_to_device(v, device, non_blocking) for k, v in data.items()}
    else:
        return data


def load_balanced_group_indices(
    load: List[int],
    num_groups: int,
    equal_size: bool = False,
) -> List[List[int]]:
    """
    Split indices into groups with balanced load.
    """
    if equal_size:
        group_size = len(load) // num_groups
    indices = np.argsort(load)[::-1]
    groups = [[] for _ in range(num_groups)]
    group_load = np.zeros(num_groups)
    for idx in indices:
        min_group_idx = np.argmin(group_load)
        groups[min_group_idx].append(idx)
        if equal_size and len(groups[min_group_idx]) == group_size:
            group_load[min_group_idx] = float('inf')
        else:
            group_load[min_group_idx] += load[idx]
    return groups


def root_sampling_weights(
    instances: Sequence[Tuple[Any, str]],
    roots: Union[dict, list],
    temperature: float = 1.0,
    root_weights: Optional[Dict[str, float]] = None,
    boost: Optional[Dict[str, Dict[str, float]]] = None,
    max_samples_per_asset: Optional[float] = None,
    total_draws: Optional[int] = None,
) -> Tuple[np.ndarray, Dict[str, Dict[str, float]]]:
    """
    Per-instance sampling probabilities from per-root temperature weighting.

    Root r with n_r assets gets share proportional to root_weights[r] * n_r ** temperature
    (temperature 1 = uniform over assets, 0 = uniform over roots). Inside a root, assets share
    the root's mass in proportion to their boost factor (default 1). `boost` maps a root name to
    {file of sha256s (one per line, '#' comments allowed): factor}; it applies only inside that
    root (sha256s can repeat across roots, e.g. hy3d vs partnext). If max_samples_per_asset and
    total_draws are given, no asset may expect more than max_samples_per_asset draws over the
    run; the excess mass is redistributed proportionally to the uncapped assets.

    Returns (probabilities summing to 1, per-root summary).
    """
    if isinstance(roots, dict):
        names = {id(r): k for k, r in roots.items()}
        root_of = [names[id(r)] for r, _ in instances]
    else:
        root_of = [os.path.basename(str(r).rstrip('/')) for r, _ in instances]
    root_of = np.array(root_of)
    keys = list(dict.fromkeys(root_of.tolist()))
    root_weights = root_weights or {}
    unknown = set(root_weights) - set(keys)
    assert not unknown, f'root_weights for roots not in the dataset: {sorted(unknown)}'

    factor = np.ones(len(instances))
    unknown = set(boost or {}) - set(keys)
    assert not unknown, f'boost for roots not in the dataset: {sorted(unknown)}'
    for root, lists in (boost or {}).items():
        for path, f in lists.items():
            with open(path) as fp:
                shas = {l.strip().split('\t')[0] for l in fp if l.strip() and not l.startswith('#')}
            hit = (root_of == root) & np.array([sha in shas for _, sha in instances])
            assert hit.any(), f'boost list {path} matches no {root} instance'
            factor[hit] *= f

    counts = {k: int((root_of == k).sum()) for k in keys}
    share = {k: root_weights.get(k, 1.0) * counts[k] ** temperature for k in keys}
    total = sum(share.values())
    p = np.zeros(len(instances))
    for k in keys:
        m = root_of == k
        p[m] = share[k] / total * factor[m] / factor[m].sum()

    if max_samples_per_asset is not None and total_draws is not None:
        cap = max_samples_per_asset / total_draws
        assert cap * len(p) >= 1, 'max_samples_per_asset too low to place every draw'
        for _ in range(100):
            over = p > cap * (1 + 1e-9)
            if not over.any():
                break
            excess = (p[over] - cap).sum()
            p[over] = cap
            free = p < cap * (1 - 1e-9)
            p[free] += excess * p[free] / p[free].sum()
    p = p / p.sum()

    summary = {}
    for k in keys:
        m = root_of == k
        summary[k] = {'assets': counts[k], 'share': float(p[m].sum()),
                      'max_draws_per_asset': float(p[m].max() * total_draws) if total_draws else None}
    return p, summary


def cycle(data_loader: DataLoader) -> Iterator:
    while True:
        for data in data_loader:
            if isinstance(data_loader.sampler, ResumableSampler):
                data_loader.sampler.idx += data_loader.batch_size   # type: ignore[attr-defined]
            yield data
        if isinstance(data_loader.sampler, DistributedSampler):
            data_loader.sampler.epoch += 1
        if isinstance(data_loader.sampler, ResumableSampler):
            data_loader.sampler.epoch += 1
            data_loader.sampler.idx = 0
        

class ResumableSampler(Sampler):
    """
    Distributed sampler that is resumable.

    Args:
        dataset: Dataset used for sampling.
        rank (int, optional): Rank of the current process within :attr:`num_replicas`.
            By default, :attr:`rank` is retrieved from the current distributed
            group.
        shuffle (bool, optional): If ``True`` (default), sampler will shuffle the
            indices.
        seed (int, optional): random seed used to shuffle the sampler if
            :attr:`shuffle=True`. This number should be identical across all
            processes in the distributed group. Default: ``0``.
        drop_last (bool, optional): if ``True``, then the sampler will drop the
            tail of the data to make it evenly divisible across the number of
            replicas. If ``False``, the sampler will add extra indices to make
            the data evenly divisible across the replicas. Default: ``False``.
    """

    def __init__(
        self,
        dataset: Dataset,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
        weights: Optional[Sequence[float]] = None,
    ) -> None:
        self.dataset = dataset
        # Optional per-instance sampling probabilities (root_sampling_weights): each epoch draws
        # len(dataset) indices with replacement instead of a permutation. None = permutation.
        self.weights = None if weights is None else torch.as_tensor(weights, dtype=torch.float64)
        if self.weights is not None:
            assert len(self.weights) == len(dataset), 'weights must have one entry per instance'
        self.epoch = 0
        self.idx = 0
        self.drop_last = drop_last
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        # If the dataset length is evenly divisible by # of replicas, then there
        # is no need to drop any data, since the dataset will be split equally.
        if self.drop_last and len(self.dataset) % self.world_size != 0:  # type: ignore[arg-type]
            # Split to nearest available length that is evenly divisible.
            # This is to ensure each rank receives the same amount of data when
            # using this Sampler.
            self.num_samples = math.ceil(
                (len(self.dataset) - self.world_size) / self.world_size  # type: ignore[arg-type]
            )
        else:
            self.num_samples = math.ceil(len(self.dataset) / self.world_size)  # type: ignore[arg-type]
        self.total_size = self.num_samples * self.world_size
        self.shuffle = shuffle
        self.seed = seed

    def _epoch_indices(self) -> List[int]:
        if self.shuffle:
            # deterministically shuffle based on epoch and seed
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            if self.weights is not None:
                return torch.multinomial(self.weights, len(self.dataset), replacement=True,
                                         generator=g).tolist()
            return torch.randperm(len(self.dataset), generator=g).tolist()  # type: ignore[arg-type]
        assert self.weights is None, 'weighted sampling requires shuffle=True'
        return list(range(len(self.dataset)))  # type: ignore[arg-type]

    def __iter__(self) -> Iterator:
        indices = self._epoch_indices()

        if not self.drop_last:
            # add extra samples to make it evenly divisible
            padding_size = self.total_size - len(indices)
            if padding_size <= len(indices):
                indices += indices[:padding_size]
            else:
                indices += (indices * math.ceil(padding_size / len(indices)))[
                    :padding_size
                ]
        else:
            # remove tail of data to make it evenly divisible.
            indices = indices[: self.total_size]
        assert len(indices) == self.total_size

        # subsample
        indices = indices[self.rank : self.total_size : self.world_size]
        
        # resume from previous state
        indices = indices[self.idx:]

        return iter(indices)

    def __len__(self) -> int:
        return self.num_samples

    def state_dict(self) -> dict[str, int]:
        return {
            'epoch': self.epoch,
            'idx': self.idx,
        }
        
    def load_state_dict(self, state_dict):
        self.epoch = state_dict['epoch']
        self.idx = state_dict['idx']
        

class BalancedResumableSampler(ResumableSampler):
    """
    Distributed sampler that is resumable and balances the load among the processes.

    Args:
        dataset: Dataset used for sampling.
        rank (int, optional): Rank of the current process within :attr:`num_replicas`.
            By default, :attr:`rank` is retrieved from the current distributed
            group.
        shuffle (bool, optional): If ``True`` (default), sampler will shuffle the
            indices.
        seed (int, optional): random seed used to shuffle the sampler if
            :attr:`shuffle=True`. This number should be identical across all
            processes in the distributed group. Default: ``0``.
        drop_last (bool, optional): if ``True``, then the sampler will drop the
            tail of the data to make it evenly divisible across the number of
            replicas. If ``False``, the sampler will add extra indices to make
            the data evenly divisible across the replicas. Default: ``False``.
    """

    def __init__(
        self,
        dataset: Dataset,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
        batch_size: int = 1,
        weights: Optional[Sequence[float]] = None,
    ) -> None:
        assert hasattr(dataset, 'loads'), 'Dataset must have "loads" attribute to use BalancedResumableSampler'
        super().__init__(dataset, shuffle, seed, drop_last, weights)
        self.batch_size = batch_size
        self.loads = dataset.loads
        
    def __iter__(self) -> Iterator:
        indices = self._epoch_indices()

        if not self.drop_last:
            # add extra samples to make it evenly divisible
            padding_size = self.total_size - len(indices)
            if padding_size <= len(indices):
                indices += indices[:padding_size]
            else:
                indices += (indices * math.ceil(padding_size / len(indices)))[
                    :padding_size
                ]
        else:
            # remove tail of data to make it evenly divisible.
            indices = indices[: self.total_size]
        assert len(indices) == self.total_size

        # balance load among processes
        num_batches = len(indices) // (self.batch_size * self.world_size)
        balanced_indices = []
        for i in range(num_batches):
            start_idx = i * self.batch_size * self.world_size
            end_idx = (i + 1) * self.batch_size * self.world_size
            batch_indices = indices[start_idx:end_idx]
            batch_loads = [self.loads[idx] for idx in batch_indices]
            groups = load_balanced_group_indices(batch_loads, self.world_size, equal_size=True)
            balanced_indices.extend([batch_indices[j] for j in groups[self.rank]])
        
        # resume from previous state
        indices = balanced_indices[self.idx:]

        return iter(indices)
