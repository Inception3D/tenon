from contextlib import contextmanager
from typing import *
import math
from ..modules import sparse as sp
from ..utils.elastic_utils import ElasticModuleMixin


class SparseTransformerElasticMixin(ElasticModuleMixin):
    def _get_input_size(self, x: sp.SparseTensor, *args, **kwargs):
        return x.feats.shape[0]
    
    @contextmanager
    def with_mem_ratio(self, mem_ratio=1.0):
        num_blocks = len(self.blocks)
        num_checkpoint_blocks = (0 if mem_ratio == 1.0 else
                                 min(math.ceil((1 - mem_ratio) * num_blocks) + 1, num_blocks))
        # Explicit model checkpoint settings are a minimum. The controller may
        # checkpoint more blocks, but must not disable the configured policy.
        previous = [block.use_checkpoint for block in self.blocks]
        for i, block in enumerate(self.blocks):
            block.use_checkpoint = previous[i] or i < num_checkpoint_blocks
        actual_checkpoint_blocks = sum(block.use_checkpoint for block in self.blocks)
        exact_mem_ratio = (1 - (actual_checkpoint_blocks - 1) / num_blocks
                           if actual_checkpoint_blocks else 1.0)
        try:
            yield exact_mem_ratio
        finally:
            for block, enabled in zip(self.blocks, previous):
                block.use_checkpoint = enabled
