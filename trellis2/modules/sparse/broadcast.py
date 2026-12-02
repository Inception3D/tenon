"""Batch broadcasting with PyTorch 2.6 CUDA indexing's reduction order.

The accumulator is rounded to the input dtype after every addition, matching
the existing indexing backward kernel. Keeping it in a register avoids that
kernel's repeated global-memory reads and writes. This is deliberately not a
parallel sum: reassociation changes BF16 training gradients substantially.
"""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _sequential_sum(grad, output, N, C: tl.constexpr, BLOCK: tl.constexpr):
    c = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    accumulator = tl.full((BLOCK,), 0, tl.float32)
    for row in tl.range(0, N, num_stages=3):
        value = tl.load(grad + row * C + c, c < C, other=0).to(tl.float32)
        accumulator = (accumulator + value).to(grad.dtype.element_ty).to(tl.float32)
    tl.store(output + c, accumulator, c < C)


class _SequentialBroadcast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, lengths):
        ctx.lengths = lengths
        ctx.channels = math.prod(values.shape[1:])
        return torch.cat([
            values[i:i + 1].expand(n, *values.shape[1:])
            for i, n in enumerate(lengths)
        ], dim=0)

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            raise RuntimeError('Sequential sparse broadcasting supports first-order training gradients only')
        grad = grad.contiguous()
        result = grad.new_empty((len(ctx.lengths), *grad.shape[1:]))
        offset = 0
        for i, length in enumerate(ctx.lengths):
            _sequential_sum[(triton.cdiv(ctx.channels, 32),)](
                grad[offset:offset + length], result[i], length, ctx.channels, 32,
                num_warps=1, enable_fp_fusion=False,
            )
            offset += length
        return result, None


def try_batch_broadcast(tensor, shape, layout, num_tokens):
    """Return optimized features, or None to use the existing indexing path."""
    if (not torch.is_grad_enabled() or not tensor.requires_grad or not tensor.is_cuda
            or tensor.dtype not in (torch.float32, torch.bfloat16)):
        return None
    try:
        values = torch.broadcast_to(tensor, shape)
    except RuntimeError:
        return None
    # PyTorch uses a different accumulation algorithm for narrow features.
    if math.prod(values.shape[1:]) <= 32:
        return None
    lengths = tuple(s.stop - s.start for s in layout)
    if not lengths or sum(lengths) != num_tokens or values.numel() == 0:
        return None
    return _SequentialBroadcast.apply(values, lengths)


def install_for_running_process():
    """Install the same opt-in path in an already imported SparseTensor class.

    Call only at a synchronized, completed training-step boundary. Fresh
    processes use the explicit branch in basic.py instead.
    """
    from .basic import SparseTensor
    from . import config
    if getattr(SparseTensor.__elemwise__, '_sequential_broadcast', False):
        return
    original = SparseTensor.__elemwise__

    def elemwise(self, other, op):
        if config.BATCH_BROADCAST == 'sequential' and isinstance(other, torch.Tensor):
            features = try_batch_broadcast(other, self.shape, self.layout, self.feats.shape[0])
            if features is not None:
                return self.replace(op(self.feats, features))
        return original(self, other, op)

    elemwise._sequential_broadcast = True
    SparseTensor.__elemwise__ = elemwise
    config.BATCH_BROADCAST = 'sequential'
