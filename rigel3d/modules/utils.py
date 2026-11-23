import torch
import torch.nn as nn
from ..modules import sparse as sp

FP16_MODULES = (
    nn.Conv1d,
    nn.Conv2d,
    nn.Conv3d,
    nn.ConvTranspose1d,
    nn.ConvTranspose2d,
    nn.ConvTranspose3d,
    nn.Linear,
    sp.SparseConv3d,
    sp.SparseInverseConv3d,
    sp.SparseLinear,
)


def convert_module_to_dtype(layer, dtype):
    """
    Cast the parameters of primitive modules to ``dtype``.
    """
    if isinstance(layer, FP16_MODULES):
        for p in layer.parameters():
            p.data = p.data.to(dtype)


def convert_module_to_f16(layer):
    """
    Convert primitive modules to float16.
    """
    convert_module_to_dtype(layer, torch.float16)


def convert_module_to_bf16(layer):
    """
    Convert primitive modules to bfloat16.
    """
    convert_module_to_dtype(layer, torch.bfloat16)


def convert_module_to_f32(layer):
    """
    Convert primitive modules to float32, undoing convert_module_to_f16().
    """
    convert_module_to_dtype(layer, torch.float32)


def zero_module(module):
    """
    Zero out the parameters of a module and return it.
    """
    for p in module.parameters():
        p.detach().zero_()
    return module


def scale_module(module, scale):
    """
    Scale the parameters of a module and return it.
    """
    for p in module.parameters():
        p.detach().mul_(scale)
    return module


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
