from typing import *

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, einsum

from ...modules.norm import LayerNorm32
from ...modules.sparse import SparseTensor, SparseLinear
from ...modules.sparse.attention import SparseMultiHeadAttention
from ...modules.sparse.transformer import ReverseSparseTransformerCrossBlock
from ...modules.transformer import AbsolutePositionEmbedder
from ...modules.utils import convert_module_to_dtype, convert_module_to_f32


class PointEmbed(nn.Module):
    """
    Fourier-feature embedding of a (position, direction) pair.

    Six input channels -- xyz plus either a normal or a second endpoint
    """
    def __init__(self, hidden_dim: int = 48, dim: int = 128):
        super().__init__()
        assert hidden_dim % 12 == 0, f"hidden_dim must be divisible by 12, got {hidden_dim}"

        self.embedding_dim = hidden_dim
        chunk_size = self.embedding_dim // 12
        freq = torch.pow(2, torch.arange(chunk_size)).float() * np.pi

        e = torch.zeros(6, chunk_size * 6)
        for i in range(6):
            e[i, i * chunk_size:(i + 1) * chunk_size] = freq

        self.register_buffer('basis', e)
        self.mlp = nn.Linear(self.embedding_dim + 6, dim)

    @staticmethod
    def embed(input: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
        projections = torch.einsum('bnd,de->bne', input, basis)
        return torch.cat([projections.sin(), projections.cos()], dim=2)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        # input: [B, N, 6]
        x = self.embed(input, self.basis.to(input.dtype))
        return self.mlp(torch.cat([x, input], dim=2))


def _sparse_cross(channels, ctx_channels, num_heads, qkv_bias):
    """Dense-query / sparse-KV cross attention, the varlen kernel's 2-arg form."""
    return SparseMultiHeadAttention(
        channels=channels, ctx_channels=ctx_channels, type='cross',
        num_heads=num_heads, attn_mode='full', qkv_bias=qkv_bias, qk_rms_norm=False,
    )


class SWTransformerBlock(nn.Module):
    """
    self attention
    cross attention to the surface SLat
    cross attention to the rig SLat
    FFN

    """
    def __init__(
        self,
        channels: int,
        ctx_channels: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        assert channels % num_heads == 0, \
            f"channels {channels} must be divisible by num_heads {num_heads}"
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        # points: SA, surface CA, rig CA, bones CA, FFN
        self.norm_pc_sa = LayerNorm32(channels)
        self.norm_pc_surf = LayerNorm32(channels)
        self.norm_pc_rig = LayerNorm32(channels)
        self.norm_pc_bones = LayerNorm32(channels)
        self.norm_pc_ffn = LayerNorm32(channels)

        self.pc_qkv = nn.Linear(channels, channels * 3, bias=qkv_bias)
        self.pc_out = nn.Linear(channels, channels)

        self.pc_surface_ca = _sparse_cross(channels, ctx_channels, num_heads, qkv_bias)
        self.pc_rig_ca = _sparse_cross(channels, ctx_channels, num_heads, qkv_bias)

        # points -> bones is dense on both sides, but the bones are padded, so it needs a key mask that the dense MultiHeadAttention cannot take.
        self.pc_bones_q = nn.Linear(channels, channels, bias=qkv_bias)
        self.pc_bones_kv = nn.Linear(channels, channels * 2, bias=qkv_bias)
        self.pc_bones_out = nn.Linear(channels, channels)
        self.norm_bones_kv = LayerNorm32(channels)

        self.ffn = nn.Sequential(
            nn.Linear(channels, int(channels * mlp_ratio)),
            nn.GELU(approximate='tanh'),
            nn.Linear(int(channels * mlp_ratio), channels),
        )

        # bones branch: SA (masked), surface CA, FFN
        self.bones_block = ReverseSparseTransformerCrossBlock(
            channels, ctx_channels, num_heads=num_heads, mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias, use_checkpoint=use_checkpoint,
        )

    def _pc_self_attn(self, h: torch.Tensor) -> torch.Tensor:
        B, N, _ = h.shape
        q, k, v = self.pc_qkv(h).reshape(
            B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(q, k, v)
        return self.pc_out(h.transpose(1, 2).reshape(B, N, self.channels))

    def _pc_bones_attn(self, h: torch.Tensor, bones_emb: torch.Tensor,
                       valid_mask: Optional[torch.Tensor]) -> torch.Tensor:
        B, N, _ = h.shape
        Nb = bones_emb.shape[1]
        q = self.pc_bones_q(h).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k, v = self.pc_bones_kv(self.norm_bones_kv(bones_emb)).reshape(
            B, Nb, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        attn_mask = None
        if valid_mask is not None:
            attn_mask = valid_mask[:, None, None, :].to(torch.bool)
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.pc_bones_out(h.transpose(1, 2).reshape(B, N, self.channels))

    def forward(
        self,
        pc_emb: torch.Tensor,           # [B, Np, C]
        bones_emb: torch.Tensor,        # [B, Nb, C], padded
        surface_slats: SparseTensor,
        rig_slats: SparseTensor,
        valid_mask: Optional[torch.Tensor] = None,   # [B, Nb], True where real
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # bones read the shape
        bones_emb = self.bones_block(bones_emb, surface_slats, key_padding_mask=valid_mask)

        # points read each other, then the shape, then the rig, then the bones
        pc_emb = pc_emb + self._pc_self_attn(self.norm_pc_sa(pc_emb))
        pc_emb = pc_emb + self.pc_surface_ca(self.norm_pc_surf(pc_emb), surface_slats)
        pc_emb = pc_emb + self.pc_rig_ca(self.norm_pc_rig(pc_emb), rig_slats)
        pc_emb = pc_emb + self._pc_bones_attn(self.norm_pc_bones(pc_emb), bones_emb, valid_mask)
        pc_emb = pc_emb + self.ffn(self.norm_pc_ffn(pc_emb))

        return pc_emb, bones_emb


class SWTransformer(nn.Module):
    """
    Predicts per-point skinning weights over a given bone sequence.

    Returns raw logits

    Args:
        dim (int): point and bone emb dim
        ctx_dim (int): SLat projection dim.
        num_layers (int): number of SWTransformerBlock.
        num_heads (int): number of attention heads
        slat_channels (int): original SLat dim (8)
        point_embed_dim (int): Fourier bands per input; must be divisible by 12.
        mlp_ratio (float): FFN ratio
        use_checkpoint (bool): activation checkpointing
    """
    def __init__(
        self,
        dim: int = 768,
        ctx_dim: int = 256,
        num_layers: int = 1,
        num_heads: int = 8,
        slat_channels: int = 8,
        point_embed_dim: int = 768,
        mlp_ratio: float = 4.0,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.ctx_dim = ctx_dim
        self.slat_channels = slat_channels
        self.dtype = torch.float32

        self.pc_embedder = PointEmbed(point_embed_dim, dim=dim)
        self.bone_embedder = PointEmbed(point_embed_dim, dim=dim)

        self.surface_slat_proj = SparseLinear(slat_channels, ctx_dim)
        self.rig_slat_proj = SparseLinear(slat_channels, ctx_dim)
        self.slat_pos_embedder = AbsolutePositionEmbedder(ctx_dim)

        self.attn_layers = nn.ModuleList([
            SWTransformerBlock(dim, ctx_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                               use_checkpoint=use_checkpoint)
            for _ in range(num_layers)
        ])

        self.norm_pc_out = LayerNorm32(dim)
        self.norm_bones_out = LayerNorm32(dim)
        self.logit_scale = nn.Parameter(torch.tensor(1.0))

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def convert_to_fp16(self, dtype: torch.dtype = torch.float16) -> None:
        assert dtype in (torch.float16, torch.bfloat16), \
            f"convert_to_fp16 expects float16 or bfloat16, got {dtype}"
        self.dtype = dtype
        self.attn_layers.apply(lambda m: convert_module_to_dtype(m, dtype=dtype))

    def convert_to_fp32(self) -> None:
        self.dtype = torch.float32
        self.attn_layers.apply(convert_module_to_f32)

    def _embed_slats(self, slats: SparseTensor, proj: SparseLinear) -> SparseTensor:
        """Project a SLat to ``ctx_dim`` and add its voxel position embedding."""
        h = proj(slats.type(proj.weight.dtype))
        h = h + self.slat_pos_embedder(h.coords[:, 1:])
        return h.type(self.dtype)

    def forward(
        self,
        points: torch.Tensor,            # [B, Np, 6] xyz + normal
        bones: torch.Tensor,             # [B, Nb, 6] head + tail, padded
        surface_slats: SparseTensor,
        rig_slats: SparseTensor,
        valid_mask: Optional[torch.Tensor] = None,   # [B, Nb], True where real
    ) -> torch.Tensor:
        """
        Returns:
            [B, Np, Nb] scores, padded bones get -inf,
        """
        if bones.dim() == 4:                        # [B, Nb, 2, 3] -> [B, Nb, 6]
            bones = bones.flatten(-2)

        pc_emb = self.pc_embedder(points).type(self.dtype)
        bones_emb = self.bone_embedder(bones).type(self.dtype)

        surface_slats = self._embed_slats(surface_slats, self.surface_slat_proj)
        rig_slats = self._embed_slats(rig_slats, self.rig_slat_proj)

        for layer in self.attn_layers:
            pc_emb, bones_emb = layer(pc_emb, bones_emb, surface_slats, rig_slats, valid_mask)

        # scoring in fp32
        pc_emb = self.norm_pc_out(pc_emb).float()
        bones_emb = self.norm_bones_out(bones_emb).float()

        score = einsum('b i d, b j d -> b i j',
                       F.normalize(pc_emb, p=2, dim=-1),
                       F.normalize(bones_emb, p=2, dim=-1))
        score = (self.logit_scale.float().abs() + 1e-9) * score

        if valid_mask is not None:
            score = score.masked_fill(~valid_mask[:, None, :].to(torch.bool), -1e4)
        return score
