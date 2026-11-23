from typing import *

import math

import torch
import torch.nn as nn
import torch.utils.checkpoint
import torch.nn.functional as F

from ...modules.norm import LayerNorm32
from ...modules.sparse import SparseTensor, SparseLinear
from ...modules.sparse.attention import SparseMultiHeadAttention, sparse_scaled_dot_product_attention
from ...modules.transformer import AbsolutePositionEmbedder
from ...modules.utils import convert_module_to_dtype, convert_module_to_f32
from ..skinning_weights.sw_transformer import PointEmbed


class SLatCrossAttention(SparseMultiHeadAttention):
    """
    Dense queries attending to a sparse SLat, with the KV projection split out.

    Same weights and the same varlen kernel as a ``type='cross'``
    ``SparseMultiHeadAttention`` -- the dense [B, L, C] query goes straight in, no
    packing into a SparseTensor and scattering back. The split exists for the
    autoregressive decode: the SLat does not change from one step to the next, so
    ``JointLabelTransformer.generate`` projects each layer's K/V once instead of
    re-projecting tens of thousands of voxels per decoded joint.
    """
    def __init__(self, channels: int, ctx_channels: int, num_heads: int, qkv_bias: bool = True):
        super().__init__(channels, num_heads, ctx_channels=ctx_channels, type='cross',
                         attn_mode='full', qkv_bias=qkv_bias, qk_rms_norm=False)

    def project_kv(self, context: SparseTensor) -> SparseTensor:
        return self._fused_pre(self._linear(self.to_kv, context), num_fused=2)

    def attend(self, x: torch.Tensor, kv: SparseTensor) -> torch.Tensor:
        q = self._reshape_chs(self._linear(self.to_q, x), (self.num_heads, -1))
        h = sparse_scaled_dot_product_attention(q, kv)
        return self._linear(self.to_out, self._reshape_chs(h, (-1,)))

    def forward(self, x: torch.Tensor, context: SparseTensor) -> torch.Tensor:
        return self.attend(x, self.project_kv(context))


class LabelTransformerBlock(nn.Module):
    """
    One layer over the joint sequence:
    self attention
    cross attention to the surface SLats
    cross attention to the rig SLats
    cross attention to the label history
    FFN

    causal=False for encoder layers (full self attention, no labels)
    causal=True for decoder layers (for self and label attention)
    """
    def __init__(
        self,
        channels: int,
        ctx_channels: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        causal: bool = False,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        assert channels % num_heads == 0, \
            f"channels {channels} must be divisible by num_heads {num_heads}"
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.causal = causal
        self.use_checkpoint = use_checkpoint

        self.norm_sa = LayerNorm32(channels, eps=1e-6)
        self.norm_surf = LayerNorm32(channels, eps=1e-6)
        self.norm_rig = LayerNorm32(channels, eps=1e-6)
        self.norm_ffn = LayerNorm32(channels, eps=1e-6)

        self.to_qkv = nn.Linear(channels, channels * 3, bias=qkv_bias)
        self.to_out = nn.Linear(channels, channels)

        self.surface_ca = SLatCrossAttention(channels, ctx_channels, num_heads, qkv_bias)
        self.rig_ca = SLatCrossAttention(channels, ctx_channels, num_heads, qkv_bias)

        if causal:
            self.norm_label = LayerNorm32(channels, eps=1e-6)
            self.norm_memory = LayerNorm32(channels, eps=1e-6)
            self.label_q = nn.Linear(channels, channels, bias=qkv_bias)
            self.label_kv = nn.Linear(channels, channels * 2, bias=qkv_bias)
            self.label_out = nn.Linear(channels, channels)

        self.ffn = nn.Sequential(
            nn.Linear(channels, int(channels * mlp_ratio)),
            nn.GELU(approximate='tanh'),
            nn.Linear(int(channels * mlp_ratio), channels),
        )

    def context_kv(self, surface: SparseTensor, rig: SparseTensor) -> Tuple[SparseTensor, SparseTensor]:
        return self.surface_ca.project_kv(surface), self.rig_ca.project_kv(rig)

    def _heads(self, t: torch.Tensor, n: int) -> torch.Tensor:
        B, L, _ = t.shape
        return t.reshape(B, L, n, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)

    def _merge(self, h: torch.Tensor) -> torch.Tensor:
        B, _, L, _ = h.shape
        return h.transpose(1, 2).reshape(B, L, self.channels)

    def _self_attn(self, h: torch.Tensor, valid_mask: Optional[torch.Tensor]) -> torch.Tensor:
        q, k, v = self._heads(self.to_qkv(h), 3)
        if self.causal:
            h = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            attn_mask = None if valid_mask is None else valid_mask[:, None, None, :].to(torch.bool)
            h = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.to_out(self._merge(h))

    def _label_attn(self, h: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        q = self._heads(self.label_q(h), 1)[0]
        k, v = self._heads(self.label_kv(self.norm_memory(memory)), 2)
        h = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.label_out(self._merge(h))

    def _forward(self, x, surface_kv, rig_kv, valid_mask, memory):
        x = x + self._self_attn(self.norm_sa(x), valid_mask)
        x = x + self.surface_ca.attend(self.norm_surf(x), surface_kv)
        x = x + self.rig_ca.attend(self.norm_rig(x), rig_kv)
        if self.causal:
            x = x + self._label_attn(self.norm_label(x), memory)
        return x + self.ffn(self.norm_ffn(x))

    def forward(
        self,
        x: torch.Tensor,                       # [B, L, C]
        surface_kv: SparseTensor,              # from context_kv()
        rig_kv: SparseTensor,
        valid_mask: Optional[torch.Tensor] = None,   # [B, L], encoder only
        memory: Optional[torch.Tensor] = None,       # [B, L, C], decoder only
    ) -> torch.Tensor:
        if self.use_checkpoint and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(
                self._forward, x, surface_kv, rig_kv, valid_mask, memory, use_reentrant=False)
        return self._forward(x, surface_kv, rig_kv, valid_mask, memory)


class JointLabelTransformer(nn.Module):
    """
    Joint labeling module.
    Use num_encoder_layers=0, tree_features=False for the original paper version.

    Args:
        dim (int): joint emb dim
        ctx_dim (int): SLat projection dim
        text_dim (int): text embedding dim (512 for CLIP ViT-B/32)
        num_encoder_layers (int): number of bidirectional encoder layers (not in the original paper model)
        num_decoder_layers (int): number of causal decoder layers
        num_heads (int): number of attention heads
        slat_channels (int): initial SLat dim (8)
        point_embed_dim (int): fourier feature dim for joint-parent coords
        mlp_ratio (float): FFN ratio
        parent_label (bool): add parent label to decoder input
        use_checkpoint (bool): activation checkpointing
        ------------------------------------------------------
        (not in original paper)
        max_depth (int): tree depths above this share an embedding.
        max_children (int): child counts above this share an embedding.
        tree_features (bool): depth and child-count embeddings to the joint embs

    """
    def __init__(
        self,
        dim: int = 768,
        ctx_dim: int = 256,
        text_dim: int = 512,
        num_encoder_layers: int = 2,
        num_decoder_layers: int = 3,
        num_heads: int = 8,
        slat_channels: int = 8,
        point_embed_dim: int = 96,
        mlp_ratio: float = 4.0,
        max_depth: int = 32,
        max_children: int = 4,
        tree_features: bool = True,
        parent_label: bool = True,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        assert num_decoder_layers > 0, 'the decoder is where labels come in; it needs a layer'
        self.dim = dim
        self.text_dim = text_dim
        self.max_depth = max_depth
        self.max_children = max_children
        self.use_tree_features = tree_features
        self.parent_label = parent_label
        self.dtype = torch.float32

        self.joint_embedder = PointEmbed(point_embed_dim, dim=dim)
        if tree_features:
            self.depth_embedder = nn.Embedding(max_depth + 1, dim)
            self.children_embedder = nn.Embedding(max_children + 1, dim)

        self.surface_slat_proj = SparseLinear(slat_channels, ctx_dim)
        self.rig_slat_proj = SparseLinear(slat_channels, ctx_dim)
        self.slat_pos_embedder = AbsolutePositionEmbedder(ctx_dim)

        self.encoder = nn.ModuleList([
            LabelTransformerBlock(dim, ctx_dim, num_heads, mlp_ratio, causal=False,
                                  use_checkpoint=use_checkpoint)
            for _ in range(num_encoder_layers)
        ])
        self.decoder = nn.ModuleList([
            LabelTransformerBlock(dim, ctx_dim, num_heads, mlp_ratio, causal=True,
                                  use_checkpoint=use_checkpoint)
            for _ in range(num_decoder_layers)
        ])

        self.bos = nn.Parameter(torch.randn(text_dim) / math.sqrt(text_dim))
        self.memory_label_proj = nn.Linear(text_dim, dim)
        if parent_label:
            self.parent_label_proj = nn.Linear(text_dim, dim)

        self.norm_out = LayerNorm32(dim, eps=1e-6)
        self.out_proj = nn.Linear(dim, text_dim)

        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07))) # from CLIP

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def convert_to_fp16(self, dtype: torch.dtype = torch.float16) -> None:
        assert dtype in (torch.float16, torch.bfloat16), \
            f"convert_to_fp16 expects float16 or bfloat16, got {dtype}"
        self.dtype = dtype
        self.encoder.apply(lambda m: convert_module_to_dtype(m, dtype=dtype))
        self.decoder.apply(lambda m: convert_module_to_dtype(m, dtype=dtype))

    def convert_to_fp32(self) -> None:
        self.dtype = torch.float32
        self.encoder.apply(convert_module_to_f32)
        self.decoder.apply(convert_module_to_f32)

    def logit_scale_exp(self) -> torch.Tensor:
        return self.logit_scale.float().clamp(max=math.log(100.0)).exp()

    # ---------------------------------------------------------------- inputs

    @staticmethod
    def tree_features(parents: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        input: [B, N] parent indices (root, padding have themselves as parents)
        output: depth [B,N] int
                number of children [B, N] int
        """
        B, N = parents.shape
        idx = torch.arange(N, device=parents.device).expand(B, N)
        is_child = (parents != idx).long()
        children = torch.zeros_like(is_child).scatter_add_(1, parents, is_child)
        depth, anc = is_child, parents
        for _ in range(max(1, (N - 1).bit_length())):
            depth = depth + depth.gather(1, anc)
            anc = anc.gather(1, anc)
        return depth, children

    def embed_joints(self, joints: torch.Tensor, parents: torch.Tensor) -> torch.Tensor:
        parent_xyz = joints.gather(1, parents.unsqueeze(-1).expand(-1, -1, joints.shape[-1]))
        h = self.joint_embedder(torch.cat([joints, parent_xyz], dim=-1).float())
        if self.use_tree_features:
            depth, children = self.tree_features(parents)
            h = h + self.depth_embedder(depth.clamp(max=self.max_depth)) \
                  + self.children_embedder(children.clamp(max=self.max_children))
        return h.type(self.dtype)

    def _embed_slats(self, slats: SparseTensor, proj: SparseLinear) -> SparseTensor:
        h = proj(slats.type(proj.weight.dtype))
        h = h + self.slat_pos_embedder(h.coords[:, 1:])
        return h.type(self.dtype)

    def embed_context(self, surface_slats: SparseTensor,
                      rig_slats: SparseTensor) -> Tuple[SparseTensor, SparseTensor]:
        return (self._embed_slats(surface_slats, self.surface_slat_proj),
                self._embed_slats(rig_slats, self.rig_slat_proj))

    # --------------------------------------------------------------- stacks

    def encode(self, joints: torch.Tensor, parents: torch.Tensor,
               context: Tuple[SparseTensor, SparseTensor],
               valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.embed_joints(joints, parents)
        for layer in self.encoder:
            x = layer(x, *layer.context_kv(*context), valid_mask=valid_mask)
        return x

    def decoder_kv(self, context: Tuple[SparseTensor, SparseTensor]) -> List[Tuple[SparseTensor, SparseTensor]]:
        return [layer.context_kv(*context) for layer in self.decoder]

    def decode(self, enc: torch.Tensor, parents: torch.Tensor, labels: torch.Tensor,
               context_kv: List[Tuple[SparseTensor, SparseTensor]],
               length: Optional[int] = None) -> torch.Tensor:
        if length is not None:
            enc, parents, labels = enc[:, :length], parents[:, :length], labels[:, :length]
        B, L, _ = enc.shape

        labels = F.normalize(labels.float(), dim=-1)
        bos = F.normalize(self.bos.float(), dim=0).expand(B, 1, -1)

        memory = self.memory_label_proj(torch.cat([bos, labels[:, :-1]], dim=1))
        memory = memory + F.pad(enc[:, :-1].float(), (0, 0, 1, 0))
        x = enc
        if self.parent_label:
            idx = torch.arange(L, device=parents.device)
            parent_labels = labels.gather(1, parents.unsqueeze(-1).expand(-1, -1, labels.shape[-1]))
            # a root is its own parent: without this it would be handed its own label.
            parent_labels = torch.where((parents == idx).unsqueeze(-1), bos, parent_labels)
            x = x + self.parent_label_proj(parent_labels).type(self.dtype)

        memory = memory.type(self.dtype)
        for layer, (surface_kv, rig_kv) in zip(self.decoder, context_kv):
            x = layer(x, surface_kv, rig_kv, memory=memory)
        return self.out_proj(self.norm_out(x).float())

    def forward(
        self,
        joints: torch.Tensor,            # [B, N, 3], parents before children
        parents: torch.Tensor,           # [B, N] int64, a root (and padding) points at itself
        labels: torch.Tensor,            # [B, N, text_dim] label embeddings
        surface_slats: SparseTensor,
        rig_slats: SparseTensor,
        valid_mask: Optional[torch.Tensor] = None,   # [B, N], True where real
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns ([B, N, text_dim] fp32 joint embeddings, unnormalised
        """
        context = self.embed_context(surface_slats, rig_slats)
        enc = self.encode(joints, parents, context, valid_mask)
        return self.decode(enc, parents, labels, self.decoder_kv(context)), self.logit_scale_exp()

    # ------------------------------------------------------------- inference

    @torch.no_grad()
    def generate(
        self,
        joints: torch.Tensor,
        parents: torch.Tensor,
        surface_slats: SparseTensor,
        rig_slats: SparseTensor,
        candidates: torch.Tensor,                        # [B or 1, K, text_dim]
        candidate_mask: Optional[torch.Tensor] = None,   # [B or 1, K], True where real
        valid_mask: Optional[torch.Tensor] = None,
        top_k: int = 5,
    ) -> Dict[str, torch.Tensor]:
        """
        Labels a skeleton greedily
        Each step feeds the top-1 candidate back as that joint's label

        Returns {'topk': [B, N, k] candidate indices, best first,
                 'scores': [B, N, k] their cosine similarities}.
        """
        B, N = parents.shape
        assert bool((parents <= torch.arange(N, device=parents.device)).all()), \
            'parents must precede their children'
        context = self.embed_context(surface_slats, rig_slats)
        enc = self.encode(joints, parents, context, valid_mask)
        context_kv = self.decoder_kv(context)

        cand = F.normalize(candidates, dim=-1)
        shared = cand.shape[0] == 1
        if candidate_mask is not None:
            candidate_mask = candidate_mask.to(torch.bool)
        k = min(top_k, cand.shape[1])

        labels = torch.zeros(B, N, self.text_dim, device=enc.device)
        topk = torch.zeros(B, N, k, dtype=torch.long, device=enc.device)
        scores = torch.zeros(B, N, k, device=enc.device)
        for i in range(N):
            feat = F.normalize(self.decode(enc, parents, labels, context_kv, length=i + 1)[:, i], dim=-1)
            feat = feat.to(cand.dtype)
            sim = feat @ cand[0].T if shared else torch.einsum('bd,bkd->bk', feat, cand)
            sim = sim.float()
            if candidate_mask is not None:
                sim = sim.masked_fill(~candidate_mask, float('-inf'))
            scores[:, i], topk[:, i] = sim.topk(k, dim=-1)
            best = topk[:, i, 0]
            labels[:, i] = cand[0][best] if shared else cand[torch.arange(B, device=best.device), best]
        return {'topk': topk, 'scores': scores}
