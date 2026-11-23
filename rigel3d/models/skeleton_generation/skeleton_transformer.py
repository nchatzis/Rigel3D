from typing import *

import torch
from torch import nn
import torch.nn.functional as F

from ...modules.transformer import AbsolutePositionEmbedder
from ...modules.norm import LayerNorm32
from ...modules.sparse.attention import SparseMultiHeadAttention
from ...modules.sparse import SparseTensor, SparseLinear
from ...modules.utils import convert_module_to_dtype, convert_module_to_f32


def undiscretize(t, low, high, num_discrete):
    assert (t >= 0).all() and (t <= num_discrete - 1).all()
    assert high > low
    t = t.float() / num_discrete
    t = t * (high - low) + low
    assert (t < high).all() and (t >= low).all()
    return t


# from https://github.com/jhkim0759/FastMesh
def discretize(
    t,
    continuous_range,  # (-0.5, 0.5)
    num_discrete: int = 128
):
    lo, hi = continuous_range
    assert hi > lo

    t = (t - lo) / (hi - lo)  # 0 <= t < 1
    t *= num_discrete  # [0, num_discrete-1]

    t = t.clamp(min=0, max=num_discrete - 1)
    assert (t <= num_discrete - 1).all() and (t >= 0).all()  # 0 to num_discrete-1

    return t.long()


class BonePositionalEmbedding(nn.Embedding):

    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__(num_embeddings, embedding_dim)

    def forward(self, bone_ids: torch.Tensor) -> torch.Tensor:
        """``bone_ids`` is expected to be [bsz x seqlen]."""
        return super().forward(bone_ids)


class LearnedPositionalEmbedding(nn.Embedding):
    """
    This module learns positional embeddings up to a fixed maximum size.
    """

    def __init__(self, num_embeddings: int, embedding_dim: int):
        self.offset = 2
        super().__init__(num_embeddings + self.offset, embedding_dim)

    def forward(
        self,
        attention_mask: torch.LongTensor,
        past_key_values_length: int = 0,
        position_ids: torch.LongTensor | None = None,
    ):
        """`input_ids_shape` is expected to be [bsz x seqlen]."""

        if position_ids is None:
            position_ids = torch.cumsum(attention_mask, dim=1)
            position_ids = (position_ids * attention_mask - 1).long()
            # cut positions if `past_key_values_length` is > 0
            position_ids = position_ids[:, past_key_values_length:]

        return super().forward(position_ids + self.offset)


class SparseTokenLayerNorm(nn.LayerNorm):
    """
    LayerNorm over a SparseTensor's channel dimension, per token.
    Not to be confused with ``modules.sparse.norm.SparseLayerNorm``, which normalises each channel over the tokens of a batch element instead.
    """

    def forward(self, input: SparseTensor) -> SparseTensor:
        normalized_feats = super().forward(input.feats.float()).type(input.dtype)
        return input.replace(normalized_feats)


class TripleAttentionLayer(nn.Module):
    """
    One decoder block:
    causal self-attention over the token sequence
    cross attention to the surface SLat
    cross attention to the rig SLat
    MLP
    """

    def __init__(self, embed_dim, ctx_dim, num_heads, ffn_mult=4):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.ffn_dim = ffn_mult * embed_dim

        # for kv cache
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.rig_slats_ca = SparseMultiHeadAttention(
            channels=embed_dim, ctx_channels=ctx_dim, type='cross',
            num_heads=num_heads, attn_mode='full', qkv_bias=True, qk_rms_norm=False
        )

        self.surface_slats_ca = SparseMultiHeadAttention(
            channels=embed_dim, ctx_channels=ctx_dim, type='cross',
            num_heads=num_heads, attn_mode='full', qkv_bias=True, qk_rms_norm=False
        )

        self.self_attn_layer_norm = LayerNorm32(self.embed_dim)
        self.cross_attn_layer_norm1 = LayerNorm32(self.embed_dim)
        self.cross_attn_layer_norm2 = LayerNorm32(self.embed_dim)
        self.final_layer_norm = LayerNorm32(self.embed_dim)

        self.activation_fn = nn.GELU()
        self.fc1 = nn.Linear(self.embed_dim, self.ffn_dim, bias=False)
        self.fc2 = nn.Linear(self.ffn_dim, self.embed_dim, bias=False)

    @staticmethod
    def _cross_attend(ca, h, ctx, sparse_index):
        """
        Cross-attend ``h`` [B, S, D] to a SparseTensor context.

        ``sparse_index`` is the (batch_idx, seq_idx, coords) triple identifying the non-padding tokens, precomputed once per forward by the parent module
        """
        if sparse_index is None:
            return ca(h, ctx)
        batch_idx, seq_idx, coords = sparse_index
        h_sparse = SparseTensor(
            feats=h[batch_idx, seq_idx],
            coords=coords,
            shape=torch.Size([h.shape[0], h.shape[2]]),
        )
        out = torch.zeros_like(h)
        out[batch_idx, seq_idx] = ca(h_sparse, ctx).feats
        return out

    def forward(self, x: torch.Tensor, surface_slats, rig_slats, sparse_index=None, layer_past=None):
        B, S, D = x.shape

        h = self.self_attn_layer_norm(x)

        q = self.q_proj(h).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)

        if layer_past is not None:
            past_k, past_v = layer_past
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        present = (k, v)

        is_causal = (layer_past is None and S > 1) # true for training

        h_attn = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)

        h_attn = h_attn.transpose(1, 2).reshape(B, S, D)
        h_attn = self.out_proj(h_attn)

        x = x + h_attn

        # joint token embeddings - surface slat sparse CA
        h = self.cross_attn_layer_norm1(x)
        x = x + self._cross_attend(self.surface_slats_ca, h, surface_slats, sparse_index)

        # joint token embeddings - rig slat sparse CA
        h = self.cross_attn_layer_norm2(x)
        x = x + self._cross_attend(self.rig_slats_ca, h, rig_slats, sparse_index)

        h = self.final_layer_norm(x)
        h = self.fc2(self.activation_fn(self.fc1(h)))
        x = x + h

        return x, present


class SkeletonTransformer(nn.Module):
    """
    Autoregressive skeleton generator, builds on MagicArticulate / Puppeteer.

    Args:
        n_discrete_size (int): number of coordinate bins per axis
        n_max_bones (int): longest skeleton allowed in bones
        n_max_joints (int): the same budget in joints puppeteer tokenization
        tokenization (str): 'bone_coords' (MagicArticulate) or 'parent_index' (Puppeteer)
        hidden_size (int): token embedding / residual stream dim
        ctx_dim (int): SLat projection dim
        ctx_norm (bool): layer-norm the projected SLats
        num_heads (int): number of attention heads
        num_layers (int): number of decoder blocks
        slat_dim (int): original SLat dim (8)
        coor_continuous_range (tuple): the interval the bins span
    """

    def __init__(
            self,
            n_discrete_size: int = 128,
            n_max_bones: int = 100,
            hidden_size: int = 1024,
            ctx_dim: int = 256,
            ctx_norm: bool = True,
            num_heads: int = 16,
            num_layers: int = 20,
            slat_dim: int = 8,
            coor_continuous_range: Tuple[float, float] = (-0.5, 0.5),
            tokenization: str = 'bone_coords',
            n_max_joints: Optional[int] = None,
    ):
        super().__init__()

        self.n_discrete_size = n_discrete_size  # 128
        self.n_max_bones = n_max_bones
        self.hidden_size = hidden_size
        self.ctx_dim = ctx_dim
        self.ctx_norm = ctx_norm
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.slat_dim = slat_dim

        assert tokenization in ('bone_coords', 'parent_index'), \
            f"tokenization must be 'bone_coords' or 'parent_index', got {tokenization!r}"
        self.tokenization = tokenization
        self.n_max_joints = (n_max_bones + 1) if n_max_joints is None else n_max_joints

        if tokenization == 'bone_coords':
            self.bone_per_token = 6                 # (2 joints per bone)
            self.n_max_groups = self.n_max_bones
        else:
            self.bone_per_token = 4                 # (1 joint + its parent index)
            self.n_max_groups = self.n_max_joints
            assert self.n_max_joints < n_discrete_size, (
                f'parent_index needs n_max_joints ({self.n_max_joints}) < '
                f'n_discrete_size ({n_discrete_size}): a parent id shares the '
                f'coordinate bins')

        self.max_length = int(self.n_max_groups * self.bone_per_token + 2)
        self.pad_id = -1

        self.coor_continuous_range = tuple(coor_continuous_range)

        self.vocab_size = self.n_discrete_size + 3  # 3 for bos, eos, pad

        self.bos_token_id = 0
        self.eos_token_id = 1
        self.pad_token_id = 2

        self.word_embed_proj_dim = self.hidden_size  # 1024

        self.dtype = torch.float32

        # project SLats to higher dim
        self.surface_slat_proj = SparseLinear(self.slat_dim, self.ctx_dim)
        self.rig_slat_proj = SparseLinear(self.slat_dim, self.ctx_dim)
        self.slat_pos_embedder = AbsolutePositionEmbedder(self.ctx_dim)
        if self.ctx_norm:
            self.surface_slat_norm = SparseTokenLayerNorm(self.ctx_dim)
            self.rig_slat_norm = SparseTokenLayerNorm(self.ctx_dim)

        self.embed_positions = LearnedPositionalEmbedding(self.max_length, self.hidden_size)
        self.token_embed_positions = BonePositionalEmbedding(self.bone_per_token + 3, self.word_embed_proj_dim)

        self.embed_tokens = nn.Embedding(self.vocab_size, self.word_embed_proj_dim)

        self.transformer_layers = nn.ModuleList([
            TripleAttentionLayer(self.hidden_size, self.ctx_dim, self.num_heads)
            for _ in range(self.num_layers)])

        self.final_layer_norm = LayerNorm32(self.hidden_size)

        self.lm_head = nn.Linear(self.word_embed_proj_dim, self.vocab_size, bias=False)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def convert_to_fp16(self, dtype: torch.dtype = torch.float16) -> None:
        assert dtype in (torch.float16, torch.bfloat16), \
            f"convert_to_fp16 expects float16 or bfloat16, got {dtype}"
        self.dtype = dtype
        self.transformer_layers.apply(lambda m: convert_module_to_dtype(m, dtype=dtype))

    def convert_to_fp32(self) -> None:
        """
        Convert the torso of the model to float32.
        """
        self.dtype = torch.float32
        self.transformer_layers.apply(convert_module_to_f32)

    def get_bone_ids(self, input_ids):
        """
        compute bone_ids [B, seq_length]
        """
        B, seq_len = input_ids.shape
        device = input_ids.device

        bone_ids = input_ids.clone()

        # keep bos, eos, pad as is
        special_mask = torch.isin(
            input_ids,
            torch.tensor([self.bos_token_id, self.eos_token_id, self.pad_token_id],
                         dtype=input_ids.dtype, device=device))

        positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(B, -1) - 1

        # bone indices
        bone_indices = positions % self.bone_per_token + 3

        # apply to non-special tokens
        update_mask = ~special_mask
        bone_ids[update_mask] = bone_indices[update_mask]

        return bone_ids

    def tokenize(self, bones_coors, coor_continuous_range=None, n_discrete_size=None):
        """
        MagicArticulate-style tokenization
        [num_bones, 2, 3] continuous coordinates -> [num_bones * 6] discrete ids.

        The ids returned are raw bin indices; the +3 offset that makes room for
        BOS/EOS/PAD in the vocabulary is applied by the caller.
        """
        coor_continuous_range = coor_continuous_range or self.coor_continuous_range
        n_discrete_size = n_discrete_size or self.n_discrete_size
        num_bones = bones_coors.shape[0]

        tokens = discretize(bones_coors, coor_continuous_range, n_discrete_size)  # [num_bones, 2, 3]
        return tokens.reshape(num_bones * 6)

    def tokenize_alt(self, joints, conn, coor_continuous_range=None, n_discrete_size=None):
        """
        Puppeteer-style tokenization
        [num_joints, 3] coordinates + [num_joints] parent array -> [num_joints * 4]

        The ids are raw bin indices; the +3 offset that makes room for BOS/EOS/PAD is applied by the caller.
        For this to work properly, a joint's parent must precede it in the sequence.
        """
        coor_continuous_range = coor_continuous_range or self.coor_continuous_range
        n_discrete_size = n_discrete_size or self.n_discrete_size

        tokens = discretize(joints, coor_continuous_range, n_discrete_size)  # [num_joints, 3]

        idx = torch.arange(conn.shape[0], device=conn.device)
        parent = torch.where((conn == idx) | (conn < 0), torch.zeros_like(conn), conn + 1)

        assert bool((parent <= idx).all()), (
            'parent_index tokenization needs every joint to follow its parent: '
            'serve the rig with parents_first=True and joint_order="bfs"')
        assert bool((parent < n_discrete_size).all()), (
            f'parent id {int(parent.max())} does not fit in {n_discrete_size} '
            f'coordinate bins -- raise n_discrete_size or lower max_num_bones')

        tokens = torch.cat([tokens, parent.unsqueeze(-1).to(tokens.dtype)], dim=-1)
        return tokens.reshape(-1)

    def detokenize(self, input_ids) -> List[torch.Tensor]:
        """
        [B, L] discrete ids (padded with ``self.pad_id``) -> per-sample bones.

        Returns a list of B tensors of shape [num_bones_i, 2, 3]

        A run that is not a whole number of bones long is truncated to the last complete bone, as MagicArticulate does.
        """
        bones = []
        for row in input_ids:
            ids = row[row != self.pad_id]
            num_bones = ids.numel() // self.bone_per_token
            if ids.numel() % self.bone_per_token != 0:
                ids = ids[:num_bones * self.bone_per_token]
            if num_bones == 0:
                bones.append(torch.zeros((0, 2, 3), dtype=torch.float32, device=input_ids.device))
                continue
            coors = undiscretize(
                ids, self.coor_continuous_range[0], self.coor_continuous_range[1], self.n_discrete_size)
            bones.append(coors.reshape(num_bones, 2, 3))
        return bones

    def detokenize_alt(self, input_ids) -> List[torch.Tensor]:
        """
        [B, L] discrete ids (padded with ``self.pad_id``) -> per-sample bones, in
        the same [num_bones_i, 2, 3] list form ``detokenize`` returns.

        A run that is not a whole number of joints long is truncated to the last complete joint.
        A parent naming a joint outside the sequence, or the joint itself is dropped.
        """
        bones = []
        for row in input_ids:
            ids = row[row != self.pad_id]
            num_joints = ids.numel() // self.bone_per_token
            if num_joints == 0:
                bones.append(torch.zeros((0, 2, 3), dtype=torch.float32, device=input_ids.device))
                continue
            groups = ids[:num_joints * self.bone_per_token].reshape(
                num_joints, self.bone_per_token)

            coors = undiscretize(
                groups[:, :3], self.coor_continuous_range[0], self.coor_continuous_range[1],
                self.n_discrete_size)
            child = torch.arange(num_joints, device=ids.device)
            parent = groups[:, 3] - 1  # -1 at a root, which emits no bone
            keep = (parent >= 0) & (parent < num_joints) & (parent != child)
            bones.append(torch.stack([coors[parent[keep]], coors[child[keep]]], dim=1))
        return bones

    def _embed_contexts(self, surface_slats: SparseTensor, rig_slats: SparseTensor):
        """
        Project both SLats to ``ctx_dim``, add a positional embedding built from
        their own voxel coordinates, optionally norm, and cast to dtype.
        """
        surface_slats = self.surface_slat_proj(surface_slats.type(self.surface_slat_proj.weight.dtype))
        surface_slats = surface_slats + self.slat_pos_embedder(surface_slats.coords[:, 1:])
        rig_slats = self.rig_slat_proj(rig_slats.type(self.rig_slat_proj.weight.dtype))
        rig_slats = rig_slats + self.slat_pos_embedder(rig_slats.coords[:, 1:])
        if self.ctx_norm:
            surface_slats = self.surface_slat_norm(surface_slats)
            rig_slats = self.rig_slat_norm(rig_slats)
        return surface_slats.type(self.dtype), rig_slats.type(self.dtype)

    def _build_sequences(self, data_dict: dict):
        """
        rig -> ``BOS <tokens> EOS <PAD...>`` + attention mask
        both [B, S]
        """
        if self.tokenization == 'parent_index':
            joints, conn = data_dict['joints'], data_dict['conn']
            B, device = joints.shape[0], joints.device
            counts = data_dict['num_joints'].to(torch.long).clamp(max=self.n_max_groups)
            tokens = [self.tokenize_alt(joints[b, :counts[b]], conn[b, :counts[b]])
                      for b in range(B)]
        else:
            bones = data_dict['bones']
            B, device = bones.shape[0], bones.device
            counts = data_dict['num_bones'].to(torch.long).clamp(max=self.n_max_groups)
            tokens = [self.tokenize(bones[b, :counts[b]]) for b in range(B)]

        tokens = torch.nn.utils.rnn.pad_sequence(
            tokens, batch_first=True, padding_value=self.pad_id)

        is_valid = tokens != self.pad_id
        tokens = tokens + 3 * is_valid  # +3 for BOS, EOS, PAD

        lengths = is_valid.sum(dim=1)
        new_S = int(lengths.max().item()) + 2  # for BOS, EOS

        input_ids = torch.full((B, new_S), self.pad_token_id, dtype=torch.long, device=device)
        input_ids[:, 0] = self.bos_token_id

        positions = torch.arange(new_S, device=device).unsqueeze(0)
        body = (positions >= 1) & (positions <= lengths.unsqueeze(1))
        input_ids[body] = tokens[is_valid]
        input_ids[torch.arange(B, device=device), lengths + 1] = self.eos_token_id

        attention_mask = (positions < (lengths + 2).unsqueeze(1)).long()  # valid up to EOS

        return input_ids, attention_mask

    def _sparse_index(self, attention_mask: torch.Tensor):
        """
        (batch_idx, seq_idx, coords) for the non-padding tokens
        """
        batch_idx, seq_idx = torch.where(attention_mask.bool())
        coords = torch.stack([batch_idx, seq_idx], dim=-1).to(dtype=torch.int32)
        return batch_idx, seq_idx, coords

    def _decode(self, input_ids, bone_ids, position_ids, attention_mask,
                surface_slats, rig_slats, sparse_index=None, past_key_values=None):
        """
        Embed ``input_ids`` and run the decoder stack. Shared by forward() (full
        sequence, no cache) and generate() (one token, cached).
        """
        hidden_states = self.embed_tokens(input_ids)
        hidden_states = hidden_states + self.token_embed_positions(bone_ids)
        hidden_states = hidden_states + self.embed_positions(
            attention_mask, position_ids=position_ids)
        hidden_states = hidden_states.type(self.dtype)

        if past_key_values is None:
            past_key_values = [None] * len(self.transformer_layers)

        presents = []
        for layer, layer_past in zip(self.transformer_layers, past_key_values):
            hidden_states, present = layer(
                hidden_states, surface_slats, rig_slats,
                sparse_index=sparse_index, layer_past=layer_past)
            presents.append(present)

        hidden_states = self.final_layer_norm(hidden_states)
        logits = self.lm_head(hidden_states.type(self.lm_head.weight.dtype))
        return logits, presents

    # adapted from https://github.com/buaacyw/MeshAnythingV2 and https://github.com/Seed3D/Puppeteer
    def forward(self, data_dict: dict) -> Dict[str, torch.Tensor]:
        """
        Teacher-forced forward pass.

        Args:
            data_dict: dict that contains
                surface_slats: SparseTensor surface shape condition.
                rig_slats: SparseTensor rig condition.
                and, under ``tokenization='bone_coords'``,
                bones: [B, max_num_bones, 2, 3] tensor of (parent, joint) pairs, in
                    the render frame. Rows past ``num_bones[b]`` are ignored.
                num_bones: [B] tensor of the real bone count per sample.
                or, under ``tokenization='parent_index'``,
                joints: [B, max_num_joints, 3] tensor of joints in the render
                    frame, parents-first. Rows past ``num_joints[b]`` are ignored.
                conn: [B, max_num_joints] parent array, ``conn[b, j] == j`` at a
                    root.
                num_joints: [B] tensor of the real joint count per sample.

        Returns:
            {'loss': scalar next-token cross-entropy, averaged over real tokens}
        """
        surface_slats, rig_slats = self._embed_contexts(
            data_dict['surface_slats'], data_dict['rig_slats'])

        with torch.no_grad():
            input_ids, attention_mask = self._build_sequences(data_dict)
            bone_ids = self.get_bone_ids(input_ids)
            sparse_index = self._sparse_index(attention_mask)

        B = input_ids.shape[0]

        logits, _ = self._decode(
            input_ids, bone_ids, None, attention_mask,
            surface_slats, rig_slats, sparse_index=sparse_index)

        # shift
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        shift_masks = attention_mask[:, 1:].contiguous()

        loss_per_token = F.cross_entropy(
            shift_logits.view(-1, self.vocab_size),
            shift_labels.view(-1),
            reduction='none'
        ).view(B, -1)

        loss = torch.sum(loss_per_token * shift_masks) / (torch.sum(shift_masks) + 1e-8)

        return {'loss': loss}

    @torch.no_grad()
    def generate(self, data_dict, top_k=1, temperature=1.0) -> Dict[str, Any]:
        """
        Batch autoregressively decode a skeleton per batch element.

        Returns:
            {'pred_bones': list of B tensors [num_bones_i, 2, 3],
             'tokens': [B, L] the raw de-offset ids, padded with ``self.pad_id``}
        """
        surface_slats = data_dict['surface_slats']
        rig_slats = data_dict['rig_slats']
        B = surface_slats.shape[0]
        assert rig_slats.shape[0] == B, \
            f"surface/rig SLat batch mismatch: {B} vs {rig_slats.shape[0]}"
        device = surface_slats.device

        surface_slats, rig_slats = self._embed_contexts(surface_slats, rig_slats)

        current_input_id = torch.full((B, 1), self.bos_token_id, dtype=torch.long, device=device)
        past_key_values = None
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        dummy_mask = torch.ones((B, 1), dtype=torch.long, device=device)

        max_gen_length = self.n_max_groups * self.bone_per_token + 1  # + EOS
        generated = []

        for step in range(max_gen_length):
            if step == 0:
                bone_ids = torch.full((B, 1), self.bos_token_id, dtype=torch.long, device=device)
            else:
                idx = (step - 1) % self.bone_per_token + 3
                bone_ids = torch.full((B, 1), idx, dtype=torch.long, device=device)
                bone_ids[finished] = self.pad_token_id
            position_ids = torch.full((B, 1), step, dtype=torch.long, device=device)

            logits, past_key_values = self._decode(
                current_input_id, bone_ids, position_ids, dummy_mask,
                surface_slats, rig_slats, past_key_values=past_key_values)

            logits = logits[:, 0, :].float() / temperature

            # disable BOS, PAD
            logits[:, self.bos_token_id] = -float('inf')
            logits[:, self.pad_token_id] = -float('inf')

            if self.tokenization == 'parent_index':
                slot = step % self.bone_per_token
                if slot == self.bone_per_token - 1:
                    group = min(step // self.bone_per_token, self.n_discrete_size - 1)
                    logits[:, 3 + group + 1:] = -float('inf')
                    logits[:, self.eos_token_id] = -float('inf')
                elif slot != 0:
                    logits[:, self.eos_token_id] = -float('inf')

            probs = F.softmax(logits, dim=-1)
            topk_probs, topk_indices = torch.topk(probs, k=top_k, dim=-1)
            topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True)

            sampled_idx = torch.multinomial(topk_probs, num_samples=1)
            next_token = torch.gather(topk_indices, dim=-1, index=sampled_idx)  # [B, 1]

            # item in batch that already finished
            next_token = torch.where(finished.unsqueeze(1),
                                     torch.full_like(next_token, self.pad_token_id),
                                     next_token)
            finished = finished | (next_token.squeeze(1) == self.eos_token_id)

            generated.append(next_token)
            if bool(finished.all()):
                break

            current_input_id = torch.where(finished.unsqueeze(1),
                                           torch.full_like(next_token, self.pad_token_id),
                                           next_token)

        outputs = torch.cat(generated, dim=1)  # [B, L], BOS already dropped

        special = ((outputs == self.bos_token_id)
                   | (outputs == self.eos_token_id)
                   | (outputs == self.pad_token_id))
        outputs = torch.where(special, torch.full_like(outputs, self.pad_id), outputs - 3)

        detokenize = (self.detokenize_alt if self.tokenization == 'parent_index'
                      else self.detokenize)
        return {
            'pred_bones': detokenize(outputs),
            'tokens': outputs,
        }
