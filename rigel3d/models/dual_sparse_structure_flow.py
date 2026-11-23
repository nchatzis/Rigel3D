"""Two coupled sparse-structure flows -- surface and rig -- in one denoiser.

Sourced from AniGen (https://github.com/VAST-AI-Research/AniGen), adapted for this repo.
Not part of the original paper results.
"""

from typing import *
from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from ..modules.utils import convert_module_to_dtype, convert_module_to_f32
from ..modules.transformer import AbsolutePositionEmbedder, ModulatedTransformerCrossBlock
from ..modules.spatial import patchify, unpatchify
from ..modules.norm import LayerNorm32


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.

        Args:
            t: a 1-D Tensor of N indices, one per batch element.
                These may be fractional.
            dim: the dimension of the output.
            max_period: controls the minimum frequency of the embeddings.

        Returns:
            an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -np.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class DualSparseStructureFlowModel(nn.Module):
    """
    Coupled surface + rig sparse-structure flow.

    Args:
        resolution (int): side of the latent grid, i.e. the VAE's R/4. Shared by
            both branches -- they come from two VAEs of the same shape.
        in_channels (int): surface latent channels in.
        in_channels_skl (int): rig latent channels in.
        out_channels (int): surface latent channels out; equals in_channels for a
            velocity-prediction flow model.
        out_channels_skl (int): rig latent channels out.
        model_channels (int): surface branch width.
        model_channels_skl (int): rig branch width. May differ from
            model_channels; num_heads_skl then has to divide it.
        cond_channels (int): width of the conditioning sequence (DINOv2 tokens).
        num_blocks (int): transformer blocks per branch.
        num_heads (int): attention heads in the surface branch. Defaults to
            model_channels // num_head_channels.
        num_heads_skl (int): attention heads in the rig branch. Defaults to
            num_heads when the two branches are the same width, and to
            model_channels_skl // num_head_channels otherwise.
        num_head_channels (int): channels per head, used when num_heads is None.
        mlp_ratio (float): FFN expansion ratio.
        patch_size (int): side of the latent patch folded into one token.
        pe_mode (str): 'ape' | 'rope', as in the single-branch model.
        use_fp16 (bool): build the torso in reduced precision. The trainer
            overrides the dtype via convert_to_fp16(fp16_dtype).
        use_checkpoint (bool): activation checkpointing in the blocks. Worth ~4 GB
            per rank on the single-branch model for ~13% throughput; roughly
            double that here.
        share_mod (bool): one adaLN modulation per branch instead of one per block.
        qk_rms_norm (bool): RMS-norm q/k in self-attention.
        qk_rms_norm_cross (bool): RMS-norm q/k in cross-attention.
        comm_mode (str): 'linear' | 'cross' | 'none' -- how the branches exchange
            information. See the module docstring. Forced to 'cross' when either
            branch uses global tokens.
        adapter_ss_to_skl (bool): let the rig branch read the surface branch.
        adapter_skl_to_ss (bool): let the surface branch read the rig branch.
            Setting one of these False makes the coupling one-way.
        cross_adapter_every (int): with comm_mode='cross', insert the cross blocks
            after every n-th block rather than all of them.
        skl_cross_from_ss (bool): replace the rig branch's image cross-attention
            with cross-attention to the surface branch's tokens. A third, much
            tighter coupling: the rig branch then sees the image only through the
            surface branch. Off by default -- it removes the rig branch's direct
            conditioning, so it can only work once the surface branch is good.
        predict_x0 (bool), predict_x0_skl (bool): interpret the branch output as
            x_0 and convert it to a velocity, instead of predicting the velocity
            directly.
        t_eps (float): floor on the normalised timestep in that conversion.
        t_scale (float): what the incoming t is scaled by (the trainers pass
            t * 1000).
        z_is_global (bool), z_skl_is_global (bool): the branch's input is already
            a token sequence, not a grid to patchify.
        global_token_num (int), global_token_num_skl (int): sequence length in
            that case.
        freeze_ss_branch (bool): freeze the surface branch's own weights (the
            ones a TRELLIS warm start fills in), training only the rig branch and
            the adapters.
        modules_to_freeze (list[str]): which attributes freeze_ss_branch applies
            to.
    """
    def __init__(
        self,
        resolution: int,
        in_channels: int,
        model_channels: int,
        cond_channels: int,
        out_channels: int,
        num_blocks: int,
        in_channels_skl: Optional[int] = None,
        out_channels_skl: Optional[int] = None,
        model_channels_skl: Optional[int] = None,
        num_heads: Optional[int] = None,
        num_heads_skl: Optional[int] = None,
        num_head_channels: Optional[int] = 64,
        mlp_ratio: float = 4,
        patch_size: int = 2,
        pe_mode: Literal["ape", "rope"] = "ape",
        use_fp16: bool = False,
        use_checkpoint: bool = False,
        share_mod: bool = False,
        qk_rms_norm: bool = False,
        qk_rms_norm_cross: bool = False,
        comm_mode: Literal["linear", "cross", "none"] = "linear",
        adapter_ss_to_skl: bool = True,
        adapter_skl_to_ss: bool = True,
        cross_adapter_every: int = 4,
        skl_cross_from_ss: bool = False,
        predict_x0: bool = False,
        predict_x0_skl: bool = False,
        t_eps: float = 5e-2,
        t_scale: float = 1e3,
        z_is_global: bool = False,
        z_skl_is_global: bool = False,
        global_token_num: int = 1024,
        global_token_num_skl: int = 1024,
        freeze_ss_branch: bool = False,
        modules_to_freeze: Optional[List[str]] = None,
    ):
        super().__init__()
        self.resolution = resolution
        self.in_channels = in_channels
        self.in_channels_skl = in_channels_skl if in_channels_skl is not None else in_channels
        self.model_channels = model_channels
        self.model_channels_skl = model_channels_skl if model_channels_skl is not None else model_channels
        self.cond_channels = cond_channels
        self.out_channels = out_channels
        self.out_channels_skl = out_channels_skl if out_channels_skl is not None else out_channels
        self.num_blocks = num_blocks
        self.num_heads = num_heads or model_channels // num_head_channels
        if num_heads_skl is not None:
            self.num_heads_skl = num_heads_skl
        elif self.model_channels_skl == model_channels:
            self.num_heads_skl = self.num_heads
        else:
            self.num_heads_skl = self.model_channels_skl // num_head_channels
        self.mlp_ratio = mlp_ratio
        self.patch_size = patch_size
        self.pe_mode = pe_mode
        self.use_fp16 = use_fp16
        self.use_checkpoint = use_checkpoint
        self.share_mod = share_mod
        self.qk_rms_norm = qk_rms_norm
        self.qk_rms_norm_cross = qk_rms_norm_cross
        self.dtype = torch.float16 if use_fp16 else torch.float32
        self.adapter_ss_to_skl = adapter_ss_to_skl
        self.adapter_skl_to_ss = adapter_skl_to_ss
        self.skl_cross_from_ss = skl_cross_from_ss
        self.predict_x0 = predict_x0
        self.predict_x0_skl = predict_x0_skl
        self.t_eps = t_eps
        self.t_scale = t_scale
        self.z_is_global = z_is_global
        self.z_skl_is_global = z_skl_is_global
        self.global_token_num = global_token_num
        self.global_token_num_skl = global_token_num_skl
        self.cross_adapter_every = max(1, int(cross_adapter_every))
        self.freeze_ss_branch = freeze_ss_branch
        self.modules_to_freeze = modules_to_freeze if modules_to_freeze is not None else [
            'blocks', 'input_layer', 'out_layer', 't_embedder']

        if comm_mode not in ('linear', 'cross', 'none'):
            raise ValueError(f"comm_mode must be 'linear' | 'cross' | 'none', got {comm_mode!r}")
        if (z_is_global or z_skl_is_global) and comm_mode == 'linear':
            raise ValueError(
                "comm_mode='linear' needs both branches on the same token grid, "
                "but z_is_global/z_skl_is_global put one of them on a global "
                "token sequence. Use comm_mode='cross'.")
        if not (adapter_ss_to_skl or adapter_skl_to_ss):
            comm_mode = 'none'
        self.comm_mode = comm_mode

        self.t_embedder = TimestepEmbedder(model_channels)
        self.t_embedder_skl = TimestepEmbedder(self.model_channels_skl)
        if share_mod:
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(model_channels, 6 * model_channels, bias=True)
            )
            self.adaLN_modulation_skl = nn.Sequential(
                nn.SiLU(),
                nn.Linear(self.model_channels_skl, 6 * self.model_channels_skl, bias=True)
            )

        if pe_mode == "ape":
            # Built on CPU: register_buffer moves it with the module, and self.device is not meaningful during __init__.
            coords = torch.meshgrid(*[torch.arange(res) for res in [resolution // patch_size] * 3], indexing='ij')
            coords = torch.stack(coords, dim=-1).reshape(-1, 3)
            if self.z_is_global:
                pos_emb = AbsolutePositionEmbedder(model_channels, 1)(
                    torch.arange(self.global_token_num)[:, None])
            else:
                pos_emb = AbsolutePositionEmbedder(model_channels, 3)(coords)
            self.register_buffer("pos_emb", pos_emb)
            if self.z_skl_is_global:
                pos_emb_skl = AbsolutePositionEmbedder(self.model_channels_skl, 1)(
                    torch.arange(self.global_token_num_skl)[:, None])
            else:
                pos_emb_skl = AbsolutePositionEmbedder(self.model_channels_skl, 3)(coords)
            self.register_buffer("pos_emb_skl", pos_emb_skl)

        self.input_layer = nn.Linear(self.in_channels * patch_size**3, model_channels)
        self.input_layer_skl = nn.Linear(self.in_channels_skl * patch_size**3, self.model_channels_skl)

        self.blocks = nn.ModuleList([
            ModulatedTransformerCrossBlock(
                model_channels,
                cond_channels,
                num_heads=self.num_heads,
                mlp_ratio=self.mlp_ratio,
                attn_mode='full',
                use_checkpoint=self.use_checkpoint,
                use_rope=(pe_mode == "rope"),
                share_mod=share_mod,
                qk_rms_norm=self.qk_rms_norm,
                qk_rms_norm_cross=self.qk_rms_norm_cross,
            )
            for _ in range(num_blocks)
        ])
        self.blocks_skl = nn.ModuleList([
            ModulatedTransformerCrossBlock(
                self.model_channels_skl,
                cond_channels if not skl_cross_from_ss else model_channels,
                num_heads=self.num_heads_skl,
                mlp_ratio=self.mlp_ratio,
                attn_mode='full',
                use_checkpoint=self.use_checkpoint,
                use_rope=(pe_mode == "rope"),
                share_mod=share_mod,
                qk_rms_norm=self.qk_rms_norm,
                qk_rms_norm_cross=self.qk_rms_norm_cross,
            )
            for _ in range(num_blocks)
        ])

        # normalise here, or the rig branch's cross-attention sees its context rescale under it every step
        if skl_cross_from_ss:
            self.ss_context_norm = LayerNorm32(model_channels, elementwise_affine=True, eps=1e-6)

        self.cross_block_indices: List[int] = []
        if self.comm_mode == 'cross':
            self.cross_block_indices = [
                idx for idx in range(num_blocks)
                if (idx + 1) % self.cross_adapter_every == 0
            ]
            if not self.cross_block_indices and num_blocks > 0:
                self.cross_block_indices = [num_blocks - 1]

        if self.comm_mode == 'linear':
            if adapter_ss_to_skl:
                self.adapter_ss_to_skl_layers = nn.ModuleList([
                    nn.Linear(model_channels, self.model_channels_skl) for _ in range(num_blocks)
                ])
            if adapter_skl_to_ss:
                self.adapter_skl_to_ss_layers = nn.ModuleList([
                    nn.Linear(self.model_channels_skl, model_channels) for _ in range(num_blocks)
                ])
        elif self.comm_mode == 'cross':
            if adapter_ss_to_skl:
                self.cross_blocks_ss_to_skl = nn.ModuleList([
                    ModulatedTransformerCrossBlock(
                        self.model_channels_skl,
                        model_channels,
                        num_heads=self.num_heads_skl,
                        mlp_ratio=self.mlp_ratio,
                        attn_mode='full',
                        use_checkpoint=self.use_checkpoint,
                        use_rope=(pe_mode == "rope"),
                        share_mod=share_mod,
                        qk_rms_norm=self.qk_rms_norm,
                        qk_rms_norm_cross=self.qk_rms_norm_cross,
                    )
                    for _ in self.cross_block_indices
                ])
                self.cross_blocks_ss_to_skl_out = nn.ModuleList([
                    nn.Linear(self.model_channels_skl, self.model_channels_skl, bias=True)
                    for _ in self.cross_block_indices
                ])
            if adapter_skl_to_ss:
                self.cross_blocks_skl_to_ss = nn.ModuleList([
                    ModulatedTransformerCrossBlock(
                        model_channels,
                        self.model_channels_skl,
                        num_heads=self.num_heads,
                        mlp_ratio=self.mlp_ratio,
                        attn_mode='full',
                        use_checkpoint=self.use_checkpoint,
                        use_rope=(pe_mode == "rope"),
                        share_mod=share_mod,
                        qk_rms_norm=self.qk_rms_norm,
                        qk_rms_norm_cross=self.qk_rms_norm_cross,
                    )
                    for _ in self.cross_block_indices
                ])
                self.cross_blocks_skl_to_ss_out = nn.ModuleList([
                    nn.Linear(model_channels, model_channels, bias=True)
                    for _ in self.cross_block_indices
                ])

        self.out_layer = nn.Linear(model_channels, self.out_channels * patch_size**3)
        self.out_layer_skl = nn.Linear(self.model_channels_skl, self.out_channels_skl * patch_size**3)

        self.initialize_weights()
        if use_fp16:
            self.convert_to_fp16()

        if self.freeze_ss_branch:
            self._freeze_ss_branch()

    def _freeze_ss_branch(self) -> None:
        """
        Freeze the surface branch, leaving the rig branch and the adapters to train.
        """
        for name in self.modules_to_freeze:
            mod = getattr(self, name, None)
            if isinstance(mod, nn.Module):
                for p in mod.parameters():
                    p.requires_grad = False
            elif isinstance(mod, torch.Tensor):
                mod.requires_grad = False

    @property
    def device(self) -> torch.device:
        """
        Return the device of the model.
        """
        return next(self.parameters()).device

    def _torso(self) -> List[nn.Module]:
        """
        The submodules that follow ``self.dtype``, i.e. everything between the input layers and the output layers.
        """
        mods = [self.blocks, self.blocks_skl]
        for name in ('adapter_ss_to_skl_layers', 'adapter_skl_to_ss_layers',
                     'cross_blocks_ss_to_skl', 'cross_blocks_ss_to_skl_out',
                     'cross_blocks_skl_to_ss', 'cross_blocks_skl_to_ss_out'):
            mod = getattr(self, name, None)
            if mod is not None:
                mods.append(mod)
        return mods

    def convert_to_fp16(self, dtype: torch.dtype = torch.float16) -> None:
        """
        Convert the torso of the model to a reduced-precision dtype.
        """
        assert dtype in (torch.float16, torch.bfloat16), \
            f"convert_to_fp16 expects float16 or bfloat16, got {dtype}"
        self.use_fp16 = True
        self.dtype = dtype
        for mod in self._torso():
            mod.apply(partial(convert_module_to_dtype, dtype=dtype))

    def convert_to_fp32(self) -> None:
        """
        Convert the torso of the model to float32.
        """
        self.use_fp16 = False
        self.dtype = torch.float32
        for mod in self._torso():
            mod.apply(convert_module_to_f32)

    def initialize_weights(self) -> None:
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize timestep embedding MLP:
        for embedder in (self.t_embedder, self.t_embedder_skl):
            nn.init.normal_(embedder.mlp[0].weight, std=0.02)
            nn.init.normal_(embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in DiT blocks:
        if self.share_mod:
            for mod in (self.adaLN_modulation, self.adaLN_modulation_skl):
                nn.init.constant_(mod[-1].weight, 0)
                nn.init.constant_(mod[-1].bias, 0)
        else:
            for block in list(self.blocks) + list(self.blocks_skl):
                nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
                nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        for layer in (self.out_layer, self.out_layer_skl):
            nn.init.constant_(layer.weight, 0)
            nn.init.constant_(layer.bias, 0)

        # Zero-out every path between the branches
        for name in ('adapter_ss_to_skl_layers', 'adapter_skl_to_ss_layers',
                     'cross_blocks_ss_to_skl_out', 'cross_blocks_skl_to_ss_out'):
            layers = getattr(self, name, None)
            if layers is None:
                continue
            for layer in layers:
                nn.init.constant_(layer.weight, 0)
                nn.init.constant_(layer.bias, 0)

    # ------------------------------------------------------------- warm start

    def adapt_finetune_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Accept a single-branch ``SparseStructureFlowModel`` checkpoint.

        Passing this model's own checkpoint through is a no-op, so resuming and
        finetuning from a dual checkpoint still work.
        """
        own = self.state_dict()
        if any(k.endswith('_skl') or '_skl.' in k for k in state_dict):
            # Already a dual checkpoint.
            return state_dict

        def twin(key: str) -> Optional[str]:
            for stem in ('blocks', 'input_layer', 'out_layer', 't_embedder',
                         'pos_emb', 'adaLN_modulation'):
                if key == stem or key.startswith(stem + '.'):
                    return key.replace(stem, stem + '_skl', 1)
            return None

        adapted = dict(own)
        copied, skipped = 0, []
        for k, v in state_dict.items():
            for target in (k, twin(k)):
                if target is None or target not in adapted:
                    continue
                if adapted[target].shape != v.shape:
                    skipped.append(target)
                    continue
                adapted[target] = v
                copied += 1
        print(f'Warm start: expanded a single-branch sparse-structure flow into '
              f'both branches ({copied} tensors copied, {len(adapted) - copied} '
              f'left at init' + (f', {len(skipped)} shape-mismatched: '
                                 f'{sorted(skipped)[:4]}' if skipped else '') + ')')
        return adapted

    # ---------------------------------------------------------------- forward

    def _tokenize(self, x: torch.Tensor, is_global: bool, input_layer: nn.Module,
                  pos_emb: torch.Tensor) -> torch.Tensor:
        if is_global:
            h = x
        else:
            h = patchify(x, self.patch_size)
            h = h.view(*h.shape[:2], -1).permute(0, 2, 1).contiguous()
        h = input_layer(h)
        return h + pos_emb[None]

    def _untokenize(self, h: torch.Tensor, is_global: bool, out_layer: nn.Module,
                    out_dtype: torch.dtype) -> torch.Tensor:
        h = h.type(out_dtype)
        h = F.layer_norm(h, h.shape[-1:])
        h = out_layer(h)
        if is_global:
            return h
        h = h.permute(0, 2, 1).view(h.shape[0], h.shape[2], *[self.resolution // self.patch_size] * 3)
        return unpatchify(h, self.patch_size).contiguous()

    def _to_velocity(self, h: torch.Tensor, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Reinterpret an x_0 prediction as the velocity the trainers and samplers expect.
        """
        t_normalized = t / self.t_scale
        factor = (1 / t_normalized.clamp_min(self.t_eps)).reshape([t.shape[0], *([1] * (xt.dim() - 1))])
        return (xt - h) * factor

    def forward(self, x: torch.Tensor, x_skl: torch.Tensor, t: torch.Tensor,
                cond: torch.Tensor, **kwargs) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [N, in_channels, R, R, R] noisy surface latent.
            x_skl: [N, in_channels_skl, R, R, R] noisy rig latent.
            t: [N] timestep, scaled by t_scale (the trainers pass t * 1000).
            cond: [N, L, cond_channels] conditioning sequence.

        Returns:
            (v, v_skl), the velocity for each branch, each the shape of its input.
        """
        if not self.z_is_global:
            assert [*x.shape] == [x.shape[0], self.in_channels, *[self.resolution] * 3], \
                f"Input shape mismatch, got {x.shape}, expected {[x.shape[0], self.in_channels, *[self.resolution] * 3]}"
        if not self.z_skl_is_global:
            assert [*x_skl.shape] == [x_skl.shape[0], self.in_channels_skl, *[self.resolution] * 3], \
                f"Input shape mismatch, got {x_skl.shape}, expected {[x_skl.shape[0], self.in_channels_skl, *[self.resolution] * 3]}"

        xt, xt_skl = x, x_skl

        h = self._tokenize(x, self.z_is_global, self.input_layer, self.pos_emb)
        h_skl = self._tokenize(x_skl, self.z_skl_is_global, self.input_layer_skl, self.pos_emb_skl)

        # One timestep for both branches
        t_emb = self.t_embedder(t)
        t_emb_skl = self.t_embedder_skl(t)
        if self.share_mod:
            t_emb = self.adaLN_modulation(t_emb)
            t_emb_skl = self.adaLN_modulation_skl(t_emb_skl)

        t_emb = t_emb.type(self.dtype)
        t_emb_skl = t_emb_skl.type(self.dtype)
        h = h.type(self.dtype)
        h_skl = h_skl.type(self.dtype)
        cond = cond.type(self.dtype)

        cross_pos = {b: c for c, b in enumerate(self.cross_block_indices)}

        for idx, (block, block_skl) in enumerate(zip(self.blocks, self.blocks_skl)):
            ctx_skl = self.ss_context_norm(h) if self.skl_cross_from_ss else cond
            f = block(h, t_emb, cond)
            f_skl = block_skl(h_skl, t_emb_skl, ctx_skl)

            if self.comm_mode == 'linear':
                h_skl = (f_skl + self.adapter_ss_to_skl_layers[idx](f)
                         if self.adapter_ss_to_skl else f_skl)
                h = (f + self.adapter_skl_to_ss_layers[idx](f_skl)
                     if self.adapter_skl_to_ss else f)
            elif self.comm_mode == 'cross' and idx in cross_pos:
                c = cross_pos[idx]
                if self.adapter_ss_to_skl:
                    out_skl = self.cross_blocks_ss_to_skl[c](f_skl, t_emb_skl, f)
                    h_skl = f_skl + self.cross_blocks_ss_to_skl_out[c](out_skl - f_skl)
                else:
                    h_skl = f_skl
                if self.adapter_skl_to_ss:
                    out = self.cross_blocks_skl_to_ss[c](f, t_emb, f_skl)
                    h = f + self.cross_blocks_skl_to_ss_out[c](out - f)
                else:
                    h = f
            else:
                h, h_skl = f, f_skl

        h = self._untokenize(h, self.z_is_global, self.out_layer, x.dtype)
        h_skl = self._untokenize(h_skl, self.z_skl_is_global, self.out_layer_skl, x_skl.dtype)

        if self.predict_x0:
            h = self._to_velocity(h, xt, t)
        if self.predict_x0_skl:
            h_skl = self._to_velocity(h_skl, xt_skl, t)

        return h, h_skl
