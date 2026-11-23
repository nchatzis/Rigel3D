from typing import *
from functools import partial
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from ...modules.utils import zero_module, convert_module_to_dtype, convert_module_to_f32
from ...modules import sparse as sp
from .base import SparseTransformerBase, SparseConditionedTransformerBase
from ...representations import MeshExtractResult
from ...representations.mesh import SparseFeatures2Mesh
from ..sparse_elastic_mixin import SparseTransformerElasticMixin


class SparseSubdivideBlock3d(nn.Module):
    """
    A 3D subdivide block that can subdivide the sparse tensor.

    Args:
        channels: channels in the inputs and outputs.
        out_channels: if specified, the number of output channels.
        num_groups: the number of groups for the group norm.
    """
    def __init__(
        self,
        channels: int,
        resolution: int,
        out_channels: Optional[int] = None,
        num_groups: int = 32
    ):
        super().__init__()
        self.channels = channels
        self.resolution = resolution
        self.out_resolution = resolution * 2
        self.out_channels = out_channels or channels

        self.act_layers = nn.Sequential(
            sp.SparseGroupNorm32(num_groups, channels),
            sp.SparseSiLU()
        )

        self.sub = sp.SparseSubdivide()

        self.out_layers = nn.Sequential(
            sp.SparseConv3d(channels, self.out_channels, 3, indice_key=f"res_{self.out_resolution}"),
            sp.SparseGroupNorm32(num_groups, self.out_channels),
            sp.SparseSiLU(),
            zero_module(sp.SparseConv3d(self.out_channels, self.out_channels, 3, indice_key=f"res_{self.out_resolution}")),
        )

        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        else:
            self.skip_connection = sp.SparseConv3d(channels, self.out_channels, 1, indice_key=f"res_{self.out_resolution}")

    def forward(self, x: sp.SparseTensor) -> sp.SparseTensor:
        """
        Apply the block to a Tensor, conditioned on a timestep embedding.

        Args:
            x: an [N x C x ...] Tensor of features.
        Returns:
            an [N x C x ...] Tensor of outputs.
        """
        h = self.act_layers(x)
        h = self.sub(h)
        x = self.sub(x)
        h = self.out_layers(h)
        h = h + self.skip_connection(x)
        return h


class SLatMeshDecoder(SparseTransformerBase):
    def __init__(
        self,
        resolution: int,
        model_channels: int,
        latent_channels: int,
        num_blocks: int,
        num_heads: Optional[int] = None,
        num_head_channels: Optional[int] = 64,
        mlp_ratio: float = 4,
        attn_mode: Literal["full", "shift_window", "shift_sequence", "shift_order", "swin"] = "swin",
        window_size: int = 8,
        pe_mode: Literal["ape", "rope"] = "ape",
        use_fp16: bool = False,
        use_checkpoint: bool = False,
        qk_rms_norm: bool = False,
        representation_config: dict = None,
    ):
        super().__init__(
            in_channels=latent_channels,
            model_channels=model_channels,
            num_blocks=num_blocks,
            num_heads=num_heads,
            num_head_channels=num_head_channels,
            mlp_ratio=mlp_ratio,
            attn_mode=attn_mode,
            window_size=window_size,
            pe_mode=pe_mode,
            use_fp16=use_fp16,
            use_checkpoint=use_checkpoint,
            qk_rms_norm=qk_rms_norm,
        )
        self.resolution = resolution
        self.rep_config = representation_config
        self.mesh_extractor = SparseFeatures2Mesh(res=self.resolution*4, use_color=self.rep_config.get('use_color', False))
        self.out_channels = self.mesh_extractor.feats_channels
        self.upsample = nn.ModuleList([
            SparseSubdivideBlock3d(
                channels=model_channels,
                resolution=resolution,
                out_channels=model_channels // 4
            ),
            SparseSubdivideBlock3d(
                channels=model_channels // 4,
                resolution=resolution * 2,
                out_channels=model_channels // 8
            )
        ])
        self.out_layer = sp.SparseLinear(model_channels // 8, self.out_channels)
        # Tracks the subdivide stack separately from the torso's self.dtype;
        # convert_to_fp16() moves it, and may hold it at fp16 while the torso
        # goes to bf16 (spconv has no bf16 kernels).
        self.upsample_dtype = self.dtype

        self.initialize_weights()
        if use_fp16:
            self.convert_to_fp16()

    def initialize_weights(self) -> None:
        super().initialize_weights()
        # Zero-out output layers:
        nn.init.constant_(self.out_layer.weight, 0)
        nn.init.constant_(self.out_layer.bias, 0)

    def convert_to_fp16(self, dtype: torch.dtype = torch.float16) -> None:
        """
        Convert the torso of the model to a reduced-precision dtype.

        The subdivide stack is held separately in ``upsample_dtype`` because
        spconv has no bfloat16 kernels -- its dtype table raises
        ``KeyError: torch.bfloat16``, and under autocast it casts its inputs to
        fp16 regardless. So a bf16 torso feeds an fp16 upsample stack, and
        forward() casts at the boundary. Loss scaling stays on in the trainer to
        keep those fp16 gradients off the denormal floor.
        """
        super().convert_to_fp16(dtype)
        self.upsample_dtype = torch.float16 if dtype == torch.bfloat16 else dtype
        self.upsample.apply(partial(convert_module_to_dtype, dtype=self.upsample_dtype))

    def convert_to_fp32(self) -> None:
        """
        Convert the torso of the model to float32.
        """
        super().convert_to_fp32()
        self.upsample_dtype = torch.float32
        self.upsample.apply(convert_module_to_f32)

    def to_representation(self, x: sp.SparseTensor) -> List[MeshExtractResult]:
        """
        Convert a batch of network outputs to 3D representations.

        Args:
            x: The [N x * x C] sparse tensor output by the network.

        Returns:
            list of representations
        """
        ret = []
        for i in range(x.shape[0]):
            mesh = self.mesh_extractor(x[i], training=self.training)
            ret.append(mesh)
        return ret

    def forward(self, x: sp.SparseTensor) -> List[MeshExtractResult]:
        h = super().forward(x)
        h = h.type(self.upsample_dtype)
        for block in self.upsample:
            h = block(h)
        h = h.type(x.dtype)
        h = self.out_layer(h)
        return self.to_representation(h)


class ElasticSLatMeshDecoder(SparseTransformerElasticMixin, SLatMeshDecoder):
    """
    Slat VAE Mesh decoder with elastic memory management.
    Used for training with low VRAM.
    """
    pass


class SkeletonConditionedSLatMeshDecoder(SparseConditionedTransformerBase):
    def __init__(
        self,
        resolution: int,
        model_channels: int,
        latent_channels: int,
        ctx_channels: int,
        num_blocks: int,
        num_heads: Optional[int] = None,
        num_head_channels: Optional[int] = 64,
        mlp_ratio: float = 4,
        attn_mode: Literal["full", "shift_window", "shift_sequence", "shift_order", "swin"] = "swin",
        window_size: int = 8,
        pe_mode: Literal["ape", "rope"] = "ape",
        ctx_model_channels: Optional[int] = None,
        ctx_pe_mode: Literal["ape", "none"] = "ape",
        use_fp16: bool = False,
        use_checkpoint: bool = False,
        qk_rms_norm: bool = False,
        representation_config: dict = None,
    ):

        super().__init__(
            in_channels=latent_channels,
            model_channels=model_channels,
            ctx_channels=ctx_channels,
            num_blocks=num_blocks,
            num_heads=num_heads,
            num_head_channels=num_head_channels,
            mlp_ratio=mlp_ratio,
            attn_mode=attn_mode,
            window_size=window_size,
            pe_mode=pe_mode,
            ctx_model_channels=ctx_model_channels,
            ctx_pe_mode=ctx_pe_mode,
            use_fp16=use_fp16,
            use_checkpoint=use_checkpoint,
            qk_rms_norm=qk_rms_norm,
        )

        self.resolution = resolution
        self.rep_config = representation_config
        self.mesh_extractor = SparseFeatures2Mesh(res=self.resolution*4, use_color=self.rep_config.get('use_color', False))
        self.out_channels = self.mesh_extractor.feats_channels
        self.upsample = nn.ModuleList([
            SparseSubdivideBlock3d(
                channels=model_channels,
                resolution=resolution,
                out_channels=model_channels // 4
            ),
            SparseSubdivideBlock3d(
                channels=model_channels // 4,
                resolution=resolution * 2,
                out_channels=model_channels // 8
            )
        ])
        self.out_layer = sp.SparseLinear(model_channels // 8, self.out_channels)
        # Tracks the subdivide stack separately from the torso's self.dtype;
        # convert_to_fp16() moves it, and may hold it at fp16 while the torso
        # goes to bf16 (spconv has no bf16 kernels).
        self.upsample_dtype = self.dtype

        self.initialize_weights()
        if use_fp16:
            self.convert_to_fp16()

    def initialize_weights(self) -> None:
        super().initialize_weights()
        # Zero-out output layers:
        nn.init.constant_(self.out_layer.weight, 0)
        nn.init.constant_(self.out_layer.bias, 0)
        for block in self.blocks:
            nn.init.constant_(block.cross_attn.to_out.weight, 0)
            nn.init.constant_(block.cross_attn.to_out.bias, 0)

    def convert_to_fp16(self, dtype: torch.dtype = torch.float16) -> None:
        """
        Convert the torso of the model to a reduced-precision dtype.

        The subdivide stack is held separately in ``upsample_dtype`` because
        spconv has no bfloat16 kernels -- its dtype table raises
        ``KeyError: torch.bfloat16``, and under autocast it casts its inputs to
        fp16 regardless. So a bf16 torso feeds an fp16 upsample stack, and
        forward() casts at the boundary. Loss scaling stays on in the trainer to
        keep those fp16 gradients off the denormal floor.
        """
        super().convert_to_fp16(dtype)
        self.upsample_dtype = torch.float16 if dtype == torch.bfloat16 else dtype
        self.upsample.apply(partial(convert_module_to_dtype, dtype=self.upsample_dtype))

    def convert_to_fp32(self) -> None:
        """
        Convert the torso of the model to float32.
        """
        super().convert_to_fp32()
        self.upsample_dtype = torch.float32
        self.upsample.apply(convert_module_to_f32)

    def to_representation(self, x: sp.SparseTensor, losses: bool=True) -> List[MeshExtractResult]:
        """
        Convert a batch of network outputs to 3D representations.

        Args:
            x: The [N x * x C] sparse tensor output by the network.

        Returns:
            list of representations
        """
        ret = []
        for i in range(x.shape[0]):
            # mesh = self.mesh_extractor(x[i], training=self.training)\
            mesh = self.mesh_extractor(x[i], training=losses)
            ret.append(mesh)
        return ret

    def adapt_finetune_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Accept a checkpoint from the *unconditioned* SLatMeshDecoder as a warm start.
        The two models share everything except the cross-attention.
        - ``blocks.i.attn.*`` is called ``blocks.i.self_attn.*`` here.
        - ``blocks.i.cross_attn.*`` and ``ctx_input_layer.*`` have no counterpart.
        """
        if any('.cross_attn.' in k for k in state_dict):
            return state_dict

        own = self.state_dict()
        adapted = {}
        for k, v in state_dict.items():
            adapted[re.sub(r'^(blocks\.\d+\.)attn\.', r'\1self_attn.', k)] = v

        missing = [k for k in own if k not in adapted]
        unexpected = [k for k in adapted if k not in own]
        assert not unexpected, (
            f"Unconditioned checkpoint has keys this decoder does not: {sorted(unexpected)[:6]}"
        )
        assert all(('.cross_attn.' in k) or k.startswith('ctx_') for k in missing), (
            "Unconditioned checkpoint is missing non-conditioning weights: "
            f"{sorted(k for k in missing if '.cross_attn.' not in k and not k.startswith('ctx_'))[:6]}"
        )
        for k in missing:
            adapted[k] = own[k]
        return adapted

    def forward(self, x: sp.SparseTensor, condition: Union[sp.SparseTensor, torch.Tensor], losses: bool=True) -> List[MeshExtractResult]:
        h = super().forward(x, condition)
        h = h.type(self.upsample_dtype)
        for block in self.upsample:
            h = block(h)
        h = h.type(x.dtype)
        h = self.out_layer(h)
        return self.to_representation(h, losses)


class ElasticSkeletonConditionedSLatMeshDecoder(SparseTransformerElasticMixin, SkeletonConditionedSLatMeshDecoder):
    """
    Skeleton conditioned Mesh decoder with elastic memory management.
    """
    pass
