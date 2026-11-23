import importlib

__attributes = {
    'SparseStructureEncoder': 'sparse_structure_vae',
    'SparseStructureDecoder': 'sparse_structure_vae',
    'SparseStructureFlowModel': 'sparse_structure_flow',
    'DualSparseStructureFlowModel': 'dual_sparse_structure_flow',
    'SLatMeshDecoder': 'structured_latent_vae',
    'ElasticSLatMeshDecoder': 'structured_latent_vae',
    'SkeletonConditionedSLatMeshDecoder': 'structured_latent_vae',
    'ElasticSkeletonConditionedSLatMeshDecoder': 'structured_latent_vae',
    'SLatFlowModel': 'structured_latent_flow',
    'ElasticSLatFlowModel': 'structured_latent_flow',
    'SkeletonTransformer': 'skeleton_generation.skeleton_transformer',
    'SWTransformer': 'skinning_weights.sw_transformer',
    'JointLabelTransformer': 'joint_labeling.label_transformer',
}

__submodules = []

__all__ = list(__attributes.keys()) + __submodules

def __getattr__(name):
    if name not in globals():
        if name in __attributes:
            module_name = __attributes[name]
            module = importlib.import_module(f".{module_name}", __name__)
            globals()[name] = getattr(module, name)
        elif name in __submodules:
            module = importlib.import_module(f".{name}", __name__)
            globals()[name] = module
        else:
            raise AttributeError(f"module {__name__} has no attribute {name}")
    return globals()[name]


DTYPES = ('float32', 'float16', 'bfloat16')


def _pt_to_safetensors(pt_file: str, st_file: str) -> None:
    """
    Convert a training checkpoint (a bare state dict, as the trainers write
    ``<model>_ema<rate>_step*.pt``) to safetensors, once, beside it.

    ``weights_only=True`` keeps the unpickler from running anything but tensor
    reconstruction, so a .pt is not an arbitrary-code risk here; the conversion
    is for load speed (safetensors mmaps) and so the pipeline dir ends up in the
    same format as a released one. The .pt is left in place.

    Tensors are cloned contiguous because safetensors refuses shared or strided
    storage, and the trainers' state dicts can be views into flattened master
    params. Written to a temp name and renamed so a concurrent loader never
    reads a half-written file.
    """
    import os
    import torch
    from safetensors.torch import save_file
    state = torch.load(pt_file, map_location='cpu', weights_only=True)
    if not isinstance(state, dict) or not all(torch.is_tensor(v) for v in state.values()):
        raise ValueError(f'{pt_file} is not a bare state dict of tensors')
    state = {k: v.contiguous().clone() for k, v in state.items()}
    tmp = f'{st_file}.tmp{os.getpid()}'
    save_file(state, tmp)
    os.replace(tmp, st_file)
    print(f'Converted {pt_file} -> {st_file}')


def from_pretrained(path: str, **kwargs):
    """
    Load a model from a pretrained checkpoint.

    Args:
        path: The path to the checkpoint. Can be either local path or a Hugging Face model name.
              NOTE: config file and model file should take the name f'{path}.json' and f'{path}.safetensors' respectively.
              Locally, a f'{path}.pt' state dict stands in for a missing .safetensors and is
              converted to one on first load.
        **kwargs: Additional arguments for the model constructor.

    The config may carry an optional top-level ``"dtype"`` (``float32`` | ``float16`` |
    ``bfloat16``), the dtype the model's torso ran in during training. When present, the
    model is built in fp32, loaded, and then ``convert_to_fp16(dtype)``-ed -- the same
    route ``build_ss_decoder`` takes, and the only one that reaches bf16, since
    ``use_fp16`` in the constructor always means float16. It also covers models with no
    ``use_fp16`` arg at all (SkeletonTransformer, SWTransformer), whose torso the trainer
    converted regardless. Without it the constructor args are used as they are, which is
    what the released TRELLIS configs expect.
    """
    import os
    import json
    import torch
    from safetensors.torch import load_file

    if os.path.exists(f"{path}.json"):
        config_file = f"{path}.json"
        model_file = f"{path}.safetensors"
        if not os.path.exists(model_file):
            if not os.path.exists(f"{path}.pt"):
                raise FileNotFoundError(f"{config_file} exists but neither {model_file} nor {path}.pt does")
            _pt_to_safetensors(f"{path}.pt", model_file)
    else:
        from huggingface_hub import hf_hub_download
        path_parts = path.split('/')
        repo_id = f'{path_parts[0]}/{path_parts[1]}'
        model_name = '/'.join(path_parts[2:])
        config_file = hf_hub_download(repo_id, f"{model_name}.json")
        model_file = hf_hub_download(repo_id, f"{model_name}.safetensors")

    with open(config_file, 'r') as f:
        config = json.load(f)
    args = {**config['args'], **kwargs}
    dtype = config.get('dtype')
    if dtype is not None:
        if dtype not in DTYPES:
            raise ValueError(f"{config_file}: dtype must be one of {list(DTYPES)}, got {dtype!r}")
        if 'use_fp16' in args:
            args['use_fp16'] = False
    model = __getattr__(config['name'])(**args)
    model.load_state_dict(load_file(model_file))
    if dtype is not None and dtype != 'float32':
        model.convert_to_fp16(getattr(torch, dtype))

    return model


# For Pylance
if __name__ == '__main__':
    from .sparse_structure_vae import (
        SparseStructureEncoder,
        SparseStructureDecoder,
    )

    from .sparse_structure_flow import SparseStructureFlowModel
    from .dual_sparse_structure_flow import DualSparseStructureFlowModel

    from .structured_latent_vae import (
        SLatMeshDecoder,
        ElasticSLatMeshDecoder,
        SkeletonConditionedSLatMeshDecoder,
        ElasticSkeletonConditionedSLatMeshDecoder
    )

    from .skeleton_generation.skeleton_transformer import SkeletonTransformer
    from .skinning_weights.sw_transformer import SWTransformer
    from .joint_labeling.label_transformer import JointLabelTransformer

    from .structured_latent_flow import (
        SLatFlowModel,
        ElasticSLatFlowModel,
    )
