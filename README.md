# Rigel3D

[![arXiv](https://img.shields.io/badge/arXiv-2605.13129-b31b1b.svg)](https://arxiv.org/abs/2605.13129)
[![Project Page](https://img.shields.io/badge/Project-Page-blue.svg)](https://nchatzis.github.io/Rigel3D/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow.svg)](https://huggingface.co/nchatzis/Rigel3D)

Code for "Rigel3D: Rig-aware Latents for Animation-Ready 3D Asset Generation" (NeurIPS 2026).

Rigel3D turns a single image into an animation-ready 3D character: a textured mesh, a skeleton, skinning weights and a semantic label for every joint, exported as a rigged `.glb` or `.fbx`.

<!-- TODO: teaser figure / gifs -->

This repository contains the inference code.

## TODO

- [ ] Detailed setup instructions
- [ ] Example assets
- [ ] Explanation of the released pipelines

## Installation

Tested on Linux with Python 3.10, PyTorch 2.4.0 and CUDA 11.8 on NVIDIA GPUs with at least 24 GB of memory.

```bash
git clone --recurse-submodules <repo-url> Rigel3D
cd Rigel3D

conda create -n rigel3d python=3.10 -y
conda activate rigel3d

# PyTorch
pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu118

# Python dependencies
pip install -r requirements.txt

# CUDA extensions
pip install flash-attn==2.6.3 --no-build-isolation
pip install spconv-cu118==2.3.8
pip install kaolin==0.18.0 -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.4.0_cu118.html
pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git@v0.4.0
pip install git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8
```

If you cloned without `--recurse-submodules`, fetch FlexiCubes with `git submodule update --init`.

Building `nvdiffrast` needs a CUDA toolkit (`nvcc`) matching your PyTorch build.

On GPUs that `flash-attn` does not support (for example V100), install `xformers==0.0.27.post2` from the same PyTorch index and set `ATTN_BACKEND=xformers`.

To export `.fbx` files you also need [Blender 4.x](https://www.blender.org/download/). Either put it on your `PATH` or set `BLENDER_PATH` to the `blender` binary. `.glb` export does not need Blender.

## Pretrained models

The pretrained pipelines are on Hugging Face at [nchatzis/Rigel3D](https://huggingface.co/nchatzis/Rigel3D), one folder per pipeline: `rigel3d-image`, `rigel3d-image-ada`, `rigel3d-image-ada-duet`, `rigel3d-image-parent` and `rigel3d-image-parent-duet`.

A pipeline is a folder holding a `pipeline.json`, its `ckpts/` and `label_vocabulary.pt`. Every script takes `--pipeline`, which accepts either a local folder or a pipeline folder in a Hugging Face repo, as `owner/repo/pipeline-name`, e.g. `--pipeline nchatzis/Rigel3D/rigel3d-image` (only that folder is downloaded).

On first use, DINOv2 is downloaded through `torch.hub` into `$TORCH_HOME/hub`. If the input image has no alpha channel, the `rembg` background-removal model is also downloaded into `$U2NET_HOME`.

## Usage

### Generate and visualise

```bash
python example.py --image path/to/image.png --pipeline <pipeline> --output_dir outputs/example
```

This writes turntable videos of the mesh, the skeleton, the skeleton inside the mesh and the skinning weights. It also writes `labels.json` and `labels.png` with the predicted joint labels. An RGBA input is used as-is; an RGB input first goes through background removal.

### Export a rigged asset

```bash
python export_glb.py --image path/to/image.png --pipeline <pipeline> --output outputs/character.glb
python export_fbx.py --image path/to/image.png --pipeline <pipeline> --output outputs/character.fbx [--blend]
```

Both scripts write a textured, skinned and labelled character. Each bone is named after its joint's predicted label. Useful options:

| Option | Meaning |
|---|---|
| `--labels FILE` | Choose joint labels from this list (one per line, e.g. `LeftForeArm` or `left fore arm`) instead of the training vocabulary. |
| `--no_labels` | Skip labelling; bones are named `joint_000`, ... |
| `--simplify` | Fraction of the decoded faces removed by decimation (default 0.95). |
| `--texture_size` | Baked texture resolution; `0` keeps per-vertex colours. |
| `--root center\|generator` | Root the armature at the skeleton's centre, or where the decoded tree is rooted. |
| `--seed` | Random seed. |

### Python API

```python
from PIL import Image
from rigel3d import pipelines

pipeline = pipelines.from_pretrained("<pipeline>")
pipeline.cuda()

outputs = pipeline.run(Image.open("image.png"), seed=1)
mesh     = outputs["mesh"][0]       # MeshExtractResult, in [-0.5, 0.5]^3, Z-up
skeleton = outputs["skeleton"][0]   # {'joints' [J, 3], 'bones' [B, 2], 'conn' [J]}
skinning = outputs["skinning"][0]   # {'bone_joints' [Nb, 2], 'vertex_weights' [V, Nb], ...}
labels   = outputs["labels"][0]     # {'labels' [J], 'topk' [J][k], 'scores' [J, k]}
```

See `Rigel3DPipeline.run` for all options, and `rigel3d/utils/asset_utils.py` for building and writing rigged assets.

### Environment variables

| Variable | Values | Default |
|---|---|---|
| `ATTN_BACKEND` | `flash_attn`, `xformers`, `sdpa`, `naive` (dense attention) | `flash_attn` |
| `SPARSE_ATTN_BACKEND` | `flash_attn`, `xformers` (sparse attention) | `ATTN_BACKEND` |
| `SPARSE_BACKEND` | `spconv`, `torchsparse` | `spconv` |
| `SPCONV_ALGO` | `native`, `auto` (`auto` benchmarks at start-up) | set to `native` by the scripts |
| `BLENDER_PATH` | path to the `blender` binary, for `.fbx` export | `blender` |

## Acknowledgements

This code builds on [TRELLIS](https://github.com/microsoft/TRELLIS), whose sparse structured-latent architecture, modules and pipelines it extends. It uses [FlexiCubes](https://github.com/MaxtirError/FlexiCubes) for mesh extraction.

The dual sparse-structure flow and parts of the skinning utilities are adapted from [AniGen](https://github.com/VAST-AI-Research/AniGen). These models are extensions of the original paper and were not used for the initial results. None of the smoothing utilities were used for the results of the paper, but can be optionally used for the extracted assets.

The skeleton tokenisations follow [MagicArticulate](https://github.com/Seed3D/MagicArticulate) and [Puppeteer](https://github.com/Seed3D/Puppeteer). Parts of the skeleton post-processing come from [Anymate](https://github.com/yfde/Anymate). We thank the authors for releasing their code.

<!-- TODO: double-check the credits above against the final code -->

## Citation

If you find this work useful, please cite:

```bibtex
@article{chatzis2026rigel3d,
  title={Rigel3D: Rig-aware Latents for Animation-Ready 3D Asset Generation},
  author={Nikitas Chatzis and Marios Loizou and Evangelos Kalogerakis},
  journal={Advances in Neural Information Processing Systems},
  year={2026},
}
```

## License

See [LICENSE](LICENSE).
