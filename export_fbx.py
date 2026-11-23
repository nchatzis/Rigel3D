import os
os.environ['SPCONV_ALGO'] = 'native'        # run once: skip spconv's benchmarking

import argparse
import time

from PIL import Image

from rigel3d import pipelines
from rigel3d.pipelines import Rigel3DPipeline
from rigel3d.utils import asset_utils


parser = argparse.ArgumentParser(description='Image -> rigged, labelled character as an .fbx (written by Blender)')
parser.add_argument('--image', type=str, required=True, help='Input image; RGBA is used as-is, RGB goes through rembg')
parser.add_argument('--output', type=str, default='outputs/export/character.fbx')
parser.add_argument('--blend', action='store_true', help='Also save the Blender scene beside it as .blend')
parser.add_argument('--blender', type=str, default=None,
                    help=f'Blender binary; default $BLENDER_PATH, then {asset_utils.DEFAULT_BLENDER_PATH}')
parser.add_argument('--pipeline', type=str, default='pipelines/rigel3d-image',
                    help='Pipeline folder (with pipeline.json) or Hugging Face repo id')
parser.add_argument('--seed', type=int, default=1)
parser.add_argument('--labels', type=str, default=None,
                    help='Text file of joint labels to choose from, one per line; default: the training vocabulary')
parser.add_argument('--no_labels', action='store_true', help='Skip labelling; bones are named joint_000, ...')
parser.add_argument('--simplify', type=float, default=0.95, help='Fraction of the decoded faces decimation removes')
parser.add_argument('--texture_size', type=int, default=1024, help='Baked texture size; 0 keeps per-vertex colours')
parser.add_argument('--root', choices=['center', 'generator'], default='center',
                    help="Armature root: the skeleton's centre, or wherever the decoded tree is rooted (its lowest joint)")
parser.add_argument('--smooth_iterations', type=int, default=10, help='Skinning-weight smoothing rounds over the mesh')
parser.add_argument('--max_influences', type=int, default=4, help='Bones per vertex')
opt = parser.parse_args()
os.makedirs(os.path.dirname(os.path.abspath(opt.output)), exist_ok=True)

t0 = time.time()
pipeline = pipelines.from_pretrained(opt.pipeline)
pipeline.cuda()
print(f'Loaded pipeline in {time.time() - t0:.1f}s')

t0 = time.time()
asset = asset_utils.rigged_asset_from_image(
    pipeline, Image.open(opt.image), seed=opt.seed,
    labels=Rigel3DPipeline.read_labels(opt.labels) if opt.labels else None,
    labeling=not opt.no_labels, mesh_params={'simplify': opt.simplify},
    texture_size=opt.texture_size, root=opt.root,
    smooth_iterations=opt.smooth_iterations, max_influences=opt.max_influences)
blend = os.path.splitext(opt.output)[0] + '.blend' if opt.blend else None
asset_utils.write_fbx(opt.output, asset, blender_path=opt.blender, blend_path=blend)
print(f'Generated in {time.time() - t0:.1f}s: {asset_utils.describe(asset)}')
print(f"Wrote {opt.output}{' and ' + blend if blend else ''}")
