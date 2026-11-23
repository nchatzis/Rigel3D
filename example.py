import os
# os.environ['ATTN_BACKEND'] = 'xformers'   # Can be 'flash_attn' or 'xformers', default is 'flash_attn'
os.environ['SPCONV_ALGO'] = 'native'        # Can be 'native' or 'auto', default is 'auto'.
                                            # 'auto' is faster but will do benchmarking at the beginning.
                                            # Recommended to set to 'native' if run only once.

import argparse
import json
import time

import imageio
import numpy as np
import torch
from PIL import Image

from rigel3d import pipelines
from rigel3d.pipelines import Rigel3DPipeline
from rigel3d.representations import MeshWithSWExtractResult
from rigel3d.utils import render_utils
from rigel3d.utils.skeleton_postproc_utils import skeleton_to_renderable_mesh


parser = argparse.ArgumentParser()
parser.add_argument('--image', type=str, required=True, help='Input image; RGBA is used as-is, RGB goes through rembg')
parser.add_argument('--pipeline', type=str, default='pipelines/rigel3d-image',
                    help='Pipeline folder (with pipeline.json) or Hugging Face repo id')
parser.add_argument('--output_dir', type=str, default='outputs/example')
parser.add_argument('--seed', type=int, default=1)
parser.add_argument('--num_frames', type=int, default=120)
parser.add_argument('--resolution', type=int, default=512)
parser.add_argument('--mesh_alpha', type=float, default=0.3,
                    help='Mesh opacity in the skeleton-inside-mesh renders')
parser.add_argument('--labels', type=str, default=None,
                    help='Text file of joint labels to assign, one per line (see '
                         'Rigel3DPipeline.read_labels). Default: the training vocabulary '
                         '(label_params.vocab_min_count in pipeline.json)')
parser.add_argument('--no_labels', action='store_true', help='Skip joint labelling')
opt = parser.parse_args()
os.makedirs(opt.output_dir, exist_ok=True)

# Load a pipeline from a local model folder or a Hugging Face repo; pipeline.json
# names the pipeline class (Rigel3DPipeline or Rigel3DDuetPipeline).
t0 = time.time()
pipeline = pipelines.from_pretrained(opt.pipeline)
pipeline.cuda()
print(f'Loaded pipeline in {time.time() - t0:.1f}s')

# Load an image, and preprocess it once here (background removal, crop, 518^2)
# so the conditioning image can be saved beside the renders
image = pipeline.preprocess_image(Image.open(opt.image))
image.save(os.path.join(opt.output_dir, 'input.png'))

# Run the pipeline
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
outputs = pipeline.run(
    image,
    seed=opt.seed,
    preprocess_image=False,
    labels=Rigel3DPipeline.read_labels(opt.labels) if opt.labels else None,
    labeling=not opt.no_labels,
    # Optional parameters
    # sparse_structure_sampler_params={
    #     "steps": 25,
    #     "cfg_strength": 5.0,
    # },
    # rig_sparse_structure_sampler_params={
    #     "cfg_strength": 3.0,     # rig branch only, on top of the shared params
    # },
    # slat_sampler_params={
    #     "steps": 25,
    #     "cfg_strength": 5.0,
    # },
)
print(f'Ran pipeline in {time.time() - t0:.1f}s, '
      f'peak memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB')
# outputs is a dictionary of per-sample lists:
# - outputs['mesh']:     MeshExtractResult, in the render frame ([-0.5, 0.5]^3, Z-up)
# - outputs['skeleton']: {'joints' [J, 3], 'bones' [b, 2], 'conn' [J]}, or None if the decode failed
# - outputs['skinning']: {'bone_joints' [Nb, 2], 'vertex_weights' [V, Nb], ...}, or None
# - outputs['labels']:   {'labels' [J], 'topk' [J][k], 'scores' [J, k]}, or None
# plus the intermediates outputs['sparse_structure'] and outputs['slat'], keyed 'surface' / 'rig'.

mesh = outputs['mesh'][0]
skeleton = outputs['skeleton'][0]
skinning = outputs['skinning'][0]
labels = outputs['labels'][0]
print(f"surface voxels {len(outputs['sparse_structure']['surface'])}, "
      f"rig voxels {len(outputs['sparse_structure']['rig'])}, "
      f"mesh {mesh.vertices.shape[0]} verts / {mesh.faces.shape[0]} faces")
if skeleton is None:
    print('Skeleton decode produced nothing usable.')
else:
    print(f"skeleton {len(skeleton['joints'])} joints / {len(skeleton['bones'])} bones")


def skeleton_mesh(skeleton, joint_colors=None):
    """skeleton_to_renderable_mesh draws joint 0 as the root, so put a root first."""
    conn = skeleton['conn']
    root = int(np.flatnonzero(conn == np.arange(len(conn)))[0])
    order = np.concatenate([[root], np.delete(np.arange(len(conn)), root)])
    new = np.empty_like(order)
    new[order] = np.arange(len(order))
    return skeleton_to_renderable_mesh(
        joints=torch.from_numpy(skeleton['joints'][order]), conns=torch.from_numpy(new[conn[order]]),
        joint_colors=None if joint_colors is None else np.asarray(joint_colors)[order], device='cuda')


# Render the outputs, all along the same camera path
render_kwargs = {'resolution': opt.resolution, 'num_frames': opt.num_frames}
videos = {}

videos['mesh'] = render_utils.render_video(mesh, **render_kwargs)['normal']
if mesh.vertex_attrs is not None:
    videos['mesh_color'] = render_utils.render_video(mesh, return_types=['color'], **render_kwargs)['color']

if skeleton is not None:
    skel_mesh = skeleton_mesh(skeleton)
    videos['skeleton'] = render_utils.render_video(skel_mesh, return_types=['color'], **render_kwargs)['color']
    # the skeleton seen through the mesh, to check that it sits inside it
    videos['skeleton_in_mesh'] = render_utils.render_blend_video(
        mesh, skel_mesh, mesh_alpha=opt.mesh_alpha, **render_kwargs)['blended']

if skinning is not None:
    sw_mesh = MeshWithSWExtractResult(
        vertices=mesh.vertices, faces=mesh.faces, vertex_sw=skinning['vertex_weights'])
    videos['skinning'] = render_utils.render_video(
        sw_mesh, return_types=['skinning_weights'], **render_kwargs)['skinning_weights']

for name, frames in videos.items():
    imageio.mimsave(os.path.join(opt.output_dir, f'sample_{name}.mp4'), frames, fps=30)
# and side by side, for a quick look
imageio.mimsave(os.path.join(opt.output_dir, 'sample_all.mp4'),
                [np.concatenate(f, axis=1) for f in zip(*videos.values())], fps=30)
print(f"Wrote {', '.join(videos)} videos to {opt.output_dir}")

if labels is not None:
    # Every joint's label (and the runners-up) as data...
    with open(os.path.join(opt.output_dir, 'labels.json'), 'w') as f:
        json.dump([{
            'joint': j,
            'parent': int(skeleton['conn'][j]),
            'position': [round(float(x), 5) for x in skeleton['joints'][j]],
            'label': labels['labels'][j],
            'topk': [{'label': l, 'score': round(float(c), 4)}
                     for l, c in zip(labels['topk'][j], labels['scores'][j])],
        } for j in range(len(labels['labels']))], f, indent=1)
    # ...and called out on four views of the skeleton inside the mesh, joints and
    # text coloured by the side the label names (blue left, red right).
    colors = [render_utils.LABEL_SIDE_COLORS[render_utils.label_side(l)] for l in labels['labels']]
    views = render_utils.render_label_views(
        mesh, skeleton_mesh(skeleton, joint_colors=colors), skeleton['joints'], labels['labels'],
        colors=colors, mesh_alpha=opt.mesh_alpha)
    sheet = np.concatenate([np.concatenate(views[:2], axis=1), np.concatenate(views[2:], axis=1)], axis=0)
    Image.fromarray(sheet).save(os.path.join(opt.output_dir, 'labels.png'))
    print(f"Labelled {len(labels['labels'])} joints "
          f"({len(set(labels['labels']))} distinct labels); wrote labels.json, labels.png")
