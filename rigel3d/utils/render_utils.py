import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import utils3d
from PIL import Image

from ..renderers import MeshRenderer
from ..representations import MeshExtractResult
from .rig_utils import label_to_text


def yaw_pitch_r_fov_to_extrinsics_intrinsics(yaws, pitchs, rs, fovs):
    is_list = isinstance(yaws, list)
    if not is_list:
        yaws = [yaws]
        pitchs = [pitchs]
    if not isinstance(rs, list):
        rs = [rs] * len(yaws)
    if not isinstance(fovs, list):
        fovs = [fovs] * len(yaws)
    extrinsics = []
    intrinsics = []
    for yaw, pitch, r, fov in zip(yaws, pitchs, rs, fovs):
        fov = torch.deg2rad(torch.tensor(float(fov))).cuda()
        yaw = torch.tensor(float(yaw)).cuda()
        pitch = torch.tensor(float(pitch)).cuda()
        orig = torch.tensor([
            torch.sin(yaw) * torch.cos(pitch),
            torch.cos(yaw) * torch.cos(pitch),
            torch.sin(pitch),
        ]).cuda() * r
        extr = utils3d.torch.extrinsics_look_at(orig, torch.tensor([0, 0, 0]).float().cuda(), torch.tensor([0, 0, 1]).float().cuda())
        intr = utils3d.torch.intrinsics_from_fov_xy(fov, fov)
        extrinsics.append(extr)
        intrinsics.append(intr)
    if not is_list:
        extrinsics = extrinsics[0]
        intrinsics = intrinsics[0]
    return extrinsics, intrinsics


def get_renderer(sample, **kwargs):
    if isinstance(sample, MeshExtractResult):
        renderer = MeshRenderer()
        renderer.rendering_options.resolution = kwargs.get('resolution', 512)
        renderer.rendering_options.near = kwargs.get('near', 1)
        renderer.rendering_options.far = kwargs.get('far', 100)
        renderer.rendering_options.ssaa = kwargs.get('ssaa', 4)
    else:
        raise ValueError(f'Unsupported sample type: {type(sample)}')
    return renderer


def render_frames(sample, extrinsics, intrinsics, options={}, verbose=True, return_types=None, **kwargs):
    """
    ``return_types`` picks the mesh images to return (any 3-channel type
    ``MeshRenderer.render`` knows: 'normal', 'color', 'skinning_weights', ...),
    defaulting to just 'normal'.
    """
    renderer = get_renderer(sample, **options)
    rets = {}
    types = list(return_types or ['normal'])
    for extr, intr in tqdm(zip(extrinsics, intrinsics), total=len(extrinsics), desc='Rendering', disable=not verbose):
        res = renderer.render(sample, extr, intr, return_types=types)
        for t in types:
            img = res[t].detach().cpu().numpy()
            img = img[0] if img.ndim == 4 else img.transpose(1, 2, 0)   # empty-mesh fallback is [1, H, W, 3]
            rets.setdefault(t, []).append(np.clip(img * 255, 0, 255).astype(np.uint8))
    return rets


def render_video(sample, resolution=512, bg_color=(0, 0, 0), num_frames=300, r=2, fov=40, **kwargs):
    yaws = torch.linspace(0, 2 * 3.1415, num_frames)
    pitch = 0.25 + 0.5 * torch.sin(torch.linspace(0, 2 * 3.1415, num_frames))
    yaws = yaws.tolist()
    pitch = pitch.tolist()
    extrinsics, intrinsics = yaw_pitch_r_fov_to_extrinsics_intrinsics(yaws, pitch, r, fov)
    return render_frames(sample, extrinsics, intrinsics, {'resolution': resolution, 'bg_color': bg_color}, **kwargs)


def render_blend_frames(mesh, skeleton, extrinsics, intrinsics, mesh_alpha=0.4, options={},
                        mesh_type='normal', verbose=True, **kwargs):
    """
    The skeleton seen through a translucent mesh.
    """
    resolution = options.get('resolution', 512)
    ssaa = options.get('ssaa', 4)
    renderer = get_renderer(mesh, **{**options, 'resolution': resolution * ssaa, 'ssaa': 1})
    bg = torch.tensor(options.get('bg_color', (0, 0, 0)), dtype=torch.float32, device='cuda').view(3, 1, 1)
    has_skeleton = skeleton is not None and skeleton.faces.shape[0] > 0
    rets = {'blended': []}
    for extr, intr in tqdm(zip(extrinsics, intrinsics), desc='Rendering', disable=not verbose,
                           total=len(extrinsics)):
        if mesh.vertices.shape[0] == 0 or mesh.faces.shape[0] == 0:
            mesh_color = torch.zeros(3, resolution * ssaa, resolution * ssaa, device='cuda')
            mesh_depth = torch.zeros(resolution * ssaa, resolution * ssaa, device='cuda')
        else:
            res = renderer.render(mesh, extr, intr, return_types=[mesh_type, 'depth'])
            mesh_color, mesh_depth = res[mesh_type], res['depth']
        mesh_exists = mesh_depth > 0

        under = bg.expand_as(mesh_color)
        if has_skeleton:
            res = renderer.render(skeleton, extr, intr, return_types=['color', 'depth'])
            skel_color, skel_depth = res['color'], res['depth']
            skel_exists = skel_depth > 0
            under = torch.where(skel_exists, skel_color, under)
        final = torch.where(mesh_exists, mesh_alpha * mesh_color + (1 - mesh_alpha) * under, under)
        if has_skeleton:
            skel_front = skel_exists & (~mesh_exists | (skel_depth < mesh_depth))
            final = torch.where(skel_front, skel_color, final)

        if ssaa > 1:
            final = F.avg_pool2d(final[None], ssaa)[0]
        rets['blended'].append(np.clip(final.detach().cpu().numpy().transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8))
    return rets


def render_blend_video(mesh, skeleton, mesh_alpha=0.4, resolution=512, bg_color=(0, 0, 0), num_frames=300, r=2, fov=40, **kwargs):
    """``render_video``'s camera path through ``render_blend_frames``."""
    yaws = torch.linspace(0, 2 * 3.1415, num_frames)
    pitch = 0.25 + 0.5 * torch.sin(torch.linspace(0, 2 * 3.1415, num_frames))
    yaws = yaws.tolist()
    pitch = pitch.tolist()
    extrinsics, intrinsics = yaw_pitch_r_fov_to_extrinsics_intrinsics(yaws, pitch, r, fov)
    return render_blend_frames(mesh, skeleton, extrinsics, intrinsics, mesh_alpha, {'resolution': resolution, 'bg_color': bg_color}, **kwargs)


# Text/joint colours of a label by the side it names: left, right, neither.
LABEL_SIDE_COLORS = {'left': (80, 150, 255), 'right': (255, 95, 70), 'center': (225, 225, 225)}


def label_side(label: str) -> str:
    """'left' | 'right' | 'center', from the words of the label's phrase."""
    words = label_to_text(label).split()
    if 'left' in words:
        return 'left'
    if 'right' in words:
        return 'right'
    return 'center'


def project_points(points, extrinsics, intrinsics, resolution):
    """
    [N, 3] world points -> ([N, 2] pixel xy, [N] camera depth) for one of
    ``yaw_pitch_r_fov_to_extrinsics_intrinsics``' cameras (OpenCV extrinsics,
    normalised intrinsics, y down).
    """
    pts = torch.as_tensor(np.asarray(points), dtype=torch.float32, device=extrinsics.device)
    cam = pts @ extrinsics[:3, :3].T + extrinsics[:3, 3]
    uv = cam @ intrinsics.T
    uv = uv[:, :2] / uv[:, 2:3]
    return (uv * resolution).cpu().numpy(), cam[:, 2].cpu().numpy()


def _label_font(size):
    from PIL import ImageFont
    try:
        from matplotlib import font_manager
        return ImageFont.truetype(font_manager.findfont('DejaVu Sans'), size)
    except Exception:
        return ImageFont.load_default(size)


def _spread(desired, spacing, lo, hi):
    """Positions as close to ``desired`` (sorted) as a minimum ``spacing`` allows, within [lo, hi]."""
    y = list(desired)
    for i in range(len(y)):
        y[i] = max(y[i], lo if i == 0 else y[i - 1] + spacing)
    for i in reversed(range(len(y))):
        y[i] = min(y[i], hi if i == len(y) - 1 else y[i + 1] - spacing)
    return [max(v, lo) for v in y]


def draw_label_callouts(image, points_2d, texts, colors, margin=280, font_size=13):
    """
    ``image`` [H, W, 3] uint8 widened by ``margin`` on both sides, each point's
    text written in the margin on its side of the image and joined to the point
    by a leader line.

    Within a column the texts keep the vertical order of their points and are
    pushed apart only as far as their line height needs, so leader lines stay
    short and rarely cross. A column with more texts than fit at
    ``font_size`` gets a smaller font, down to 8 px.
    """
    from PIL import ImageDraw
    H, W = image.shape[:2]
    canvas = Image.new('RGB', (W + 2 * margin, H), (0, 0, 0))
    canvas.paste(Image.fromarray(image), (margin, 0))
    draw = ImageDraw.Draw(canvas)
    pts = np.asarray(points_2d, dtype=np.float64)
    for side in ('left', 'right'):
        idx = [i for i in range(len(texts)) if (pts[i, 0] < W / 2) == (side == 'left')]
        if not idx:
            continue
        idx.sort(key=lambda i: pts[i, 1])
        size = int(max(8, min(font_size, (H - 8) / len(idx) - 2)))
        font = _label_font(size)
        ys = _spread([pts[i, 1] for i in idx], size + 2, size / 2 + 2, H - size / 2 - 2)
        for i, y in zip(idx, ys):
            px, py = pts[i, 0] + margin, pts[i, 1]
            color = tuple(int(c) for c in colors[i])
            if side == 'left':
                end = margin - 6
                draw.text((end - 4, y), texts[i], fill=color, font=font, anchor='rm')
            else:
                end = margin + W + 6
                draw.text((end + 4, y), texts[i], fill=color, font=font, anchor='lm')
            draw.line([(px, py), (end, y)], fill=color, width=1)
            draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill=color)
    return np.asarray(canvas)


def render_label_views(mesh, skeleton, joints, labels, colors=None, resolution=768,
                       mesh_alpha=0.3, num_views=4, pitch=0.25, r=2, fov=40,
                       margin=280, font_size=13, mesh_type='normal', verbose=False):
    """
    ``num_views`` evenly spaced views of the skeleton inside the translucent mesh
    (``render_blend_frames``), each with every joint's label called out in the
    margins. Returns the list of [H, W + 2 * margin, 3] images.

    Args:
        skeleton: the renderable skeleton mesh (``skeleton_to_renderable_mesh``).
        joints: [J, 3] the joints the labels belong to, in the render frame.
        labels: [J] str.
        colors: [J, 3] 0-255 per label; default by side (``LABEL_SIDE_COLORS``).
    """
    if colors is None:
        colors = [LABEL_SIDE_COLORS[label_side(l)] for l in labels]
    yaws = [2 * np.pi * i / num_views for i in range(num_views)]
    extrinsics, intrinsics = yaw_pitch_r_fov_to_extrinsics_intrinsics(yaws, [pitch] * num_views, r, fov)
    images = render_blend_frames(mesh, skeleton, extrinsics, intrinsics, mesh_alpha,
                                 {'resolution': resolution}, mesh_type=mesh_type, verbose=verbose)['blended']
    out = []
    for image, extr, intr in zip(images, extrinsics, intrinsics):
        pts, _ = project_points(joints, extr, intr, resolution)
        out.append(draw_label_callouts(image, pts, labels, colors, margin, font_size))
    return out
