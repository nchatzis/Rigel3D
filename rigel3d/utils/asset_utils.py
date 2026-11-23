"""
Pipeline outputs -> a rigged asset (mesh + armature + skinning weights + joint
labels) and the writers for it: ``write_glb`` (pure Python) and ``write_fbx``
(through Blender).

Everything is assembled in the render frame (``[-0.5, 0.5]^3``, Z-up, which is
Blender's own frame); ``write_glb`` turns it to glTF's Y-up the way TRELLIS'
``to_glb`` does, and Blender's FBX exporter does the same on its side.

The armature
------------
The skinning head scores *segments* -- one column per skeleton edge -- while an
armature deforms by *bones*, each rotating about its head. The training data
built those segments from the source rig's bones as (head, tail) joint pairs, and
labels a joint by the bone whose head lies on it, so the natural inverse is one
bone per joint, named by the joint's label, carrying the weights of the
segments it heads (``skin_utils.segment_weights_to_joints``). Leaf joints then
weigh nothing, like an artist rig's ``_End`` bones.

That merges sibling segments: every segment leaving a joint rotates with that
joint's bone. Artist rigs never need it -- a hip joint's legs start at their own
sockets, joined to it by segments that carry no weight -- but generated
skeletons often branch with several weighted segments at once (a pelvis joint
straight into both thighs and the spine). So a joint keeps its heaviest child
segment, and every other child segment that is some vertex's strongest
influence becomes a bone of its own, head at the same joint, named
``<joint>_to_<child>``. Segments that are nobody's strongest influence stay
merged; that only moves secondary weight onto their parent.

The hierarchy itself is re-rooted at the skeleton's centre by default: the
decoded tree is rooted wherever ``bones_to_conn`` started its walk, which under
the spatial joint order is the lowest joint, i.e. a foot. Segment weights do not
care -- each one just goes to whichever endpoint ends up as the parent.
"""
import json
import os
import re
import struct
import subprocess
import tempfile
from collections import deque
from typing import Dict, List, Optional

import numpy as np
import trimesh

from . import skin_utils
from . import postprocessing_utils

DEFAULT_BLENDER_PATH = 'blender'   # Blender 4.x on $PATH; override with $BLENDER_PATH
BLENDER_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'blender_scripts', 'rig_to_fbx.py')
MAX_NAME_LENGTH = 63   # Blender's bone name limit


# ------------------------------------------------------------------ hierarchy

def reroot(joints: np.ndarray, conn: np.ndarray, root: str = 'center') -> np.ndarray:
    """
    ``conn`` (``conn[j] == j`` at a root) -> a parent array with ``-1`` at the
    roots. ``root='generator'`` keeps the decoded tree's roots; ``'center'``
    re-roots every tree at its joint of least eccentricity in bone length, i.e.
    the one whose farthest joint along the skeleton is nearest -- for a
    character, somewhere along the spine.
    """
    n = len(conn)
    if root == 'generator':
        return np.where(conn == np.arange(n), -1, conn)
    assert root == 'center', root
    adj = [[] for _ in range(n)]
    for j, p in enumerate(conn):
        if p != j:
            w = float(np.linalg.norm(joints[j] - joints[p]))
            adj[j].append((p, w))
            adj[p].append((j, w))

    def walk(src):
        """distances from src over its tree, and the BFS parent of each joint"""
        dist, par = {src: 0.0}, {src: -1}
        queue = deque([src])
        while queue:
            u = queue.popleft()
            for v, w in adj[u]:
                if v not in dist:
                    dist[v], par[v] = dist[u] + w, u
                    queue.append(v)
        return dist, par

    parents = np.full(n, -2, dtype=np.int64)
    for start in range(n):
        if parents[start] != -2:
            continue
        component = list(walk(start)[0])
        center = min(component, key=lambda j: (max(walk(j)[0].values()), j))
        for j, p in walk(center)[1].items():
            parents[j] = p
    return parents


def bone_name(label: str) -> str:
    """A label phrase as a bone name: 'left fore arm' -> 'LeftForeArm'; names
    that are already one word keep their spelling."""
    words = label.split()
    name = words[0] if len(words) == 1 else ''.join(w[:1].upper() + w[1:] for w in words)
    return re.sub(r'[^0-9A-Za-z_.:\-]', '_', name) or 'Joint'


def _unique(names: List[str]) -> List[str]:
    seen, out = {}, []
    for name in names:
        name = name[:MAX_NAME_LENGTH - 4]
        k = seen.get(name, 0)
        seen[name] = k + 1
        out.append(name if k == 0 else f'{name}_{k + 1}')
    return out


def build_rig(skeleton: Dict, bone_joints: np.ndarray, segment_weights: np.ndarray,
              labels: Optional[Dict] = None, root: str = 'center') -> Dict:
    """
    Skeleton + per-segment weights ``[V, Nb]`` (``bone_joints`` [Nb, 2] the
    segments) + optional ``label_skeleton`` output -> the armature, as parallel
    per-bone lists (parents before children):

        'names'   [N]      unique bone names
        'heads'   [N, 3]   bone origins (render frame)
        'tails'   [N, 3]   bone ends, for armatures that have them
        'parents' [N]      parent bone, -1 at a root
        'weights' [V, N]   per-vertex weights, rows summing to 1
        'extras'  [N]      dict per bone: the joint index and its label + top-k
                           alternatives, or the segment a split bone carries
    """
    joints = np.asarray(skeleton['joints'], dtype=np.float32)
    J = len(joints)
    parents = reroot(joints, np.asarray(skeleton['conn']), root)
    children = [[] for _ in range(J)]
    for j, p in enumerate(parents):
        if p >= 0:
            children[p].append(j)

    # each segment keyed by its child joint under the new hierarchy
    seg_of = {}
    for b, (u, v) in enumerate(np.asarray(bone_joints)):
        c = v if parents[v] == u else u
        assert parents[c] == (u if c == v else v), f'segment ({u}, {v}) is not an edge'
        seg_of[c] = b
    mass = segment_weights.sum(axis=0)
    dominant = np.zeros(segment_weights.shape[1], dtype=bool)
    dominant[np.unique(segment_weights.argmax(axis=1))] = True

    # primary child: the heaviest segment, ties to the largest subtree
    size = np.ones(J, dtype=np.int64)
    order = _parents_first(parents)
    for j in order[::-1]:
        if parents[j] >= 0:
            size[parents[j]] += size[j]
    primary = {p: max(ch, key=lambda c: (mass[seg_of[c]], size[c])) for p, ch in enumerate(children) if ch}

    label_names = None
    if labels is not None:
        label_names = [bone_name(l) for l in labels['labels']]
    jname = (lambda j: label_names[j]) if label_names else (lambda j: f'joint_{j:03d}')

    names, heads, tails, bparents, columns, extras = [], [], [], [], [], []
    bone_of_joint = {}   # joint -> its bone
    split_child = {}     # child joint -> the split bone its segment became

    def add(name, head, tail, parent, cols, extra):
        names.append(name)
        heads.append(head)
        tails.append(tail)
        bparents.append(parent)
        columns.append(cols)
        extras.append(extra)
        return len(names) - 1

    for j in order:
        p = parents[j]
        if p < 0:
            parent_bone = -1
        elif j in split_child:
            parent_bone = split_child[j]
        else:
            parent_bone = bone_of_joint[p]
        cols = [seg_of[c] for c in children[j] if c == primary[j] or not dominant[seg_of[c]]]
        tail = joints[primary[j]] if children[j] else _leaf_tail(joints, parents, j)
        extra = {'joint': int(j)}
        if labels is not None:
            extra.update({'label': labels['labels'][j],
                          'label_topk': list(labels['topk'][j]),
                          'label_scores': [round(float(s), 4) for s in labels['scores'][j]]})
        bone_of_joint[j] = add(jname(j), joints[j], tail, parent_bone, cols, extra)
        for c in children[j]:
            if c != primary[j] and dominant[seg_of[c]]:
                split_child[c] = add(f'{jname(j)}_to_{jname(c)}', joints[j], joints[c],
                                     bone_of_joint[j], [seg_of[c]], {'segment': [int(j), int(c)]})

    weights = np.zeros((segment_weights.shape[0], len(names)), dtype=np.float32)
    for k, cols in enumerate(columns):
        if cols:
            weights[:, k] = segment_weights[:, cols].sum(axis=1)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    return {
        'names': _unique(names),
        'heads': np.asarray(heads, dtype=np.float32),
        'tails': np.asarray(tails, dtype=np.float32),
        'parents': np.asarray(bparents, dtype=np.int64),
        'weights': weights,
        'extras': extras,
        'root': root,
    }


def _parents_first(parents: np.ndarray) -> List[int]:
    children = [[] for _ in parents]
    roots = []
    for j, p in enumerate(parents):
        (roots if p < 0 else children[p]).append(j)
    order, queue = [], deque(roots)
    while queue:
        j = queue.popleft()
        order.append(j)
        queue.extend(children[j])
    return order


def _leaf_tail(joints, parents, j, min_length=0.01):
    """A leaf bone points on along its parent segment, half as long."""
    p = parents[j]
    if p < 0:
        return joints[j] + np.array([0, 0, 0.05], dtype=np.float32)
    d = joints[j] - joints[p]
    length = max(0.5 * float(np.linalg.norm(d)), min_length)
    return joints[j] + d / max(np.linalg.norm(d), 1e-8) * length


# ----------------------------------------------------------------------- mesh

def build_mesh(mesh, mesh_dense=None, texture_size: int = 1024) -> Dict:
    """
    A ``MeshExtractResult`` -> numpy mesh arrays for export.

    With ``texture_size > 0`` the mesh is UV-unwrapped (xatlas, which splits
    vertices along the seams) and its colour baked into a texture from
    ``mesh_dense`` -- the decoder's own mesh, whose ~300k vertex colours hold
    far more detail than a decimated mesh's few thousand can; without it, from
    the mesh's own colours. With ``texture_size == 0`` the colours stay per
    vertex.

    Returns 'vertices' [V', 3], 'faces' [F, 3], 'normals' [V', 3], 'uvs' [V', 2]
    or None (OpenGL convention, v up), 'texture' [S, S, 3] uint8 or None,
    'colors' [V', 3] or None, and 'vmapping' [V'], the input vertex each output
    vertex copies -- per-vertex data such as the skinning weights follows as
    ``data[vmapping]``.
    """
    vertices = mesh.vertices.detach().float().cpu().numpy()
    faces = mesh.faces.detach().cpu().numpy().astype(np.int64)
    attrs = None if mesh.vertex_attrs is None else mesh.vertex_attrs.detach().float().cpu().numpy()
    # smooth normals from the unsplit mesh, so UV seams do not show in the shading
    normals = trimesh.Trimesh(vertices=vertices, faces=faces, process=False).vertex_normals
    out = {'uvs': None, 'texture': None, 'colors': None}
    if texture_size > 0 and attrs is not None:
        v_split, f_split, uvs, vmapping = postprocessing_utils.parametrize_mesh(vertices, faces)
        src = mesh_dense if mesh_dense is not None else mesh
        out['texture'] = postprocessing_utils.bake_vertex_colors_to_texture(
            src.vertices.detach().float().cpu().numpy(), src.faces.detach().cpu().numpy(),
            np.clip(src.vertex_attrs[:, :3].detach().float().cpu().numpy(), 0, 1),
            v_split, f_split, uvs, texture_size=texture_size)
        out['uvs'] = uvs.astype(np.float32)
        vertices, faces = v_split, f_split.astype(np.int64)
    else:
        vmapping = np.arange(len(vertices))
        if attrs is not None:
            out['colors'] = np.clip(attrs[:, :3], 0, 1)
    out.update({
        'vertices': vertices.astype(np.float32),
        'faces': faces,
        'normals': np.asarray(normals, dtype=np.float32)[vmapping],
        'vmapping': np.asarray(vmapping, dtype=np.int64),
    })
    return out


def build_asset(mesh, skeleton: Dict, skinning: Dict, labels: Optional[Dict] = None,
                mesh_dense=None, texture_size: int = 1024, root: str = 'center',
                smooth_iterations: int = 10, smooth_alpha: float = 0.5,
                max_influences: int = 4) -> Dict:
    faces = mesh.faces.detach().cpu().numpy()
    seg_w = skinning['vertex_weights'].detach().float().cpu().numpy()
    seg_w = skin_utils.smooth_skin_weights_on_mesh(faces, seg_w, smooth_iterations, smooth_alpha)
    rig = build_rig(skeleton, skinning['bone_joints'].cpu().numpy(), seg_w, labels, root)
    m = build_mesh(mesh, mesh_dense, texture_size)
    skin_index, skin_weight = skin_utils.limit_influences(rig['weights'][m['vmapping']], max_influences)
    return {'mesh': m, 'rig': rig, 'skin_index': skin_index, 'skin_weight': skin_weight}


def rigged_asset_from_image(pipeline, image, seed: int = 1, labels: Optional[List[str]] = None,
                            labeling: bool = True, mesh_params: dict = {}, texture_size: int = 1024,
                            root: str = 'center', smooth_iterations: int = 10,
                            max_influences: int = 4, **run_kwargs) -> Dict:
    """
    ``Rigel3DPipeline.run`` with the mesh postprocessed before skinning, then
    ``build_asset`` on its sample -- what the export scripts call. Returns the
    asset, with the pipeline's outputs under ``'outputs'``; raises if the sample
    has no skeleton or no weights to rig with.
    """
    outputs = pipeline.run(image, seed=seed, labels=labels, labeling=labeling,
                           mesh_postprocess=True, mesh_params=mesh_params, **run_kwargs)
    mesh, skeleton, skinning = outputs['mesh'][0], outputs['skeleton'][0], outputs['skinning'][0]
    if skeleton is None or skinning is None:
        raise RuntimeError('the skeleton decode produced nothing usable; try another --seed')
    asset = build_asset(mesh, skeleton, skinning, outputs['labels'][0],
                        mesh_dense=outputs['mesh_dense'][0], texture_size=texture_size, root=root,
                        smooth_iterations=smooth_iterations, max_influences=max_influences)
    asset['outputs'] = outputs
    return asset


def describe(asset: Dict) -> str:
    m, rig = asset['mesh'], asset['rig']
    split = sum('segment' in e for e in rig['extras'])
    roots = [rig['names'][k] for k in np.flatnonzero(rig['parents'] < 0)]
    return (f"mesh {len(m['vertices'])} verts / {len(m['faces'])} faces, "
            f"{'%d^2 texture' % m['texture'].shape[0] if m['texture'] is not None else 'vertex colours'}; "
            f"{len(rig['names'])} bones ({split} split off a branching joint), rooted at {', '.join(roots)}")



# render frame (Z-up) -> glTF (Y-up): (x, y, z) -> (x, z, -y), as TRELLIS' to_glb
_TO_GLTF = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float32)


def write_glb(path: str, asset: Dict) -> None:
    """
    The asset as a binary glTF 2.0: one skinned mesh (POSITION, NORMAL,
    TEXCOORD_0 + an embedded PNG or COLOR_0, JOINTS_0/WEIGHTS_0), one node per
    bone under an ``Armature`` node, the bones posed by translation only so the
    bind pose is the rest pose. A bone's label and its top-k alternatives go in
    the node's ``extras``, which Blender's importer turns into custom properties.
    """
    m, rig = asset['mesh'], asset['rig']
    nbones = len(rig['names'])
    blob = bytearray()
    buffer_views, accessors = [], []

    def view(data: bytes, target=None) -> int:
        while len(blob) % 4:
            blob.append(0)
        buffer_views.append({'buffer': 0, 'byteOffset': len(blob), 'byteLength': len(data),
                             **({'target': target} if target else {})})
        blob.extend(data)
        return len(buffer_views) - 1

    def accessor(array: np.ndarray, gltf_type: str, component: int, target=None,
                 normalized=False, minmax=False) -> int:
        acc = {'bufferView': view(np.ascontiguousarray(array).tobytes(), target),
               'componentType': component, 'count': int(array.shape[0]), 'type': gltf_type}
        if normalized:
            acc['normalized'] = True
        if minmax:
            acc['min'] = array.min(axis=0).tolist()
            acc['max'] = array.max(axis=0).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    FLOAT, UBYTE, USHORT, UINT = 5126, 5121, 5123, 5125
    ARRAY, ELEMENTS = 34962, 34963
    attributes = {
        'POSITION': accessor((m['vertices'] @ _TO_GLTF).astype(np.float32), 'VEC3', FLOAT, ARRAY, minmax=True),
        'NORMAL': accessor((m['normals'] @ _TO_GLTF).astype(np.float32), 'VEC3', FLOAT, ARRAY),
    }
    material = {'name': 'material', 'doubleSided': False,
                'pbrMetallicRoughness': {'baseColorFactor': [1, 1, 1, 1], 'metallicFactor': 0.0, 'roughnessFactor': 1.0}}
    extra = {}
    if m['uvs'] is not None:
        # glTF puts the UV origin at the image's top-left
        uvs = np.stack([m['uvs'][:, 0], 1 - m['uvs'][:, 1]], axis=1).astype(np.float32)
        attributes['TEXCOORD_0'] = accessor(uvs, 'VEC2', FLOAT, ARRAY)
        png = _png_bytes(m['texture'])
        extra['images'] = [{'bufferView': view(png), 'mimeType': 'image/png'}]
        extra['samplers'] = [{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 33071, 'wrapT': 33071}]
        extra['textures'] = [{'source': 0, 'sampler': 0}]
        material['pbrMetallicRoughness']['baseColorTexture'] = {'index': 0}
    elif m['colors'] is not None:
        attributes['COLOR_0'] = accessor(m['colors'].astype(np.float32), 'VEC3', FLOAT, ARRAY)

    joint_type = UBYTE if nbones <= 256 else USHORT
    attributes['JOINTS_0'] = accessor(
        _pad4(asset['skin_index']).astype(np.uint8 if joint_type == UBYTE else np.uint16), 'VEC4', joint_type, ARRAY)
    attributes['WEIGHTS_0'] = accessor(_pad4(asset['skin_weight']).astype(np.float32), 'VEC4', FLOAT, ARRAY)
    indices = accessor(m['faces'].reshape(-1).astype(np.uint32), 'SCALAR', UINT, ELEMENTS)

    # nodes: 0 the mesh, 1..N the bones, N+1 the armature
    heads = rig['heads'] @ _TO_GLTF
    bone_nodes = []
    for k in range(nbones):
        p = rig['parents'][k]
        node = {'name': rig['names'][k],
                'translation': (heads[k] - (heads[p] if p >= 0 else 0)).tolist(),
                'extras': rig['extras'][k]}
        kids = [1 + c for c in range(nbones) if rig['parents'][c] == k]
        if kids:
            node['children'] = kids
        bone_nodes.append(node)
    armature = {'name': 'Armature', 'children': [1 + k for k in range(nbones) if rig['parents'][k] < 0]}
    # bind pose: bone k at its head with no rotation, so its inverse is a translation
    ibm = np.tile(np.eye(4, dtype=np.float32), (nbones, 1, 1))
    ibm[:, :3, 3] = -heads
    ibm = accessor(ibm.transpose(0, 2, 1).reshape(nbones, 16), 'MAT4', FLOAT)  # column-major

    gltf = {
        'asset': {'version': '2.0', 'generator': 'Rigel3D'},
        'scene': 0,
        'scenes': [{'nodes': [nbones + 1, 0]}],
        'nodes': [{'name': 'Character', 'mesh': 0, 'skin': 0}] + bone_nodes + [armature],
        'meshes': [{'name': 'Character', 'primitives': [
            {'attributes': attributes, 'indices': indices, 'material': 0, 'mode': 4}]}],
        'materials': [material],
        'skins': [{'name': 'Armature', 'joints': list(range(1, nbones + 1)),
                   'inverseBindMatrices': ibm, 'skeleton': nbones + 1}],
        **extra,
        'accessors': accessors,
        'bufferViews': buffer_views,
        'buffers': [{'byteLength': len(blob)}],
    }
    js = json.dumps(gltf, separators=(',', ':')).encode()
    js += b' ' * (-len(js) % 4)
    blob.extend(b'\0' * (-len(blob) % 4))
    with open(path, 'wb') as f:
        f.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(blob)))
        f.write(struct.pack('<II', len(js), 0x4E4F534A) + js)
        f.write(struct.pack('<II', len(blob), 0x004E4942) + bytes(blob))


def _pad4(a: np.ndarray) -> np.ndarray:
    return a if a.shape[1] == 4 else np.pad(a, ((0, 0), (0, 4 - a.shape[1])))


def _png_bytes(image: np.ndarray) -> bytes:
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format='PNG')
    return buf.getvalue()


def write_fbx(path: str, asset: Dict, blender_path: str = None, blend_path: str = None,
              timeout: int = 600) -> None:
    """
    The asset as FBX, built and exported by Blender (``blender_scripts/rig_to_fbx.py``
    run headless): a mesh object with its texture (embedded) or vertex colours,
    an armature of head/tail bones, one vertex group per bone, and each bone's
    label + top-k as custom properties. ``blend_path`` also saves the scene as
    a .blend. ``blender_path`` defaults to ``$BLENDER_PATH``, then ``blender``
    on ``$PATH``.
    """
    blender_path = blender_path or os.environ.get('BLENDER_PATH', DEFAULT_BLENDER_PATH)
    m, rig = asset['mesh'], asset['rig']
    with tempfile.TemporaryDirectory() as tmp:
        arrays = {
            'vertices': m['vertices'], 'faces': m['faces'], 'normals': m['normals'],
            'heads': rig['heads'], 'tails': rig['tails'], 'parents': rig['parents'],
            'skin_index': asset['skin_index'], 'skin_weight': asset['skin_weight'],
        }
        if m['uvs'] is not None:
            arrays['uvs'] = m['uvs']
            from PIL import Image
            Image.fromarray(m['texture']).save(os.path.join(tmp, 'texture.png'))
        if m['colors'] is not None:
            arrays['colors'] = m['colors']
        np.savez(os.path.join(tmp, 'asset.npz'), **arrays)
        with open(os.path.join(tmp, 'asset.json'), 'w') as f:
            json.dump({'names': rig['names'], 'extras': rig['extras']}, f)
        cmd = [blender_path, '-b', '--factory-startup', '-noaudio', '-P', BLENDER_SCRIPT, '--',
               '--input', tmp, '--output', os.path.abspath(path)]
        if blend_path:
            cmd += ['--blend', os.path.abspath(blend_path)]
        if os.path.exists(path):
            os.remove(path)   # so a failed export cannot pass for a stale file
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if res.returncode != 0 or not os.path.exists(path):
            raise RuntimeError(f'Blender FBX export failed ({res.returncode}):\n'
                               f'{res.stdout[-3000:]}\n{res.stderr[-3000:]}')
