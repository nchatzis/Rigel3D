from typing import *
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import trimesh
from PIL import Image

from .base import resolve_pipeline_path
from .trellis_image_to_3d import TrellisImageTo3DPipeline
from . import samplers
from ..modules import sparse as sp
from ..representations import MeshExtractResult
from ..utils.skeleton_postproc_utils import postprocess_bone_coords
from ..utils import postprocessing_utils
from ..utils.rig_utils import bfs_bone_order, serialise_joints, label_to_text


BRANCHES = ('surface', 'rig')


class Rigel3DPipeline(TrellisImageTo3DPipeline):
    """
    Image -> rigged mesh: geometry, skeleton and skinning weights.

    Model keys (``pipeline.json``'s ``models``):
        surface_sparse_structure_flow_model, surface_sparse_structure_decoder,
        rig_sparse_structure_flow_model, rig_sparse_structure_decoder,
        surface_slat_flow_model, rig_slat_flow_model,
        slat_decoder_mesh, skeleton_generator_model, skinning_weight_model,
        joint_label_model (optional: without it the pipeline does not label)

    Args:
        models (dict[str, nn.Module]): The models to use in the pipeline.
        sparse_structure_sampler (samplers.Sampler): Sampler for both SS flows.
        slat_sampler (samplers.Sampler): Sampler for both SLat flows.
        surface_slat_normalization (dict): mean/std of the surface SLat set.
        rig_slat_normalization (dict): mean/std of the rig SLat set.
        image_cond_model (str): The name of the image conditioning model.
        skeleton_params (dict): ``top_k``, ``temperature`` of the autoregressive
            decode, and the ``merge_tolerance`` of its postprocessing.
        skinning_params (dict): see ``DEFAULT_SKINNING_PARAMS``.
        mesh_params (dict): see ``DEFAULT_MESH_PARAMS``.
        label_params (dict): see ``DEFAULT_LABEL_PARAMS``.
        label_vocabulary (str): ``pipeline.json``-relative path of the label
            table the labeller picks from when no label list is given: a dict of
            ``texts``, their CLIP ``embeddings``, training ``counts`` and the
            prompt ``template``.
        label_text_model (str): Hugging Face id of the text encoder those
            embeddings came from, for labels a caller passes that the table does
            not hold. Loaded on first such call.
    """

    DEFAULT_SKELETON_PARAMS = {
        # Greedy decoding, and MagicArticulate's joint-merge tolerance.
        'top_k': 1,
        'temperature': 1.0,
        'merge_tolerance': 0.0025,
    }

    DEFAULT_SKINNING_PARAMS = {
        # Size of the surface sample the skinning head scores
        'num_points': 8192,
        # Anymate/MagicArticulate sparsification of the per-vertex weights.
        'weight_threshold': 1e-3,
        'weight_ratio': 0.35,
    }

    DEFAULT_MESH_PARAMS = {
        # TRELLIS' to_glb postprocessing: quadric decimation, then faces no camera sees removed and small holes filled
        'simplify': 0.95,
        'fill_holes': True,
        'fill_holes_max_hole_size': 0.04,
        'fill_holes_resolution': 1024,
        'fill_holes_num_views': 1000,
    }

    DEFAULT_LABEL_PARAMS = {
        # the joint serialisation the labeller was trained on
        'label_order': 'dfs',
        # alternatives kept per joint, best first.
        'top_k': 5,
        'vocab_min_count': 10, # for full vocab runs
    }

    def __init__(
        self,
        models: dict[str, nn.Module] = None,
        sparse_structure_sampler: samplers.Sampler = None,
        slat_sampler: samplers.Sampler = None,
        surface_slat_normalization: dict = None,
        rig_slat_normalization: dict = None,
        image_cond_model: str = None,
        skeleton_params: dict = None,
        skinning_params: dict = None,
        mesh_params: dict = None,
        label_params: dict = None,
        label_vocabulary: dict = None,
        label_text_model: str = None,
    ):
        if models is None:
            return
        super().__init__(models, sparse_structure_sampler, slat_sampler, None, image_cond_model)
        self.slat_normalization = {
            'surface': surface_slat_normalization,
            'rig': rig_slat_normalization,
        }
        self.skeleton_params = {**self.DEFAULT_SKELETON_PARAMS, **(skeleton_params or {})}
        self.skinning_params = {**self.DEFAULT_SKINNING_PARAMS, **(skinning_params or {})}
        self.mesh_params = {**self.DEFAULT_MESH_PARAMS, **(mesh_params or {})}
        self.label_params = {**self.DEFAULT_LABEL_PARAMS, **(label_params or {})}
        self.label_vocabulary = label_vocabulary
        self.label_text_model = label_text_model
        self._text_encoder = None

    @staticmethod
    def from_pretrained(path: str) -> "Rigel3DPipeline":
        """
        Load a pretrained model.

        Args:
            path (str): The path to the model: a local folder, or a Hugging Face repo as
                ``owner/repo`` or ``owner/repo/pipeline-folder``.
        """
        path = resolve_pipeline_path(path)
        pipeline = super(TrellisImageTo3DPipeline, TrellisImageTo3DPipeline).from_pretrained(path)
        new_pipeline = Rigel3DPipeline()
        new_pipeline.__dict__ = pipeline.__dict__
        args = pipeline._pretrained_args

        new_pipeline.sparse_structure_sampler = getattr(samplers, args['sparse_structure_sampler']['name'])(**args['sparse_structure_sampler']['args'])
        new_pipeline.sparse_structure_sampler_params = args['sparse_structure_sampler']['params']

        new_pipeline.slat_sampler = getattr(samplers, args['slat_sampler']['name'])(**args['slat_sampler']['args'])
        new_pipeline.slat_sampler_params = args['slat_sampler']['params']

        new_pipeline.slat_normalization = {
            'surface': args['surface_slat_normalization'],
            'rig': args['rig_slat_normalization'],
        }
        new_pipeline.skeleton_params = {**Rigel3DPipeline.DEFAULT_SKELETON_PARAMS, **args.get('skeleton_params', {})}
        new_pipeline.skinning_params = {**Rigel3DPipeline.DEFAULT_SKINNING_PARAMS, **args.get('skinning_params', {})}
        new_pipeline.mesh_params = {**Rigel3DPipeline.DEFAULT_MESH_PARAMS, **args.get('mesh_params', {})}
        new_pipeline.label_params = {**Rigel3DPipeline.DEFAULT_LABEL_PARAMS, **args.get('label_params', {})}
        new_pipeline.label_vocabulary = None
        if 'joint_label_model' in new_pipeline.models:
            # texts / embeddings / counts / template; weights_only, since it is a
            # plain dict of tensors and strings.
            vocab_file = os.path.join(path, args['label_vocabulary'])
            new_pipeline.label_vocabulary = torch.load(vocab_file, map_location='cpu', weights_only=True)
        new_pipeline.label_text_model = args.get('label_text_model')
        new_pipeline._text_encoder = None
        new_pipeline.rembg_session = None

        new_pipeline._init_image_cond_model(args['image_cond_model'])

        return new_pipeline

    # ------------------------------------------------------------ sampling

    def sample_sparse_structure(
        self,
        cond: dict,
        num_samples: int = 1,
        sampler_params: dict = {},
        branch: str = 'surface',
        generators: Optional[List[torch.Generator]] = None,
        verbose: bool = True,
    ) -> torch.Tensor:
        """
        Sample one branch's sparse structure: [N, 4] (batch, x, y, z) int coords on the 64^3 grid.

        Args:
            cond (dict): The conditioning information.
            num_samples (int): The number of samples to generate.
            sampler_params (dict): Additional parameters for the sampler.
            branch (str): 'surface' or 'rig'.
            generators (list[torch.Generator]): One CPU generator per sample to
                draw its noise from, instead of the global RNG -- see ``run_batch``.
        """
        assert branch in BRANCHES, f"branch must be one of {BRANCHES}, got {branch!r}"
        flow_model = self.models[f'{branch}_sparse_structure_flow_model']
        reso = flow_model.resolution
        shape = (flow_model.in_channels, reso, reso, reso)
        if generators is None:
            noise = torch.randn(num_samples, *shape).to(self.device)
        else:
            assert len(generators) == num_samples
            noise = torch.stack([torch.randn(shape, generator=g) for g in generators]).to(self.device)
        sampler_params = {**self.sparse_structure_sampler_params, **sampler_params}
        z_s = self.sparse_structure_sampler.sample(
            flow_model,
            noise,
            **cond,
            **sampler_params,
            verbose=verbose
        ).samples

        return self.decode_sparse_structure(z_s, branch)

    def decode_sparse_structure(self, z_s: torch.Tensor, branch: str) -> torch.Tensor:
        """
        One branch's SS latent [N, C, R, R, R] decoded to [N, 4] (batch, x, y, z) int coords on the 64^3 grid
        """
        decoder = self.models[f'{branch}_sparse_structure_decoder']
        return torch.argwhere(decoder(z_s) > 0)[:, [0, 2, 3, 4]].int()

    def sample_sparse_structures(
        self,
        cond: dict,
        num_samples: int,
        sampler_params: Dict[str, dict],
        generators: Optional[List[torch.Generator]] = None,
        verbose: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Both branches' sparse structures, keyed by branch, each from its own flow.
        ``sampler_params`` is keyed by branch too.
        """
        return {branch: self.sample_sparse_structure(
                    cond, num_samples, sampler_params[branch], branch=branch,
                    generators=generators, verbose=verbose)
                for branch in BRANCHES}

    def sample_slat(
        self,
        cond: dict,
        coords: torch.Tensor,
        sampler_params: dict = {},
        branch: str = 'surface',
        generators: Optional[List[torch.Generator]] = None,
        verbose: bool = True,
    ) -> sp.SparseTensor:
        """
        Sample one branch's structured latent on the given coords, return it raw

        Args:
            cond (dict): The conditioning information.
            coords (torch.Tensor): The coordinates of the sparse structure.
            sampler_params (dict): Additional parameters for the sampler.
            branch (str): 'surface' or 'rig'.
            generators (list[torch.Generator]): One CPU generator per sample, each
                drawing that sample's voxels' noise -- see ``run_batch``.
        """
        assert branch in BRANCHES, f"branch must be one of {BRANCHES}, got {branch!r}"
        flow_model = self.models[f'{branch}_slat_flow_model']
        if generators is None:
            feats = torch.randn(coords.shape[0], flow_model.in_channels)
        else:
            # coords come out of argwhere batch-major, so per-sample chunks in batch order line up with the rows they belong to.
            counts = torch.bincount(coords[:, 0].long(), minlength=len(generators)).tolist()
            feats = torch.cat([torch.randn(n, flow_model.in_channels, generator=g)
                               for n, g in zip(counts, generators)])
        noise = sp.SparseTensor(feats=feats.to(self.device), coords=coords)
        sampler_params = {**self.slat_sampler_params, **sampler_params}
        slat = self.slat_sampler.sample(
            flow_model,
            noise,
            **cond,
            **sampler_params,
            verbose=verbose
        ).samples

        norm = self.slat_normalization[branch]
        std = torch.tensor(norm['std'])[None].to(slat.device)
        mean = torch.tensor(norm['mean'])[None].to(slat.device)
        slat = slat * std + mean

        return slat

    # ------------------------------------------------------------ decoding

    def decode_slat(
        self,
        surface_slat: sp.SparseTensor,
        rig_slat: sp.SparseTensor,
    ) -> List[MeshExtractResult]:
        """
        The surface SLat decoded to a mesh, cross-attending to the rig SLat.
        ``losses=False`` keeps FlexiCubes out of its training path (the regulariser terms, and the tsdf state it keeps for them).

        One sample at a time.
        """
        decoder = self.models['slat_decoder_mesh']
        return [mesh for i in range(surface_slat.shape[0])
                for mesh in decoder(surface_slat[i], rig_slat[i], losses=False)]

    def postprocess_mesh(self, mesh: MeshExtractResult, mesh_params: dict = {}) -> MeshExtractResult:
        params = {**self.mesh_params, **mesh_params}
        if not mesh.success:
            return mesh
        vertices, faces = postprocessing_utils.postprocess_mesh(
            mesh.vertices.detach().float().cpu().numpy(),
            mesh.faces.detach().cpu().numpy(),
            simplify=params['simplify'] > 0,
            simplify_ratio=params['simplify'],
            fill_holes=params['fill_holes'],
            fill_holes_max_hole_size=params['fill_holes_max_hole_size'],
            fill_holes_max_hole_nbe=int(250 * np.sqrt(1 - params['simplify'])),
            fill_holes_resolution=params['fill_holes_resolution'],
            fill_holes_num_views=params['fill_holes_num_views'],
        )
        vertex_attrs = None
        if mesh.vertex_attrs is not None:
            dense = trimesh.Trimesh(
                vertices=mesh.vertices.detach().float().cpu().numpy(),
                faces=mesh.faces.detach().cpu().numpy(), process=False)
            vertex_attrs = torch.from_numpy(postprocessing_utils.barycentric_transfer_attributes(
                dense, mesh.vertex_attrs.detach().float().cpu().numpy(), vertices)).to(self.device)
        return MeshExtractResult(
            vertices=torch.from_numpy(np.ascontiguousarray(vertices)).float().to(self.device),
            faces=torch.from_numpy(np.ascontiguousarray(faces)).long().to(self.device),
            vertex_attrs=vertex_attrs, res=mesh.res)

    @torch.no_grad()
    def generate_skeleton(
        self,
        surface_slat: sp.SparseTensor,
        rig_slat: sp.SparseTensor,
        skeleton_params: dict = {},
    ) -> List[Optional[Dict[str, np.ndarray]]]:
        """
        Autoregressively decode a skeleton per batch element and postprocess it (joint merging, connectivity repair).

        Returns
        {
            'joints': [J, 3],
            'bones': [b, 2] joint-index edges,
            'conn': [J] parent array (conn[j] == j at a root),
            'bone_coords': [n, 2, 3]
        }
        """
        params = {**self.skeleton_params, **skeleton_params}
        out = self.models['skeleton_generator_model'].generate(
            {'surface_slats': surface_slat, 'rig_slats': rig_slat},
            top_k=params['top_k'],
            temperature=params['temperature'],
        )
        skeletons = []
        for bone_coor in out['pred_bones']:
            joints, bones, conn = postprocess_bone_coords(bone_coor, tolerance=params['merge_tolerance'])
            if joints is None:
                skeletons.append(None)
                continue
            skeletons.append({
                'joints': np.asarray(joints, dtype=np.float32),
                'bones': np.asarray(bones, dtype=np.int64),
                'conn': np.asarray(conn, dtype=np.int64),
                'bone_coords': bone_coor.float().cpu().numpy(),
            })
        return skeletons

    def _sample_surface_points(self, mesh: MeshExtractResult, num_points: int,
                               seed: int) -> torch.Tensor:
        """
        [num_points, 6] area-uniform surface sample with face normals
        """
        tm = trimesh.Trimesh(
            vertices=mesh.vertices.detach().float().cpu().numpy(),
            faces=mesh.faces.detach().cpu().numpy(),
            process=False,
        )
        points, face_idx = trimesh.sample.sample_surface(tm, num_points, seed=seed)
        normals = tm.face_normals[face_idx]
        return torch.from_numpy(np.concatenate([points, normals], axis=-1)).float().to(self.device)

    @staticmethod
    def _points_to_vertices(points: torch.Tensor, point_weights: torch.Tensor,
                            vertices: torch.Tensor, chunk: int = 16384) -> torch.Tensor:
        """
        Carry per-point weights onto mesh vertices by nearest sample point
        """
        out = []
        for i in range(0, vertices.shape[0], chunk):
            nn_idx = torch.cdist(vertices[i:i + chunk].float(), points.float()).argmin(dim=1)
            out.append(point_weights[nn_idx])
        return torch.cat(out, dim=0)

    @staticmethod
    def sparsify_weights(weights: torch.Tensor, threshold: float, ratio: float) -> torch.Tensor:
        """
        Anymate/MagicArticulate's sparsification: drop negligible weights, drop anything under ``ratio`` of the row's strongest bone, renormalise.
        """
        w = weights.clone()
        w[w < threshold] = 0.0
        w[w < w.max(dim=1, keepdim=True).values * ratio] = 0.0
        return w / w.sum(dim=1, keepdim=True).clamp_min(1e-10)

    @torch.no_grad()
    def predict_skinning(
        self,
        mesh: MeshExtractResult,
        skeleton: Dict[str, np.ndarray],
        surface_slat: sp.SparseTensor,
        rig_slat: sp.SparseTensor,
        seed: int = 0,
        skinning_params: dict = {},
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            mesh: the decoded mesh (render frame).
            skeleton: a ``generate_skeleton`` entry.
            surface_slat, rig_slat: this sample's SLats, batch size 1.

        Returns a dict with
            'bone_joints'   [Nb, 2] (parent, child) joint indices, the weights' column order
            'bones'         [Nb, 2, 3] their endpoints
            'points'        [P, 6] the scored surface sample (xyz + normal)
            'point_weights' [P, Nb] the head's softmax
            'vertex_weights_raw' [V, Nb] those carried onto the mesh vertices
            'vertex_weights'     [V, Nb] the same, sparsified -- what a rig is built from
        """
        params = {**self.skinning_params, **skinning_params}
        model = self.models['skinning_weight_model']

        joints = torch.from_numpy(skeleton['joints']).float()
        conn = torch.from_numpy(skeleton['conn']).long()
        bone_joints = bfs_bone_order(joints, conn)
        bones = joints[bone_joints].to(self.device)                       # [Nb, 2, 3]
        valid_mask = torch.ones(1, bones.shape[0], dtype=torch.bool, device=self.device)

        points = self._sample_surface_points(mesh, params['num_points'], seed)
        scores = model(points[None], bones[None], surface_slat, rig_slat, valid_mask)
        point_weights = F.softmax(scores.float(), dim=-1)[0]                # [P, Nb]

        raw = self._points_to_vertices(points[:, :3], point_weights, mesh.vertices)
        return {
            'bone_joints': bone_joints,
            'bones': bones.cpu(),
            'points': points,
            'point_weights': point_weights,
            'vertex_weights_raw': raw,
            'vertex_weights': self.sparsify_weights(raw, params['weight_threshold'], params['weight_ratio']),
        }

    @staticmethod
    def read_labels(path: str) -> List[str]:
        """
        Read labels, one per line.
        """
        with open(path) as f:
            lines = [line.split('#', 1)[0].strip() for line in f]
        labels = [line for line in lines if line]
        if not labels:
            raise ValueError(f'{path} holds no labels')
        return labels

    @torch.no_grad()
    def _encode_texts(self, texts: List[str]) -> torch.Tensor:
        """
        Unit-norm [len(texts), D] float16 text embeddings
        """
        if self.label_text_model is None:
            raise RuntimeError('labels outside the vocabulary need pipeline.json\'s label_text_model')
        from transformers import CLIPTextModelWithProjection, CLIPTokenizer
        def load(cls):
            # The local cache first, so an offline machine does not wait on
            # the hub's retries before falling back to it.
            try:
                return cls.from_pretrained(self.label_text_model, local_files_only=True)
            except OSError:
                return cls.from_pretrained(self.label_text_model)

        if self._text_encoder is None:
            self._text_encoder = (
                load(CLIPTokenizer),
                load(CLIPTextModelWithProjection).eval().to(self.device),
            )
        tokenizer, model = self._text_encoder
        template = self.label_vocabulary.get('template', '{}')
        tokens = tokenizer([template.format(t) for t in texts], padding='max_length', max_length=77,
                           truncation=True, return_tensors='pt').to(self.device)
        return F.normalize(model(**tokens).text_embeds.float(), dim=-1).half()

    def label_candidates(self, labels: Optional[List[str]] = None,
                         label_params: dict = {}) -> Tuple[List[str], torch.Tensor]:
        """
        (names, [K, D] embeddings) the labeller chooses among.
        """
        params = {**self.label_params, **label_params}
        vocab = self.label_vocabulary
        if labels is None:
            keep = torch.nonzero(vocab['counts'] >= params['vocab_min_count']).flatten()
            return [vocab['texts'][i] for i in keep.tolist()], vocab['embeddings'][keep].to(self.device)

        names, phrases = [], []
        for label in labels:
            phrase = label_to_text(label)
            if phrase not in phrases:
                names.append(label)
                phrases.append(phrase)
        if not hasattr(self, '_vocab_row'):
            self._vocab_row = {t: i for i, t in enumerate(vocab['texts'])}
        rows = [self._vocab_row.get(p) for p in phrases]
        emb = torch.zeros(len(phrases), vocab['embeddings'].shape[1], dtype=torch.float16, device=self.device)
        known = [i for i, r in enumerate(rows) if r is not None]
        if known:
            emb[known] = vocab['embeddings'][[rows[i] for i in known]].to(self.device)
        missing = [i for i, r in enumerate(rows) if r is None]
        if missing:
            emb[missing] = self._encode_texts([phrases[i] for i in missing])
        return names, emb

    @torch.no_grad()
    def label_skeleton(
        self,
        skeleton: Dict[str, np.ndarray],
        surface_slat: sp.SparseTensor,
        rig_slat: sp.SparseTensor,
        candidates: Tuple[List[str], torch.Tensor],
        label_params: dict = {},
    ) -> Dict[str, Any]:
        """
        A label per joint of skeleton, chosen among candidates

        Returns
            'labels' [J] str, the top-1 name per joint
            'topk'   [J][k] str, best first
            'scores' [J, k] cosine similarity of each
        """
        params = {**self.label_params, **label_params}
        names, emb = candidates
        joints = torch.from_numpy(skeleton['joints']).float()
        conn = torch.from_numpy(skeleton['conn']).long()
        order, parents = serialise_joints(joints, conn, params['label_order'])
        position = torch.empty_like(order)
        position[order] = torch.arange(len(order))

        out = self.models['joint_label_model'].generate(
            joints[order][None].to(self.device), parents[None].to(self.device),
            surface_slat, rig_slat, emb[None], top_k=params['top_k'])
        topk = out['topk'][0].cpu()[position]               # back to skeleton order
        scores = out['scores'][0].float().cpu()[position]
        topk_names = [[names[i] for i in row] for row in topk.tolist()]
        return {
            'labels': [row[0] for row in topk_names],
            'topk': topk_names,
            'scores': scores.numpy(),
        }

    @torch.no_grad()
    def run(
        self,
        image: Image.Image,
        num_samples: int = 1,
        seed: int = 42,
        sparse_structure_sampler_params: dict = {},
        slat_sampler_params: dict = {},
        rig_sparse_structure_sampler_params: dict = {},
        rig_slat_sampler_params: dict = {},
        skeleton_params: dict = {},
        skinning_params: dict = {},
        preprocess_image: bool = True,
        skinning: bool = True,
        labels: Optional[List[str]] = None,
        label_params: dict = {},
        labeling: bool = True,
        mesh_postprocess: bool = False,
        mesh_params: dict = {},
    ) -> dict:
        """
        Run the pipeline.

        Args:
            image (Image.Image): The image prompt.
            num_samples (int): The number of samples to generate.
            seed (int): The random seed.
            sparse_structure_sampler_params (dict): Overrides for both SS samplers.
            slat_sampler_params (dict): Overrides for both SLat samplers.
            rig_sparse_structure_sampler_params (dict): Overrides for the rig SS
                sampler only, on top of the shared ones -- the rig grid is ~0.1%
                occupied, and may want different guidance than the surface.
            rig_slat_sampler_params (dict): Same, for the rig SLat sampler.
            skeleton_params (dict): Overrides for ``skeleton_params``.
            skinning_params (dict): Overrides for ``skinning_params``.
            preprocess_image (bool): Whether to preprocess the image.
            skinning (bool): Whether to predict skinning weights.
            labels (list[str]): The labels to assign to the joints (see
                ``read_labels``); None picks from the whole training vocabulary.
            label_params (dict): Overrides for ``label_params``.
            labeling (bool): Whether to label the joints. Off without a
                ``joint_label_model``.
            mesh_postprocess (bool): Whether to run ``postprocess_mesh`` on the
                decoded mesh *before* skinning, so the weights are predicted on
                the mesh that gets exported rather than transferred onto it.
            mesh_params (dict): Overrides for ``mesh_params``.

        Returns a dict of per-sample lists:
            'mesh'      -- MeshExtractResult (postprocessed if ``mesh_postprocess``)
            'mesh_dense' -- the decoder's own mesh, only with ``mesh_postprocess``
            'skeleton'  -- ``generate_skeleton`` dicts (None where it failed)
            'skinning'  -- ``predict_skinning`` dicts (None where there is no skeleton)
            'labels'    -- ``label_skeleton`` dicts (None where there is no skeleton)
        plus the intermediates, 'sparse_structure' and 'slat', each keyed by branch.
        """
        if preprocess_image:
            image = self.preprocess_image(image)
        cond = self.get_cond([image])
        torch.manual_seed(seed)
        return self._run_from_cond(
            cond, num_samples, seed,
            sparse_structure_sampler_params, slat_sampler_params,
            rig_sparse_structure_sampler_params, rig_slat_sampler_params,
            skeleton_params, skinning_params, skinning,
            labels, label_params, labeling, mesh_postprocess, mesh_params,
            generators=None, strict=True, verbose=True)

    @torch.no_grad()
    def run_batch(
        self,
        images: List[Image.Image],
        seed: Union[int, List[int]] = 42,
        sparse_structure_sampler_params: dict = {},
        slat_sampler_params: dict = {},
        rig_sparse_structure_sampler_params: dict = {},
        rig_slat_sampler_params: dict = {},
        skeleton_params: dict = {},
        skinning_params: dict = {},
        preprocess_image: bool = True,
        skinning: bool = True,
        labels: Optional[List[str]] = None,
        label_params: dict = {},
        labeling: bool = True,
        mesh_postprocess: bool = False,
        mesh_params: dict = {},
        verbose: bool = False,
    ) -> dict:
        """
        One sample per image, all images through each stage together.

        Returns ``run``'s dict, lists of ``len(images)``, plus
            'status'   -- per sample, 'ok' | 'empty_surface_ss' | 'empty_rig_ss'
            'timings'  -- seconds per stage for the whole batch (CUDA-synchronised)
        and 'sparse_structure' / 'slat' cover only the surviving samples, in order.
        """
        if preprocess_image:
            images = [self.preprocess_image(im) for im in images]
        seeds = [seed] * len(images) if isinstance(seed, int) else list(seed)
        assert len(seeds) == len(images)
        generators = [torch.Generator().manual_seed(int(s)) for s in seeds]

        torch.cuda.synchronize()
        t0 = time.time()
        cond = self.get_cond(images)
        torch.cuda.synchronize()
        t_cond = time.time() - t0
        out = self._run_from_cond(
            cond, len(images), seeds,
            sparse_structure_sampler_params, slat_sampler_params,
            rig_sparse_structure_sampler_params, rig_slat_sampler_params,
            skeleton_params, skinning_params, skinning,
            labels, label_params, labeling, mesh_postprocess, mesh_params,
            generators=generators, strict=False, verbose=verbose)
        out['timings'] = {'cond': t_cond, **out['timings']}
        return out

    def _run_from_cond(
        self,
        cond: dict,
        num_samples: int,
        seed: Union[int, List[int]],
        sparse_structure_sampler_params: dict,
        slat_sampler_params: dict,
        rig_sparse_structure_sampler_params: dict,
        rig_slat_sampler_params: dict,
        skeleton_params: dict,
        skinning_params: dict,
        skinning: bool,
        labels: Optional[List[str]],
        label_params: dict,
        labeling: bool,
        mesh_postprocess: bool,
        mesh_params: dict,
        generators: Optional[List[torch.Generator]],
        strict: bool,
        verbose: bool,
    ) -> dict:
        ss_params = {
            'surface': sparse_structure_sampler_params,
            'rig': {**sparse_structure_sampler_params, **rig_sparse_structure_sampler_params},
        }
        slat_params = {
            'surface': slat_sampler_params,
            'rig': {**slat_sampler_params, **rig_slat_sampler_params},
        }
        timings = {}
        clock = [time.time()]

        def lap(name):
            torch.cuda.synchronize()
            now = time.time()
            timings[name] = now - clock[0]
            clock[0] = now

        slats = {}
        status = ['ok'] * num_samples
        coords = self.sample_sparse_structures(cond, num_samples, ss_params, generators, verbose)
        for branch in BRANCHES:
            counts = torch.bincount(coords[branch][:, 0].long(), minlength=num_samples)
            empty = torch.nonzero(counts == 0).flatten().tolist()
            if empty and strict:
                raise RuntimeError(
                    f"{branch} sparse structure decoded to an empty grid for sample(s) "
                    f"{empty}; try another seed")
            for i in empty:
                if status[i] == 'ok':
                    status[i] = f'empty_{branch}_ss'
        lap('sparse_structure')

        # Drop the samples with an empty grid on either branch
        keep = [i for i, s in enumerate(status) if s == 'ok']
        if len(keep) < num_samples:
            remap = torch.full((num_samples,), -1, dtype=torch.int32, device=self.device)
            remap[keep] = torch.arange(len(keep), dtype=torch.int32, device=self.device)
            for branch in BRANCHES:
                c = coords[branch]
                c = c[remap[c[:, 0].long()] >= 0]
                c[:, 0] = remap[c[:, 0].long()]
                coords[branch] = c
            cond = {k: v[keep] for k, v in cond.items()}
            generators = [generators[i] for i in keep]

        meshes, skeletons, skins = [None] * num_samples, [None] * num_samples, [None] * num_samples
        dense_meshes = meshes
        joint_labels = [None] * num_samples
        labeling = labeling and 'joint_label_model' in self.models
        if keep:
            for branch in BRANCHES:
                slats[branch] = self.sample_slat(
                    cond, coords[branch], slat_params[branch], branch=branch,
                    generators=generators, verbose=verbose)
            lap('slat')

            for j, m in zip(keep, self.decode_slat(slats['surface'], slats['rig'])):
                meshes[j] = m
            lap('decode_mesh')
            if mesh_postprocess:
                dense_meshes = meshes
                meshes = [None if m is None else self.postprocess_mesh(m, mesh_params) for m in meshes]
                lap('postprocess_mesh')
            for j, s in zip(keep, self.generate_skeleton(slats['surface'], slats['rig'], skeleton_params)):
                skeletons[j] = s
            lap('skeleton')

            for k, i in enumerate(keep):
                if not skinning or skeletons[i] is None or not meshes[i].success:
                    continue
                sample_seed = seed[i] if isinstance(seed, (list, tuple)) else seed + k
                skins[i] = self.predict_skinning(
                    meshes[i], skeletons[i], slats['surface'][k], slats['rig'][k],
                    seed=sample_seed, skinning_params=skinning_params)
            lap('skinning')

            if labeling:
                candidates = self.label_candidates(labels, label_params)
                for k, i in enumerate(keep):
                    if skeletons[i] is None:
                        continue
                    joint_labels[i] = self.label_skeleton(
                        skeletons[i], slats['surface'][k], slats['rig'][k],
                        candidates, label_params)
                lap('labeling')

        out = {
            'mesh': meshes,
            'skeleton': skeletons,
            'skinning': skins,
            'labels': joint_labels,
            'sparse_structure': coords,
            'slat': slats,
            'status': status,
            'timings': timings,
        }
        if mesh_postprocess:
            out['mesh_dense'] = dense_meshes
        return out

    def run_multi_image(self, *args, **kwargs):
        raise NotImplementedError("Rigel3DPipeline does not support multi-image conditioning yet.")
