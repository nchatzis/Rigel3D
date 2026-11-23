from typing import *

import torch

from .rigel3d_image import Rigel3DPipeline, BRANCHES


class Rigel3DDuetPipeline(Rigel3DPipeline):
    """
    Rigel3DPipeline with a ``DualSparseStructureFlowModel``, which denoises the surface and rig ss latents together at a shared timestep.
    """

    @staticmethod
    def from_pretrained(path: str) -> "Rigel3DDuetPipeline":
        pipeline = Rigel3DPipeline.from_pretrained(path)
        new_pipeline = Rigel3DDuetPipeline()
        new_pipeline.__dict__ = pipeline.__dict__
        return new_pipeline

    def sample_sparse_structure(self, *args, **kwargs):
        raise NotImplementedError(
            "Rigel3DDuetPipeline samples both branches in one pass; use sample_sparse_structures")

    def sample_sparse_structures(
        self,
        cond: dict,
        num_samples: int,
        sampler_params: Dict[str, dict],
        generators: Optional[List[torch.Generator]] = None,
        verbose: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Both branches' sparse structures from one run of the duet flow, keyed by
        branch: [N, 4] (batch, x, y, z) int coords each.

        One sampler call covers both branches, so they share its parameters: a
        rig-only override (``rig_sparse_structure_sampler_params``) cannot apply
        and is refused rather than dropped.
        """
        if sampler_params['rig'] != sampler_params['surface']:
            raise ValueError(
                "the duet SS flow samples both branches in one pass with one set of "
                "sampler params; rig_sparse_structure_sampler_params is not supported")
        flow_model = self.models['sparse_structure_flow_model']
        reso = flow_model.resolution
        shapes = {
            'surface': (flow_model.in_channels, reso, reso, reso),
            'rig': (flow_model.in_channels_skl, reso, reso, reso),
        }
        if generators is None:
            noise = {b: torch.randn(num_samples, *shapes[b]).to(self.device) for b in BRANCHES}
        else:
            assert len(generators) == num_samples
            draws = [{b: torch.randn(shapes[b], generator=g) for b in BRANCHES} for g in generators]
            noise = {b: torch.stack([d[b] for d in draws]).to(self.device) for b in BRANCHES}

        params = {**self.sparse_structure_sampler_params, **sampler_params['surface']}
        res = self.sparse_structure_sampler.sample(
            flow_model,
            noise['surface'],
            noise['rig'],
            **cond,
            **params,
            verbose=verbose
        )
        z_s = {'surface': res.samples, 'rig': res.samples_skl}
        return {b: self.decode_sparse_structure(z_s[b], b) for b in BRANCHES}
