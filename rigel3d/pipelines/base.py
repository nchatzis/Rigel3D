from typing import *
import torch
import torch.nn as nn
from .. import models


def resolve_pipeline_path(path: str) -> str:
    """
    A local folder holding ``pipeline.json`` for ``path``.

    ``path`` is either such a folder already, or a Hugging Face model repo, given as
    ``owner/repo`` (pipeline at the repo root) or ``owner/repo/sub/folder`` (one of
    several pipelines in a repo). For a repo, only the pipeline's folder is
    downloaded (to the Hugging Face cache), and the local copy is returned.
    """
    import os
    if os.path.exists(os.path.join(path, 'pipeline.json')):
        return path
    from huggingface_hub import snapshot_download
    parts = path.strip('/').split('/')
    if len(parts) < 2:
        raise FileNotFoundError(f'{path} is neither a folder with a pipeline.json nor a Hugging Face repo id')
    repo_id, subfolder = '/'.join(parts[:2]), '/'.join(parts[2:])
    local = snapshot_download(repo_id, allow_patterns=[f'{subfolder}/*'] if subfolder else None)
    if subfolder:
        local = os.path.join(local, subfolder)
    if not os.path.exists(os.path.join(local, 'pipeline.json')):
        raise FileNotFoundError(f"no pipeline.json in {repo_id}{'/' + subfolder if subfolder else ''}")
    return local


class Pipeline:
    """
    A base class for pipelines.
    """
    def __init__(
        self,
        models: dict[str, nn.Module] = None,
    ):
        if models is None:
            return
        self.models = models
        for model in self.models.values():
            model.eval()

    @staticmethod
    def from_pretrained(path: str) -> "Pipeline":
        """
        Load a pretrained model from a local folder or Hugging Face repo (see
        ``resolve_pipeline_path``).
        """
        import os
        import json
        path = resolve_pipeline_path(path)
        with open(os.path.join(path, 'pipeline.json'), 'r') as f:
            args = json.load(f)['args']

        _models = {}
        for k, v in args['models'].items():
            if os.path.exists(f"{path}/{v}.json"):
                _models[k] = models.from_pretrained(f"{path}/{v}")
            else:
                # not in the folder: a Hugging Face path to a model elsewhere
                _models[k] = models.from_pretrained(v)

        new_pipeline = Pipeline(_models)
        new_pipeline._pretrained_args = args
        return new_pipeline

    @property
    def device(self) -> torch.device:
        for model in self.models.values():
            if hasattr(model, 'device'):
                return model.device
        for model in self.models.values():
            if hasattr(model, 'parameters'):
                return next(model.parameters()).device
        raise RuntimeError("No device found.")

    def to(self, device: torch.device) -> None:
        for model in self.models.values():
            model.to(device)

    def cuda(self) -> None:
        self.to(torch.device("cuda"))

    def cpu(self) -> None:
        self.to(torch.device("cpu"))
