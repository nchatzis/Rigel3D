from . import samplers
from .base import resolve_pipeline_path
from .trellis_image_to_3d import TrellisImageTo3DPipeline
from .rigel3d_image import Rigel3DPipeline
from .rigel3d_duet_image import Rigel3DDuetPipeline


def from_pretrained(path: str):
    """
    Load a pipeline from a model folder or a Hugging Face model hub.

    Args:
        path: The path to the model: a local folder with a pipeline.json, or a Hugging
            Face repo, as ``owner/repo`` or ``owner/repo/pipeline-folder``.
    """
    import os
    import json
    path = resolve_pipeline_path(path)
    with open(os.path.join(path, 'pipeline.json'), 'r') as f:
        config = json.load(f)
    return globals()[config['name']].from_pretrained(path)
