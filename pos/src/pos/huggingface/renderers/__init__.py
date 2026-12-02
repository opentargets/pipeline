"""Per-model renderers: the files a model's repo holds besides those copied from the run.

An asset's `model.yaml` names its renderer. A new model reuses a renderer when its run files and
card have the same shape, and adds one here otherwise.
"""

from pos.huggingface.renderers import l2g
from pos.huggingface.renderers.base import RenderContext, Renderer

RENDERERS: dict[str, Renderer] = {'l2g': l2g.render}

__all__ = ['RENDERERS', 'RenderContext', 'Renderer']
