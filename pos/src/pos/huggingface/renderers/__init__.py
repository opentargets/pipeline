"""Per-model renderers: the files a model's repo holds besides those copied from the run.

An asset's `model.yaml` names its renderer. A new model reuses a renderer when its run files and
card have the same shape, and adds one here otherwise.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RenderContext:
    """The run and repo a model's files are rendered for.

    source: the run, `release_uri`
    sources: repo file -> the run file it was copied from
    asset_dir: the model's asset directory; the renderer reads its `model.yaml`
    """

    repo_id: str
    release: str
    source: str
    sources: Mapping[str, str]
    asset_dir: Path


# the files copied from the run (repo path -> local path) in, the generated files (repo path -> content) out
Renderer = Callable[[Mapping[str, Path], RenderContext], dict[str, bytes]]


def renderers() -> dict[str, Renderer]:
    """The renderers by the name an asset's `model.yaml` gives.

    >>> sorted(renderers())
    ['l2g']
    """
    from pos.huggingface.renderers import l2g  # imported here: l2g imports RenderContext from this module

    return {'l2g': l2g.render}
