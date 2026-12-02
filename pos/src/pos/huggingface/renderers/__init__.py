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
    """The run and repo a model's files are rendered for; `Bundle.build` makes one for the renderer.

    >>> run = 'gs://open-targets-pipeline-runs/do/platform-2612-3'
    >>> ctx = RenderContext(
    ...     repo_id='opentargets/locus_to_gene', release='26.12', source=run,
    ...     sources={'classifier.skops': f'{run}/etc/model/locus_to_gene_model/classifier.skops'},
    ...     asset_dir=Path('config/huggingface/locus_to_gene'),
    ... )
    >>> files = renderers()['l2g'](copied, ctx)  # doctest: +SKIP
    >>> sorted(files)  # doctest: +SKIP
    ['README.md', 'config.json', 'requirements.txt']
    """

    repo_id: str
    """The repo the files are published to; the card's usage snippet loads from it."""
    release: str
    """The release (`26.12`)."""
    source: str
    """The run the model was trained in, `release_uri`."""
    sources: Mapping[str, str]
    """Repo path -> the run file it was copied from."""
    asset_dir: Path
    """The model's asset directory; the renderer reads its `model.yaml` and templates there."""


# the files copied from the run (repo path -> local path) in, the generated files (repo path -> content) out
Renderer = Callable[[Mapping[str, Path], RenderContext], dict[str, bytes]]


def renderers() -> dict[str, Renderer]:
    """The renderers by the name an asset's `model.yaml` gives.

    >>> sorted(renderers())
    ['l2g']
    """
    from pos.huggingface.renderers import l2g  # imported here: l2g imports RenderContext from this module

    return {'l2g': l2g.render}
