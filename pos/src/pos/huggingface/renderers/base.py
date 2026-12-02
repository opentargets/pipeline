"""What a renderer receives and returns."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RenderContext:
    """The run and repo a model's files are rendered for.

    source: the run, `release_uri`
    sources: repo file -> the run file it was copied from
    asset_dir: the model's asset directory
    facts: the asset's `model.yaml`, without `renderer` and `name`; the renderer validates it
    """

    repo_id: str
    product: str
    release: str
    source: str
    sources: Mapping[str, str]
    asset_dir: Path
    facts: Mapping[str, Any]


# the files copied from the run (repo path -> local path) in, the generated files (repo path -> content) out
Renderer = Callable[[Mapping[str, Path], RenderContext], dict[str, bytes]]


def run_name(source: str) -> str:
    """`gs://bucket/do/platform-2612-3` -> `do/platform-2612-3`."""
    return '/'.join(source.rstrip('/').rsplit('/', 2)[-2:])
