"""The files a release puts in its repo, built in a local folder before any Hub call.

A model's asset directory holds its `model.yaml`, which names the renderer
(`pos.huggingface.renderers`) that generates the model-specific files from the run's files.
"""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml
from otter.storage.synchronous.handle import StorageHandle
from pydantic import BaseModel, ConfigDict

from pos.huggingface.errors import HuggingfaceError
from pos.huggingface.release import run_name
from pos.huggingface.renderers import RenderContext, renderers
from pos.huggingface.tree import RepoTree


class Asset(BaseModel):
    """What the engine reads from a model's `model.yaml`: its renderer and its name; the renderer reads the rest."""

    model_config = ConfigDict(extra='ignore')

    renderer: str
    name: str

    @classmethod
    def load(cls, path: Path) -> Asset:
        asset = cls.model_validate(yaml.safe_load((path / 'model.yaml').read_text(encoding='utf-8')))
        if asset.renderer not in renderers():
            raise HuggingfaceError(f'{path}: unknown renderer {asset.renderer!r}, known {sorted(renderers())}')
        return asset


@dataclass(frozen=True)
class Bundle:
    """A release's files, built locally.

    files: repo path -> local file
    sources: repo path -> the run file it was copied from; the rest were generated
    tree: the files' digests, to compare with what the Hub holds
    name: the model's name, from its asset
    release: the release (`26.12`)
    source: the run, `release_uri`
    """

    files: Mapping[str, Path]
    sources: Mapping[str, str]
    tree: RepoTree
    name: str
    release: str
    source: str

    @classmethod
    def build(
        cls, *, source: str, files: Mapping[str, str], asset_dir: Path, repo_id: str, release: str, out: Path
    ) -> Bundle:
        """Copy the run's `files` (repo path -> path under `source`) into `out` and add the rendered files.

        A path without a suffix names a directory holding one parquet file. Fails when a run file is
        missing, a directory holds other than one parquet file, or the renderer would overwrite a copied file.
        """
        source = source.rstrip('/')
        asset = Asset.load(asset_dir)
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        built: dict[str, Path] = {}
        sources: dict[str, str] = {}
        for name, rel in files.items():
            uri = _one_file(f'{source}/{rel}', name)
            data, _ = StorageHandle(uri).read()
            built[name], sources[name] = _write(out / name, data), uri

        context = RenderContext(repo_id=repo_id, release=release, source=source, sources=sources, asset_dir=asset_dir)
        for name, content in renderers()[asset.renderer](dict(built), context).items():
            if name in built:
                raise HuggingfaceError(f'renderer {asset.renderer} would overwrite {name}, copied from the run')
            built[name] = _write(out / name, content)
        return cls(
            files=built, sources=sources, tree=RepoTree.read(built), name=asset.name, release=release, source=source
        )

    @property
    def message(self) -> str:
        """The commit and tag message.

        >>> Bundle({}, {}, RepoTree({}), 'L2G model', '26.12', 'gs://runs/do/platform-2612-3').message
        '26.12: L2G model from do/platform-2612-3'
        """
        return f'{self.release}: {self.name} from {run_name(self.source)}'

    @property
    def description(self) -> str:
        """The commit description: the run, each copied file's origin and sha256, and the generated files."""
        lines = [f'{self.name} trained in pipeline run `{self.source}`.', '', 'Copied from the run:']
        for name, uri in sorted(self.sources.items()):
            lines.append(f'- `{name}` ← `{uri}` (sha256 `{self.tree.files[name].sha256[:12]}…`)')
        generated = sorted(set(self.files) - set(self.sources))
        return '\n'.join([*lines, '', 'Generated: ' + ', '.join(f'`{n}`' for n in generated) + '.'])


def _write(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _one_file(uri: str, name: str) -> str:
    """`uri` itself, or the one parquet file under it when it names a directory."""
    if Path(uri).suffix:
        return uri
    found = StorageHandle(uri).glob('*.parquet')
    if len(found) != 1:
        raise HuggingfaceError(f'{name}: expected one parquet file under {uri}, found {len(found)}')
    return found[0]
