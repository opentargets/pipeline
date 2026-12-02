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
    """What the engine reads from a model's `model.yaml`: its renderer and its name; the renderer reads the rest.

    >>> asset = Asset.load(Path('config/huggingface/locus_to_gene'))
    >>> asset.renderer, asset.name
    ('l2g', 'L2G model')
    """

    model_config = ConfigDict(extra='ignore', use_attribute_docstrings=True)

    renderer: str
    """The renderer that generates the model's own files, by its name in `renderers()` (`l2g`)."""
    name: str
    """The model's name in commit and tag messages (`L2G model`)."""

    @classmethod
    def load(cls, path: Path) -> Asset:
        asset = cls.model_validate(yaml.safe_load((path / 'model.yaml').read_text(encoding='utf-8')))
        if asset.renderer not in renderers():
            raise HuggingfaceError(f'{path}: unknown renderer {asset.renderer!r}, known {sorted(renderers())}')
        return asset


@dataclass(frozen=True)
class Bundle:
    """A release's files, built locally before any Hub call.

    >>> bundle = Bundle.build(  # doctest: +SKIP
    ...     source='gs://open-targets-pipeline-runs/do/platform-2612-3',
    ...     files={'classifier.skops': 'etc/model/locus_to_gene_model/classifier.skops',
    ...            'metrics.json': 'etc/model/locus_to_gene_model/metrics.json'},
    ...     asset_dir=Path('config/huggingface/locus_to_gene'),
    ...     repo_id='opentargets/locus_to_gene', release='26.12', out=Path('work/huggingface/files'),
    ... )
    >>> sorted(bundle.files)  # doctest: +SKIP
    ['README.md', 'classifier.skops', 'config.json', 'metrics.json', 'requirements.txt']
    >>> bundle.message  # doctest: +SKIP
    '26.12: L2G model from do/platform-2612-3'
    """

    files: Mapping[str, Path]
    """Repo path -> the local file it is published from, copied and generated alike."""
    sources: Mapping[str, str]
    """Repo path -> the run file it was copied from; the files missing here were generated."""
    tree: RepoTree
    """The files' digests, compared with what the Hub holds."""
    name: str
    """The model's name, from its asset (`L2G model`)."""
    release: str
    """The release the files are published for (`26.12`)."""
    source: str
    """The run the model was trained in, `release_uri` (`gs://open-targets-pipeline-runs/do/platform-2612-3`)."""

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
