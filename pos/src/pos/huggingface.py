"""Publishing a run's L2G model to the Hugging Face Hub: assets, files, versions and refs.

`huggingface_publish` builds the files, decides what the repo needs and writes a plan;
`huggingface_release` carries the plan out on the base branch. The plan is the only state
passed between them.
"""

import hashlib
import json
import re
import shutil
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TypeVar

import yaml
from huggingface_hub import (
    CommitOperationAdd,
    CommitOperationDelete,
    EvalResult,
    HfApi,
    ModelCard,
    ModelCardData,
)
from huggingface_hub.errors import HfHubHTTPError
from huggingface_hub.hf_api import RepoFile
from loguru import logger
from otter.storage.synchronous.handle import StorageHandle
from otter.util.errors import OtterError
from pydantic import BaseModel

# files every repo keeps that a release does not write
KEPT = frozenset({'.gitattributes'})
RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
RETRIES = 4
PLAN = 'plan.json'

T = TypeVar('T')


class HuggingfaceError(OtterError):
    """A Hub repo or a run is not in the state publishing needs."""


class ModelAsset(BaseModel):
    """The facts a model card and config.json state, from `config/huggingface/<model>/model.yaml`."""

    card_template: str
    license: str
    tags: list[str]
    # metrics.json key, model-index type, label
    metrics: list[tuple[str, str, str]]
    model_index_metrics: int
    config: dict[str, Any]
    requirements: dict[str, str | None]

    @classmethod
    def load(cls, path: Path) -> 'ModelAsset':
        return cls.model_validate(yaml.safe_load((path / 'model.yaml').read_text()))


@dataclass(frozen=True)
class Digest:
    """What the Hub reports for a file: the LFS sha256, and the git blob id of a file stored in git."""

    sha256: str
    blob_id: str

    @classmethod
    def of(cls, data: bytes) -> 'Digest':
        blob = hashlib.sha1(f'blob {len(data)}\0'.encode() + data, usedforsecurity=False).hexdigest()
        return cls(sha256=hashlib.sha256(data).hexdigest(), blob_id=blob)


@dataclass
class Plan:
    """What `huggingface_publish` decided, for `huggingface_release` to carry out.

    action: `publish` (a branch holds new files), `tag` (the base branch already holds them,
    untagged) or `noop` (the base branch holds them and a tag of the release points at it).
    """

    repo_id: str
    release: str
    base_branch: str
    base_sha: str
    action: Literal['publish', 'tag', 'noop']
    version: str | None
    message: str
    files: dict[str, dict[str, str]]
    tagged_commit: str | None = None
    sources: dict[str, str] = field(default_factory=dict)

    def digests(self) -> dict[str, Digest]:
        return {name: Digest(**d) for name, d in self.files.items()}

    def save(self, directory: Path) -> None:
        (directory / PLAN).write_text(json.dumps(asdict(self), indent=2) + '\n')

    @classmethod
    def load(cls, directory: Path) -> 'Plan':
        path = directory / PLAN
        if not path.exists():
            raise HuggingfaceError(f'no {PLAN} in {directory}: run huggingface_publish first')
        return cls(**json.loads(path.read_text()))


def release_pattern(release: str) -> re.Pattern[str]:
    """Tags and branches of a release: `26.12`, `26.12.1`, ...; never `26.1` for release `26.12`."""
    return re.compile(rf'^{re.escape(release)}(?:\.(?P<patch>\d+))?$')


def next_version(release: str, refs: list[str]) -> str:
    """`release` if no ref of the release exists, else `release.<highest patch + 1>`."""
    pattern = release_pattern(release)
    patches = [int(m['patch'] or 0) for r in refs if (m := pattern.fullmatch(r))]
    return f'{release}.{max(patches) + 1}' if patches else release


def workdir(work_path: Path, repo_id: str, release: str) -> Path:
    """Where the step keeps a release's files and plan."""
    return Path(work_path) / 'huggingface' / repo_id.replace('/', '--') / release


def run_name(source: str) -> str:
    """`gs://bucket/do/platform-2612-3` -> `do/platform-2612-3`."""
    return '/'.join(source.rstrip('/').rsplit('/', 2)[-2:])


def matches(tree: Mapping[str, Digest | None], expected: Mapping[str, Digest]) -> bool:
    """Whether a Hub tree holds exactly the expected files, `.gitattributes` aside.

    A tree entry is `None` when the Hub reports no LFS sha256, so it is compared by blob id.
    """
    names = set(tree) - KEPT
    if names != set(expected):
        return False
    return all(_same(tree[n], expected[n]) for n in names)


def _same(found: Digest | None, expected: Digest) -> bool:
    return found is not None and (found.sha256 == expected.sha256 or found.blob_id == expected.blob_id)


class Hub:
    """The Hub calls publishing makes, each retried on rate limits and server errors."""

    def __init__(self, api: HfApi | None = None, sleep: Callable[[float], None] = time.sleep) -> None:
        self.api = api or HfApi()
        self._sleep = sleep

    def _call(self, what: str, fn: Callable[[], T]) -> T:
        for attempt in range(RETRIES):
            try:
                return fn()
            except HfHubHTTPError as e:
                status = e.response.status_code if e.response is not None else None
                if status not in RETRY_STATUS or attempt == RETRIES - 1:
                    raise
                wait = 2.0 ** (attempt + 1)
                logger.warning(f'{what}: HTTP {status}, retrying in {wait:.0f}s')
                self._sleep(wait)
        raise AssertionError('unreachable')

    def identity(self) -> str:
        return self._call('whoami', self.api.whoami)['name']

    def refs(self, repo_id: str) -> tuple[dict[str, str], list[str]]:
        """Branches (name -> head) and tag names."""
        refs = self._call('list refs', lambda: self.api.list_repo_refs(repo_id))
        return {b.name: b.target_commit for b in refs.branches}, [t.name for t in refs.tags]

    def peel(self, repo_id: str, revision: str) -> str:
        """The commit a branch or tag (annotated or not) points at."""
        return self._call(f'resolve {revision}', lambda: self.api.list_repo_commits(repo_id, revision=revision))[
            0
        ].commit_id

    def tree(self, repo_id: str, revision: str) -> dict[str, Digest | None]:
        entries = self._call(
            f'list files at {revision}', lambda: list(self.api.list_repo_tree(repo_id, revision=revision))
        )
        return {
            e.path: Digest(sha256=e.lfs.sha256 if e.lfs else '', blob_id=e.blob_id)
            for e in entries
            if isinstance(e, RepoFile)
        }

    def create_branch(self, repo_id: str, branch: str, revision: str) -> None:
        self._call(f'create branch {branch}', lambda: self.api.create_branch(repo_id, branch=branch, revision=revision))

    def delete_branch(self, repo_id: str, branch: str) -> None:
        self._call(f'delete branch {branch}', lambda: self.api.delete_branch(repo_id, branch=branch))

    def commit(
        self, repo_id: str, revision: str, parent: str, files: Mapping[str, Path], drop: list[str], message: str,
        description: str,
    ) -> str:
        """One commit on `revision` that adds `files` and deletes `drop`; fails if `revision` moved off `parent`."""
        ops: list[Any] = [CommitOperationAdd(path_in_repo=n, path_or_fileobj=str(p)) for n, p in sorted(files.items())]
        ops += [CommitOperationDelete(path_in_repo=n) for n in sorted(drop)]
        info = self._call(
            f'commit to {revision}',
            lambda: self.api.create_commit(
                repo_id, operations=ops, commit_message=message, commit_description=description,
                revision=revision, parent_commit=parent,
            ),
        )
        return info.oid

    def tag(self, repo_id: str, tag: str, revision: str, message: str) -> None:
        self._call(f'tag {tag}', lambda: self.api.create_tag(repo_id, tag=tag, revision=revision, tag_message=message))


def build(
    source: str, files: Mapping[str, str], asset_dir: Path, repo_id: str, product: str, release: str, out: Path
) -> tuple[dict[str, Path], dict[str, str]]:
    """Copy the run's files and render config.json, requirements.txt and README.md into `out`.

    Returns the files (repo path -> local path) and the source URI of each copied file.
    Everything is checked before anything is written to the Hub.
    """
    source = source.rstrip('/')
    asset = ModelAsset.load(asset_dir)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    built: dict[str, Path] = {}
    sources: dict[str, str] = {}
    for name, rel in files.items():
        uri = _one_file(f'{source}/{rel}', name)
        data, _ = StorageHandle(uri).read()
        (out / name).write_bytes(data)
        built[name], sources[name] = out / name, uri

    for required in ('metrics.json', 'classifier.skops'):
        if required not in built:
            raise HuggingfaceError(f'files: must include {required}')
    metrics = json.loads(built['metrics.json'].read_text())
    features = metrics['features']
    if missing := [f for f in features if f not in metrics['featureMissingness']]:
        raise HuggingfaceError(f'metrics.json: no missingness for {missing}')
    mtime = StorageHandle(sources['classifier.skops']).stat().mtime
    if mtime is None:
        raise HuggingfaceError(f'{sources["classifier.skops"]}: no modification time')
    trained_on = datetime.fromtimestamp(mtime, UTC).strftime('%Y-%m-%d')

    config = {
        'task': 'tabular-classification',
        'features': features,
        **{k: asset.config[k] for k in ('label', 'id_columns', 'preprocessing', 'score_threshold', 'shap')},
        'requirements': {k: v for k, v in asset.requirements.items() if v is not None},
        'source': {'run': source, 'trained_on': trained_on},
    }
    built['config.json'] = out / 'config.json'
    built['config.json'].write_text(json.dumps(config, indent=2) + '\n')
    built['requirements.txt'] = out / 'requirements.txt'
    pins = (f'{k}=={v}' if v else k for k, v in asset.requirements.items())
    built['requirements.txt'].write_text(''.join(f'{pin}\n' for pin in pins))

    held_out = metrics['heldOut']
    card_data = ModelCardData(
        language='en',
        license=asset.license,
        library_name='sklearn',
        pipeline_tag='tabular-classification',
        tags=asset.tags,
        model_name=repo_id.rsplit('/', maxsplit=1)[-1],
        eval_results=[
            EvalResult(
                task_type='tabular-classification', task_name='Locus-to-gene prioritisation',
                dataset_type='open-targets-l2g-held-out', dataset_name=f'L2G held-out split ({run_name(source)})',
                metric_type=kind, metric_name=label, metric_value=round(held_out[key], 4),
            )
            for key, kind, label in asset.metrics[: asset.model_index_metrics]
        ],
    )
    card = ModelCard.from_template(
        card_data,
        template_path=str(asset_dir / asset.card_template),
        repo_id=repo_id,
        ppp=product == 'ppp',
        release=release,
        run_uri=source,
        trained_on=trained_on,
        features=features,
        missingness=metrics['featureMissingness'],
        split=metrics['split'],
        held_out=held_out,
        held_out_unit=metrics['heldOutUnitWeighted'],
        held_out_association=metrics['heldOutPerAssociation'],
        metrics=asset.metrics,
    )
    built['README.md'] = out / 'README.md'
    built['README.md'].write_text(str(card))
    return built, sources


def _one_file(uri: str, name: str) -> str:
    """`uri` itself, or the one parquet file under it when it names a directory."""
    if Path(uri).suffix:
        return uri
    found = StorageHandle(uri).glob('*.parquet')
    if len(found) != 1:
        raise HuggingfaceError(f'{name}: expected one parquet file under {uri}, found {len(found)}')
    return found[0]


def digests(files: Mapping[str, Path]) -> dict[str, Digest]:
    return {name: Digest.of(path.read_bytes()) for name, path in files.items()}
