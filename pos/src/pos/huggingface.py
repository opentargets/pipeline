"""Publishing a run's L2G model to the Hugging Face Hub: assets, files, versions and refs.

`huggingface_publish` gathers the repo's state, builds the files, plans what the repo needs
(`make_plan`, a pure function) and executes the plan.
"""

import hashlib
import json
import re
import shutil
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TypeVar

import httpx2
import yaml
from huggingface_hub import CommitOperationAdd, EvalResult, HfApi, ModelCard, ModelCardData
from huggingface_hub.errors import HfHubHTTPError
from huggingface_hub.hf_api import RepoFile
from loguru import logger
from otter.storage.synchronous.handle import StorageHandle
from otter.util.errors import OtterError
from pydantic import BaseModel

from pos import retry
from pos.retry import RetryPolicy, Transient

# answers the Hub (or a proxy in front of it) gives when a later attempt can succeed
TRANSIENT_STATUS = frozenset({408, 429, 500, 502, 503, 504})
TRANSIENT_NETWORK = (httpx2.TimeoutException, httpx2.ConnectError, httpx2.RemoteProtocolError)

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


@dataclass(frozen=True)
class RepoState:
    """What `gather` reads from a repo before anything is written.

    release_tags: the release's tags (`26.12`, `26.12.N`) and the commit each points at
    """

    repo_id: str
    base_branch: str
    base_sha: str
    base_tree: dict[str, 'Digest | None']
    branches: dict[str, str]
    release_tags: dict[str, str]


@dataclass(frozen=True)
class Plan:
    """What the repo needs for a release.

    action: `noop` (the base branch holds the files and a release tag points at it), `tag` (it holds
    them, untagged) or `publish` (a version branch, then the base branch, then a tag)
    purge: the release's leftover branches, deleted before anything else
    """

    action: Literal['noop', 'tag', 'publish']
    version: str
    purge: tuple[str, ...]


def release_pattern(release: str) -> re.Pattern[str]:
    """Tags and branches of a release: `26.12`, `26.12.1`, ...; never `26.1` for release `26.12`."""
    return re.compile(rf'^{re.escape(release)}(?:\.(?P<patch>\d+))?$')


def next_version(release: str, refs: list[str]) -> str:
    """`release` if no ref of the release exists, else `release.<highest patch + 1>`."""
    pattern = release_pattern(release)
    patches = [int(m['patch'] or 0) for r in refs if (m := pattern.fullmatch(r))]
    return f'{release}.{max(patches) + 1}' if patches else release


def workdir(work_path: Path, repo_id: str, release: str) -> Path:
    """Where the step builds a release's files."""
    return Path(work_path) / 'huggingface' / repo_id.replace('/', '--') / release


def run_name(source: str) -> str:
    """`gs://bucket/do/platform-2612-3` -> `do/platform-2612-3`."""
    return '/'.join(source.rstrip('/').rsplit('/', 2)[-2:])


def holds(tree: Mapping[str, Digest | None], expected: Mapping[str, Digest]) -> bool:
    """Whether a Hub tree holds every expected file with the expected content; other files pass through."""
    return all(_same(tree.get(name), digest) for name, digest in expected.items())


def _same(found: Digest | None, expected: Digest) -> bool:
    return found is not None and (found.sha256 == expected.sha256 or found.blob_id == expected.blob_id)


def make_plan(release: str, state: RepoState, expected: Mapping[str, Digest]) -> Plan:
    """Decide what the repo needs; reads nothing, writes nothing."""
    pattern = release_pattern(release)
    purge = tuple(sorted(b for b in state.branches if pattern.fullmatch(b)))
    if holds(state.base_tree, expected):
        tagged = sorted(t for t, commit in state.release_tags.items() if commit == state.base_sha)
        if tagged:
            return Plan('noop', tagged[0], purge)
        return Plan('tag', next_version(release, list(state.release_tags)), purge)
    return Plan('publish', next_version(release, list(state.release_tags)), purge)


def hub_transient(error: BaseException) -> Transient | None:
    """Which Hub errors to retry: timeouts, dropped connections, 408, 429 and 5xx; honours `Retry-After`."""
    if isinstance(error, TRANSIENT_NETWORK):
        return Transient()
    if isinstance(error, HfHubHTTPError) and error.response is not None:
        if error.response.status_code in TRANSIENT_STATUS:
            return Transient(wait=_retry_after(error.response.headers.get('Retry-After')))
    return None


def _retry_after(value: str | None) -> float | None:
    """`Retry-After` in seconds; the HTTP-date form is ignored."""
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


class Hub:
    """The Hub calls publishing makes, each retried under the policy."""

    def __init__(
        self, api: HfApi | None = None, policy: RetryPolicy | None = None, sleep: Callable[[float], None] = time.sleep
    ) -> None:
        self.api = api or HfApi()
        self.policy = policy or RetryPolicy()
        self._sleep = sleep

    def _call(self, what: str, fn: Callable[[], T]) -> T:
        return retry.call(fn, policy=self.policy, classify=hub_transient, what=what, sleep=self._sleep)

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
        # exist_ok: a retry after a lost reply finds the branch; the branch check catches a stranger's
        self._call(
            f'create branch {branch}',
            lambda: self.api.create_branch(repo_id, branch=branch, revision=revision, exist_ok=True),
        )

    def delete_branch(self, repo_id: str, branch: str) -> None:
        """Delete a branch; one already gone (a retry after a lost reply, or never created) is done."""
        try:
            self._call(f'delete branch {branch}', lambda: self.api.delete_branch(repo_id, branch=branch))
        except HfHubHTTPError as e:
            if _status(e) != 404:
                raise

    def commit(
        self, repo_id: str, revision: str, parent: str, files: Mapping[str, Path], message: str, description: str
    ) -> str:
        """One commit on `revision` that adds or overwrites `files`; fails if `revision` moved off `parent`."""
        ops = [CommitOperationAdd(path_in_repo=n, path_or_fileobj=str(p)) for n, p in sorted(files.items())]
        try:
            info = self._call(
                f'commit to {revision}',
                lambda: self.api.create_commit(
                    repo_id, operations=ops, commit_message=message, commit_description=description,
                    revision=revision, parent_commit=parent,
                ),
            )
        except HfHubHTTPError as e:
            if _status(e) != 412:
                raise
            return self._reconcile_commit(repo_id, revision, parent, files, e)
        return info.oid

    def _reconcile_commit(
        self, repo_id: str, revision: str, parent: str, files: Mapping[str, Path], error: HfHubHTTPError
    ) -> str:
        """After a 412, accept the head as ours when it sits on `parent` and holds exactly `files`.

        That is a commit whose reply was lost; anything else is someone else's change.
        """
        history = self._call(f'resolve {revision}', lambda: self.api.list_repo_commits(repo_id, revision=revision))
        head = history[0].commit_id
        on_parent = len(history) > 1 and history[1].commit_id == parent
        if on_parent and holds(self.tree(repo_id, head), digests(files)):
            logger.warning(f'commit to {revision}: reply lost, {head[:8]} on {parent[:8]} holds the files')
            return head
        raise HuggingfaceError(f'{revision} moved off {parent[:8]} to {head[:8]}: not this commit') from error

    def tag(self, repo_id: str, tag: str, revision: str, message: str) -> None:
        # exist_ok: a retry after a lost reply finds the tag; validate checks it points at `revision`
        self._call(
            f'tag {tag}',
            lambda: self.api.create_tag(repo_id, tag=tag, revision=revision, tag_message=message, exist_ok=True),
        )


def _status(error: HfHubHTTPError) -> int | None:
    return error.response.status_code if error.response is not None else None


def gather(hub: Hub, repo_id: str, base_branch: str, release: str) -> RepoState:
    """Read the repo: the base branch's commit and files, its branches, and the release's tags."""
    branches, tags = hub.refs(repo_id)
    if base_branch not in branches:
        raise HuggingfaceError(f'{repo_id} has no branch {base_branch}')
    base_sha = branches[base_branch]
    pattern = release_pattern(release)
    return RepoState(
        repo_id=repo_id,
        base_branch=base_branch,
        base_sha=base_sha,
        base_tree=hub.tree(repo_id, base_sha),
        branches=branches,
        release_tags={t: hub.peel(repo_id, t) for t in tags if pattern.fullmatch(t)},
    )


def execute(
    hub: Hub, state: RepoState, plan: Plan, files: Mapping[str, Path], expected: Mapping[str, Digest], message: str,
    description: str,
) -> str:
    """Carry out the plan; return the commit the release tag points at.

    The version branch is deleted whatever happens; a failed deletion is logged and the next run's
    purge removes it.
    """
    repo = state.repo_id
    for leftover in plan.purge:
        logger.warning(f'deleting leftover branch {leftover}')
        hub.delete_branch(repo, leftover)
    if plan.action == 'noop':
        logger.info(f'{state.base_branch} already holds these files, tagged {plan.version}')
        return state.base_sha
    if plan.action == 'tag':
        logger.info(f'{state.base_branch} already holds these files: tagging {plan.version}')
        hub.tag(repo, plan.version, state.base_sha, message)
        return state.base_sha

    try:
        hub.create_branch(repo, plan.version, state.base_sha)
        hub.commit(repo, plan.version, state.base_sha, files, message, description)
        if not holds(hub.tree(repo, plan.version), expected):
            raise HuggingfaceError(f'branch {plan.version} does not hold the built files')
        logger.info(f'{len(files)} files validated on branch {plan.version}')
        validated = f'{description}\n\nValidated on branch `{plan.version}`.'
        commit = hub.commit(repo, state.base_branch, state.base_sha, files, message, validated)
        if not holds(hub.tree(repo, commit), expected):
            raise HuggingfaceError(f'{state.base_branch}@{commit[:8]} does not hold the built files')
        hub.tag(repo, plan.version, commit, message)
        logger.info(f'{repo}: {state.base_branch}@{commit[:8]} tagged {plan.version}')
        return commit
    finally:
        try:
            hub.delete_branch(repo, plan.version)
        # never mask the step's own error; the next run's purge removes the branch
        except Exception as e:
            logger.error(f'could not delete branch {plan.version}: {e}')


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
