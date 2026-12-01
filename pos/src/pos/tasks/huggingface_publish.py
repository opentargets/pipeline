# Build a run's model files and put them on a version branch of its Hugging Face repo

from pathlib import Path

from loguru import logger
from otter.task.model import Spec, Task, TaskContext
from otter.task.task_reporter import report
from otter.util.errors import TaskValidationError

from pos.huggingface import (
    Hub,
    HuggingfaceError,
    Plan,
    build,
    digests,
    matches,
    next_version,
    release_pattern,
    run_name,
    workdir,
)
from pos.run import scratch_enabled


class HuggingfaceSpec(Spec):
    """Configuration fields shared by the Hugging Face tasks.

    product: the run's product; picks the repo
    release: the run's release (`26.12`); versions are `26.12`, `26.12.1`, ...
    repos: product -> repo id
    scratch_repos: product -> repo id in scratch mode
    base_branch: the branch a release lands on
    """

    product: str
    release: str
    repos: dict[str, str]
    scratch_repos: dict[str, str]
    base_branch: str = 'main'

    def repo_id(self) -> str:
        repos = self.scratch_repos if scratch_enabled() else self.repos
        if self.product not in repos:
            raise HuggingfaceError(f'no repo for product {self.product} in {sorted(repos)}')
        return repos[self.product]


class HuggingfacePublishSpec(HuggingfaceSpec):
    """Configuration fields for the publish task.

    source: the run, `release_uri`
    files: repo file -> path under `source`; a path without a suffix names a directory with one parquet file
    asset: the model's asset directory, holding `model.yaml` and the card template
    """

    source: str
    files: dict[str, str]
    asset: str


class HuggingfacePublish(Task):
    def __init__(self, spec: HuggingfacePublishSpec, context: TaskContext, hub: Hub | None = None) -> None:
        super().__init__(spec, context)
        self.spec: HuggingfacePublishSpec
        self.hub = hub or Hub()

    @report
    def run(self) -> Task:
        repo = self.spec.repo_id()
        directory = workdir(self.context.config.work_path, repo, self.spec.release)
        logger.info(f'publishing {self.spec.source} to {repo} as {self.hub.identity()}')

        branches, tags = self.hub.refs(repo)
        if self.spec.base_branch not in branches:
            raise HuggingfaceError(f'{repo} has no branch {self.spec.base_branch}')
        base_sha = branches[self.spec.base_branch]

        files, sources = build(
            self.spec.source, self.spec.files, Path(self.spec.asset), repo, self.spec.product, self.spec.release,
            directory / 'files',
        )
        expected = digests(files)
        message = f'{self.spec.release}: L2G model from {run_name(self.spec.source)}'
        base_tree = self.hub.tree(repo, base_sha)

        pattern = release_pattern(self.spec.release)
        ours = [t for t in tags if pattern.fullmatch(t)]
        if matches(base_tree, expected):
            tagged = [t for t in ours if self.hub.peel(repo, t) == base_sha]
            action, version = ('noop', tagged[0]) if tagged else ('tag', next_version(self.spec.release, ours))
            logger.info(f'{self.spec.base_branch} already holds these files: {action} {version}')
        else:
            # a leftover branch is a failed attempt: tags alone decide the version
            for stale in sorted(b for b in branches if pattern.fullmatch(b)):
                logger.warning(f'deleting leftover branch {stale}')
                self.hub.delete_branch(repo, stale)
            action, version = 'publish', next_version(self.spec.release, ours)
            drop = sorted(set(base_tree) - set(expected) - {'.gitattributes'})
            self.hub.create_branch(repo, version, base_sha)
            description = _description(self.spec.source, sources, expected)
            self.hub.commit(repo, version, base_sha, files, drop, message, description)
            logger.info(f'{len(files)} files on branch {version}, {len(drop)} removed')

        Plan(
            repo_id=repo, release=self.spec.release, base_branch=self.spec.base_branch, base_sha=base_sha,
            action=action, version=version, message=message,
            files={n: {'sha256': d.sha256, 'blob_id': d.blob_id} for n, d in expected.items()}, sources=sources,
        ).save(directory)
        return self

    @report
    def validate(self) -> Task:
        repo = self.spec.repo_id()
        plan = Plan.load(workdir(self.context.config.work_path, repo, self.spec.release))
        if plan.version is None:
            raise TaskValidationError(f'{repo}: the plan has no version')
        revision = plan.version if plan.action == 'publish' else plan.base_sha
        if not matches(self.hub.tree(repo, revision), plan.digests()):
            raise TaskValidationError(f'{repo}@{revision} does not hold exactly the built files')
        logger.info(f'{repo}@{revision} holds the {len(plan.files)} built files')
        return self


def _description(source: str, sources: dict[str, str], expected: dict) -> str:
    lines = [f'L2G model trained in pipeline run `{source.rstrip("/")}`.', '', 'Copied from the run:']
    lines += [f'- `{n}` ← `{uri}` (sha256 `{expected[n].sha256[:12]}…`)' for n, uri in sorted(sources.items())]
    lines += ['', 'Generated: `config.json`, `requirements.txt`, `README.md`.']
    return '\n'.join(lines)
