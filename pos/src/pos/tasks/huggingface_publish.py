# Publish a run's model to its Hugging Face repo: gather, build, plan, execute, validate

from pathlib import Path

from loguru import logger
from otter.task.model import Spec, Task, TaskContext
from otter.task.task_reporter import report
from otter.util.errors import TaskValidationError

from pos.huggingface import Hub, HuggingfaceError, build, digests, execute, gather, make_plan, run_name, workdir
from pos.retry import RetryPolicy
from pos.run import scratch_enabled


class HuggingfacePublishSpec(Spec):
    """Configuration fields for the publish task.

    product: the run's product; picks the repo
    release: the run's release (`26.12`); versions are `26.12`, `26.12.1`, ...
    repos: product -> repo id
    scratch_repos: product -> repo id in scratch mode
    base_branch: the branch a release lands on
    source: the run, `release_uri`
    files: repo file -> path under `source`; a path without a suffix names a directory with one parquet file
    asset: the model's asset directory, holding `model.yaml` and the card template
    retry: how long each Hub call is retried
    """

    product: str
    release: str
    repos: dict[str, str]
    scratch_repos: dict[str, str]
    base_branch: str = 'main'
    source: str
    files: dict[str, str]
    asset: str
    retry: RetryPolicy = RetryPolicy()

    def repo_id(self) -> str:
        repos = self.scratch_repos if scratch_enabled() else self.repos
        if self.product not in repos:
            raise HuggingfaceError(f'no repo for product {self.product} in {sorted(repos)}')
        return repos[self.product]


class HuggingfacePublish(Task):
    def __init__(self, spec: HuggingfacePublishSpec, context: TaskContext, hub: Hub | None = None) -> None:
        super().__init__(spec, context)
        self.spec: HuggingfacePublishSpec
        self.hub = hub or Hub(policy=self.spec.retry)
        # set by run() for validate(), which otter may call on a copy of this task
        self.version: str | None = None
        self.tagged_commit: str | None = None

    @report
    def run(self) -> Task:
        repo = self.spec.repo_id()
        logger.info(f'publishing {self.spec.source} to {repo} as {self.hub.identity()}')
        state = gather(self.hub, repo, self.spec.base_branch, self.spec.release)
        files, sources, asset = build(
            self.spec.source, self.spec.files, Path(self.spec.asset), repo, self.spec.product, self.spec.release,
            workdir(self.context.config.work_path, repo, self.spec.release) / 'files',
        )
        expected = digests(files)
        plan = make_plan(self.spec.release, state, expected)
        logger.info(f'plan: {plan.action} {plan.version}, purge {list(plan.purge) or "nothing"}')
        message = f'{self.spec.release}: {asset.name} from {run_name(self.spec.source)}'
        description = _description(asset.name, self.spec.source, sources, expected)
        self.tagged_commit = execute(self.hub, state, plan, files, expected, message, description)
        self.version = plan.version
        return self

    @report
    def validate(self) -> Task:
        repo = self.spec.repo_id()
        if self.version is None or self.tagged_commit is None:
            raise TaskValidationError(f'{repo}: run() tagged nothing')
        _, tags = self.hub.refs(repo)
        if self.version not in tags:
            raise TaskValidationError(f'{repo} has no tag {self.version}')
        if (commit := self.hub.peel(repo, self.version)) != self.tagged_commit:
            raise TaskValidationError(f'tag {self.version} points at {commit[:8]}, not {self.tagged_commit[:8]}')
        logger.info(f'{repo}: tag {self.version} is {self.tagged_commit[:8]}')
        return self


def _description(name: str, source: str, sources: dict[str, str], expected: dict) -> str:
    lines = [f'{name} trained in pipeline run `{source.rstrip("/")}`.', '', 'Copied from the run:']
    lines += [f'- `{n}` ← `{uri}` (sha256 `{expected[n].sha256[:12]}…`)' for n, uri in sorted(sources.items())]
    generated = sorted(set(expected) - set(sources))
    lines += ['', 'Generated: ' + ', '.join(f'`{n}`' for n in generated) + '.']
    return '\n'.join(lines)
