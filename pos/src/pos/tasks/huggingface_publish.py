# Publish a run's model to its Hugging Face repo: gather, build, plan, execute, validate

from pathlib import Path

from loguru import logger
from otter.task.model import Spec, Task, TaskContext
from otter.task.task_reporter import report
from otter.util.errors import TaskValidationError
from pydantic import Field

from pos.huggingface import Hub, build, execute, gather, make_plan, workdir
from pos.retry import RetryPolicy
from pos.run import scratch_enabled


class HuggingfacePublishSpec(Spec):
    """Configuration fields for the publish task.

    release: the run's release (`26.12`); versions are `26.12`, `26.12.1`, ...
    repo: the repo a release lands in
    scratch_repo: the repo in scratch mode
    base_branch: the branch a release lands on
    source: the run, `release_uri`
    files: repo file -> path under `source`; a path without a suffix names a directory with one parquet file
    asset: the model's asset directory, holding `model.yaml` and the renderer's templates
    retry: how long each Hub call is retried
    """

    release: str
    repo: str
    scratch_repo: str
    base_branch: str = 'main'
    source: str
    files: dict[str, str]
    asset: str
    retry: RetryPolicy = Field(default_factory=RetryPolicy)

    def repo_id(self) -> str:
        return self.scratch_repo if scratch_enabled() else self.repo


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
        built = build(
            self.spec.source, self.spec.files, Path(self.spec.asset), repo, self.spec.release,
            workdir(self.context.config.work_path, repo, self.spec.release) / 'files',
        )
        plan = make_plan(self.spec.release, state, built.digests)
        logger.info(f'plan: {plan.action} {plan.version}, purge {list(plan.purge) or "nothing"}')
        self.tagged_commit = execute(self.hub, state, plan, built)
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
