# Publish a run's model to its Hugging Face repo: build, plan, publish, validate

from __future__ import annotations

from pathlib import Path

from loguru import logger
from otter.task.model import Spec, Task, TaskContext
from otter.task.task_reporter import report
from otter.util.errors import TaskValidationError
from pydantic import Field

from pos.huggingface import Bundle, HfHubApi, HfHubApiContext, Planner, Publisher
from pos.huggingface.ops import ListRefs, ResolveRevision, WhoAmI
from pos.retry import RetryPolicy


class HuggingfacePublishSpec(Spec):
    """Configuration fields for the publish task.

    release: the run's release (`26.12`); versions are `26.12`, `26.12.1`, ...
    repo: the repo a release lands in (`huggingface_repo`, the scratch repo in scratch mode)
    base_branch: the branch a release lands on (`huggingface_base_branch`)
    source: the run, `release_uri`
    files: repo file -> path under `source`; a path without a suffix names a directory with one parquet file
    asset: the model's asset directory, holding `model.yaml` and the renderer's templates
    retry: how long each Hub call is retried
    """

    release: str
    repo: str
    base_branch: str
    source: str
    files: dict[str, str]
    asset: str
    retry: RetryPolicy = Field(default_factory=RetryPolicy)


class HuggingfacePublish(Task):
    def __init__(self, spec: HuggingfacePublishSpec, context: TaskContext, api: HfHubApi | None = None) -> None:
        super().__init__(spec, context)
        self.spec: HuggingfacePublishSpec
        self.api = api or HfHubApi(HfHubApiContext(policy=self.spec.retry))
        # set by run() for validate(), which otter may call on a copy of this task
        self.version: str | None = None
        self.tagged_commit: str | None = None

    @report
    def run(self) -> Task:
        spec = self.spec
        logger.info(f'publishing {spec.source} to {spec.repo} as {self.api.run(WhoAmI())}')
        bundle = Bundle.build(
            source=spec.source, files=spec.files, asset_dir=Path(spec.asset), repo_id=spec.repo,
            release=spec.release, out=_workdir(self.context.config.work_path, spec.repo, spec.release),
        )  # fmt: skip
        plan = Planner(self.api, spec.repo, spec.base_branch).plan(bundle)
        logger.info(f'plan: {plan}')
        self.tagged_commit = Publisher(self.api).publish(plan)
        self.version = plan.version
        return self

    @report
    def validate(self) -> Task:
        repo = self.spec.repo
        if self.version is None or self.tagged_commit is None:
            raise TaskValidationError(f'{repo}: run() tagged nothing')
        if self.version not in self.api.run(ListRefs(repo)).tags:
            raise TaskValidationError(f'{repo} has no tag {self.version}')
        if (commit := self.api.run(ResolveRevision(repo, self.version))) != self.tagged_commit:
            raise TaskValidationError(f'tag {self.version} points at {commit[:8]}, not {self.tagged_commit[:8]}')
        logger.info(f'{repo}: tag {self.version} is {self.tagged_commit[:8]}')
        return self


def _workdir(work_path: Path, repo_id: str, release: str) -> Path:
    """Where the step builds a release's files."""
    return Path(work_path) / 'huggingface' / repo_id.replace('/', '--') / release / 'files'
