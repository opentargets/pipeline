# Land a validated version branch on the base branch of its Hugging Face repo, and tag it

from loguru import logger
from otter.task.model import Task, TaskContext
from otter.task.task_reporter import report
from otter.util.errors import TaskValidationError

from pos.huggingface import Hub, HuggingfaceError, Plan, matches, workdir
from pos.tasks.huggingface_publish import HuggingfaceSpec


class HuggingfaceReleaseSpec(HuggingfaceSpec):
    """Configuration fields for the release task: those of `HuggingfaceSpec`.

    It reads the plan `huggingface_publish` wrote for the same repo and release.
    """


class HuggingfaceRelease(Task):
    def __init__(self, spec: HuggingfaceReleaseSpec, context: TaskContext, hub: Hub | None = None) -> None:
        super().__init__(spec, context)
        self.spec: HuggingfaceReleaseSpec
        self.hub = hub or Hub()

    @report
    def run(self) -> Task:
        repo = self.spec.repo_id()
        directory = workdir(self.context.config.work_path, repo, self.spec.release)
        plan = Plan.load(directory)
        if plan.action == 'noop':
            logger.info(f'{plan.base_branch} already tagged {plan.version}: nothing to do')
            return self
        assert plan.version is not None

        branches, tags = self.hub.refs(repo)
        if plan.version in tags:
            raise HuggingfaceError(f'{repo} already has tag {plan.version}: rerun huggingface_publish')
        if branches.get(plan.base_branch) != plan.base_sha:
            raise HuggingfaceError(f'{plan.base_branch} moved off {plan.base_sha[:8]}: rerun the step')

        if plan.action == 'tag':
            commit = plan.base_sha
        else:
            if plan.version not in branches:
                raise HuggingfaceError(f'branch {plan.version} is gone: rerun the step')
            if not matches(self.hub.tree(repo, branches[plan.version]), plan.digests()):
                raise HuggingfaceError(f'branch {plan.version} changed since it was validated')
            files = {name: directory / 'files' / name for name in plan.files}
            drop = sorted(set(self.hub.tree(repo, plan.base_sha)) - set(plan.files) - {'.gitattributes'})
            commit = self.hub.commit(
                repo, plan.base_branch, plan.base_sha, files, drop, plan.message,
                f'Validated on branch `{plan.version}`.',
            )
            if not matches(self.hub.tree(repo, commit), plan.digests()):
                raise HuggingfaceError(f'{plan.base_branch}@{commit[:8]} differs from the validated branch')
            self.hub.delete_branch(repo, plan.version)

        self.hub.tag(repo, plan.version, commit, f'{plan.message}\n\nRelease {plan.release}, version {plan.version}.')
        plan.tagged_commit = commit
        plan.save(directory)
        logger.info(f'{repo}: {plan.base_branch}@{commit[:8]} tagged {plan.version}')
        return self

    @report
    def validate(self) -> Task:
        repo = self.spec.repo_id()
        plan = Plan.load(workdir(self.context.config.work_path, repo, self.spec.release))
        assert plan.version is not None
        branches, tags = self.hub.refs(repo)
        if plan.version not in tags:
            raise TaskValidationError(f'{repo} has no tag {plan.version}')
        commit = self.hub.peel(repo, plan.version)
        if commit != branches.get(plan.base_branch):
            raise TaskValidationError(f"tag {plan.version} is not {plan.base_branch}'s head")
        if not matches(self.hub.tree(repo, commit), plan.digests()):
            raise TaskValidationError(f'tag {plan.version} does not hold the built files')
        logger.info(f'{repo}: tag {plan.version} is {plan.base_branch}@{commit[:8]} with the built files')
        return self
