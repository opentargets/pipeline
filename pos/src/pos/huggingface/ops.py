"""The Hub operations publishing makes; each is safe to repeat after a lost reply.

Reads return what they read. A plan's operations return the commit they made, or None; `Verify`
and `Tag` without a `revision` act on the last commit a plan made (`at`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol, Self, runtime_checkable

from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.errors import HfHubHTTPError, RevisionNotFoundError
from huggingface_hub.hf_api import RepoFile
from loguru import logger

from pos.huggingface.bundle import Bundle
from pos.huggingface.errors import HuggingfaceError
from pos.huggingface.tree import Digest, RepoTree


@runtime_checkable
class FollowsHead(Protocol):
    """An operation that, given no revision, acts on the last commit a plan made."""

    def at(self, head: str) -> Self: ...


@dataclass(frozen=True)
class Refs:
    """A repo's branches (name -> head commit) and tag names."""

    branches: dict[str, str]
    tags: list[str]


@dataclass(frozen=True)
class WhoAmI:
    """The name of the account the token belongs to."""

    def __call__(self, api: HfApi) -> str:
        return api.whoami()['name']

    def __str__(self) -> str:
        return 'whoami'


@dataclass(frozen=True)
class ListRefs:
    repo_id: str

    def __call__(self, api: HfApi) -> Refs:
        refs = api.list_repo_refs(self.repo_id)
        return Refs({b.name: b.target_commit for b in refs.branches}, [t.name for t in refs.tags])

    def __str__(self) -> str:
        return f'list refs of {self.repo_id}'


@dataclass(frozen=True)
class ResolveRevision:
    """The commit a branch or a tag points at; an annotated tag's own id is not a commit."""

    repo_id: str
    revision: str

    def __call__(self, api: HfApi) -> str:
        return api.list_repo_commits(self.repo_id, revision=self.revision)[0].commit_id

    def __str__(self) -> str:
        return f'resolve {self.revision}'


@dataclass(frozen=True)
class ListTree:
    """Every file at a revision, in folders too."""

    repo_id: str
    revision: str

    def __call__(self, api: HfApi) -> RepoTree:
        entries = api.list_repo_tree(self.repo_id, revision=self.revision, recursive=True)
        return RepoTree({
            e.path: Digest(sha256=e.lfs.sha256 if e.lfs else '', blob_id=e.blob_id)
            for e in entries
            if isinstance(e, RepoFile)
        })  # fmt: skip

    def __str__(self) -> str:
        return f'list files at {self.revision}'


@dataclass(frozen=True)
class CreateBranch:
    """A branch at `revision`; one that exists (a retry after a lost reply) is done.

    >>> str(CreateBranch('opentargets/locus_to_gene', '26.12', 'a1b2c3d4e5'))
    'create branch 26.12 at a1b2c3d4'
    """

    repo_id: str
    branch: str
    revision: str

    def __call__(self, api: HfApi) -> None:
        # a stranger's branch is caught by the commit's parent check
        api.create_branch(self.repo_id, branch=self.branch, revision=self.revision, exist_ok=True)

    def __str__(self) -> str:
        return f'create branch {self.branch} at {self.revision[:8]}'


@dataclass(frozen=True)
class DeleteBranch:
    """Delete a branch; one already gone (a retry after a lost reply, or never created) is done.

    >>> str(DeleteBranch('opentargets/locus_to_gene', '26.12'))
    'delete branch 26.12'
    """

    repo_id: str
    branch: str

    def __call__(self, api: HfApi) -> None:
        try:
            api.delete_branch(self.repo_id, branch=self.branch)
        except RevisionNotFoundError:
            pass

    def __str__(self) -> str:
        return f'delete branch {self.branch}'


@dataclass(frozen=True)
class Commit:
    """One commit on `branch` that adds or overwrites the bundle's files; refused when `branch` moved off `parent`.

    After a 412, a head that sits on `parent` and holds the files is this commit, its reply lost;
    any other head is someone else's change. `note` is appended to the bundle's description.

    >>> bundle = Bundle({'README.md': None}, {}, RepoTree({}), 'L2G model', '26.12', 'gs://runs/do/platform-2612-3')
    >>> str(Commit('opentargets/locus_to_gene', 'main', 'a1b2c3d4e5', bundle))
    'commit 1 files to main on a1b2c3d4'
    """

    repo_id: str
    branch: str
    parent: str
    bundle: Bundle
    note: str = ''

    def __call__(self, api: HfApi) -> str:
        ops = [CommitOperationAdd(path_in_repo=n, path_or_fileobj=str(p)) for n, p in sorted(self.bundle.files.items())]
        try:
            info = api.create_commit(
                self.repo_id, operations=ops, commit_message=self.bundle.message,
                commit_description=self.bundle.description + self.note, revision=self.branch,
                parent_commit=self.parent,
            )  # fmt: skip
        except HfHubHTTPError as error:
            if error.response is None or error.response.status_code != 412:
                raise
            return self._reconcile(api, error)
        return info.oid

    def __str__(self) -> str:
        return f'commit {len(self.bundle.files)} files to {self.branch} on {self.parent[:8]}'

    def _reconcile(self, api: HfApi, error: HfHubHTTPError) -> str:
        history = api.list_repo_commits(self.repo_id, revision=self.branch)
        head = history[0].commit_id
        on_parent = len(history) > 1 and history[1].commit_id == self.parent
        if on_parent and ListTree(self.repo_id, head)(api).holds(self.bundle.tree):
            logger.warning(f'commit to {self.branch}: reply lost, {head[:8]} on {self.parent[:8]} holds the files')
            return head
        raise HuggingfaceError(f'{self.branch} moved off {self.parent[:8]} to {head[:8]}: not this commit') from error


@dataclass(frozen=True)
class Verify:
    """Check a revision holds the bundle's files; read-only, so a plan may repeat it.

    >>> str(Verify('opentargets/locus_to_gene', RepoTree({})).at('a1b2c3d4e5'))
    'verify a1b2c3d4'
    """

    repo_id: str
    expected: RepoTree
    revision: str | None = None

    def __call__(self, api: HfApi) -> None:
        if self.revision is None:
            raise HuggingfaceError('verify: no revision')
        if not ListTree(self.repo_id, self.revision)(api).holds(self.expected):
            raise HuggingfaceError(f'{self.repo_id}@{self.revision[:8]} does not hold the built files')

    def __str__(self) -> str:
        return f'verify {self.revision[:8] if self.revision else "the last commit"}'

    def at(self, head: str) -> Self:
        return self if self.revision else replace(self, revision=head)


@dataclass(frozen=True)
class Tag:
    """A tag on `revision`; one that exists (a retry after a lost reply) is done, and validate checks its commit.

    >>> str(Tag('opentargets/locus_to_gene', '26.12', '26.12: L2G model'))
    'tag 26.12 on the last commit'
    """

    repo_id: str
    tag: str
    message: str
    revision: str | None = None

    def __call__(self, api: HfApi) -> None:
        if self.revision is None:
            raise HuggingfaceError(f'tag {self.tag}: no revision')
        api.create_tag(self.repo_id, tag=self.tag, revision=self.revision, tag_message=self.message, exist_ok=True)

    def __str__(self) -> str:
        return f'tag {self.tag} on {self.revision[:8] if self.revision else "the last commit"}'

    def at(self, head: str) -> Self:
        return self if self.revision else replace(self, revision=head)
