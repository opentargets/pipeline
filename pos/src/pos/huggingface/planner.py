"""What a repo needs to hold a release's bundle on its base branch, tagged with the release's next version."""

from __future__ import annotations

from dataclasses import dataclass

from pos.huggingface.api import HfHubApi, HfHubOperation
from pos.huggingface.bundle import Bundle
from pos.huggingface.errors import HuggingfaceError
from pos.huggingface.ops import (
    Commit,
    CreateBranch,
    DeleteBranch,
    ListRefs,
    ListTree,
    ResolveRevision,
    Tag,
    Verify,
)
from pos.huggingface.release import next_version, release_pattern


@dataclass(frozen=True)
class Plan:
    """The operations a release needs, in order, and those run after them whatever happens.

    `Planner.plan` makes one and `Publisher.publish` runs it; its text is what the step logs.

    >>> print(Plan('26.12', 'a1b2c3d4e5', (DeleteBranch('o/r', '26.12.1'), Tag('o/r', '26.12', 'm', 'a1b2c3d4e5'))))
    26.12 from a1b2c3d4: delete branch 26.12.1, tag 26.12 on a1b2c3d4
    >>> print(Plan('26.12', 'a1b2c3d4e5'))
    26.12 from a1b2c3d4: nothing to do
    """

    version: str
    """The version the release's tag gets (`26.12`, `26.12.N`), or the tag that already points at `base`."""
    base: str
    """The base branch's commit the plan was made from, and the head before the first operation."""
    ops: tuple[HfHubOperation[str | None], ...] = ()
    """The operations, in order; empty when the base branch holds the bundle and a release tag points at it."""
    teardown: tuple[HfHubOperation[str | None], ...] = ()
    """Run after `ops`, even when one fails: the version branch's deletion."""

    def __str__(self) -> str:
        steps = ', '.join(str(op) for op in self.ops) or 'nothing to do'
        then = f'; then {", ".join(str(op) for op in self.teardown)}' if self.teardown else ''
        return f'{self.version} from {self.base[:8]}: {steps}{then}'


class Planner:
    """Reads a repo and plans a release onto its base branch; never writes.

    The plan deletes the release's leftover branches first. When the base branch already holds the
    bundle it tags it (or does nothing when a release tag points at it). Otherwise it commits the
    bundle to a version branch, verifies it, commits the same files onto the base branch under a
    parent check, verifies that commit and tags it; the version branch is deleted whatever happens.
    Other files on the base branch pass through.

    >>> plan = Planner(HfHubApi(), 'opentargets/locus_to_gene', 'main').plan(bundle)  # doctest: +SKIP
    >>> print(plan)  # doctest: +SKIP
    26.12 from 4d0d8876: tag 26.12 on 4d0d8876
    """

    def __init__(self, api: HfHubApi, repo_id: str, base_branch: str) -> None:
        self.api = api
        self.repo_id = repo_id
        self.base_branch = base_branch

    def plan(self, bundle: Bundle) -> Plan:
        repo, release = self.repo_id, bundle.release
        refs = self.api.run(ListRefs(repo))
        if self.base_branch not in refs.branches:
            raise HuggingfaceError(f'{repo} has no branch {self.base_branch}')
        base = refs.branches[self.base_branch]
        pattern = release_pattern(release)
        purge = tuple(DeleteBranch(repo, b) for b in sorted(refs.branches) if pattern.fullmatch(b))
        tags = {t: self.api.run(ResolveRevision(repo, t)) for t in refs.tags if pattern.fullmatch(t)}

        if self.api.run(ListTree(repo, base)).holds(bundle.tree):
            if tagged := sorted(t for t, commit in tags.items() if commit == base):
                return Plan(tagged[0], base, purge)
            version = next_version(release, tags)
            return Plan(version, base, (*purge, Tag(repo, version, bundle.message, base)))

        version = next_version(release, tags)
        publish = (
            CreateBranch(repo, version, base),
            Commit(repo, version, base, bundle),
            Verify(repo, bundle.tree),
            Commit(repo, self.base_branch, base, bundle, f'\n\nValidated on branch `{version}`.'),
            Verify(repo, bundle.tree),
            Tag(repo, version, bundle.message),
        )
        return Plan(version, base, (*purge, *publish), (DeleteBranch(repo, version),))
