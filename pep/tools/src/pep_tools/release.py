"""The release tags of the members: `pep release cut | latest <member>` and `pep release check <tag>…`.

A member is released by its agent: after a development PR merges, the agent runs
`pep release cut <member>`, which tags the remote's main `pep-<kebab>@v<YYYY.M.D>`, with
`.N` for a later release the same day (UTC), checks the tag and pushes it. A tag is valid
when the member exists, the tagged commit is on the remote's main, and the member is at
development in that commit. CI checks every pushed member tag again.

>>> problems = check_tag(Path('/'), 'pep-ukb-ppp@v2026.12.09')
>>> problems
['pep-ukb-ppp@v2026.12.09 is not pep-<kebab>@v<YYYY.M.D>[.N], e.g. pep-ukb-ppp@v2026.12.9']
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

from pep_tools import repository
from pep_tools.errors import InvalidMemberNameError, InvalidStatusError, ReleaseError
from pep_tools.names import MemberName
from pep_tools.repository import PIPELINES, STATUS_FILE, Git
from pep_tools.status import Phase, Status, member_folders

TAG_PREFIX = 'pep-'
"""The prefix of every member's release tags."""


def cut(repo: Path, name: str, remote: str = 'origin', today: dt.date | None = None, git: Git = repository.git) -> str:
    """Tag the remote's main with the next release of the member `name`, check the tag and push it; return it.

    `today` is the day of the version, by default today in UTC.

    Raises:
        ReleaseError: If the remote cannot be fetched, the tag fails its check, or the push fails.
    """
    member = MemberName.of(name)
    tag = next_tag(member, _fetched_tags(repo, member, remote, git), today)
    if (made := git(repo, 'tag', tag, f'{remote}/main')).returncode != 0:
        raise ReleaseError(f'cannot tag {remote}/main {tag}: {made.stderr.strip()}')
    if problems := check_tag(repo, tag, remote, git):
        git(repo, 'tag', '-d', tag)
        raise ReleaseError(problems[0])
    if (pushed := git(repo, 'push', '-q', remote, f'refs/tags/{tag}')).returncode != 0:
        git(repo, 'tag', '-d', tag)
        raise ReleaseError(f'{tag} is not pushed to {remote}, and not kept here: {pushed.stderr.strip()}')
    return tag


def latest(repo: Path, name: str, remote: str = 'origin', git: Git = repository.git) -> str:
    """The latest release tag of the member `name` on the remote, the ref its test and prod phases run.

    Raises:
        ReleaseError: If the remote cannot be fetched, or the member has no release.
    """
    member = MemberName.of(name)
    if (found := latest_tag(member, _fetched_tags(repo, member, remote, git))) is None:
        raise ReleaseError(f'{name} has no release: cut one with pep release cut {name}')
    return found


def latest_tag(member: MemberName, tags: list[str]) -> str | None:
    """The release tag of `member` with the highest date version among `tags`, if any.

    >>> latest_tag(MemberName.of('ukb_ppp'), ['pep-ukb-ppp@v2026.12.9', 'pep-ukb-ppp@v2026.12.11', 'pep-x@v2027.1.1'])
    'pep-ukb-ppp@v2026.12.11'
    >>> latest_tag(MemberName.of('ukb_ppp'), ['pep-ukb-ppp@v2026.12.11.9', 'pep-ukb-ppp@v2026.12.11.10'])
    'pep-ukb-ppp@v2026.12.11.10'
    """
    released = [t for t in tags if member.is_release_tag(t)]
    return max(released, key=lambda t: tuple(int(p) for p in t.partition('@v')[2].split('.')), default=None)


def next_tag(member: MemberName, tags: list[str], today: dt.date | None = None) -> str:
    """The next release tag of `member` on `today` (default: today in UTC), given its existing `tags`.

    >>> name = MemberName.of('ukb_ppp')
    >>> next_tag(name, ['pep-ukb-ppp@v2026.12.10'], dt.date(2026, 12, 11))
    'pep-ukb-ppp@v2026.12.11'
    >>> next_tag(name, ['pep-ukb-ppp@v2026.12.11', 'pep-ukb-ppp@v2026.12.11.1'], dt.date(2026, 12, 11))
    'pep-ukb-ppp@v2026.12.11.2'
    """
    day = today or dt.datetime.now(dt.UTC).date()
    version = f'{day.year}.{day.month}.{day.day}'
    released = [t.removeprefix(f'{member.distribution}@v').split('.') for t in tags if member.is_release_tag(t)]
    suffixes = [int(parts[3]) if len(parts) == 4 else 0 for parts in released if parts[:3] == version.split('.')]
    return f'{member.distribution}@v{version}' + (f'.{max(suffixes) + 1}' if suffixes else '')


def check_tag(repo: Path, tag: str, remote: str = 'origin', git: Git = repository.git) -> list[str]:
    """The problems with the member release tag `tag` in `repo`, empty when it is valid.

    The commit must be on `<remote>/main`, fetched; `git` runs git, by default for real.
    """
    member = _member(repo, tag)
    if member is None:
        if _has_release_form(tag):
            return [f'{tag} names no member: no folder under {PIPELINES}/ is {tag.partition("@v")[0]}']
        return [f'{tag} is not pep-<kebab>@v<YYYY.M.D>[.N], e.g. pep-ukb-ppp@v2026.12.9']
    commit = git(repo, 'rev-parse', '--verify', '--quiet', f'refs/tags/{tag}^{{commit}}')
    if commit.returncode != 0:
        return [f'{tag} is not a tag of the repository']
    sha = commit.stdout.strip()
    if git(repo, 'merge-base', '--is-ancestor', sha, f'{remote}/main').returncode != 0:
        return [f'{tag} tags {sha[:7]}, which is not on {remote}/main: tag main after the development PR merges']
    shown = git(repo, 'show', f'{sha}:{PIPELINES}/{member.folder}/{STATUS_FILE}')
    try:
        phase = Status.from_toml(shown.stdout).phase if shown.returncode == 0 else None
    except InvalidStatusError:
        phase = None
    if phase is not Phase.DEVELOPMENT:
        found = f'at {phase}' if phase else 'without a valid status'
        return [f'{tag} tags {sha[:7]}, where {member.folder} is {found}: a release follows a development merge']
    return []


def _fetched_tags(repo: Path, member: MemberName, remote: str, git: Git) -> list[str]:
    """The tags of `member` once the remote's main and tags are fetched, the remote's winning over stale local ones."""
    if (fetched := git(repo, 'fetch', '-q', '--tags', '--force', remote, 'main')).returncode != 0:
        raise ReleaseError(f'cannot fetch {remote}: {fetched.stderr.strip()}')
    return git(repo, 'tag', '--list', f'{member.distribution}@v*').stdout.split()


def _member(repo: Path, tag: str) -> MemberName | None:
    """The member whose release tag `tag` is, when it has the form of one."""
    names = [_name(folder.name) for folder in member_folders(repo)]
    return next((name for name in names if name is not None and name.is_release_tag(tag)), None)


def _has_release_form(tag: str) -> bool:
    """Whether `tag` has the form of a member release tag, whichever member it names.

    >>> _has_release_form('pep-finngen@v2026.12.11.1'), _has_release_form('pep-finngen@v1.0.0rc1')
    (True, False)
    """
    prefix = tag.partition('@v')[0]
    name = _name(prefix.removeprefix(TAG_PREFIX).replace('-', '_')) if prefix.startswith(TAG_PREFIX) else None
    return name is not None and name.is_release_tag(tag)


def _name(folder: str) -> MemberName | None:
    """The name of the member in `folder`, or None when the folder name is no member name.

    >>> _name('ukb_ppp').distribution, _name('Ukb-PPP')
    ('pep-ukb-ppp', None)
    """
    try:
        return MemberName.of(folder)
    except InvalidMemberNameError:
        return None
