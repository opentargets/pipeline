"""The release tags of the members: `pep release cut | latest <member>`, `pep release check <tag>…`, `check-refs`.

A member is released by its agent: after a development PR merges, the agent runs
`pep release cut <member>`, which tags the member's newest development merge on the remote's main
`pep-<kebab>@v<YYYY.M.D>`, with `.N` for a later release the same day (UTC), checks the tag
and pushes it. A tag is valid when the tagged commit is on the remote's main and the member
is at development in that commit. CI checks every pushed member tag again, and checks that
each member at test or prod runs its latest valid release.

>>> check_tag(Path('/'), 'pep-ukb-ppp@v2026.12.09')
['pep-ukb-ppp@v2026.12.09 is not pep-<kebab>@v<YYYY.M.D>[.N], e.g. pep-ukb-ppp@v2026.12.9']
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

from pep_tools import repository
from pep_tools.checks import CheckResult
from pep_tools.errors import InvalidMemberNameError, InvalidStatusError, ReleaseError
from pep_tools.names import MemberName
from pep_tools.repository import DAGS, PIPELINES, STATUS_FILE, Git
from pep_tools.status import Phase, Status, load

TAG_PREFIX = 'pep-'
"""The prefix of every member's release tags."""


def cut(repo: Path, name: str, remote: str = 'origin', today: dt.date | None = None, git: Git = repository.git) -> str:
    """Tag the newest development merge of the member `name` with its next release, check the tag and push it.

    The tagged commit is the newest on the remote's main that changed the member's folder
    or DAG folder while the member was at development; return the tag. `today` is the day of
    the version, by default today in UTC.

    Raises:
        ReleaseError: If the remote cannot be fetched, the member has no development merge
            or it is released already, the tag fails its check, or the push fails.
    """
    member = MemberName.of(name)
    tags = _fetched_tags(repo, member, remote, git)
    sha = _development_merge(repo, member, remote, git)
    if released := [t for t in git(repo, 'tag', '--points-at', sha).stdout.split() if member.is_release_tag(t)]:
        raise ReleaseError(f'{name} is released already at {sha[:7]}, its development merge, as {released[0]}')
    tag = next_tag(member, tags, today)
    if (made := git(repo, '-c', 'tag.gpgSign=false', 'tag', tag, sha)).returncode != 0:
        raise ReleaseError(f'cannot tag {sha[:7]} {tag}: {made.stderr.strip()}')
    if problems := check_tag(repo, tag, remote, git):
        git(repo, 'tag', '-d', tag)
        raise ReleaseError(problems[0])
    if (pushed := git(repo, 'push', '-q', remote, f'refs/tags/{tag}')).returncode != 0:
        git(repo, 'tag', '-d', tag)
        raise ReleaseError(f'{tag} is not pushed to {remote}, and not kept here: {pushed.stderr.strip()}')
    return tag


def latest(repo: Path, name: str, remote: str = 'origin', git: Git = repository.git) -> str:
    """The highest valid release tag of the member `name` on the remote, the ref its test and prod phases run.

    Raises:
        ReleaseError: If the remote cannot be read, or the member has no valid release.
    """
    member = MemberName.of(name)
    _fetched_tags(repo, member, remote, git)
    listed = git(repo, 'ls-remote', '--tags', '--refs', remote, f'refs/tags/{member.distribution}@v*')
    if listed.returncode != 0:
        raise ReleaseError(f'cannot list the tags of {remote}: {listed.stderr.strip()}')
    tags = [line.split('refs/tags/', 1)[1] for line in listed.stdout.splitlines() if 'refs/tags/' in line]
    if (found := latest_valid(repo, member, tags, remote, git)) is None:
        raise ReleaseError(f'{name} has no valid release on {remote}: cut one with pep release cut {name}')
    return found


def latest_valid(repo: Path, member: MemberName, tags: list[str], remote: str, git: Git) -> str | None:
    """The release tag of `member` among `tags` with the highest date version that passes `check_tag`, if any."""
    return next((t for t in _by_version(member, tags) if not check_tag(repo, t, remote, git)), None)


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

    The member is read at the tagged commit, which must be on `<remote>/main`, fetched;
    `git` runs git, by default for real.
    """
    if (member := _member_of(tag)) is None:
        return [f'{tag} is not pep-<kebab>@v<YYYY.M.D>[.N], e.g. pep-ukb-ppp@v2026.12.9']
    commit = git(repo, 'rev-parse', '--verify', '--quiet', f'refs/tags/{tag}^{{commit}}')
    if commit.returncode != 0:
        return [f'{tag} is not a tag of the repository']
    sha = commit.stdout.strip()
    if git(repo, 'merge-base', '--is-ancestor', sha, f'{remote}/main').returncode != 0:
        return [f'{tag} tags {sha[:7]}, which is not on {remote}/main: tag main after the development PR merges']
    match _phase_at(repo, member, sha, git):
        case None:
            return [f'{tag} names no member at {sha[:7]}: {PIPELINES}/{member.folder}/{STATUS_FILE} is missing']
        case Phase.DEVELOPMENT:
            return []
        case phase:
            return [f'{tag} tags {sha[:7]}, where {member.folder} is at {phase}: a release follows a development merge']


def check_refs(repo: Path, remote: str = 'origin', git: Git = repository.git) -> CheckResult:
    """Check each member at test or prod runs its latest valid release, from the local tags.

    The environment of the phase (test or prod) of the member's DAG config names the
    release as `pep_ref`.
    """
    members, problems = load(repo)
    checked = 0
    for found in (m for m in members if m.status.phase.runs):
        checked += 1
        member, env = MemberName.of(found.status.member), str(found.status.phase)
        config = repo / DAGS / member.folder / 'config.yaml'
        tags = git(repo, 'tag', '--list', f'{member.distribution}@v*').stdout.split()
        expected = latest_valid(repo, member, tags, remote, git)
        ref = pep_ref(config.read_text(), env) if config.exists() else None
        if ref is None:
            problems.append(
                f'{DAGS}/{member.folder}/config.yaml: no {env} pep_ref found; set it as '
                f'environments: {env}: scratchpad: pep_ref:, one key per line, indented by two spaces'
            )
        elif ref != expected:
            problems.append(
                f'{DAGS}/{member.folder}/config.yaml: {env} pep_ref is {ref}, not the latest release {expected}'
            )
    return CheckResult(max(checked - len(problems), 0), tuple(problems))


def pep_ref(config: str, env: str) -> str | None:
    r"""The `pep_ref` of the environment `env` in the DAG config text `config`, if it sets one.

    >>> pep_ref("environments:\n  test:\n    scratchpad:\n      pep_ref: 'pep-x@v2026.12.11' # tag\n", 'test')
    'pep-x@v2026.12.11'
    """
    block = re.search(rf'(?ms)^  {env}:\n(.*?)(?=^  \S|^\S|\Z)', config)
    found = re.search(r'(?m)^\s+pep_ref:\s*([^#\n]*)', block[1]) if block else None
    return found[1].strip().strip('\'"') or None if found else None


def _development_merge(repo: Path, member: MemberName, remote: str, git: Git) -> str:
    """The newest commit on the remote's main that changed `member` while it was at development.

    1. List the commits of the remote's main, first parents only, that change the member's
       folder or its DAG folder, newest first; commits of other PRs are left out.
    2. Return the first at which the member is at development: a code-only fix merged after
       the move to development is included, and a later move to test is skipped.
    """
    paths = [f'{PIPELINES}/{member.folder}/', f'{DAGS}/{member.folder}/']
    log = git(repo, 'log', '--first-parent', '--format=%H', f'{remote}/main', '--', *paths).stdout.split()
    if found := next((sha for sha in log if _phase_at(repo, member, sha, git) is Phase.DEVELOPMENT), None):
        return found
    raise ReleaseError(f'{member.folder} has no development merge on {remote}/main to release')


def _phase_at(repo: Path, member: MemberName, sha: str, git: Git) -> Phase | None:
    """The phase of `member` at the commit `sha`, or None without a valid status there."""
    shown = git(repo, 'show', f'{sha}:{PIPELINES}/{member.folder}/{STATUS_FILE}')
    try:
        return Status.from_toml(shown.stdout).phase if shown.returncode == 0 else None
    except InvalidStatusError:
        return None


def _by_version(member: MemberName, tags: list[str]) -> list[str]:
    """The release tags of `member` among `tags`, highest date version first.

    >>> _by_version(MemberName.of('ukb_ppp'), ['pep-ukb-ppp@v2026.12.9', 'pep-ukb-ppp@v2026.12.11.10', 'x'])
    ['pep-ukb-ppp@v2026.12.11.10', 'pep-ukb-ppp@v2026.12.9']
    """
    released = [t for t in tags if member.is_release_tag(t)]
    return sorted(released, key=lambda t: tuple(int(p) for p in t.partition('@v')[2].split('.')), reverse=True)


def _fetched_tags(repo: Path, member: MemberName, remote: str, git: Git) -> list[str]:
    """The tags of `member` once the remote's main and tags are fetched, the remote's winning over stale local ones."""
    if (fetched := git(repo, 'fetch', '-q', '--tags', '--force', remote, 'main')).returncode != 0:
        raise ReleaseError(f'cannot fetch {remote}: {fetched.stderr.strip()}')
    return git(repo, 'tag', '--list', f'{member.distribution}@v*').stdout.split()


def _member_of(tag: str) -> MemberName | None:
    """The member a tag of the release form names, whichever folder it has.

    >>> _member_of('pep-finngen@v2026.12.11.1').folder, _member_of('pep-finngen@v1.0.0rc1')
    ('finngen', None)
    """
    prefix = tag.partition('@v')[0]
    if not prefix.startswith(TAG_PREFIX):
        return None
    try:
        name = MemberName.of(prefix.removeprefix(TAG_PREFIX).replace('-', '_'))
    except InvalidMemberNameError:
        return None
    return name if name.is_release_tag(tag) else None
