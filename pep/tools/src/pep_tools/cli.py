"""The `pep` command: `scaffold`, `status [check | advance]`, `release [cut | check]` and `expectations`.

Each subcommand takes the repository with `--repo`, by default the git repository of the
current folder.
"""

import argparse
import sys
from pathlib import Path

from pep_tools import expectations, release, repository, scaffold, status
from pep_tools.checks import CheckResult
from pep_tools.errors import PepToolsError


def main(argv: list[str] | None = None, lock: scaffold.Lock | None = None) -> int:
    """Run a `pep` subcommand and return its exit code: 0 on success, 1 on a problem.

    `lock` locks a scaffolded pep; the default runs `uv lock`.
    """
    args = parser().parse_args(argv)
    try:
        repo = repository.root(getattr(args, 'repo', Path.cwd()))
        match args.command, getattr(args, 'action', None):
            case 'scaffold', _:
                return _scaffold(repo, args.name, args.add_pts, lock)
            case 'status', 'advance':
                path = status.advance(repo, args.name, args.phase, args.pr)
                moved = status.Status.from_toml(path.read_text())
                print(f'{path.relative_to(repo).as_posix()}: {moved.member} moved to {moved.phase}')  # noqa: T201
                return 0
            case 'release', 'cut':
                tag = release.cut(repo, args.name, args.remote)
                print(f'pushed {tag} to {args.remote}')  # noqa: T201
                return 0
            case 'release', 'latest':
                print(release.latest(repo, args.name, args.remote))  # noqa: T201
                return 0
            case 'release', 'check-refs':
                return _report(release.check_refs(repo, args.remote), 'member(s) at test or prod')
            case 'release', 'check':
                problems = [p for tag in args.tags for p in release.check_tag(repo, tag, args.remote)]
                return _report(CheckResult(len(args.tags), tuple(problems)), 'release tag(s)')
            case 'expectations', _:
                return _expectations(repo, args.check, args.write)
            case 'status', 'check':
                return _report(status.check(repo, args.base), 'member(s)')
            case _:
                found, problems = status.load(repo)
                print(status.summary(found))  # noqa: T201
                return _report(CheckResult(len(found), tuple(problems)), None)
    except PepToolsError as e:
        print(f'pep: {e}', file=sys.stderr)  # noqa: T201
        return 1


def parser() -> argparse.ArgumentParser:
    """The argument parser of the `pep` command, every subcommand included."""
    repo_option = argparse.ArgumentParser(add_help=False)
    repo_option.add_argument(
        '--repo', type=Path, default=argparse.SUPPRESS, help='a folder of the repository (default: the current folder)'
    )
    root = argparse.ArgumentParser(prog='pep', description='Tools of the platform ephemeral pipelines.')
    commands = root.add_subparsers(dest='command', required=True)
    scaffold_parser = commands.add_parser('scaffold', parents=[repo_option], help='create a member')
    scaffold_parser.add_argument('name', help='snake_case name of the member, e.g. ukb_ppp')
    scaffold_parser.add_argument('--add-pts', action='store_true', help='depend on pts at its latest release tag')
    status_parser = commands.add_parser('status', parents=[repo_option], help='summarise or check the members')
    status_commands = status_parser.add_subparsers(dest='action')
    check_parser = status_commands.add_parser('check', parents=[repo_option], help='check every member')
    check_parser.add_argument('--base', help='git revision to check each phase move from, e.g. the PR base')
    advance_parser = status_commands.add_parser('advance', parents=[repo_option], help='move a member to a phase')
    advance_parser.add_argument('name', help='name of the member, e.g. ukb_ppp')
    advance_parser.add_argument('phase', type=status.Phase, choices=list(status.Phase), help='the phase to move to')
    advance_parser.add_argument('--pr', type=_positive, help='number of the PR that makes the move')
    release_parser = commands.add_parser('release', help='cut, find and check the release tags of the members')
    release_commands = release_parser.add_subparsers(dest='action', required=True)
    release_cut = release_commands.add_parser(
        'cut', parents=[repo_option], help="tag the remote's main with a member's next release and push it"
    )
    release_cut.add_argument('name', help='name of the member, e.g. ukb_ppp')
    release_cut.add_argument('--remote', default='origin', help='the remote to tag the main of and push to')
    release_latest = release_commands.add_parser(
        'latest', parents=[repo_option], help="print a member's latest release tag on the remote"
    )
    release_latest.add_argument('name', help='name of the member, e.g. ukb_ppp')
    release_latest.add_argument('--remote', default='origin', help='the remote to fetch the tags from')
    release_check = release_commands.add_parser('check', parents=[repo_option], help='check member release tags')
    refs_check = release_commands.add_parser(
        'check-refs', parents=[repo_option], help='check each member at test or prod runs its latest release'
    )
    refs_check.add_argument('--remote', default='origin', help='the remote whose main the releases must be on')
    release_check.add_argument('tags', nargs='+', help='release tags, e.g. pep-ukb-ppp@v2026.12.11')
    release_check.add_argument('--remote', default='origin', help='the remote whose main the tags must be on')
    expectations_parser = commands.add_parser(
        'expectations', parents=[repo_option], help='list, check or write the core points of the pep documents'
    )
    mode = expectations_parser.add_mutually_exclusive_group()
    mode.add_argument(
        '--check', action='store_true', help=f'fail when the core points differ from {expectations.SNAPSHOT}'
    )
    mode.add_argument('--write', action='store_true', help=f'write the core points to {expectations.SNAPSHOT}')
    return root


def _scaffold(repo: Path, name: str, add_pts: bool, lock: scaffold.Lock | None) -> int:
    """Scaffold a member and list what it wrote."""
    done = scaffold.scaffold(repo, name, add_pts=add_pts, lock=lock)
    for path in done.files:
        print(f'wrote {path.relative_to(repo).as_posix()}')  # noqa: T201
    if done.workspace_entry:
        print(f'add this folder to {scaffold.WORKSPACE}:\n{done.workspace_entry}', end='')  # noqa: T201
    return 0


def _expectations(repo: Path, check: bool, write: bool) -> int:
    """List the core points, check them against the snapshot, or write the snapshot."""
    if write:
        print(f'{expectations.write(repo)} core point(s) written to {expectations.SNAPSHOT}')  # noqa: T201
        return 0
    if check:
        result = expectations.check(repo)
        if result.ok:
            print(f'{result.valid} core point(s) match the snapshot')  # noqa: T201
        return _report(result, None)
    for point in expectations.extract(repo):
        print(point.line)  # noqa: T201
    return 0


def _positive(value: str) -> int:
    """A PR number: a positive integer.

    >>> _positive('12')
    12
    """
    if not value.isdigit() or int(value) < 1:
        raise argparse.ArgumentTypeError(f'{value!r} is not a positive integer')
    return int(value)


def _report(result: CheckResult, counted: str | None) -> int:
    """Print the problems of `result`, or the count of `counted` files when it has none; 1 on a problem."""
    if result.ok and counted:
        print(f'{result.valid} {counted} valid')  # noqa: T201
    for problem in result.problems:
        print(problem, file=sys.stderr)  # noqa: T201
    return 0 if result.ok else 1
