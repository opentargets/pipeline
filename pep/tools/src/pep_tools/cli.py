"""The `pep` command: `pep scaffold <name>`, `pep status [check [--base <rev>]]` and `pep decisions check`.

Each subcommand takes the repository with `--repo`, by default the git repository of the
current folder.
"""

import argparse
import sys
from pathlib import Path

from pep_tools import decisions, repository, scaffold, status
from pep_tools.checks import CheckResult
from pep_tools.errors import PepToolsError


def main(argv: list[str] | None = None, lock: scaffold.Lock | None = None) -> int:
    """Run a `pep` subcommand and return its exit code: 0 on success, 1 on a problem.

    `lock` locks a scaffolded pep; the default runs `uv lock`.
    """
    repo_option = argparse.ArgumentParser(add_help=False)
    repo_option.add_argument(
        '--repo', type=Path, default=argparse.SUPPRESS, help='a folder of the repository (default: the current folder)'
    )
    parser = argparse.ArgumentParser(prog='pep', description='Tools of the platform ephemeral pipelines.')
    commands = parser.add_subparsers(dest='command', required=True)
    scaffold_parser = commands.add_parser('scaffold', parents=[repo_option], help='create a pep')
    scaffold_parser.add_argument('name', help='snake_case name of the pep, e.g. ukb_ppp')
    scaffold_parser.add_argument('--add-pts', action='store_true', help='depend on pts at its latest release tag')
    status_parser = commands.add_parser('status', parents=[repo_option], help='summarise or check the status files')
    status_commands = status_parser.add_subparsers(dest='action')
    check_parser = status_commands.add_parser('check', parents=[repo_option], help='validate every status file')
    check_parser.add_argument('--base', help='git revision to compare with, e.g. the PR base')
    decisions_parser = commands.add_parser('decisions', help='check the decision records')
    decisions_commands = decisions_parser.add_subparsers(dest='action', required=True)
    decisions_commands.add_parser('check', parents=[repo_option], help='validate every decision record')
    args = parser.parse_args(argv)
    try:
        repo = repository.root(getattr(args, 'repo', Path.cwd()))
        match args.command, args.action if args.command != 'scaffold' else None:
            case 'scaffold', _:
                return _scaffold(repo, args.name, args.add_pts, lock)
            case 'decisions', _:
                return _report(decisions.check(repo), 'decision record(s)')
            case 'status', 'check':
                return _report(status.check(repo, args.base), 'status file(s)')
            case _:
                peps, problems = status.load(repo)
                print(status.summary(peps))  # noqa: T201
                return _report(CheckResult(len(peps), tuple(problems)), None)
    except PepToolsError as e:
        print(f'pep: {e}', file=sys.stderr)  # noqa: T201
        return 1


def _scaffold(repo: Path, name: str, add_pts: bool, lock: scaffold.Lock | None) -> int:
    """Scaffold a pep and list what it wrote."""
    done = scaffold.scaffold(repo, name, add_pts=add_pts, lock=lock)
    for path in done.files:
        print(f'wrote {path.relative_to(repo).as_posix()}')  # noqa: T201
    if done.workspace_entry:
        print(f'add this folder to {scaffold.WORKSPACE}:\n{done.workspace_entry}', end='')  # noqa: T201
    return 0


def _report(result: CheckResult, counted: str | None) -> int:
    """Print the problems of `result`, or the count of `counted` files when it has none; 1 on a problem."""
    if result.ok and counted:
        print(f'{result.valid} {counted} valid')  # noqa: T201
    for problem in result.problems:
        print(problem, file=sys.stderr)  # noqa: T201
    return 0 if result.ok else 1
