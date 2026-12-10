"""The `pep` command: `pep scaffold <name>`, `pep status [check [--base <rev>]]` and `pep decisions check`.

Each subcommand takes the repository with `--repo`, by default the git repository of the
current folder.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from pep_tools import decisions, scaffold, status
from pep_tools.errors import PepToolsError, RepositoryError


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
        repo = repository(getattr(args, 'repo', Path.cwd()))
        match args.command:
            case 'scaffold':
                return _scaffold(repo, args.name, args.add_pts, lock)
            case 'decisions':
                return _decisions(repo)
            case _:
                return _status(repo, args.action, getattr(args, 'base', None))
    except PepToolsError as e:
        print(f'pep: {e}', file=sys.stderr)  # noqa: T201
        return 1


def repository(folder: Path) -> Path:
    """The root of the git repository holding `folder`.

    Raises:
        RepositoryError: If `folder` is not in a git repository.
    """
    found = subprocess.run(
        ['git', '-C', str(folder), 'rev-parse', '--show-toplevel'], capture_output=True, text=True, check=False
    )
    if found.returncode != 0:
        raise RepositoryError(f'{folder} is not in a git repository')
    return Path(found.stdout.strip())


def _scaffold(repo: Path, name: str, add_pts: bool, lock: scaffold.Lock | None) -> int:
    """Scaffold a pep and list what it wrote."""
    done = scaffold.scaffold(repo, name, add_pts=add_pts, lock=lock)
    for path in done.files:
        print(f'wrote {path.relative_to(repo).as_posix()}')  # noqa: T201
    if done.workspace_entry:
        print(f'add this folder to {scaffold.WORKSPACE}:\n{done.workspace_entry}', end='')  # noqa: T201
    return 0


def _decisions(repo: Path) -> int:
    """Check the decision records; 1 when a problem is found."""
    result = decisions.check(repo)
    if result.ok:
        print(f'{result.valid} decision record(s) valid')  # noqa: T201
    for problem in result.problems:
        print(problem, file=sys.stderr)  # noqa: T201
    return 0 if result.ok else 1


def _status(repo: Path, action: str | None, base: str | None) -> int:
    """Print the summary, or check the status files; 1 when a problem is found."""
    if action == 'check':
        result = status.check(repo, base)
        problems = list(result.problems)
        if result.ok:
            print(f'{result.valid} status file(s) valid')  # noqa: T201
    else:
        print(status.summary(repo))  # noqa: T201
        problems = status.load(repo)[1]
    for problem in problems:
        print(problem, file=sys.stderr)  # noqa: T201
    return 1 if problems else 0
