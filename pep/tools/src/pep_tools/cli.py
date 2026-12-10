"""The `pep` command: `pep status [check [--base <rev>]]`.

Each subcommand takes the repository root with `--repo`, by default the git repository of
the current folder.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from pep_tools import status
from pep_tools.errors import PepToolsError


def main(argv: list[str] | None = None) -> int:
    """Run a `pep` subcommand and return its exit code: 0 on success, 1 on a problem."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--repo', type=Path, help='repository root (default: the git repository of the current folder)')
    parser = argparse.ArgumentParser(prog='pep', description='Tools of the platform ephemeral pipelines.')
    commands = parser.add_subparsers(dest='command', required=True)
    status_parser = commands.add_parser('status', parents=[common], help='summarise or check the status files')
    status_commands = status_parser.add_subparsers(dest='action')
    check_parser = status_commands.add_parser('check', help='validate every status file')
    check_parser.add_argument('--base', help='git revision to compare with, e.g. the PR base')
    args = parser.parse_args(argv)
    try:
        repo = (args.repo or _repo_root()).resolve()
        return _status(repo, args.action, getattr(args, 'base', None))
    except PepToolsError as e:
        print(f'pep: {e}', file=sys.stderr)  # noqa: T201
        return 1


def _status(repo: Path, action: str | None, base: str | None) -> int:
    """Print the summary, or check the status files; 1 when a problem is found."""
    if action == 'check':
        problems = status.check(repo, base)
        if not problems:
            print(f'{len(status.load(repo)[0])} status file(s) valid')  # noqa: T201
    else:
        print(status.summary(repo))  # noqa: T201
        problems = status.load(repo)[1]
    for problem in problems:
        print(problem, file=sys.stderr)  # noqa: T201
    return 1 if problems else 0


def _repo_root() -> Path:
    """The root of the git repository of the current folder, or the current folder outside one."""
    found = subprocess.run(['git', 'rev-parse', '--show-toplevel'], capture_output=True, text=True, check=False)
    return Path(found.stdout.strip()) if found.returncode == 0 else Path.cwd()
