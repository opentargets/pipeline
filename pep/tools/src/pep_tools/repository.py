"""The repository pep-tools works in: where its parts live, and how git runs in it.

>>> PIPELINES, FILES
('pep/pipelines', ('facts.md', 'decisions.md', 'status.toml'))
"""

import subprocess
from pathlib import Path
from typing import Protocol

from pep_tools.errors import RepositoryError

PIPELINES = 'pep/pipelines'
"""Folder of the members, relative to the repository root."""
DAGS = 'orchestration/src/orchestration/dags'
"""Folder of the DAG folders, relative to the repository root."""
STATUS_FILE = 'status.toml'
"""Name of the status file of a member."""
FILES = ('facts.md', 'decisions.md', STATUS_FILE)
"""The files every member holds in every phase."""
MAKEFILE = 'Makefile'
"""The file a member registers from development on, whose targets CI runs."""
AIRFLOWIGNORE = '.airflowignore'
"""The file that hides a DAG folder from Airflow while its config is a skeleton."""


class Git(Protocol):
    """A runner of git in a repository, which returns the result of a command without raising on its failure."""

    def __call__(self, repo: Path, /, *args: str) -> subprocess.CompletedProcess[str]:
        """Run `git <args>` in `repo`."""
        ...


def git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """The result of `git <args>` run in `repo`, a failure included.

    >>> git(Path('/'), '--version').stdout.startswith('git version')
    True
    """
    return subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True, check=False)


def root(folder: Path) -> Path:
    """The root of the git repository holding `folder`.

    Raises:
        RepositoryError: If `folder` is not in a git repository.
    """
    found = git(folder, 'rev-parse', '--show-toplevel')
    if found.returncode != 0:
        raise RepositoryError(f'{folder} is not in a git repository')
    return Path(found.stdout.strip())
