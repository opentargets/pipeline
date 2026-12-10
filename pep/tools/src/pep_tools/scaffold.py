"""Scaffold a pep: `pep scaffold <name> [--add-pts]`.

A scaffold writes, for the snake_case `<name>`:

- the module `pep/pipelines/<name>/`: its `pyproject.toml` with the repository's ruff, ty
  and pytest pins, a copy of the repository's ruff rules, its lock, its package
  `pep_<name>` and one test;
- the DAG folder `orchestration/src/orchestration/dags/<name>/`: `config.yaml` with every
  top-level field empty, the DAG module, and an `.airflowignore` that hides the folder from
  Airflow until `config.yaml` is filled in;
- the status file `pep/docs/<name>/status.toml`, at `verifying`;
- a root folder of the pep in `pipeline.code-workspace`, before the repository root.

`--add-pts` makes the pep depend on pts at its latest release tag, from the git repository.
A failed scaffold removes every file it wrote and restores the workspace file.
"""

import re
import subprocess
import sys
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from pep_tools.errors import LockError, NoReleaseError, PepExistsError, RepositoryError
from pep_tools.names import PepName
from pep_tools.status import DAGS, DOCS, STATUS_FILE, Git

PIPELINES = 'pep/pipelines'
"""Folder of the pep modules, relative to the repository root."""
TOOLS_PYPROJECT = 'pep/tools/pyproject.toml'
"""The pyproject of pep-tools, whose tool pins a new pep copies."""
RUFF_CONFIG = 'ruff.toml'
"""The ruff rules of the repository, which a new pep copies as its own."""
WORKSPACE = 'pipeline.code-workspace'
"""The VS Code workspace of the repository, relative to its root."""
WORKSPACE_ANCHOR = r'"name"\s*:\s*"pipeline \(root\)"'
"""The pattern of the workspace folder a new pep's folder goes before."""
REPOSITORY_URL = 'https://github.com/opentargets/pipeline'
"""The git repository pts is installed from."""

Lock = Callable[[Path], None]
"""Locks the uv project in a folder, raising `LockError` when it fails."""

PYPROJECT = """\
[project]
name = "{distribution}"
version = "0.0.0"
description = ""
requires-python = ">=3.12,<3.14"
dependencies = [{dependencies}]

[dependency-groups]
dev = {dev}
test = {test}

[build-system]
requires = {build}
build-backend = "uv_build"

[tool.uv]
default-groups = ["dev", "test"]

[tool.pytest.ini_options]
testpaths = ["src", "tests"]
addopts = "--doctest-modules"
"""

PACKAGE = '''"""{name}: a platform ephemeral pipeline."""
'''

TEST = '''"""Tests of {module}."""

import {module}


def test_the_package_imports() -> None:
    assert {module}.__doc__
'''

CONFIG = """\
---
description: ''
env: test

environments:
  prod:
    input: {{}}
    output: ''
    scratchpad:
      pep_ref: '' # the release tag prod runs, {distribution}@v<date>
  test:
    input: {{}}
    output: ''
    scratchpad:
      pep_ref: '' # the full commit SHA of the branch under test

setup: []

infrastructure:
  clusters: {{}}

steps: {{}}
"""

DAG_MODULE = '''"""Airflow DAG of the pep {name}."""

from pathlib import Path

from airflow.sdk import DAG

from orchestration.dags.config.staging_pipeline import StagingDagConfig
from orchestration.utils import strhash
from orchestration.utils.common import shared_dag_args, shared_dag_kwargs
from orchestration.utils.staging import build_staging_dag

config = StagingDagConfig(Path(__file__).parent)

with DAG(
    dag_id=config.dag_id,
    description=config.dag.description,
    default_args=shared_dag_args,
    user_defined_filters={{'strhash': strhash}},
    max_active_runs=1,
    **shared_dag_kwargs,
) as dag:
    build_staging_dag(config)


if __name__ == '__main__':
    dag.test()
'''

AIRFLOWIGNORE = """\
# Airflow skips this DAG folder while config.yaml is a skeleton.
# Delete this file once config.yaml is filled in, in step 2 (develop and test).
*
"""

STATUS = """\
pep = "{name}"
phase = "verifying"
"""

FOLDER_ENTRY = '{{\n\t"name": "pep: {name}",\n\t"path": "{path}"\n}},\n'
"""The workspace folder of a pep, indented by the indent of the folders."""


@dataclass(frozen=True)
class Scaffolded:
    """What a scaffold wrote: the files of the pep, and a workspace folder entry it could not add.

    >>> Scaffolded(files=(Path('pep/docs/ukb_ppp/status.toml'),), workspace_entry=None).workspace_entry is None
    True
    """

    files: tuple[Path, ...]
    """The files written, the workspace file aside."""
    workspace_entry: str | None
    """The folder entry to add to the VS Code workspace by hand, when the file has no repository root folder."""


def scaffold(
    repo: Path, name: str, add_pts: bool = False, lock: Lock | None = None, git: Git | None = None
) -> Scaffolded:
    """Scaffold the pep `name` in `repo`, and add it to the VS Code workspace.

    `lock` locks the new module; the default runs `uv lock` with the uv the repository
    pins. `git` runs git; the default runs it for real.

    Raises:
        InvalidPepNameError: If `name` is not snake_case.
        PepExistsError: If the pep, or a DAG with its name, exists.
        NoReleaseError: With `add_pts`, if the repository has no pts release tag.
        RepositoryError: If the repository has no pep-tools to copy the tool pins from.
        LockError: If the lock fails.
    """
    pep = PepName.of(name)
    git = git or _git
    module = repo / PIPELINES / name
    folders = (module, repo / DAGS / name, repo / DOCS / name)
    if existing := [f for f in folders if f.exists()]:
        raise PepExistsError(f'{existing[0].relative_to(repo).as_posix()} exists')
    if dag := _dag_named(repo, name):
        raise PepExistsError(f'{dag} defines the DAG {name}')
    tools = _tools(repo)
    lock = lock or partial(_uv_lock, uv=_uv_pin(tools))
    files = _files(repo, pep, tools, [_pts_requirement(repo, git)] if add_pts else [])
    workspace = repo / WORKSPACE
    original = workspace.read_bytes() if workspace.exists() else None
    created = [f for f in _parents(repo, folders) if not f.exists()]
    try:
        for path, text in files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        lock(module)
        entry = add_to_workspace(repo, name)
    except BaseException:
        # a teardown: remove what the scaffold created, restore the workspace, then let the failure through
        for folder in sorted(created, key=lambda f: len(f.parts), reverse=True):
            if folder.exists():
                _remove_tree(folder)
        if original is not None:
            workspace.write_bytes(original)
        raise
    return Scaffolded((*files, module / 'uv.lock'), entry)


def add_to_workspace(repo: Path, name: str) -> str | None:
    """Add the pep `name` as a root folder of the VS Code workspace, before the repository root.

    The workspace file is edited as text, so its comments, line endings and indentation
    stay as they are. Return None when the folder was added or was there, and the folder
    entry to add by hand when the file has no repository root folder.
    """
    path = repo / WORKSPACE
    entry_path = f'{PIPELINES}/{name}'
    text = path.read_bytes().decode() if path.exists() else ''
    if re.search(rf'"path"\s*:\s*"{re.escape(entry_path)}"', text):
        return None
    lines = text.splitlines(keepends=True)
    code = [line.split('//', 1)[0] for line in lines]
    anchor = next((i for i, line in enumerate(code) if re.search(WORKSPACE_ANCHOR, line)), None)
    opening = (
        next((i for i in range(anchor - 1, -1, -1) if code[i].strip() == '{'), None) if anchor is not None else None
    )
    entry = FOLDER_ENTRY.format(name=name, path=entry_path)
    if opening is None:
        return entry
    indent = lines[opening][: len(lines[opening]) - len(lines[opening].lstrip())]
    unit = '\t' if indent.startswith('\t') or not indent else indent[: len(indent) // 2] or '  '
    newline = '\r\n' if lines[opening].endswith('\r\n') else '\n'
    lines[opening:opening] = [indent + line.replace('\t', unit) + newline for line in entry.splitlines()]
    path.write_bytes(''.join(lines).encode())
    return None


def _files(repo: Path, pep: PepName, tools: dict[str, Any], dependencies: list[str]) -> dict[Path, str]:
    """The files of a new pep, by path, with their text."""
    module = repo / PIPELINES / pep.folder
    dag = repo / DAGS / pep.folder
    return {
        module / 'pyproject.toml': PYPROJECT.format(
            distribution=pep.distribution,
            dependencies=', '.join(f'"{d}"' for d in dependencies),
            dev=_array(tools['dependency-groups']['dev']),
            test=_array(tools['dependency-groups']['test']),
            build=_array(tools['build-system']['requires']),
        ),
        module / RUFF_CONFIG: _ruff_rules(repo),
        module / 'src' / pep.module / '__init__.py': PACKAGE.format(name=pep.folder),
        module / 'tests' / f'test_{pep.module}.py': TEST.format(module=pep.module),
        dag / 'config.yaml': CONFIG.format(distribution=pep.distribution),
        dag / '__init__.py': DAG_MODULE.format(name=pep.folder),
        dag / '.airflowignore': AIRFLOWIGNORE,
        repo / DOCS / pep.folder / STATUS_FILE: STATUS.format(name=pep.folder),
    }


def _tools(repo: Path) -> dict[str, Any]:
    """The pyproject of pep-tools, whose tool pins a new pep copies."""
    path = repo / TOOLS_PYPROJECT
    if not path.exists():
        raise RepositoryError(f'{repo} has no {TOOLS_PYPROJECT} to copy the tool pins from')
    return tomllib.loads(path.read_text())


def _ruff_rules(repo: Path) -> str:
    """The ruff rules of the repository, which a pep keeps as its own from its scaffold on."""
    path = repo / RUFF_CONFIG
    if not path.exists():
        raise RepositoryError(f'{repo} has no {RUFF_CONFIG} to copy the ruff rules from')
    return path.read_text()


def _uv_pin(tools: dict[str, Any]) -> str:
    """The uv version the repository pins: the lower bound of the `uv_build` requirement of pep-tools.

    >>> _uv_pin({'build-system': {'requires': ['uv_build>=0.13.13,<0.14.0']}})
    '0.13.13'
    """
    requirement = next(r for r in tools['build-system']['requires'] if r.startswith('uv_build'))
    if not (found := re.search(r'>=\s*([0-9][0-9.]*)', requirement)):
        raise RepositoryError(f'the uv_build requirement {requirement!r} of {TOOLS_PYPROJECT} has no lower bound')
    return found[1]


def _dag_named(repo: Path, name: str) -> str | None:
    """The DAG file that already defines a DAG with the id `name`, if any."""
    dags = repo / DAGS
    if (dags / f'{name}.py').exists():
        return f'{DAGS}/{name}.py'
    for path in sorted(dags.rglob('*.py')) if dags.is_dir() else []:
        if re.search(rf'dag_id\s*=\s*[\'"]{re.escape(name)}[\'"]', path.read_text(errors='replace')):
            return path.relative_to(repo).as_posix()
    return None


def _parents(repo: Path, folders: tuple[Path, ...]) -> list[Path]:
    """Each of `folders`, and each of their parents inside `repo`."""
    return sorted({p for folder in folders for p in (folder, *folder.parents) if p != repo and repo in p.parents})


def _pts_requirement(repo: Path, git: Git) -> str:
    """The requirement on pts at its latest release, installed from the git repository.

    The latest release is the highest version, a final above its own release candidates.
    The `@` of the tag is percent-encoded, as uv reads a git URL with one `@` only.
    """
    listed = git(repo, 'tag', '--list', 'pts@v*').stdout.split()
    if not (releases := [t for t in listed if _release_key(t.removeprefix('pts@v'))]):
        raise NoReleaseError('no pts release tag pts@v<version> in the repository: fetch the tags')
    latest = max(releases, key=lambda t: _release_key(t.removeprefix('pts@v')))
    return f'pts @ git+{REPOSITORY_URL}@{latest.replace("@", "%40")}#subdirectory=pts'


def _release_key(version: str) -> tuple[int, ...]:
    """A sort key of a release version, `X.Y.Z` or `X.Y.ZrcN`, a final above its candidates; empty otherwise.

    >>> _release_key('27.3.0rc10') < _release_key('27.3.0') < _release_key('27.4.0rc1')
    True
    >>> _release_key('27.3.0rc11.dev1.feat-x.abc1234')
    ()
    """
    if not (found := re.fullmatch(r'(\d+)\.(\d+)\.(\d+)(?:rc(\d+))?', version)):
        return ()
    major, minor, patch, rc = found.groups()
    return (int(major), int(minor), int(patch), int(rc) if rc else sys.maxsize)


def _array(values: list[str]) -> str:
    """A TOML array of strings.

    >>> _array(['ruff==0.17.6', 'ty==0.0.115'])
    '["ruff==0.17.6", "ty==0.0.115"]'
    """
    return '[' + ', '.join(f'"{v}"' for v in values) + ']'


def _uv_lock(folder: Path, uv: str) -> None:
    """Lock the uv project in `folder` with `uv lock`, at the uv version `uv`."""
    command = ['uvx', f'uv@{uv}', 'lock', '--directory', str(folder)]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise LockError(f'uv lock failed in {folder}: {done.stderr.strip()}')


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run `git` in `repo`, returning its result without raising on a failure."""
    return subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True, check=False)


def _remove_tree(folder: Path) -> None:
    """Remove `folder` and everything in it."""
    for path in sorted(folder.rglob('*'), key=lambda p: len(p.parts), reverse=True):
        if path.is_dir() and not path.is_symlink():
            path.rmdir()
        else:
            path.unlink()
    folder.rmdir()
