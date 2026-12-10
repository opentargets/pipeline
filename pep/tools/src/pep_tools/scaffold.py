"""Scaffold a pep: `pep scaffold <name> [--add-pts]`.

A scaffold writes, for the snake_case `<name>`:

- the module `pep/pipelines/<name>/`: its `pyproject.toml` with the repository's ruff, ty
  and pytest pins, its lock, its package `pep_<name>` and one test;
- the DAG folder `orchestration/src/orchestration/dags/<name>/`: `config.yaml` with every
  top-level field empty, the DAG module, and an `.airflowignore` that hides the folder from
  Airflow until `config.yaml` is filled in;
- the status file `pep/docs/<name>/status.toml`, at `verifying`;
- a root folder of the pep in `pipeline.code-workspace`, before the repository root.

`--add-pts` makes the pep depend on pts at its latest release tag, from the git repository.
A failed scaffold removes every file it wrote and restores the workspace file.
"""

import subprocess
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pep_tools.errors import LockError, NoReleaseError, PepExistsError
from pep_tools.names import PepName
from pep_tools.status import DAGS, DOCS, STATUS_FILE, Git

PIPELINES = 'pep/pipelines'
"""Folder of the pep modules, relative to the repository root."""
TOOLS_PYPROJECT = 'pep/tools/pyproject.toml'
"""The pyproject of pep-tools, whose tool pins a new pep copies."""
WORKSPACE = 'pipeline.code-workspace'
"""The VS Code workspace of the repository, relative to its root."""
WORKSPACE_ANCHOR = '"name": "pipeline (root)"'
"""The workspace folder a new pep's folder goes before."""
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

[tool.ruff]
extend = "../../../ruff.toml"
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
      pep_ref: ''  # the release tag prod runs, {distribution}@v<date>
  test:
    input: {{}}
    output: ''
    scratchpad:
      pep_ref: ''  # the full commit SHA of the branch under test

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

    `lock` locks the new module; the default runs `uv lock`. `git` runs git; the default
    runs it for real.

    Raises:
        InvalidPepNameError: If `name` is not snake_case.
        PepExistsError: If the module, DAG or docs folder of the pep exists.
        NoReleaseError: With `add_pts`, if the repository has no pts release tag.
        LockError: If the lock fails.
    """
    pep = PepName.of(name)
    lock = lock or _uv_lock
    git = git or _git
    module = repo / PIPELINES / name
    folders = (module, repo / DAGS / name, repo / DOCS / name)
    if existing := [f for f in folders if f.exists()]:
        raise PepExistsError(f'{existing[0].relative_to(repo).as_posix()} exists')
    dependencies = [_pts_requirement(repo, git)] if add_pts else []
    files = _files(repo, pep, dependencies)
    written: list[Path] = []
    try:
        for path, text in files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            written.append(path)
        lock(module)
        written.append(module / 'uv.lock')
    except BaseException:
        # a teardown: remove what the scaffold wrote, then let the failure through
        for folder in folders:
            if folder.exists():
                _remove_tree(folder)
        _remove_empty_parents(repo, [repo / PIPELINES, repo / DOCS])
        raise
    return Scaffolded(tuple(written), add_to_workspace(repo, name))


def add_to_workspace(repo: Path, name: str) -> str | None:
    """Add the pep `name` as a root folder of the VS Code workspace, before the repository root.

    The workspace file is edited as text, so its comments and layout stay as they are.
    Return None when the folder was added or was there, and the folder entry to add by hand
    when the file has no repository root folder.
    """
    path = repo / WORKSPACE
    entry_path = f'{PIPELINES}/{name}'
    text = path.read_text() if path.exists() else ''
    if f'"path": "{entry_path}"' in text:
        return None
    lines = text.splitlines(keepends=True)
    anchor = next((i for i, line in enumerate(lines) if WORKSPACE_ANCHOR in line), None)
    opening = next((i for i in range(anchor - 1, -1, -1) if lines[i].strip() == '{'), None) if anchor else None
    entry = FOLDER_ENTRY.format(name=name, path=entry_path)
    if opening is None:
        return entry
    indent = lines[opening][: len(lines[opening]) - len(lines[opening].lstrip())]
    lines[opening:opening] = [indent + line for line in entry.splitlines(keepends=True)]
    path.write_text(''.join(lines))
    return None


def _files(repo: Path, pep: PepName, dependencies: list[str]) -> dict[Path, str]:
    """The files of a new pep, by path, with their text."""
    tools = tomllib.loads((repo / TOOLS_PYPROJECT).read_text())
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
        module / 'src' / pep.module / '__init__.py': PACKAGE.format(name=pep.folder),
        module / 'tests' / f'test_{pep.module}.py': TEST.format(module=pep.module),
        dag / 'config.yaml': CONFIG.format(distribution=pep.distribution),
        dag / '__init__.py': DAG_MODULE.format(name=pep.folder),
        dag / '.airflowignore': AIRFLOWIGNORE,
        repo / DOCS / pep.folder / STATUS_FILE: STATUS.format(name=pep.folder),
    }


def _pts_requirement(repo: Path, git: Git) -> str:
    """The requirement on pts at its latest release tag, installed from the git repository.

    The `@` of the tag is percent-encoded, as uv reads a git URL with one `@` only.
    """
    listed = git(repo, 'tag', '--list', 'pts@v*', '--sort=-creatordate').stdout.split()
    if not (releases := [t for t in listed if '.dev' not in t]):
        raise NoReleaseError('no pts release tag pts@v<version> in the repository: fetch the tags')
    return f'pts @ git+{REPOSITORY_URL}@{releases[0].replace("@", "%40")}#subdirectory=pts'


def _array(values: list[str]) -> str:
    """A TOML array of strings.

    >>> _array(['ruff==0.17.6', 'ty==0.0.115'])
    '["ruff==0.17.6", "ty==0.0.115"]'
    """
    return '[' + ', '.join(f'"{v}"' for v in values) + ']'


def _uv_lock(folder: Path) -> None:
    """Lock the uv project in `folder` with `uv lock`."""
    done = subprocess.run(['uv', 'lock', '--directory', str(folder)], capture_output=True, text=True, check=False)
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


def _remove_empty_parents(repo: Path, folders: list[Path]) -> None:
    """Remove each of `folders` that is empty, and its empty parents up to `repo`."""
    for folder in folders:
        while folder != repo and folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()
            folder = folder.parent
