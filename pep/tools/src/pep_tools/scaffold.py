"""Scaffold a member: `pep scaffold <member> [--add-pts]`.

A scaffold writes, for the snake_case `<member>`, the folder `pep/pipelines/<member>/`:

- `facts.md`, `decisions.md` and `status.toml` at `due-diligence`, the files every
  member holds, with suggested headings;
- `readme.md`, a `Makefile` with the targets `dev`, `test` and `lint`, `pyproject.toml`
  with the repository's ruff, ty and pytest pins, a copy of the repository's ruff rules,
  its lock, the package `src/pep_<member>/`, one test in `test/`, and the empty folders
  `docs/`, `assets/` and `data/`;

and a folder of the member in `pipeline.code-workspace`, before the repository root.

`--add-pts` makes the member depend on pts at its latest release tag, from the git
repository. The staging DAG, the runner files (an install script or a Dockerfile) and the
command line are the agent's to write, following the staging DAGs of orchestration. A
failed scaffold removes every file it wrote and restores the workspace file.
"""

import re
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from pep_tools.errors import LockError, MemberExistsError, NoReleaseError, RepositoryError
from pep_tools.names import MemberName
from pep_tools.repository import DAGS, MAKEFILE, PIPELINES, STATUS_FILE, git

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
testpaths = ["src", "test"]
addopts = "--doctest-modules"
"""

PACKAGE = '''"""{name}: a platform ephemeral pipeline."""
'''

TEST = '''"""Tests of {module}."""

import {module}


def test_the_package_imports() -> None:
    assert {module}.__doc__
'''

STATUS = """\
member = "{name}"
phase = "due-diligence"
"""

FACTS = """\
# {name}: facts

The due diligence on the source, as facts. Metadata collected from publications or
supplements goes into `data/` as structured files (TSV, CSV, JSON, Parquet), which this
file links to and summarises.

## Source

The study or resource, the release or data freeze ingested, and the day it was accessed.

## Publications

- <link to the publication>

## Data

| Name | Location | Format | Size or rows | Genome build | Notes |
| ---- | -------- | ------ | ------------ | ------------ | ----- |
| | | | | | |

## Feasibility

Whether the data can be ingested, how, and at what cost and risk.

## Open questions

- <question>
"""

DECISIONS = """\
# {name}: decisions

The calls made on the data, newest last. Each entry is dated, states the decision and
why, and cites its evidence: a link, a count, a sample, or a pointer into `facts.md`.

## <YYYY-MM-DD> <the decision, as a title>

Decision: <what was decided>.
Why: <the reason>, citing <the evidence>.
"""

README = """\
# {name}

`{distribution}`, a member of pep: see `facts.md` for the source, `decisions.md` for the
calls made on its data, and `status.toml` for its phase.

```sh
make dev test lint
uv run python -m {module} --help
```
"""

MAKEFILE_TEXT = """\
# The targets CI runs on every PR that touches this member, from development on.
.PHONY: dev test lint

dev:  ## Install the member with every dependency group
\tuv sync --locked --all-groups

test:  ## Run the tests and doctests
\tuv run --frozen pytest -rxs

lint:  ## Lint and type-check
\tuv run --frozen ruff check . && uv run --frozen ty check
"""

KEEP = ''
"""The text of the `.gitkeep` file that keeps an empty folder in git."""

FOLDER_ENTRY = '{{\n\t"name": "pep: {name}",\n\t"path": "{path}"\n}},\n'
"""The workspace folder of a member, indented by the indent of the folders."""


@dataclass(frozen=True)
class Scaffolded:
    """What a scaffold wrote: the files of the pep, and a workspace folder entry it could not add.

    >>> Scaffolded(files=(Path('pep/pipelines/ukb_ppp/status.toml'),), workspace_entry=None).workspace_entry is None
    True
    """

    files: tuple[Path, ...]
    """The files written, the workspace file aside."""
    workspace_entry: str | None
    """The folder entry to add to the VS Code workspace by hand, when the file has no repository root folder."""


def scaffold(repo: Path, name: str, add_pts: bool = False, lock: Lock | None = None) -> Scaffolded:
    """Scaffold the pep `name` in `repo`, and add it to the VS Code workspace.

    `lock` locks the new module; the default runs `uv lock` with the uv the repository
    pins.

    Raises:
        InvalidMemberNameError: If `name` is not snake_case.
        MemberExistsError: If the pep, or a DAG with its name, exists.
        NoReleaseError: With `add_pts`, if the repository has no pts release tag.
        RepositoryError: If the repository has no pep-tools to copy the tool pins from.
        LockError: If the lock fails.
    """
    pep = MemberName.of(name)
    module = repo / PIPELINES / name
    folders = (module, repo / DAGS / name)
    if existing := [f for f in folders if f.exists()]:
        raise MemberExistsError(f'{existing[0].relative_to(repo).as_posix()} exists')
    if dag := _dag_named(repo, name):
        raise MemberExistsError(f'{dag} defines the DAG {name}')
    tools = _tools(repo)
    lock = lock or partial(_uv_lock, uv=_uv_pin(tools))
    files = _files(repo, pep, tools, [_pts_requirement(repo)] if add_pts else [])
    workspace = repo / WORKSPACE
    original = workspace.read_bytes() if workspace.exists() else None
    created = [f for f in _parents(repo, folders) if not f.exists()]
    try:
        for path, text in files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        lock(module)
        entry = _add_to_workspace(repo, name)
    except BaseException:
        # a teardown: remove what the scaffold created, restore the workspace, then let the failure through
        for folder in sorted(created, key=lambda f: len(f.parts), reverse=True):
            if folder.exists():
                shutil.rmtree(folder)
        if original is not None:
            workspace.write_bytes(original)
        raise
    return Scaffolded((*files, module / 'uv.lock'), entry)


def _add_to_workspace(repo: Path, name: str) -> str | None:
    """The folder entry of the member `name` to add by hand, or None once the VS Code workspace holds it.

    The member goes in as a root folder before the repository root. The workspace file is
    edited as text, so its comments, line endings and indentation stay as they are. The edit
    is made only when the root folder is an object of its own, opened by a `{` line inside
    `"folders"`; any other layout (one line, `[{`) is left alone and the entry returned.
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
    folders = next((i for i, line in enumerate(code) if '"folders"' in line), None)
    entry = FOLDER_ENTRY.format(name=name, path=entry_path)
    if anchor is None or opening is None or folders is None or not folders < opening:
        return entry
    if any(brace in line for line in code[opening + 1 : anchor] for brace in '{}'):
        return entry
    indent = lines[opening][: len(lines[opening]) - len(lines[opening].lstrip())]
    unit = '\t' if indent.startswith('\t') or not indent else indent[: len(indent) // 2] or '  '
    newline = '\r\n' if lines[opening].endswith('\r\n') else '\n'
    lines[opening:opening] = [indent + line.replace('\t', unit) + newline for line in entry.splitlines()]
    path.write_bytes(''.join(lines).encode())
    return None


def _files(repo: Path, pep: MemberName, tools: dict[str, Any], requirements: list[str]) -> dict[Path, str]:
    """The files of a new pep, by path, with their text."""
    module = repo / PIPELINES / pep.folder
    return {
        module / STATUS_FILE: STATUS.format(name=pep.folder),
        module / 'facts.md': FACTS.format(name=pep.folder),
        module / 'decisions.md': DECISIONS.format(name=pep.folder),
        module / 'readme.md': README.format(name=pep.folder, distribution=pep.distribution, module=pep.module),
        module / MAKEFILE: MAKEFILE_TEXT,
        **{module / folder / '.gitkeep': KEEP for folder in ('docs', 'assets', 'data')},
        module / 'pyproject.toml': PYPROJECT.format(
            distribution=pep.distribution,
            dependencies=', '.join(f'"{d}"' for d in requirements),
            dev=_array(tools['dependency-groups']['dev']),
            test=_array(tools['dependency-groups']['test']),
            build=_array(tools['build-system']['requires']),
        ),
        module / RUFF_CONFIG: _ruff_rules(repo),
        module / 'src' / pep.module / '__init__.py': PACKAGE.format(name=pep.folder),
        module / 'test' / f'test_{pep.module}.py': TEST.format(module=pep.module),
    }


def _tools(repo: Path) -> dict[str, Any]:
    """The pyproject of pep-tools, whose tool pins a new pep copies."""
    path = repo / TOOLS_PYPROJECT
    if not path.exists():
        raise RepositoryError(f'{repo} has no {TOOLS_PYPROJECT} to copy the tool pins from')
    return tomllib.loads(path.read_text())


def _ruff_rules(repo: Path) -> str:
    """The ruff rules of the repository, which a member keeps as its own from its scaffold on."""
    path = repo / RUFF_CONFIG
    if not path.exists():
        raise RepositoryError(f'{repo} has no {RUFF_CONFIG} to copy the ruff rules from')
    return path.read_text()


def _uv_pin(tools: dict[str, Any]) -> str:
    """The uv version the repository pins: the lower bound of the `uv_build` requirement of pep-tools.

    >>> _uv_pin({'build-system': {'requires': ['uv_build>=0.13.13,<0.14.0']}})
    '0.13.13'
    """
    requirement = next((r for r in tools['build-system']['requires'] if r.startswith('uv_build')), '')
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


def _pts_requirement(repo: Path) -> str:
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
