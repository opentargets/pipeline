"""A new workspace member: `pps scaffold <name> --kind one-time|incremental|shared`.

Creates `sources/<name>/`, the member `pps-<name>` (underscores become hyphens) on core,
with one example step, its settings model, a unit test and the settings schema, then
relocks the workspace with the uv of the Dockerfile. A datasource (`one-time`,
`incremental`) also gets `docs/sources/<name>/`: its status file, in `verifying`, and an
empty `decisions/` folder. A shared member gets no docs.

No DAG folder is created: the pin check validates a DAG's `pps.yaml` against the schema at
the tag of its `pps_version`, which the member has only once its first PR is merged and
released. The DAG folder comes in a later PR, in the `developing` phase.
"""

import argparse
import importlib
import json
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import yaml

from pps.errors import InvalidMemberNameError, MemberExistsError, NoUvPinError, PpsError, RelockError
from pps.schema import SCHEMA_FILE, member_schema, render
from pps.status import STATUS_FILE, Kind, Phase, Status
from pps.workspace import DOCKERFILE, DOCS, ROOT, SOURCES, MemberName

NAME = re.compile(r'[a-z][a-z0-9]*(?:_[a-z0-9]+)*')

SHARED = 'shared'

KINDS = (*Kind, SHARED)

UV_IMAGE = re.compile(r'ghcr\.io/astral-sh/uv:([^\s@]+)')

PYPROJECT = """\
[project]
name = "{package}"
version = "0.0.0"
description = "{description}"
authors = [{{ name = "Open Targets Core Team", email = "devs@opentargets.net" }}]
requires-python = "{requires_python}"
license = {{ text = "Apache-2.0" }}

dependencies = {dependencies}

[dependency-groups]
dev = {dev}
test = {test}

[tool.uv.sources]
pps = {{ workspace = true }}

[build-system]
requires = {build_requires}
build-backend = "{build_backend}"

[tool.pytest.ini_options]
testpaths = ["src", "tests"]
addopts = "--doctest-modules"

[tool.ruff]
extend = "../../../ruff.toml"
"""

STEPS = '''\
"""Steps of {package}."""

from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict


class ExampleSettings(BaseModel):
    """Settings of `example`.

    >>> ExampleSettings(destination='work/example.txt').message
    'hello from {package}'
    """

    model_config = ConfigDict(extra='forbid', frozen=True, use_attribute_docstrings=True)

    destination: str
    """Path of the text file the step writes."""
    message: str = 'hello from {package}'
    """Text the step writes."""


def example(session: Any, settings: ExampleSettings) -> None:
    """Write `settings.message` to `settings.destination`; an example to replace with a real step."""
    path = Path(settings.destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'{{settings.message}}\\n')
'''

TEST = """\
from pathlib import Path

from pps.step import resolve_step


def test_example_writes_the_message(tmp_path: Path):
    step, settings_model = resolve_step('{name}.example')
    destination = tmp_path / 'output' / 'example.txt'

    step(None, settings_model.model_validate({{'destination': str(destination), 'message': 'hi'}}))

    assert destination.read_text() == 'hi\\n'
"""

STATUS_HEADER = '# phases: verifying, approved, developing, tested, production, integrated (+ frozen if one-time)\n'


def pyproject(core: dict[str, Any], package: str, description: str) -> str:
    """The `pyproject.toml` of a new member, with the tool pins, Python range and build backend of core."""
    project, groups = core['project'], core['dependency-groups']
    return PYPROJECT.format(
        package=package,
        description=description,
        requires_python=project['requires-python'],
        dependencies=json.dumps(['pps', _requirement(project['dependencies'], 'pydantic')]),
        dev=json.dumps(groups['dev']),
        test=json.dumps([_requirement(groups['test'], 'pytest')]),
        build_requires=json.dumps(core['build-system']['requires']),
        build_backend=core['build-system']['build-backend'],
    )


def lock_command(root: Path) -> list[str]:
    """`uv lock` with the uv of the workspace Dockerfile: through uvx unless the uv on PATH is that one.

    Raises:
        NoUvPinError: If the Dockerfile names no uv image.
    """
    found = UV_IMAGE.search((root / DOCKERFILE).read_text()) if (root / DOCKERFILE).exists() else None
    if not found:
        raise NoUvPinError(f'{root / DOCKERFILE} names no ghcr.io/astral-sh/uv image to pin uv')
    pin = found[1]
    try:
        current = subprocess.run(['uv', '--version'], capture_output=True, text=True, check=False).stdout.split()
    except FileNotFoundError:
        current = []
    return ['uv', 'lock'] if current[1:2] == [pin] else ['uvx', f'uv@{pin}', 'lock']


def check_new(root: Path, name: str, kind: str) -> None:
    """Check that `name` can be scaffolded under the workspace `root`.

    Raises:
        InvalidMemberNameError: If the name is no snake_case identifier.
        MemberExistsError: If the member or its docs exist.
    """
    if not NAME.fullmatch(name):
        raise InvalidMemberNameError(f'{name!r} is not a snake_case name, e.g. gwas_catalog')
    if (member := root / SOURCES / name).exists():
        raise MemberExistsError(f'{member} exists')
    if kind != SHARED and (docs := root / DOCS / SOURCES / name).exists():
        raise MemberExistsError(f'{docs} exists')


def scaffold(root: Path, name: str, kind: str, lock: list[str] | None) -> list[Path]:
    """Write the member `name`, and the docs of a datasource, under the workspace `root`, then run `lock` there.

    `lock` is the relock command (`lock_command`); None skips the relock. On any failure,
    the folders the scaffold created are removed and the failure propagates. Returns the
    files written.

    Raises:
        InvalidMemberNameError: If the name is no snake_case identifier.
        MemberExistsError: If the member or its docs exist.
        RelockError: If the relock fails.
    """
    check_new(root, name, kind)
    member = root / SOURCES / name
    docs = root / DOCS / SOURCES / name
    created = [_first_missing(root, member), *([_first_missing(root, docs)] if kind != SHARED else [])]
    succeeded = False
    try:
        files = _write_member(root, name, kind, member, docs)
        if lock is not None:
            locked = subprocess.run(lock, cwd=root, capture_output=True, text=True, check=False)
            if locked.returncode != 0:
                raise RelockError(f'`{" ".join(lock)}` failed in {root}:\n{locked.stderr}')
        succeeded = True
    finally:
        if not succeeded:
            for folder in created:
                if folder.exists():
                    shutil.rmtree(folder)
    return files


def main(argv: list[str]) -> int:
    """Run `pps scaffold <name> --kind one-time|incremental|shared`."""
    parser = argparse.ArgumentParser(prog='pps scaffold', description='Create a workspace member.')
    parser.add_argument('name', help='snake_case folder name under sources/, e.g. gwas_catalog')
    parser.add_argument('--kind', required=True, choices=KINDS, help='a datasource (one-time, incremental) or shared')
    parser.add_argument('--root', type=Path, default=ROOT, help='pps workspace folder (default: %(default)s)')
    args = parser.parse_args(argv)
    root = args.root.resolve()

    try:
        check_new(root, args.name, args.kind)
        command = lock_command(root)
        written = scaffold(root, args.name, args.kind, command)
    except PpsError as e:
        print(e, file=sys.stderr)  # noqa: T201
        return 1
    for path in written:
        print(f'wrote {path.relative_to(root)}')  # noqa: T201
    print(f'relocked {root / "uv.lock"}')  # noqa: T201
    return 0


def _requirement(requirements: list[str], name: str) -> str:
    """The requirement on `name` among `requirements`, e.g. `pydantic>=2.11.0`."""
    return next(r for r in requirements if re.match(rf'{re.escape(name)}(?![\w.-])', r))


def _schema(root: Path, name: str, package: str) -> str:
    """The settings schema of the new member, its steps imported from its source folder."""
    src = str(root / SOURCES / name / 'src')
    sys.path.insert(0, src)
    importlib.invalidate_caches()
    try:
        return render(member_schema(package, root))
    finally:
        sys.path.remove(src)
        for module in [m for m in sys.modules if m.split('.')[0] == MemberName.of(name).module]:
            del sys.modules[module]


def _write(files: dict[Path, str]) -> None:
    """Write each file of `files`, creating its folders."""
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def _first_missing(root: Path, path: Path) -> Path:
    """The outermost folder of `path` under `root` that does not exist yet."""
    while path.parent != root and not path.parent.exists():
        path = path.parent
    return path


def _write_member(root: Path, name: str, kind: str, member: Path, docs: Path) -> list[Path]:
    """Write the member `name`, its settings schema and, for a datasource, its docs; the files written."""
    member_name = MemberName.of(name)
    package = member_name.package
    core = tomllib.loads((root / 'pyproject.toml').read_text())
    description = f'Steps of the {name} datasource' if kind != SHARED else f'{name}, shared by other members'
    src = member / 'src' / member_name.module
    files = {
        member / 'pyproject.toml': pyproject(core, package, description),
        src / '__init__.py': f'"""{description}."""\n',
        src / 'steps.py': STEPS.format(package=package),
        member / 'tests' / 'test_steps.py': TEST.format(name=name),
    }
    _write(files)
    files[member / SCHEMA_FILE] = _schema(root, name, package)
    if kind != SHARED:
        status = Status(source=name, kind=Kind(kind), phase=Phase.VERIFYING, member=package)
        files[docs / STATUS_FILE] = STATUS_HEADER + yaml.safe_dump(status.model_dump(mode='json'), sort_keys=False)
        files[docs / 'decisions' / '.gitkeep'] = ''
    _write(files)
    return list(files)
