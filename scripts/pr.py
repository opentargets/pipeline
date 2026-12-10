#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13"
# dependencies = [
#   "packaging>=26.2",
# ]
# ///
# ruff: noqa: T201

# RELEASE BUMP SCRIPT
#####################
#
# For each package changed since its last release tag on main: bump it, commit all
# bumps in one commit, tag each one and push.
#
# Packages and pps core get the next rc version. pps workspace members get a date
# version, `YYYY.M.D` (UTC), with a `.N` suffix for a later release on the same day.
# A member is released when, since its last tag, any of these changed: its folder,
# the folder of a member it depends on, its own lockfile export or its stage in
# pps/Dockerfile (the stage named after its folder); and whenever a member it
# depends on is released. Core is judged the same way on its own files, its export
# and the Dockerfile outside member stages. Docs, skills, Markdown and core's tests
# (pps/tests/) never release a workspace member or core.
#
# Each pep, a uv project in pep/pipelines/<name>/ with its own lock, gets a date
# version too, tagged `pep-<name>@v<version>`, when its folder changed outside
# Markdown since its last tag. pep-tools (pep/tools/) is a package with rc versions.

import atexit
import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from datetime import UTC, date, datetime
from functools import cache
from pathlib import Path, PurePosixPath
from types import ModuleType
from typing import Any

from packaging.version import Version
from tag import (
    PACKAGES,
    WORKSPACE,
    bail,
    get_package_version,
    get_release_tags,
    load_workspace,
    member_dirs,
    package_folder,
    subprocess_run,
)

DEPENDANTS: dict[str, tuple[str, ...]] = {'datamodels': ('pts', 'pos')}
PEPS = Path('pep/pipelines')
"""The folder of the peps, each a uv project with its own lock."""
DATE_VARIABLE = 'PR_RELEASE_DATE'
"""An ISO date that replaces today's UTC date in member versions, for tests."""


def has_changed(package: str, versions: list[Version]) -> bool:
    if not versions:
        return True  # never released
    diff = subprocess_run([
        'git',
        'diff',
        '--name-only',
        f'{package}@v{versions[-1]}',
        'HEAD',
        '--',
        f'{package_folder(package).as_posix()}/',
        *(f'{dep}/' for dep, users in DEPENDANTS.items() if package in users),
    ])
    return bool(diff)


def get_next_version(package: str, current: Version, versions: list[Version]) -> Version:
    latest_rc = 0
    for v in versions:
        if v.release != current.release:
            continue
        if not v.is_prerelease:
            bail(f'final release {package}@v{v} already exists; bump the release base first')
        if v.pre and v.pre[0] == 'rc':
            latest_rc = max(latest_rc, v.pre[1])
    next_version = Version(f'{current.base_version}rc{latest_rc + 1}')
    if next_version < current:
        bail(f'{next_version} < current {current}, check pyproject.toml')
    if next_version == current:
        bail(
            f'{package} is already at {current} but tag {package}@v{current} does not exist; '
            f'set the version to {current.base_version}rc{latest_rc} in pyproject.toml'
        )
    return next_version


def packages_to_bump() -> list[str]:
    packages = [p for p in PACKAGES if p != WORKSPACE]
    changed = [p for p in packages if has_changed(p, get_release_tags(p, merged='origin/main'))]
    return dependencies_first(changed)


def dependencies_first(packages: list[str]) -> list[str]:
    """Order `packages` so each one follows the packages in `DEPENDANTS` it depends on."""
    ordered: list[str] = []

    def visit(package: str) -> None:
        if package in ordered:
            return
        for dep, users in DEPENDANTS.items():
            if package in users and dep in packages:
                visit(dep)
        ordered.append(package)

    for package in packages:
        visit(package)
    return ordered


# pps workspace
###############


def get_next_date_version(versions: list[Version]) -> Version:
    today = date.fromisoformat(os.environ[DATE_VARIABLE]) if DATE_VARIABLE in os.environ else datetime.now(UTC).date()
    version = Version(f'{today.year}.{today.month}.{today.day}')
    same_day = [v.release[3] if len(v.release) > 3 else 0 for v in versions if v.release[:3] == version.release]
    return Version(f'{version}.{max(same_day) + 1}') if same_day else version


def is_ignored(path: str) -> bool:
    """Markdown, `.agents/` folders, and the docs of the workspace (`pps/docs/`)."""
    parts = PurePosixPath(path).parts
    docs = parts[:2] == (WORKSPACE, 'docs')
    return path.endswith('.md') or '.agents' in parts[:-1] or docs


def own_paths(member: Any) -> list[str]:
    """Git pathspecs of `member`'s files; core's lockfile and Dockerfile are judged apart, its tests never."""
    if member.name:
        return [f'{WORKSPACE}/{member.path.as_posix()}/']
    excluded = ('sources/', 'tests/', 'uv.lock', 'Dockerfile')
    return [f'{WORKSPACE}/', *(f':(exclude){WORKSPACE}/{p}' for p in excluded)]


@cache
def checkout(ref: str) -> Path:
    """The workspace folder at `ref`, extracted to a temporary folder."""
    archive = subprocess.run(['git', 'archive', ref, WORKSPACE], capture_output=True, check=True).stdout
    folder = Path(tempfile.mkdtemp(prefix='pr-'))
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(folder, filter='data')
    return folder / WORKSPACE


def lockfile_export(package: str, ref: str | None = None) -> str:
    """The third-party closure of `package` in the workspace lockfile at `ref` (default: the working tree)."""
    folder = checkout(ref) if ref else load_workspace().ROOT
    cmd = ['uv', 'export', '--frozen', '--no-dev', '--no-header', '--no-emit-workspace', '--package', package]
    result = subprocess.run(cmd, cwd=folder, capture_output=True, text=True)
    if result.returncode != 0:
        bail(f'uv export of {package} at {ref or "HEAD"} failed, so its release cannot be decided: {result.stderr}')
    return result.stdout


def dockerfile_part(workspace: ModuleType, member: Any, all_members: list[Any], ref: str) -> str:
    """`member`'s stage of the workspace Dockerfile at `ref`; for core, the text outside member stages."""
    show = subprocess.run(['git', 'show', f'{ref}:{WORKSPACE}/{workspace.DOCKERFILE}'], capture_output=True, text=True)
    stages = workspace.dockerfile_stages(show.stdout if show.returncode == 0 else '')
    if member.name:
        return stages.get(member.name.lower(), '')
    names = {m.name.lower() for m in all_members if m.name}
    return ''.join(text for name, text in stages.items() if name not in names)


def member_changed(workspace: ModuleType, member: Any, all_members: list[Any]) -> bool:
    versions = get_release_tags(member.package, merged='origin/main')
    if not versions:
        return True  # never released
    tag = f'{member.package}@v{versions[-1]}'
    by_package = {m.package: m for m in all_members}
    watched = [member, *(by_package[p] for p in sorted(workspace.dependencies(all_members, member.package)))]
    for m in watched:  # one diff each: an exclude pathspec applies to the whole diff
        diff = subprocess_run(['git', 'diff', '--name-only', tag, 'HEAD', '--', *own_paths(m)])
        if any(not is_ignored(path) for path in diff.splitlines()):
            return True
    if lockfile_export(member.package, tag) != lockfile_export(member.package):
        return True
    return dockerfile_part(workspace, member, all_members, tag) != dockerfile_part(
        workspace, member, all_members, 'HEAD'
    )


def workspace_bumps() -> list[tuple[str, Version]]:
    """The next rc of core if core changed, and a date version for each member to release."""
    if not Path(WORKSPACE).is_dir():
        return []
    workspace = load_workspace()
    all_members = workspace.members(workspace.ROOT)
    changed = {m.package for m in all_members if member_changed(workspace, m, all_members)}
    bumps = []
    for member in workspace.dependants(all_members, changed):
        versions = get_release_tags(member.package, merged='origin/main')
        if member.name:
            bumps.append((member.package, get_next_date_version(versions)))
        else:
            bumps.append((member.package, get_next_version(member.package, get_package_version(WORKSPACE), versions)))
    return bumps


# peps
######


def pep_folders() -> dict[str, Path]:
    """The folder of each pep, by distribution name, which is `pep-<folder in kebab case>`."""
    found = {}
    for folder in sorted(path.parent for path in PEPS.glob('*/pyproject.toml')):
        name = tomllib.loads((folder / 'pyproject.toml').read_text())['project']['name']
        if name != (expected := 'pep-' + folder.name.replace('_', '-')):
            bail(f'{folder}/pyproject.toml names the pep {name}, not {expected}, the name of its folder')
        found[name] = folder
    return found


def pep_changed(package: str, folder: Path) -> bool:
    """Whether `package` was never released, or its folder changed outside Markdown since its last tag."""
    versions = get_release_tags(package, merged='origin/main')
    if not versions:
        return True
    diff = subprocess_run(['git', 'diff', '--name-only', f'{package}@v{versions[-1]}', 'HEAD', '--', f'{folder}/'])
    return any(not path.endswith('.md') for path in diff.splitlines())


def pep_bumps() -> list[tuple[str, Version]]:
    """A date version for each pep to release."""
    return [
        (package, get_next_date_version(get_release_tags(package, merged='origin/main')))
        for package, folder in pep_folders().items()
        if pep_changed(package, folder)
    ]


def main():
    package_bumps = []
    for package in packages_to_bump():
        tags = get_release_tags(package, merged='origin/main')
        current = get_package_version(package)
        package_bumps.append((package, get_next_version(package, current, tags)))
    member_bumps = workspace_bumps()
    peps = pep_bumps()
    bumps = package_bumps + member_bumps + peps

    if not bumps:
        print('no packages changed', file=sys.stderr)
        return

    for package, version in package_bumps:
        subprocess_run(['uv', '--directory', package_folder(package).as_posix(), 'version', str(version)])
    for package, version in member_bumps:
        subprocess_run(['uv', '--directory', WORKSPACE, 'version', '--package', package, str(version), '--no-sync'])

    for package, _ in package_bumps:
        folder = package_folder(package).as_posix()
        subprocess_run(['uv', '--directory', folder, 'lock', '--check'])
        subprocess_run(['git', 'add', f'{folder}/pyproject.toml', f'{folder}/uv.lock'])
    folders = pep_folders()
    for package, version in peps:
        folder = folders[package].as_posix()
        subprocess_run(['uv', '--directory', folder, 'version', str(version), '--no-sync'])
        subprocess_run(['uv', '--directory', folder, 'lock', '--check'])
        subprocess_run(['git', 'add', f'{folder}/pyproject.toml', f'{folder}/uv.lock'])
    if member_bumps:
        folders = {**member_dirs(), WORKSPACE: Path(WORKSPACE)}
        subprocess_run(['uv', '--directory', WORKSPACE, 'lock', '--check'])
        pyprojects = [f'{folders[p].as_posix()}/pyproject.toml' for p, _ in member_bumps]
        subprocess_run(['git', 'add', f'{WORKSPACE}/uv.lock', *pyprojects])

    summary = ', '.join(f'{p} to {v}' for p, v in bumps)
    message = f'Bump {summary}'
    if len(message) > 50:
        message = f'Bump versions\n\n{summary}'
    subprocess_run(['git', 'commit', '-m', message])

    for package, version in bumps:
        subprocess_run(['git', 'tag', f'{package}@v{version}'])

    subprocess_run(['git', 'push', 'origin', 'HEAD:main'])
    for package, version in bumps:
        subprocess_run(['git', 'push', 'origin', f'refs/tags/{package}@v{version}'])

    print(f'bumped {len(bumps)} packages: {summary}', file=sys.stderr)


if __name__ == '__main__':
    main()
