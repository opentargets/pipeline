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
# Packages get the next rc version; pep-tools (pep/tools/) is one of them. Each pep, a
# uv project in pep/pipelines/<name>/ with its own lock, gets a date version,
# `YYYY.M.D` (UTC) with a `.N` suffix for a later release on the same day, tagged
# `pep-<name>@v<version>`, when its folder changed outside Markdown since its last tag.

import os
import sys
import tomllib
from datetime import UTC, date, datetime
from pathlib import Path

from packaging.version import Version
from tag import (
    PACKAGES,
    bail,
    get_package_version,
    get_release_tags,
    package_folder,
    subprocess_run,
)

DEPENDANTS: dict[str, tuple[str, ...]] = {'datamodels': ('pts', 'pos')}
PEPS = Path('pep/pipelines')
"""The folder of the peps, each a uv project with its own lock."""
DATE_VARIABLE = 'PR_RELEASE_DATE'
"""An ISO date that replaces today's UTC date in pep versions, for tests."""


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
    changed = [p for p in PACKAGES if has_changed(p, get_release_tags(p, merged='origin/main'))]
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


# peps
######


def get_next_date_version(versions: list[Version]) -> Version:
    today = date.fromisoformat(os.environ[DATE_VARIABLE]) if DATE_VARIABLE in os.environ else datetime.now(UTC).date()
    version = Version(f'{today.year}.{today.month}.{today.day}')
    same_day = [v.release[3] if len(v.release) > 3 else 0 for v in versions if v.release[:3] == version.release]
    return Version(f'{version}.{max(same_day) + 1}') if same_day else version


def pep_distribution(folder: str) -> str:
    """The distribution of the pep in `folder`, `pep-<folder in kebab case>`, as pep-tools names it."""
    return 'pep-' + folder.replace('_', '-')


def pep_folders() -> dict[str, Path]:
    """The folder of each pep, by distribution name, which is `pep-<folder in kebab case>`."""
    found = {}
    for folder in sorted(path.parent for path in PEPS.glob('*/pyproject.toml')):
        name = tomllib.loads((folder / 'pyproject.toml').read_text())['project']['name']
        if name != (expected := pep_distribution(folder.name)):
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
    peps = pep_bumps()
    bumps = package_bumps + peps

    if not bumps:
        print('no packages changed', file=sys.stderr)
        return

    for package, version in package_bumps:
        subprocess_run(['uv', '--directory', package_folder(package).as_posix(), 'version', str(version)])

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
