#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13"
# dependencies = [
#   "packaging>=26.2",
# ]
# ///
# ruff: noqa: T201

# PACKAGES TO TEST
##################
#
# Prints, as a JSON list, the packages a change between two commits needs tested: each package
# with a changed file, transitively the packages that import it (`pr.DEPENDANTS`), and the packages
# whose tests read its files (`READERS`, not transitive). A changed file outside every package (CI,
# scripts, root config) means every package.
#
# usage: changed_packages.py <base> <head>

import json
import sys

from pr import DEPENDANTS
from tag import PACKAGES, subprocess_run

# Packages whose tests read another package's files (its config.yaml, pyproject.toml): keep in step
# with the tests.
READERS: dict[str, tuple[str, ...]] = {
    'pis': ('pts', 'orchestration', 'pos'),
    'pts': ('orchestration', 'pos'),
    'orchestration': ('pos',),
}


def packages_to_test(files: list[str]) -> list[str]:
    changed: set[str] = set()
    for file in files:
        top = file.split('/', 1)[0] if '/' in file else ''
        if top not in PACKAGES:
            return list(PACKAGES)
        changed.add(top)
    tested = set(changed)
    todo = list(changed)
    while todo:
        for user in DEPENDANTS.get(todo.pop(), ()):
            if user not in tested:
                tested.add(user)
                todo.append(user)
    for package in changed:
        tested.update(READERS.get(package, ()))
    return [p for p in PACKAGES if p in tested]


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit('usage: changed_packages.py <base> <head>')
    base, head = sys.argv[1:]
    # --no-renames: a moved file counts for the package it left too
    files = subprocess_run(['git', 'diff', '--no-renames', '--name-only', f'{base}...{head}']).split()
    print(json.dumps(packages_to_test(files)))


if __name__ == '__main__':
    main()
