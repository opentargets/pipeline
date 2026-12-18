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
# with a changed file and, transitively, its dependants (`pr.DEPENDANTS`). A changed file outside
# every package (CI, scripts, root config) means every package.
#
# usage: changed_packages.py <base> <head>

import json
import sys

from pr import DEPENDANTS
from tag import PACKAGES, subprocess_run


def packages_to_test(files: list[str]) -> list[str]:
    changed: set[str] = set()
    for file in files:
        top = file.split('/', 1)[0] if '/' in file else ''
        if top not in PACKAGES:
            return list(PACKAGES)
        changed.add(top)
    todo = list(changed)
    while todo:
        for user in DEPENDANTS.get(todo.pop(), ()):
            if user not in changed:
                changed.add(user)
                todo.append(user)
    return [p for p in PACKAGES if p in changed]


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit('usage: changed_packages.py <base> <head>')
    base, head = sys.argv[1:]
    files = subprocess_run(['git', 'diff', '--name-only', f'{base}...{head}']).split()
    print(json.dumps(packages_to_test(files)))


if __name__ == '__main__':
    main()
