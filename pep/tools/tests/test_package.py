"""Tests of pep-tools as a package: it runs on the Python standard library alone."""

import ast
import sys
import tomllib
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]


def test_pep_tools_declares_no_runtime_dependency() -> None:
    project = tomllib.loads((PACKAGE / 'pyproject.toml').read_text())['project']
    assert project['dependencies'] == []
    assert 'optional-dependencies' not in project


def test_pep_tools_imports_the_standard_library_and_itself_only() -> None:
    imported = set()
    for path in (PACKAGE / 'src' / 'pep_tools').rglob('*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                imported |= {alias.name.split('.')[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported.add(node.module.split('.')[0])
    assert imported - sys.stdlib_module_names - {'pep_tools'} == set()
