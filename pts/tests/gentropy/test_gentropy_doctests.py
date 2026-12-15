"""The examples in the gentropy docstrings run, every module found rather than listed."""

import doctest
import importlib
import pkgutil

import pytest

import gentropy

MODULE_NAMES = sorted(module.name for module in pkgutil.walk_packages(gentropy.__path__, f'{gentropy.__name__}.'))


@pytest.mark.parametrize('module_name', MODULE_NAMES)
def test_docstring_examples(module_name: str) -> None:
    module = importlib.import_module(module_name)
    flags = doctest.NORMALIZE_WHITESPACE | doctest.ELLIPSIS | doctest.IGNORE_EXCEPTION_DETAIL
    assert doctest.testmod(module, optionflags=flags).failed == 0
