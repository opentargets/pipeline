"""Tests for the settings schema of a member: `pps schema --package pps-<member> [--check]`."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from pydantic import BaseModel

from pps.core import TOOLS
from pps.errors import InvalidStepError, NotAMemberError
from pps.schema import main, member_schema
from pps.step import resolve_step


class BaseSettings(BaseModel):
    source: str
    partitions: int = 10


class LeafSettings(BaseModel):
    destination: str


class OtherSettings(BaseModel):
    path: str


class RenamedSettings(BaseModel):
    target: str


def base_step(session: Any, settings: BaseSettings) -> None: ...


def leaf_step(session: Any, settings: LeafSettings) -> None: ...


def other_step(session: Any, settings: OtherSettings) -> None: ...


def helper(value: str) -> str:
    """A function without settings, not a step."""
    return value


def pyproject(name: str, dependencies: list[str]) -> str:
    sources = ''.join(f'{d} = {{ workspace = true }}\n' for d in dependencies)
    return f'[project]\nname = "{name}"\ndependencies = {json.dumps(dependencies)}\n[tool.uv.sources]\n{sources}'


def steps_module(name: str, **functions: Any) -> ModuleType:
    module = ModuleType(name)
    for function_name, function in functions.items():
        function.__module__ = name
        setattr(module, function_name, function)
    module.BaseModel = BaseModel  # ty: ignore[missing-attribute]
    return module


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A workspace: `leaf` depends on `base`, which depends on core; `bare` has no steps module."""
    files = {
        'pyproject.toml': pyproject('PPS', []),
        'sources/base/pyproject.toml': pyproject('pps-base', ['pps']),
        'sources/leaf/pyproject.toml': pyproject('pps-leaf', ['pps', 'pps-base']),
        'sources/other/pyproject.toml': pyproject('pps-other', ['pps']),
        'sources/bare/pyproject.toml': pyproject('pps-bare', ['pps']),
    }
    for path, text in files.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)
    for name in ('base', 'leaf', 'other', 'bare'):
        monkeypatch.setitem(sys.modules, f'pps_{name}', ModuleType(f'pps_{name}'))
    modules = {
        'pps_base.steps': steps_module('pps_base.steps', base_step=base_step, helper=helper),
        'pps_leaf.steps': steps_module('pps_leaf.steps', leaf_step=leaf_step),
        'pps_other.steps': steps_module('pps_other.steps', other_step=other_step),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return tmp_path


def test_schema_is_a_tool():
    assert TOOLS['schema'] is main


def test_a_member_schema_covers_its_steps_and_those_of_its_dependencies(root: Path):
    schema = member_schema('pps-leaf', root)

    assert schema == {
        'base.base_step': BaseSettings.model_json_schema(),
        'leaf.leaf_step': LeafSettings.model_json_schema(),
    }


def test_a_member_without_steps_has_an_empty_schema(root: Path):
    assert member_schema('pps-bare', root) == {}


def test_core_has_no_schema(root: Path):
    with pytest.raises(NotAMemberError, match='pps is not a workspace member'):
        member_schema('pps', root)


def test_a_missing_import_inside_a_steps_module_is_raised(root: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delitem(sys.modules, 'pps_bare')
    with pytest.raises(ModuleNotFoundError, match='pps_bare'):
        member_schema('pps-bare', root)


def reexported_step(session: Any, settings: OtherSettings) -> None: ...


def _private_step(session: Any, settings: OtherSettings) -> None: ...


def bad_step(session: Any, settings: dict) -> None: ...


def test_a_member_schema_holds_exactly_the_steps_the_runtime_resolves(root: Path):
    """Re-exported and underscored steps run, so they are in the schema; a non-pydantic `settings` is not a step."""
    module = ModuleType('pps_other.steps')
    for name, obj in {
        'reexported_step': reexported_step,  # defined in this test module, re-exported
        '_private_step': _private_step,
        'bad_step': bad_step,
        'helper': helper,
        'OtherSettings': OtherSettings,
    }.items():
        setattr(module, name, obj)
    sys.modules['pps_other.steps'] = module

    schema = member_schema('pps-other', root)

    assert sorted(schema) == ['other._private_step', 'other.reexported_step']
    for name in vars(module):
        if name.startswith('__'):
            continue
        try:
            resolve_step(f'other.{name}')
        except InvalidStepError:
            assert f'other.{name}' not in schema
        else:
            assert f'other.{name}' in schema


def test_schema_writes_the_member_schema_file(root: Path):
    assert main(['--package', 'pps-leaf', '--root', str(root)]) == 0

    written = (root / 'sources' / 'leaf' / 'steps.schema.json').read_text()
    assert json.loads(written) == member_schema('pps-leaf', root)
    assert written.endswith('}\n')


def test_schema_generation_is_deterministic(root: Path):
    path = root / 'sources' / 'leaf' / 'steps.schema.json'
    main(['--package', 'pps-leaf', '--root', str(root)])
    first = path.read_bytes()
    main(['--package', 'pps-leaf', '--root', str(root)])

    assert path.read_bytes() == first
    assert first.decode() == json.dumps(json.loads(first), indent=2, sort_keys=True) + '\n'


def test_check_passes_on_a_current_schema(root: Path):
    main(['--package', 'pps-leaf', '--root', str(root)])

    assert main(['--package', 'pps-leaf', '--root', str(root), '--check']) == 0


@pytest.mark.parametrize('stale', [None, '{}\n'])
def test_check_fails_on_a_missing_or_stale_schema(root: Path, stale: str | None, capsys: pytest.CaptureFixture[str]):
    path = root / 'sources' / 'leaf' / 'steps.schema.json'
    if stale is not None:
        path.write_text(stale)

    assert main(['--package', 'pps-leaf', '--root', str(root), '--check']) == 1
    assert 'pps schema --package pps-leaf' in capsys.readouterr().err
    assert path.exists() == (stale is not None)


def test_check_fails_when_a_setting_is_renamed(root: Path):
    main(['--package', 'pps-leaf', '--root', str(root)])

    def leaf_step(session: Any, settings: RenamedSettings) -> None: ...

    sys.modules['pps_leaf.steps'] = steps_module('pps_leaf.steps', leaf_step=leaf_step)

    assert main(['--package', 'pps-leaf', '--root', str(root), '--check']) == 1


def test_schema_rejects_an_unknown_package(root: Path, capsys: pytest.CaptureFixture[str]):
    assert main(['--package', 'pps-missing', '--root', str(root)]) == 1
    assert 'pps-missing' in capsys.readouterr().err
