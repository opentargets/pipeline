from __future__ import annotations

import sys
from types import ModuleType
from typing import Any

import pytest
from pydantic import BaseModel

from pps.errors import InvalidStepError
from pps.step import resolve_step


class ExampleSettings(BaseModel):
    output_path: str


def example_step(session: Any, settings: ExampleSettings) -> None: ...


@pytest.fixture(autouse=True)
def example_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Register the steps modules of members `example` and `two-words`, with one step each."""
    for module_name in ('pps_example.steps', 'pps_two_words.steps'):
        module = ModuleType(module_name)
        module.ExampleSettings = ExampleSettings  # ty: ignore[missing-attribute]
        module.example_step = example_step  # ty: ignore[missing-attribute]
        monkeypatch.setitem(sys.modules, module_name, module)


@pytest.mark.parametrize('reference', ['example.example_step', 'two-words.example_step', 'two_words.example_step'])
def test_resolve_step_returns_function_and_settings_model(reference: str):
    function, settings_model = resolve_step(reference)

    assert function is example_step
    assert settings_model is ExampleSettings


@pytest.mark.parametrize(
    ('reference', 'message'),
    [
        ('example_step', 'expected <member>.<function>'),
        ('missing_member.step', 'module pps_missing_member.steps not found'),
        ('example.missing_step', 'pps_example.steps.missing_step not found'),
        ('example.ExampleSettings', 'annotated with a pydantic model'),
    ],
)
def test_resolve_step_rejects_invalid_references(reference: str, message: str):
    with pytest.raises(InvalidStepError, match=message):
        resolve_step(reference)
