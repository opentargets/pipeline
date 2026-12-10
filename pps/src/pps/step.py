"""Resolution of step functions referenced from a pps config.

A step is a plain function living in `pps_<member>.steps`, taking a session and a
pydantic settings model:

    def top_hit_ingestion(session: Session, settings: TopHitIngestionSettings) -> None: ...

It is referenced from a task as `<member>.<function>`, e.g. `gwas_catalog.top_hit_ingestion`.
The session type belongs to the task that runs the step, e.g. `pps_spark.session.Session`.
"""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from types import ModuleType
from typing import Any, get_type_hints

from pydantic import BaseModel

from pps.errors import InvalidStepError

STEPS_MODULE = 'steps'

StepFunction = Callable[[Any, Any], None]


def resolve_step(reference: str) -> tuple[StepFunction, type[BaseModel]]:
    """Find a step function and its settings model from a `<member>.<function>` reference.

    Raises:
        InvalidStepError: If the reference is malformed, the function does not exist, or its
            `settings` argument is not annotated with a pydantic model.
    """
    member, _, function_name = reference.rpartition('.')
    if not member or not function_name:
        raise InvalidStepError(f'invalid step reference {reference!r}: expected <member>.<function>')

    module_name = f'pps_{member.replace("-", "_")}.{STEPS_MODULE}'
    try:
        module = import_module(module_name)
    except ModuleNotFoundError as e:
        raise InvalidStepError(f'invalid step reference {reference!r}: module {module_name} not found') from e

    function = getattr(module, function_name, None)
    if not callable(function):
        raise InvalidStepError(f'invalid step reference {reference!r}: {module_name}.{function_name} not found')

    model = settings_model(function)
    if model is None:
        raise InvalidStepError(f'step {reference!r} must take a `settings` argument annotated with a pydantic model')

    return function, model


def settings_model(obj: Any) -> type[BaseModel] | None:
    """The pydantic model annotating the `settings` argument of `obj`, or None if `obj` is no step function."""
    if not callable(obj):
        return None
    try:
        model = get_type_hints(obj).get('settings')
    except (NameError, TypeError):  # unresolvable annotations, or an object without any
        return None
    return model if isinstance(model, type) and issubclass(model, BaseModel) else None


def step_functions(module: ModuleType) -> dict[str, type[BaseModel]]:
    """Every attribute of a steps module `resolve_step` accepts, by name, with its settings model."""
    found = {name: settings_model(obj) for name, obj in sorted(vars(module).items())}
    return {name: model for name, model in found.items() if model is not None}
