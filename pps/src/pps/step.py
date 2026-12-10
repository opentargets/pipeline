"""Resolution of step functions referenced from a pps config.

A step is a plain function living in `pps_<member>.steps`, taking a session and a
pydantic settings model:

    def top_hit_ingestion(session: Session, settings: TopHitIngestionSettings) -> None: ...

It is referenced from a task as `<member>.<function>`, e.g. `gwas_catalog.top_hit_ingestion`.
The session type belongs to the task that runs the step, e.g. `pps_spark.session.Session`.
"""

from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from types import ModuleType
from typing import Any, get_type_hints

from otter.task.model import Spec
from pydantic import BaseModel

from pps.errors import InvalidStepError
from pps.workspace import MemberName

STEPS_MODULE = 'steps'

StepFunction = Callable[[Any, Any], None]


@dataclass(frozen=True)
class BoundStep:
    """A step function with its validated settings, run by calling it with a session.

    It pickles, as Otter runs tasks in worker processes, because both parts are importable.

    >>> from pydantic import BaseModel
    >>> class Settings(BaseModel):
    ...     destination: str
    >>> def write(session, settings: Settings) -> None:
    ...     print(session, settings.destination)
    >>> BoundStep(write, Settings(destination='work/out'))('a session')
    a session work/out
    """

    function: StepFunction
    """The step function."""
    settings: BaseModel
    """Its validated settings."""

    def __call__(self, session: Any) -> None:
        """Run the step in `session`."""
        self.function(session, self.settings)


class StepSpec(Spec):
    """The spec of an Otter task that runs one pps step: the step and its settings.

    An engine's task gets the bound step once, when the task is built, so a misconfigured
    step fails before any work starts; it then calls it with the engine's session.

    >>> StepSpec(name='polars smoke', step='smoke_polars.write_smoke').settings
    {}
    """

    step: str
    """The step to run, as `<member>.<function>`, e.g. `smoke_polars.write_smoke`."""
    settings: dict[str, Any] = {}
    """Settings for the step, validated against the step's settings model."""

    def bound(self) -> BoundStep:
        """The step function with its validated settings; call it with a session.

        Raises:
            InvalidStepError: If the step reference resolves to no step function.
            pydantic.ValidationError: If the settings break the step's settings model.
        """
        function, model = resolve_step(self.step)
        return BoundStep(function, model.model_validate(self.settings))


def resolve_step(reference: str) -> tuple[StepFunction, type[BaseModel]]:
    """Find a step function and its settings model from a `<member>.<function>` reference.

    Raises:
        InvalidStepError: If the reference is malformed, the function does not exist, or its
            `settings` argument is not annotated with a pydantic model.
    """
    member, _, function_name = reference.rpartition('.')
    if not member or not function_name:
        raise InvalidStepError(f'invalid step reference {reference!r}: expected <member>.<function>')

    module_name = f'{MemberName.of(member).module}.{STEPS_MODULE}'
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


def steps_module(member: str) -> ModuleType | None:
    """The steps module of `member` (folder, distribution or module name), or None if it has none.

    >>> import sys, types
    >>> sys.modules['pps_example'] = types.ModuleType('pps_example')
    >>> steps_module('pps-example') is None
    True
    """
    module_name = f'{MemberName.of(member).module}.{STEPS_MODULE}'
    try:
        return import_module(module_name)
    except ModuleNotFoundError as e:
        if e.name == module_name:
            return None
        raise


def step_functions(module: ModuleType) -> dict[str, type[BaseModel]]:
    """Every attribute of a steps module `resolve_step` accepts, by name, with its settings model."""
    found = {name: settings_model(obj) for name, obj in sorted(vars(module).items())}
    return {name: model for name, model in found.items() if model is not None}
