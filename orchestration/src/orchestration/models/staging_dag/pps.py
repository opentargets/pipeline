"""The `pps.yaml` of a staging DAG: the Otter config of its pps steps."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from orchestration.models.staging_dag.placeholders import stringify

if TYPE_CHECKING:
    from pathlib import Path

    from orchestration.models.staging_dag.environment import StagingEnvironment

PPS_VERSION_KEY = 'pps_version'
"""The environment scratchpad key holding the version of the member the pps steps run."""


class PpsConfig(BaseModel):
    """The optional `pps.yaml` next to the `config.yaml` of a staging DAG.

    A DAG step whose name is a key of `steps` runs that pps step, from the member
    named by `member`, at the version `pps_version` of the selected environment. The one-step
    config of a run holds the step and the scratchpad: the defaults of `pps.yaml`,
    overridden by the values of the environment, flattened into the keys of `config.yaml`
    (`input.<name>`, `output` and each scratchpad key).

    Examples:
        >>> from orchestration.models.staging_dag.environment import StagingEnvironment
        >>> pps = PpsConfig.model_validate(yaml.safe_load('''
        ... member: pps-smoke-spark
        ... scratchpad: {output: work/output, label: smoke}
        ... steps:
        ...   smoke:
        ...     - name: pyspark write smoke
        ...       step: smoke_spark.write_smoke
        ...       settings: {destination: '${output}/output/smoke'}
        ... '''))
        >>> environment = StagingEnvironment(
        ...     input={'source': 'gs://source_inputs'},
        ...     output='gs://data_bucket/prod/20261209T100000',
        ...     scratchpad={'pps_version': '0.0.0.dev1'},
        ... )
        >>> print(yaml.safe_dump(pps.step_config('smoke', environment), sort_keys=False), end='')
        scratchpad:
          output: gs://data_bucket/prod/20261209T100000
          label: smoke
          input.source: gs://source_inputs
          pps_version: 0.0.0.dev1
        steps:
          smoke:
          - name: pyspark write smoke
            step: smoke_spark.write_smoke
            settings:
              destination: ${output}/output/smoke
        >>> pps.package_ref(environment)
        'pps-smoke-spark%40v0.0.0.dev1'
    """

    model_config = ConfigDict(extra='forbid')

    member: str = Field(pattern=r'^pps-[a-z0-9][a-z0-9-]*$')
    """The member the steps run, as its distribution name, e.g. `pps-smoke-spark`."""
    scratchpad: dict[str, str | list[str]] = {}
    """Defaults of the placeholders of the steps, for a local run."""
    steps: dict[str, list[dict[str, Any]]]
    """The Otter steps, by DAG step name: each a list of tasks."""

    @field_validator('scratchpad', mode='before')
    @classmethod
    def _stringify_scratchpad(cls, scratchpad: Any) -> Any:
        """Read scalars as strings, and lists as lists of strings: the values Otter placeholders take."""
        if not isinstance(scratchpad, dict):
            return scratchpad
        return {
            k: [stringify(item) for item in v] if isinstance(v, list) else stringify(v) for k, v in scratchpad.items()
        }

    @classmethod
    def from_file(cls, path: Path) -> PpsConfig:
        """Read and validate a `pps.yaml`."""
        return cls.model_validate(yaml.safe_load(path.read_text()))

    def step_config(self, name: str, environment: StagingEnvironment) -> dict[str, Any]:
        """Return the one-step Otter config of the step `name` in `environment`."""
        return {
            'scratchpad': {**self.scratchpad, **environment.template_context},
            'steps': {name: self.steps[name]},
        }

    def package_ref(self, environment: StagingEnvironment) -> str:
        """Return the git tag of the member at the version of `environment`, url-encoded as `PPS_PACKAGE_REF`.

        Raises:
            ValueError: If the environment has no `pps_version`.
        """
        if PPS_VERSION_KEY not in environment.scratchpad:
            raise ValueError(f'the environment scratchpad has no {PPS_VERSION_KEY}, the version of {self.member}')
        return f'{self.member}%40v{environment.scratchpad[PPS_VERSION_KEY]}'
