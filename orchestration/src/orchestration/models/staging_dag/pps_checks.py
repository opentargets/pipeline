"""Import-time checks of a staging DAG with pps steps, and the placeholder rules of its two files.

A DAG step runs the pps step of the same name in `pps.yaml`, or else its own definition.
The checks fail when the DAG file is parsed, naming the DAG, the step and the rule.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from string import Template
from typing import TYPE_CHECKING, Any

from orchestration.models.staging_dag.placeholders import nested_strings
from orchestration.models.staging_dag.pps import PPS_VERSION_KEY
from orchestration.utils.common import GCP_PROJECT_GENETICS

if TYPE_CHECKING:
    from orchestration.models.staging_dag.environment import StagingEnvironment
    from orchestration.models.staging_dag.pps import PpsConfig

PPS_ROOT = Path(__file__).resolve().parents[5] / 'pps'

"""The pps workspace in the repository checkout, holding a member in each `sources/<name>/`."""


class OtterTemplate(Template):
    """The placeholders Otter's scratchpad substitutes: `${name}` and `$name`, dots allowed, `$$` escaped."""

    idpattern = r'(?a:[_a-z][._a-z0-9\s]*[_a-z0-9])'  # as otter.scratchpad.model.ScratchpadTemplate


OWN_DEFINITION = {'dataproc': ('main', 'args'), 'batch': ('index', 'job'), 'vm': ('image', 'command')}

"""The definition fields of a step that runs its own program, by step kind."""

PPS_STEP_INFRASTRUCTURE = {
    'dataproc': ('cluster',),
    'batch': (
        'instance',
        'service_account_email',
        'service_account_scopes',
        'instance_resource_spec',
        'max_run_duration',
        'max_retry_count',
        'exit_codes',
    ),
}

"""The definition fields of a step linked to `pps.yaml`, by step kind: where it runs; the builder sets the rest."""

BATCH_PROJECT_KEYS = ('project_id', 'project')

"""The keys a Batch pps step could name a project with: its job runs in the project of its operator, never another."""

DOCKERFILE = 'Dockerfile'

"""The workspace Dockerfile, in `PPS_ROOT`: a member runs in a container only with a stage named after its folder."""


def dockerfile_stages(text: str) -> frozenset[str]:
    r"""The named stages of a Dockerfile, lowercase, by the rule of `pps.workspace.dockerfile_stages`.

    Examples:
        >>> sorted(dockerfile_stages('FROM python:3.11-slim AS base\nfrom base as Smoke_Polars\nFROM base\n'))
        ['base', 'smoke_polars']
    """
    pattern = re.compile(r'\s*FROM\s+(?:--\S+\s+)*\S+(?:\s+AS\s+(\S+))?\s*$', re.IGNORECASE)
    return frozenset(m.group(1).lower() for line in text.splitlines() if (m := pattern.match(line)) and m.group(1))


def member_has_stage(dockerfile: str, folder: str) -> bool:
    r"""Whether the Dockerfile text `dockerfile` has the stage of the member in `folder`, so the member has an image.

    Examples:
        >>> member_has_stage('FROM python:3.11-slim AS base\nFROM base AS smoke_polars\n', 'smoke_polars')
        True
        >>> member_has_stage('FROM python:3.11-slim AS base\n', 'smoke_spark')
        False
    """
    return folder.lower() in dockerfile_stages(dockerfile)


class PpsCheckError(ValueError):
    """A DAG breaks a rule linking its steps to `pps.yaml`."""

    def __init__(self, dag_id: str, message: str) -> None:
        """Prefix `message` with the DAG id."""
        super().__init__(f'dag {dag_id}: {message}')


def canonical_name(name: str) -> str:
    """Return the canonical form of a distribution name, as in `pps.workspace`."""
    return re.sub(r'[-_.]+', '-', name).lower()


def workspace_dependencies(package: str, root: Path = PPS_ROOT) -> frozenset[str] | None:
    """Return the workspace members `package` declares in `[tool.uv.sources]`, or None if it is no member."""
    found = _member_pyproject(package, root)
    if found is None:
        return None
    sources = found[1].get('tool', {}).get('uv', {}).get('sources', {})
    return frozenset(canonical_name(n) for n, s in sources.items() if s.get('workspace'))


def check_images(dag_id: str, steps: dict[str, Any], pps: PpsConfig | None, root: Path = PPS_ROOT) -> None:
    """Check that the member of the Batch steps of `pps.yaml` has a stage in the workspace Dockerfile.

    A Batch pps step runs the member image, built only from that stage.

    Raises:
        PpsCheckError: If a step of `pps.yaml` runs on Batch and the member has no stage.
    """
    batch = [n for n, s in steps.items() if pps and n in pps.steps and isinstance(s, dict) and s.get('kind') == 'batch']
    if not batch or pps is None:
        return
    found = _member_pyproject(pps.package, root)
    folder = found[0].name if found else pps.package.removeprefix('pps-').replace('-', '_')
    dockerfile = root / DOCKERFILE
    if not member_has_stage(dockerfile.read_text() if dockerfile.exists() else '', folder):
        raise PpsCheckError(
            dag_id, f'step {batch[0]} runs on batch, but {pps.package} has no stage {folder} in {dockerfile}'
        )


def check_projects(dag_id: str, config: dict[str, Any], pps: PpsConfig | None) -> None:
    """Check that every step of `pps.yaml` runs in the genetics project, where the member images are.

    A Dataproc pps step runs in the project of its cluster. A Batch pps step runs in the
    project of its operator, the genetics project, and its definition names no project.

    Raises:
        PpsCheckError: If a pps step runs on a cluster in another project, or its Batch
            definition names a project.
    """
    if pps is None:
        return
    rule = f'a pps step runs in {GCP_PROJECT_GENETICS}'
    clusters = (config.get('infrastructure') or {}).get('clusters') or {}
    for name, step in (config.get('steps') or {}).items():
        if name not in pps.steps or not isinstance(step, dict):
            continue
        definition = step.get('definition') or {}
        match step.get('kind'):
            case 'dataproc':
                cluster = definition.get('cluster')
                project = (clusters.get(cluster) or {}).get('project_id', GCP_PROJECT_GENETICS)
                if project != GCP_PROJECT_GENETICS:
                    raise PpsCheckError(dag_id, f'step {name} runs on cluster {cluster} in project {project}: {rule}')
            case 'batch':
                if key := next((k for k in BATCH_PROJECT_KEYS if k in definition), None):
                    raise PpsCheckError(dag_id, f'step {name} sets {key} {definition[key]} for its batch job: {rule}')


def check_placeholder_syntax(dag_id: str, config_text: str, pps_text: str) -> None:
    """Check that `{{…}}` is only in `config.yaml` and `${…}` only in `pps.yaml`, comments included.

    Raises:
        PpsCheckError: If a file contains the placeholders of the other.
    """
    if '{{' in pps_text:
        raise PpsCheckError(dag_id, 'pps.yaml contains {{…}}: its placeholders are ${…}, {{…}} is for config.yaml')
    if '${' in config_text:
        raise PpsCheckError(dag_id, 'config.yaml contains ${…}: its placeholders are {{…}}, ${…} is for pps.yaml')


def check_steps(dag_id: str, steps: dict[str, Any], pps: PpsConfig | None) -> None:
    """Check that each DAG step has exactly one definition, and that each pps step is used.

    Raises:
        PpsCheckError: If a step is in `pps.yaml` and has its own definition, is in neither,
            or if a step of `pps.yaml` is used by no DAG step.
    """
    pps_steps = set(pps.steps) if pps else set()
    for name, step in steps.items():
        if not isinstance(step, dict) or step.get('kind') not in OWN_DEFINITION:
            continue  # reported by the validation of the steps
        definition = step.get('definition') or {}
        own = [field for field in OWN_DEFINITION[step['kind']] if field in definition]
        allowed = set(PPS_STEP_INFRASTRUCTURE.get(step['kind'], ()))
        if name in pps_steps and (extra := sorted(set(definition) - allowed)):
            raise PpsCheckError(
                dag_id, f'step {name} is in pps.yaml and also has its own definition ({", ".join(extra)})'
            )
        if name not in pps_steps and not own:
            raise PpsCheckError(dag_id, f'step {name} is neither in pps.yaml nor defined itself')
    if unused := sorted(pps_steps - set(steps)):
        raise PpsCheckError(dag_id, f'step {unused[0]} of pps.yaml is used by no DAG step')


def check_pin(dag_id: str, pps: PpsConfig, env: str, environment: StagingEnvironment) -> None:
    """Check that the selected environment pins the version of the member.

    Raises:
        PpsCheckError: If the scratchpad of the environment has no `pps_version`.
    """
    if PPS_VERSION_KEY not in environment.scratchpad:
        raise PpsCheckError(
            dag_id,
            f'environment {env} has no {PPS_VERSION_KEY}, the version of {pps.package} to run, in its scratchpad',
        )


def check_pps(dag_id: str, pps: PpsConfig, environment: StagingEnvironment, root: Path = PPS_ROOT) -> None:
    """Check the functions and the placeholders of the steps of `pps.yaml`.

    Raises:
        PpsCheckError: If a function is outside `package` and its workspace dependencies, or a
            `${…}` has no value after merging the environment over the defaults, or no default.
    """
    dependencies = workspace_dependencies(pps.package, root)
    if dependencies is None:
        raise PpsCheckError(dag_id, f'package {pps.package} of pps.yaml is not a pps workspace member in {root}')
    allowed = {pps.package, *dependencies}
    for name, tasks in pps.steps.items():
        for task in tasks:
            reference = task.get('step')
            if isinstance(reference, str) and f'pps-{canonical_name(reference.rpartition(".")[0])}' not in allowed:
                raise PpsCheckError(
                    dag_id,
                    f'step {name}: {reference} is outside {pps.package} '
                    f'and its workspace dependencies [{", ".join(sorted(dependencies))}]',
                )
        merged = pps.step_config(name, environment)['scratchpad']
        used = sorted({p for s in nested_strings(tasks) for p in OtterTemplate(s).get_identifiers()})
        if missing := [p for p in used if p not in merged]:
            raise PpsCheckError(dag_id, f'step {name}: ${{{missing[0]}}} has no value after the merge')
        if no_default := [p for p in used if p not in pps.scratchpad]:
            raise PpsCheckError(dag_id, f'step {name}: ${{{no_default[0]}}} has no default in the pps.yaml scratchpad')


def _member_pyproject(package: str, root: Path) -> tuple[Path, dict[str, Any]] | None:
    """The folder and the `pyproject.toml` of the workspace member `package`, or None if it is no member."""
    for pyproject_path in sorted(root.glob('sources/*/pyproject.toml')):
        pyproject = tomllib.loads(pyproject_path.read_text())
        if canonical_name(pyproject['project']['name']) == package:
            return pyproject_path.parent, pyproject
    return None
