"""Tests for the validation of a DAG's `pps.yaml` against the settings schema at its pin."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from orchestration.utils.pps_pins import main, validate

SCHEMA_PATH = 'pps/sources/smoke_spark/steps.schema.json'
V1 = '2026.12.9'
V2 = '2026.12.10'
SMOKE_SCHEMA = {
    'smoke_spark.write_smoke': {
        'properties': {
            'destination': {'pattern': '^gs://', 'title': 'Destination', 'type': 'string'},
            'label': {'default': 'smoke', 'title': 'Label', 'type': 'string'},
            'nested': {'$ref': '#/$defs/Nested', 'default': None},
        },
        '$defs': {'Nested': {'properties': {'rows': {'type': 'integer'}}, 'title': 'Nested', 'type': 'object'}},
        'required': ['destination'],
        'title': 'WriteSmokeSettings',
        'type': 'object',
    },
    'spark.read_any': {'properties': {}, 'title': 'ReadAnySettings', 'type': 'object'},
    'smoke_spark.typed': {
        'properties': {
            'rows': {'minimum': 1, 'type': 'integer'},
            'ratio': {'type': 'number'},
            'flag': {'type': 'boolean'},
            'limit': {'anyOf': [{'type': 'integer'}, {'type': 'null'}], 'default': None},
            'nested': {'$ref': '#/$defs/Nested', 'default': None},
        },
        '$defs': {'Nested': {'properties': {'rows': {'type': 'integer'}}, 'title': 'Nested', 'type': 'object'}},
        'title': 'TypedSettings',
        'type': 'object',
    },
}
TYPED_SCRATCHPAD = {'count': '100', 'share': '0.5', 'enabled': 'true', 'zero': '0', 'bad': 'abc'}
CONFIG = """
description: a pps dag
env: test
environments:
  prod:
    input: {{source: gs://source_inputs}}
    output: gs://data_bucket/prod/20261209T100000
    scratchpad: {{pps_version: '{prod}'}}
  test:
    input: {{source: gs://source_inputs}}
    output: gs://data_bucket/test/20261209T100000
    scratchpad: {{pps_version: '{test}'}}
steps:
  smoke:
    kind: dataproc
    definition: {{cluster: main}}
"""


def pps_yaml(settings: str, step: str = 'smoke_spark.write_smoke', scratchpad: dict[str, str] | None = None) -> str:
    extra = ''.join(f"  {k}: '{v}'\n" for k, v in (scratchpad or {}).items())
    return f"""
member: pps-smoke-spark
scratchpad:
  output: work/output
{extra}steps:
  smoke:
    - name: pyspark write smoke
      step: {step}
      settings: {settings}
"""


def git(repo: Path, *args: str) -> None:
    subprocess.run(['git', '-C', str(repo), *args], check=True, capture_output=True)


def tag(repo: Path, version: str, schema: dict[str, Any] | None) -> None:
    """Commit `schema` as the smoke member's schema (none: no schema file) and tag it `version`."""
    path = repo / SCHEMA_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    (path.parent / 'pyproject.toml').write_text('[project]\nname = "pps-smoke-spark"\n')
    if schema is None:
        path.unlink(missing_ok=True)
    else:
        path.write_text(json.dumps(schema, indent=2, sort_keys=True) + '\n')
    git(repo, 'add', '-A')
    git(repo, 'commit', '-qm', version, '--allow-empty')
    git(repo, 'tag', f'pps-smoke-spark@v{version}')


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repository with the smoke member's schema tagged at V1."""
    repo = tmp_path / 'repo'
    repo.mkdir()
    git(repo, 'init', '-q')
    git(repo, 'config', 'user.email', 'test@example.com')
    git(repo, 'config', 'user.name', 'test')
    tag(repo, V1, SMOKE_SCHEMA)
    return repo


def dag(tmp_path: Path, pps: str, prod: str = V1, test: str = V1) -> Path:
    dag_dir = tmp_path / 'pps_dag'
    dag_dir.mkdir(parents=True, exist_ok=True)
    (dag_dir / 'config.yaml').write_text(CONFIG.format(prod=prod, test=test))
    (dag_dir / 'pps.yaml').write_text(pps)
    return dag_dir


def test_settings_matching_the_schema_at_the_pin_are_valid(tmp_path: Path, repo: Path):
    dag_dir = dag(tmp_path, pps_yaml("{destination: '${output}/output/smoke', nested: {rows: 2}}"))

    assert validate(dag_dir, repo) == []


def test_settings_are_rendered_with_each_environment(tmp_path: Path, repo: Path):
    """The default `work/output` breaks the pattern; the environment outputs are on gs://."""
    dag_dir = dag(tmp_path, pps_yaml("{destination: '${input.source}/smoke'}"))

    assert validate(dag_dir, repo) == []


def test_a_renamed_setting_is_rejected(tmp_path: Path, repo: Path):
    dag_dir = dag(tmp_path, pps_yaml("{target: '${output}/output/smoke'}"))

    errors = validate(dag_dir, repo)

    assert any("'destination' is a required property" in e for e in errors)
    assert any("'target' was unexpected" in e for e in errors)
    assert all(e.startswith('dag pps_dag, environment ') for e in errors)


def test_a_removed_setting_is_rejected(tmp_path: Path, repo: Path):
    removed = json.loads(json.dumps(SMOKE_SCHEMA))
    del removed['smoke_spark.write_smoke']['properties']['label']
    tag(repo, V2, removed)
    dag_dir = dag(tmp_path, pps_yaml("{destination: '${output}/smoke', label: x}"), test=V2)

    errors = validate(dag_dir, repo)

    assert len(errors) == 1
    assert errors[0].startswith('dag pps_dag, environment test, step smoke, task pyspark write smoke:')
    assert "'label' was unexpected" in errors[0]


def test_a_nested_setting_is_checked(tmp_path: Path, repo: Path):
    dag_dir = dag(tmp_path, pps_yaml("{destination: '${output}/smoke', nested: {rows: many}}"))

    errors = validate(dag_dir, repo)

    assert len(errors) == 2
    assert all('nested.rows' in e and "'many' is not of type 'integer'" in e for e in errors)


@pytest.mark.parametrize('step', ['smoke_spark.write_smok', 'other.write_smoke'])
def test_an_unknown_function_or_one_of_an_undeclared_member_is_rejected(tmp_path: Path, repo: Path, step: str):
    dag_dir = dag(tmp_path, pps_yaml("{destination: '${output}/smoke'}", step=step))

    errors = validate(dag_dir, repo)

    assert len(errors) == 2
    assert f'{step} is not a step of pps-smoke-spark@v{V1}' in errors[0]


def test_a_dependency_step_and_a_dashed_reference_resolve(tmp_path: Path, repo: Path):
    dag_dir = dag(tmp_path, pps_yaml('{}', step='spark.read_any'))
    dashed = dag(tmp_path / 'dashed', pps_yaml("{destination: '${output}/smoke'}", step='smoke-spark.write_smoke'))

    assert validate(dag_dir, repo) == []
    assert validate(dashed, repo) == []


def test_a_pin_with_no_tag_is_rejected(tmp_path: Path, repo: Path):
    dag_dir = dag(tmp_path, pps_yaml("{destination: '${output}/smoke'}"), test='2099.1.1')

    errors = validate(dag_dir, repo)

    assert errors == [
        'dag pps_dag, environment test: pin 2099.1.1 has no tag pps-smoke-spark@v2099.1.1 (are the tags fetched?)'
    ]


def test_a_tag_without_a_schema_is_rejected(tmp_path: Path, repo: Path):
    tag(repo, V2, None)
    dag_dir = dag(tmp_path, pps_yaml("{destination: '${output}/smoke'}"), test=V2)

    errors = validate(dag_dir, repo)

    assert errors == [f'dag pps_dag, environment test: tag pps-smoke-spark@v{V2} has no {SCHEMA_PATH}']


def test_an_environment_without_a_pin_is_rejected(tmp_path: Path, repo: Path):
    dag_dir = dag(tmp_path, pps_yaml("{destination: '${output}/smoke'}"))
    config = dag_dir / 'config.yaml'
    config.write_text(config.read_text().replace(f"scratchpad: {{pps_version: '{V1}'}}", 'scratchpad: {}'))

    assert validate(dag_dir, repo) == [
        f'dag pps_dag, environment {env}: the scratchpad has no pps_version' for env in ('prod', 'test')
    ]


def test_main_validates_each_dag_and_fails_on_an_error(tmp_path: Path, repo: Path, capsys: pytest.CaptureFixture[str]):
    valid = dag(tmp_path / 'valid', pps_yaml("{destination: '${output}/smoke'}"))
    invalid = dag(tmp_path / 'invalid', pps_yaml('{}'))

    assert main(['--repo', str(repo), str(valid)]) == 0
    assert main(['--repo', str(repo), str(valid), str(invalid)]) == 1
    out, err = capsys.readouterr()
    assert "'destination' is a required property" in err
    assert f'{valid}: valid' in out


def test_main_without_dags_validates_every_dag_with_a_pps_yaml(repo: Path, monkeypatch: pytest.MonkeyPatch):
    validated: list[Path] = []
    monkeypatch.setattr('orchestration.utils.pps_pins.validate', lambda d, r: validated.append(d) or [])

    assert main(['--repo', str(repo)]) == 0
    assert validated
    assert all((d / 'pps.yaml').exists() for d in validated)


def typed(tmp_path: Path, settings: str) -> Path:
    return dag(tmp_path, pps_yaml(settings, step='smoke_spark.typed', scratchpad=TYPED_SCRATCHPAD))


def test_templated_scalars_coerce_as_pydantic_lax_mode(tmp_path: Path, repo: Path):
    settings = (
        "{rows: '${count}', ratio: '${share}', flag: '${enabled}', limit: '${count}', nested: {rows: '${count}'}}"
    )

    assert validate(typed(tmp_path, settings), repo) == []


@pytest.mark.parametrize(
    ('settings', 'error'),
    [
        ("{rows: '${bad}'}", "settings.rows: 'abc' is not of type 'integer'"),
        ("{ratio: '${bad}'}", "settings.ratio: 'abc' is not of type 'number'"),
        ("{flag: '${count}'}", "settings.flag: '100' is not of type 'boolean'"),
        ("{nested: {rows: '${share}'}}", "settings.nested.rows: '0.5' is not of type 'integer'"),
        ("{rows: '${zero}'}", 'settings.rows: '),
        ("{rows: '100'}", "settings.rows: '100' is not of type 'integer'"),
    ],
    ids=['integer', 'number', 'boolean', 'nested', 'minimum', 'literal-string-stays-strict'],
)
def test_templated_scalars_that_do_not_coerce_and_literal_strings_are_rejected(
    tmp_path: Path, repo: Path, settings: str, error: str
):
    errors = validate(typed(tmp_path, settings), repo)

    assert len(errors) == 2
    assert all(error in e for e in errors), errors


def batch_dag(tmp_path: Path) -> Path:
    """The smoke DAG with its pps step on Batch, which runs the member image of the pin."""
    dag_dir = dag(tmp_path, pps_yaml("{destination: '${output}/output/smoke'}"))
    config = dag_dir / 'config.yaml'
    config.write_text(config.read_text().replace('kind: dataproc\n    definition: {cluster: main}', 'kind: batch'))
    return dag_dir


def test_a_batch_step_needs_the_member_stage_in_the_dockerfile_at_the_pin(tmp_path: Path, repo: Path):
    (repo / 'pps' / 'Dockerfile').write_text('FROM python:3.11-slim AS base\nFROM base AS other\n')
    git(repo, 'add', '-A')
    git(repo, 'commit', '-qm', V2)
    git(repo, 'tag', f'pps-smoke-spark@v{V2}')

    errors = validate(batch_dag(tmp_path / V1), repo)
    assert errors == [
        f'dag pps_dag, environment {env}: step smoke runs on batch, but tag pps-smoke-spark@v{V1} '
        'has no pps/Dockerfile stage smoke_spark'
        for env in ('prod', 'test')
    ]
    pinned_v2 = batch_dag(tmp_path / V2)
    (pinned_v2 / 'config.yaml').write_text((pinned_v2 / 'config.yaml').read_text().replace(V1, V2))
    assert validate(pinned_v2, repo)[0].endswith(f'tag pps-smoke-spark@v{V2} has no pps/Dockerfile stage smoke_spark')


def test_a_batch_step_with_the_member_stage_at_the_pin_is_valid(tmp_path: Path, repo: Path):
    (repo / 'pps' / 'Dockerfile').write_text('FROM python:3.11-slim AS base\nFROM base AS smoke_spark\nFROM base\n')
    git(repo, 'add', '-A')
    git(repo, 'commit', '-qm', V2)
    git(repo, 'tag', f'pps-smoke-spark@v{V2}')
    dag_dir = batch_dag(tmp_path)
    (dag_dir / 'config.yaml').write_text((dag_dir / 'config.yaml').read_text().replace(V1, V2))

    assert validate(dag_dir, repo) == []
