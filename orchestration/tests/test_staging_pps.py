"""Tests for the pps steps of a staging DAG, linked by name to the sibling `pps.yaml`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from airflow.sdk import DAG, BaseOperator
from pydantic import ValidationError

from orchestration.dags.config.staging_pipeline import StagingDagConfig
from orchestration.models.staging_dag.pps import PpsConfig
from orchestration.models.staging_dag.pps_checks import PpsCheckError, check_projects
from orchestration.models.staging_dag.step import BatchStep
from orchestration.utils import strhash
from orchestration.utils.staging import build_staging_dag

PPS_VERSION = '0.0.0.dev1.feat-pps.abc1234'
CONFIG = f"""
description: a staging dag with pps steps
env: test
environments:
  prod:
    input: {{source: gs://source_inputs}}
    output: gs://data_bucket/prod/20261209T100000
    scratchpad: {{pps_version: {PPS_VERSION}, rows: '100'}}
  test:
    input: {{source: gs://data_bucket/fixtures/20261209T090000/source_inputs}}
    output: gs://data_bucket/test/20261209T100000
    scratchpad: {{pps_version: {PPS_VERSION}, rows: '2'}}
setup:
  - from: https://example.com/v4.0.0-dev.1/install_dependencies_on_cluster.sh
    to: '{{{{output}}}}/bin/install_dependencies_on_cluster.sh'
  - from: https://example.com/v4.0.0-dev.1/cli.py
    to: '{{{{output}}}}/bin/cli.py'
infrastructure:
  clusters:
    main:
      num_workers: 2
      metadata: {{GENTROPY_REF: v4.0.0-dev.1}}
      init_actions_uris: ['{{{{output}}}}/bin/install_dependencies_on_cluster.sh']
steps:
  smoke:
    kind: dataproc
    definition:
      cluster: main
  smoke_again:
    depends_on: [smoke]
    kind: dataproc
    definition:
      cluster: main
  standalone:
    depends_on: [smoke_again]
    kind: dataproc
    definition:
      cluster: main
      main: '{{{{output}}}}/bin/cli.py'
      args: step=gentropy_standalone step.input_path={{{{output}}}}/output/smoke
"""
PPS = """
package: pps-smoke-spark
scratchpad:
  input.source: work/source
  output: work/output
  label: smoke
steps:
  smoke:
    - name: pyspark write smoke
      step: smoke_spark.write_smoke
      settings:
        destination: ${output}/output/smoke
        source: ${input.source}
      session: {write_mode: overwrite}
  smoke_again:
    - name: pyspark write smoke again
      step: smoke_spark.write_smoke
      settings:
        destination: ${output}/output/smoke_again
"""
RUN = 'gs://data_bucket/test/20261209T100000'
DAGS = Path(__file__).parents[1] / 'src' / 'orchestration' / 'dags'
STEP_CONFIGS = Path(__file__).parent / 'fixtures' / 'pps_step_configs'
FILTERS = {'strhash': strhash}


def write_dag(tmp_path: Path, config: str = CONFIG, pps: str | None = PPS) -> Path:
    """Write a DAG folder with `config.yaml` and, unless `pps` is None, `pps.yaml`."""
    dag_dir = tmp_path / 'a_dag'
    dag_dir.mkdir()
    (dag_dir / 'config.yaml').write_text(config)
    if pps is not None:
        (dag_dir / 'pps.yaml').write_text(pps)
    return dag_dir


@pytest.fixture
def config(tmp_path: Path) -> StagingDagConfig:
    return StagingDagConfig(write_dag(tmp_path))


@pytest.fixture
def tasks(config: StagingDagConfig) -> dict[str, Any]:
    with DAG(dag_id=config.dag_id, schedule=None, user_defined_filters=FILTERS) as dag:
        build_staging_dag(config)
    return {task.task_id: task for task in dag.tasks if isinstance(task, BaseOperator)}


class TestPpsStepConfig:
    """The one-step config uploaded for each pps step."""

    def test_holds_only_its_step_and_the_merged_scratchpad(self, config: StagingDagConfig) -> None:
        """The environment overrides the defaults, and its keys absent from the defaults pass through."""
        uploaded = yaml.safe_load(config.pps_step_config('smoke'))
        assert uploaded == {
            'scratchpad': {
                'input.source': 'gs://data_bucket/fixtures/20261209T090000/source_inputs',
                'output': RUN,
                'label': 'smoke',
                'pps_version': PPS_VERSION,
                'rows': '2',
            },
            'steps': {
                'smoke': [
                    {
                        'name': 'pyspark write smoke',
                        'step': 'smoke_spark.write_smoke',
                        'settings': {'destination': '${output}/output/smoke', 'source': '${input.source}'},
                        'session': {'write_mode': 'overwrite'},
                    }
                ]
            },
        }

    def test_is_in_the_config_folder_of_the_run(self, config: StagingDagConfig) -> None:
        assert config.pps_step_config_uri('smoke') == f'{RUN}/config/pps/smoke.yaml'

    def test_needs_the_pps_version_of_the_environment(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match='pps_version'):
            StagingDagConfig(write_dag(tmp_path, CONFIG.replace(f'pps_version: {PPS_VERSION}, ', '')))

    def test_dag_without_pps_yaml_has_no_pps_steps(self, tmp_path: Path) -> None:
        standalone_only = CONFIG[: CONFIG.index('  smoke:')] + CONFIG[CONFIG.index('  standalone:') :].replace(
            '    depends_on: [smoke_again]\n', ''
        )
        config = StagingDagConfig(write_dag(tmp_path, standalone_only, pps=None))
        assert config.pps is None


class TestBuildPpsSteps:
    """The tasks of the pps steps and of their cluster."""

    def test_pps_step_runs_the_pps_entrypoint_with_its_config(self, tasks: dict[str, Any]) -> None:
        job = tasks['smoke.run'].py_spark_job
        assert job.main_python_file_uri == f'{RUN}/bin/pps/dataproc_pps_run.py'
        assert list(job.args) == ['-s', 'smoke', '-c', 'smoke.yaml']
        assert list(job.file_uris) == [f'{RUN}/config/pps/smoke.yaml']

    def test_standalone_step_keeps_its_definition(self, tasks: dict[str, Any]) -> None:
        job = tasks['standalone.run'].py_spark_job
        assert job.main_python_file_uri == f'{RUN}/bin/cli.py'
        assert list(job.args) == ['step=gentropy_standalone', f'step.input_path={RUN}/output/smoke']
        assert not list(job.file_uris)

    def test_uploads_the_step_configs_and_the_pps_files(self, config: StagingDagConfig, tasks: dict[str, Any]) -> None:
        for step in ('smoke', 'smoke_again'):
            upload = tasks[f'upload_pps_config_{step}']
            assert upload.contents == config.pps_step_config(step)
            assert str(upload.dst_uri) == f'{RUN}/config/pps/{step}.yaml'
        assert str(tasks['upload_pps_entrypoint'].src_path).endswith('assets/dataproc_pps_run.py')
        assert str(tasks['upload_pps_entrypoint'].dst_uri) == f'{RUN}/bin/pps/dataproc_pps_run.py'
        assert str(tasks['upload_pps_init_action'].src_path).endswith('assets/install_pps_on_cluster.sh')
        assert str(tasks['upload_pps_init_action'].dst_uri) == f'{RUN}/bin/pps/install_pps_on_cluster.sh'

    def test_cluster_waits_for_the_pps_uploads(self, tasks: dict[str, Any]) -> None:
        assert {
            'upload_pps_config_smoke',
            'upload_pps_config_smoke_again',
            'upload_pps_entrypoint',
            'upload_pps_init_action',
        } <= tasks['create_cluster_main'].upstream_task_ids

    def test_cluster_installs_the_member_at_the_pinned_version(self, tasks: dict[str, Any]) -> None:
        """The pps init action runs first, with the package ref and the member in the metadata."""
        cluster_config = tasks['create_cluster_main'].cluster_config
        init_actions = [action['executable_file'] for action in cluster_config['initialization_actions']]
        assert init_actions == [
            f'{RUN}/bin/pps/install_pps_on_cluster.sh',
            f'{RUN}/bin/install_dependencies_on_cluster.sh',
        ]
        assert cluster_config['gce_cluster_config']['metadata'] == {
            'GENTROPY_REF': 'v4.0.0-dev.1',
            'PPS_PACKAGE_REF': f'pps-smoke-spark%40v{PPS_VERSION}',
            'PPS_MEMBER': 'pps-smoke-spark',
        }


class TestPpsLabels:
    """The labels of the resources of a mixed DAG: `staging_env` on all, the pps labels on pps steps."""

    CLEAN_VERSION = PPS_VERSION.replace('.', '-')

    @pytest.fixture
    def tasks(self, tmp_path: Path) -> dict[str, Any]:
        """The DAG with `smoke_again` alone on a second cluster, so `main` mixes pps and standalone steps."""
        text = CONFIG.replace(
            "      init_actions_uris: ['{{output}}/bin/install_dependencies_on_cluster.sh']\n",
            "      init_actions_uris: ['{{output}}/bin/install_dependencies_on_cluster.sh']\n"
            '    pure:\n      num_workers: 2\n',
        ).replace(
            '  smoke_again:\n    depends_on: [smoke]\n    kind: dataproc\n    definition:\n      cluster: main',
            '  smoke_again:\n    depends_on: [smoke]\n    kind: dataproc\n    definition:\n      cluster: pure',
        )
        config = StagingDagConfig(write_dag(tmp_path, text))
        with DAG(dag_id=config.dag_id, schedule=None, user_defined_filters=FILTERS) as dag:
            build_staging_dag(config)
        return {task.task_id: task for task in dag.tasks if isinstance(task, BaseOperator)}

    def test_every_resource_has_the_environment(self, tasks: dict[str, Any]) -> None:
        for task_id in ('smoke.run', 'smoke_again.run', 'standalone.run', 'create_cluster_main', 'create_cluster_pure'):
            assert dict(tasks[task_id].labels)['staging_env'] == 'test', task_id

    def test_pps_steps_have_the_package_and_the_cleaned_version(self, tasks: dict[str, Any]) -> None:
        for task_id in ('smoke.run', 'smoke_again.run'):
            labels = dict(tasks[task_id].labels)
            assert labels['pps_package'] == 'pps-smoke-spark', task_id
            assert labels['pps_version'] == self.CLEAN_VERSION, task_id
        assert '.' not in self.CLEAN_VERSION

    def test_standalone_step_has_no_pps_labels(self, tasks: dict[str, Any]) -> None:
        labels = dict(tasks['standalone.run'].labels)
        assert 'pps_package' not in labels
        assert 'pps_version' not in labels

    def test_cluster_of_only_pps_steps_has_the_pps_labels(self, tasks: dict[str, Any]) -> None:
        labels = dict(tasks['create_cluster_pure'].labels)
        assert labels['pps_package'] == 'pps-smoke-spark'
        assert labels['pps_version'] == self.CLEAN_VERSION

    def test_cluster_with_a_standalone_step_has_no_pps_labels(self, tasks: dict[str, Any]) -> None:
        labels = dict(tasks['create_cluster_main'].labels)
        assert 'pps_package' not in labels
        assert 'pps_version' not in labels

    def test_existing_labels_are_unchanged(self, tasks: dict[str, Any]) -> None:
        job = dict(tasks['smoke.run'].labels)
        cluster = dict(tasks['create_cluster_pure'].labels)
        defaults = {
            'team': 'open-targets',
            'subteam': 'genetics',
            'product': 'platform',
            'created_by': 'gentropy-pipelines',
            'dag': 'a_dag',
        }
        assert defaults.items() <= job.items()
        assert defaults.items() <= cluster.items()
        assert job['step'] == 'smoke'
        assert cluster['cluster'] == 'pure'
        assert 'environment' in job


def test_smoke_dag_resources_carry_the_labels() -> None:
    """The pps_smoke DAG labels its cluster and jobs with the environment and the cleaned pin."""
    config = StagingDagConfig(DAGS / 'pps_smoke')
    with DAG(dag_id=config.dag_id, schedule=None, user_defined_filters=FILTERS) as dag:
        build_staging_dag(config)
    built: dict[str, Any] = {task.task_id: task for task in dag.tasks if isinstance(task, BaseOperator)}
    version = config.environment.scratchpad['pps_version'].replace('.', '-')
    for task_id in ('create_cluster_pps-smoke', 'smoke.run'):
        labels = dict(built[task_id].labels)
        assert labels['staging_env'] == config.environments.env, task_id
        assert labels['pps_package'] == 'pps-smoke-spark', task_id
        assert labels['pps_version'] == version, task_id
    check_labels = [dict(t.labels) for t in built.values() if t.task_id.startswith('check.') and hasattr(t, 'labels')]
    assert check_labels
    assert all('pps_package' not in labels and labels['staging_env'] for labels in check_labels)


def test_scratchpad_values_are_stringified(tmp_path: Path) -> None:
    """Scalar defaults and environment values become strings; lists keep their shape, with string items."""
    config = CONFIG.replace("rows: '100'", 'rows: 100').replace("rows: '2'", 'rows: 2')
    pps = PPS.replace('  label: smoke\n', '  label: smoke\n  workers: 4\n  sample: true\n  ids: [1, b]\n')
    scratchpad = yaml.safe_load(StagingDagConfig(write_dag(tmp_path, config, pps)).pps_step_config('smoke'))[
        'scratchpad'
    ]
    assert scratchpad['rows'] == '2'
    assert scratchpad['workers'] == '4'
    assert scratchpad['sample'] == 'true'
    assert scratchpad['ids'] == ['1', 'b']


def broken(tmp_path: Path, *, config: str = CONFIG, pps: str | None = PPS) -> None:
    """Build the config of a DAG folder, expected to fail at import."""
    StagingDagConfig(write_dag(tmp_path, config, pps))


class TestImportChecks:
    """A DAG whose steps and pps.yaml disagree fails when it is parsed, naming the DAG, the step and the rule."""

    def test_rejects_a_pps_step_with_its_own_definition(self, tmp_path: Path) -> None:
        config = CONFIG.replace(
            '  smoke:\n    kind: dataproc\n    definition:\n      cluster: main\n',
            "  smoke:\n    kind: dataproc\n    definition:\n      cluster: main\n      main: '{{output}}/bin/cli.py'\n",
        )
        with pytest.raises(ValueError, match=r'dag a_dag: step smoke is in pps.yaml and also has its own definition'):
            broken(tmp_path, config=config)

    def test_rejects_a_pps_step_with_any_definition_key_but_its_cluster(self, tmp_path: Path) -> None:
        """`file_uris` would be replaced silently by the pps entrypoint's."""
        config = CONFIG.replace(
            '  smoke:\n    kind: dataproc\n    definition:\n      cluster: main\n',
            "  smoke:\n    kind: dataproc\n    definition:\n      cluster: main\n      file_uris: ['gs://b/x.yaml']\n",
        )
        with pytest.raises(
            ValueError, match=r'dag a_dag: step smoke is in pps.yaml and also has its own definition \(file_uris\)'
        ):
            broken(tmp_path, config=config)

    def test_rejects_a_step_neither_in_pps_yaml_nor_defined(self, tmp_path: Path) -> None:
        config = CONFIG + '  forgotten:\n    kind: dataproc\n    definition:\n      cluster: main\n'
        with pytest.raises(ValueError, match=r'dag a_dag: step forgotten is neither in pps.yaml nor defined itself'):
            broken(tmp_path, config=config)

    def test_rejects_a_step_without_definition_in_a_dag_without_pps_yaml(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match=r'dag a_dag: step smoke is neither in pps.yaml nor defined itself'):
            broken(tmp_path, pps=None)

    def test_rejects_an_environment_without_pps_version(self, tmp_path: Path) -> None:
        config = CONFIG.replace(f'pps_version: {PPS_VERSION}, ', '')
        with pytest.raises(
            ValueError, match=r'dag a_dag: environment test has no pps_version, the version of pps-smoke-spark to run'
        ):
            StagingDagConfig(write_dag(tmp_path, config))

    def test_rejects_a_batch_dag_whose_environment_has_no_pps_version(self, tmp_path: Path) -> None:
        config = BATCH_CONFIG.replace(f'pps_version: {PPS_VERSION}', 'rows: 2')
        with pytest.raises(
            ValueError, match=r'dag a_dag: environment test has no pps_version, the version of pps-smoke-polars to run'
        ):
            StagingDagConfig(write_dag(tmp_path, config, BATCH_PPS))

    def test_rejects_a_pps_step_no_dag_step_uses(self, tmp_path: Path) -> None:
        pps = PPS + '  unused:\n    - name: pyspark write unused\n      step: smoke_spark.write_smoke\n'
        with pytest.raises(ValueError, match=r'dag a_dag: step unused of pps.yaml is used by no DAG step'):
            broken(tmp_path, pps=pps)

    def test_rejects_a_function_outside_the_member_and_its_workspace_dependencies(self, tmp_path: Path) -> None:
        pps = PPS.replace(
            'step: smoke_spark.write_smoke\n      settings:\n        destination: ${output}/output/smoke_again',
            'step: gwas_catalog.top_hit_ingestion\n      settings:\n        destination: ${output}/output/smoke_again',
        )
        with pytest.raises(
            ValueError,
            match=r'dag a_dag: step smoke_again: gwas_catalog.top_hit_ingestion is outside pps-smoke-spark '
            r'and its workspace dependencies \[pps, pps-spark\]',
        ):
            broken(tmp_path, pps=pps)

    def test_accepts_a_function_of_a_workspace_dependency(self, tmp_path: Path) -> None:
        pps = PPS.replace(
            'step: smoke_spark.write_smoke\n      settings:\n        destination: ${output}/output/smoke_again',
            'step: spark.anything\n      settings:\n        destination: ${output}/output/smoke_again',
        )
        StagingDagConfig(write_dag(tmp_path, pps=pps))

    def test_rejects_a_package_outside_the_workspace(self, tmp_path: Path) -> None:
        with pytest.raises(
            ValueError, match=r'dag a_dag: package pps-nowhere of pps.yaml is not a pps workspace member'
        ):
            broken(tmp_path, pps=PPS.replace('package: pps-smoke-spark', 'package: pps-nowhere'))

    def test_rejects_a_placeholder_without_value_after_the_merge(self, tmp_path: Path) -> None:
        pps = PPS.replace('${output}/output/smoke_again', '${nowhere}/output/smoke_again')
        with pytest.raises(
            ValueError, match=r'dag a_dag: step smoke_again: \$\{nowhere\} has no value after the merge'
        ):
            broken(tmp_path, pps=pps)

    def test_rejects_a_bare_placeholder_without_value_after_the_merge(self, tmp_path: Path) -> None:
        """Otter substitutes `$name` as well as `${name}`."""
        pps = PPS.replace('${output}/output/smoke_again', '$nowhere/output/smoke_again')
        with pytest.raises(
            ValueError, match=r'dag a_dag: step smoke_again: \$\{nowhere\} has no value after the merge'
        ):
            broken(tmp_path, pps=pps)

    def test_accepts_an_escaped_dollar(self, tmp_path: Path) -> None:
        """`$${x}` and `$$x` are a literal `${x}` and `$x` for Otter, not placeholders."""
        pps = PPS.replace('${output}/output/smoke_again', '${output}/output/$${nowhere}_$$elsewhere')
        StagingDagConfig(write_dag(tmp_path, pps=pps))


class TestPpsProject:
    """Every pps step runs in open-targets-genetics-dev; a standalone step is not checked."""

    RULE = r'a pps step runs in open-targets-genetics-dev'

    def test_rejects_a_dataproc_pps_step_on_a_cluster_in_another_project(self, tmp_path: Path) -> None:
        config = CONFIG.replace(
            '    main:\n      num_workers: 2\n',
            '    main:\n      project_id: open-targets-eu-dev\n      num_workers: 2\n',
        )
        with pytest.raises(
            PpsCheckError,
            match=rf'dag a_dag: step smoke runs on cluster main in project open-targets-eu-dev: {self.RULE}',
        ):
            broken(tmp_path, config=config)

    @pytest.mark.parametrize('key', ['project_id', 'project'])
    def test_rejects_a_batch_pps_step_setting_its_project(self, tmp_path: Path, key: str) -> None:
        """A Batch job runs in the project of its operator; a pps step's definition cannot move it."""
        config = BATCH_CONFIG.replace(BATCH_DEFINITION, BATCH_DEFINITION + f'      {key}: open-targets-eu-dev\n')
        with pytest.raises(
            PpsCheckError,
            match=rf'dag a_dag: step smoke sets {key} open-targets-eu-dev for its batch job: {self.RULE}',
        ):
            broken(tmp_path, config=config, pps=BATCH_PPS)

    def test_a_batch_step_has_no_project(self) -> None:
        """A Batch step of any kind cannot set a project: its job runs in the operator default, the genetics project."""
        definition = {
            'job': {
                'job': {
                    'task_group': {
                        'parallelism': 1,
                        'task_environments': {'environments': [{}]},
                        'task_config': {
                            'instance_resource_spec': {'cpu_milli': 2000, 'memory_mib': 4096, 'boot_disk_mib': 20000},
                            'runnable_spec': {
                                'image_uri': 'europe-west1-docker.pkg.dev/p/r/i:1',
                                'inline_commands': [],
                            },
                        },
                    },
                    'allocation': {'instance': {}},
                    'logs': {},
                }
            }
        }
        BatchStep.model_validate(definition)
        with pytest.raises(ValidationError, match='Extra inputs are not permitted'):
            BatchStep.model_validate({**definition, 'project_id': 'open-targets-eu-dev'})

    def test_batch_pps_job_runs_in_the_genetics_project(self, tmp_path: Path) -> None:
        tasks = TestPpsBatchStep.build(tmp_path)
        assert tasks['smoke.job'].project_id == 'open-targets-genetics-dev'

    def test_ignores_a_standalone_step_on_a_cluster_in_another_project(self) -> None:
        """The rule is for pps steps: a standalone step answers to the rules of its own runtime only."""
        raw = yaml.safe_load(CONFIG)
        raw['infrastructure']['clusters']['other'] = {'project_id': 'open-targets-eu-dev'}
        raw['steps']['standalone']['definition']['cluster'] = 'other'
        check_projects('a_dag', raw, PpsConfig.model_validate(yaml.safe_load(PPS)))
        check_projects('a_dag', raw, None)

    def test_accepts_a_dataproc_pps_step_on_a_cluster_in_the_genetics_project(self, tmp_path: Path) -> None:
        config = CONFIG.replace(
            '    main:\n      num_workers: 2\n',
            '    main:\n      project_id: open-targets-genetics-dev\n      num_workers: 2\n',
        )
        assert StagingDagConfig(write_dag(tmp_path, config)).pps_steps == ['smoke', 'smoke_again']

    @pytest.mark.parametrize('dag', ['pps_smoke', 'pps_smoke_batch'])
    def test_the_smoke_dags_import(self, dag: str) -> None:
        assert StagingDagConfig(DAGS / dag).pps_steps == ['smoke']


class TestPlaceholderRules:
    """`{{…}}` only in config.yaml, `${…}` only in pps.yaml, and a pps.yaml default for every `${…}`."""

    def test_rejects_double_braces_in_pps_yaml(self, tmp_path: Path) -> None:
        pps = PPS.replace('${output}/output/smoke_again', '{{output}}/output/smoke_again')
        with pytest.raises(ValueError, match=r'dag a_dag: pps.yaml contains \{\{'):
            broken(tmp_path, pps=pps)

    def test_rejects_dollar_braces_in_config_yaml_next_to_a_pps_yaml(self, tmp_path: Path) -> None:
        config = CONFIG.replace('step.input_path={{output}}', 'step.input_path=${output}')
        with pytest.raises(ValueError, match=r'dag a_dag: config.yaml contains \$\{'):
            broken(tmp_path, config=config)

    def test_accepts_dollar_braces_in_config_yaml_without_pps_yaml(self, tmp_path: Path) -> None:
        """A DAG without pps.yaml imports as before, shell variables in its commands included."""
        standalone_only = CONFIG[: CONFIG.index('  smoke:')] + CONFIG[CONFIG.index('  standalone:') :].replace(
            '    depends_on: [smoke_again]\n', ''
        ).replace('step.input_path={{output}}', 'step.input_path=${OUTPUT}')
        assert StagingDagConfig(write_dag(tmp_path, standalone_only, pps=None)).pps_steps == []

    def test_rejects_a_placeholder_without_default(self, tmp_path: Path) -> None:
        """`rows` has a value in the environment, but none for a local run."""
        pps = PPS.replace('${output}/output/smoke_again', '${output}/output/smoke_again_${rows}')
        with pytest.raises(
            ValueError, match=r'dag a_dag: step smoke_again: \$\{rows\} has no default in the pps.yaml scratchpad'
        ):
            broken(tmp_path, pps=pps)

    def test_rejects_a_bare_placeholder_without_default(self, tmp_path: Path) -> None:
        pps = PPS.replace('${output}/output/smoke_again', '$output/output/smoke_again_$rows')
        with pytest.raises(
            ValueError, match=r'dag a_dag: step smoke_again: \$\{rows\} has no default in the pps.yaml scratchpad'
        ):
            broken(tmp_path, pps=pps)


def test_step_config_is_the_one_of_a_local_run() -> None:
    """The uploaded config is the golden file that pps/tests/test_local.py builds with `pps --env test`."""
    config = StagingDagConfig(STEP_CONFIGS / 'pps_flattening')
    golden = STEP_CONFIGS / 'pps_flattening.copy.yaml'
    assert yaml.safe_load(config.pps_step_config('copy')) == yaml.safe_load(golden.read_text())


def test_smoke_dag_step_config_holds_its_step_and_environment() -> None:
    config = StagingDagConfig(DAGS / 'pps_smoke')
    pps = yaml.safe_load((DAGS / 'pps_smoke' / 'pps.yaml').read_text())
    uploaded = yaml.safe_load(config.pps_step_config('smoke'))
    assert uploaded['steps'] == {'smoke': pps['steps']['smoke']}
    assert uploaded['scratchpad']['output'] == config.environment.output
    assert uploaded['scratchpad']['pps_version'] == config.environment.scratchpad['pps_version']


BATCH_CONFIG = f"""
description: a staging dag with a pps step on Google Batch
env: test
environments:
  prod:
    input: {{}}
    output: gs://data_bucket/prod/20261209T100000
    scratchpad: {{pps_version: {PPS_VERSION}}}
  test:
    input: {{}}
    output: gs://data_bucket/test/20261209T100000
    scratchpad: {{pps_version: {PPS_VERSION}}}
steps:
  smoke:
    kind: batch
    definition:
      instance: {{machine_type: n2-standard-2, provisioning_model: STANDARD}}
      instance_resource_spec: {{cpu_milli: 2000, memory_mib: 4096, boot_disk_mib: 20000}}
      max_run_duration: 600s
"""
BATCH_PPS = """
package: pps-smoke-polars
scratchpad:
  output: work/output
steps:
  smoke:
    - name: polars write smoke
      step: smoke_polars.write_smoke
      settings:
        destination: ${output}/output/smoke.parquet
"""
BATCH_DEFINITION = (
    '    definition:\n'
    '      instance: {machine_type: n2-standard-2, provisioning_model: STANDARD}\n'
    '      instance_resource_spec: {cpu_milli: 2000, memory_mib: 4096, boot_disk_mib: 20000}\n'
    '      max_run_duration: 600s\n'
)


class TestPpsBatchStep:
    """A Batch step in pps.yaml: one job running the pps step in its member's image at the pin."""

    @staticmethod
    def build(tmp_path: Path, config_text: str = BATCH_CONFIG) -> dict[str, Any]:
        config = StagingDagConfig(write_dag(tmp_path, config_text, BATCH_PPS))
        with DAG(dag_id=config.dag_id, schedule=None, user_defined_filters=FILTERS) as dag:
            build_staging_dag(config)
        return {task.task_id: task for task in dag.tasks if isinstance(task, BaseOperator)}

    @pytest.fixture
    def tasks(self, tmp_path: Path) -> dict[str, Any]:
        return self.build(tmp_path)

    @staticmethod
    def task_spec(tasks: dict[str, Any]) -> Any:
        return tasks['smoke.job'].job.task_groups[0].task_spec

    def test_runs_the_member_image_at_the_pinned_version(self, tasks: dict[str, Any]) -> None:
        container = self.task_spec(tasks).runnables[0].container
        assert container.image_uri == (
            f'europe-west1-docker.pkg.dev/open-targets-genetics-dev/pps/pps-smoke-polars:{PPS_VERSION}'
        )
        assert container.entrypoint == 'pps'
        assert list(container.commands) == ['-s', 'smoke', '-c', '/mnt/disks/pps/smoke.yaml']

    def test_mounts_the_folder_of_the_step_configs(self, tasks: dict[str, Any]) -> None:
        (volume,) = self.task_spec(tasks).volumes
        assert volume.gcs.remote_path == 'data_bucket/test/20261209T100000/config/pps'
        assert volume.mount_path == '/mnt/disks/pps'

    def test_runs_one_task_on_the_infrastructure_of_its_definition(self, tasks: dict[str, Any]) -> None:
        job = tasks['smoke.job'].job
        spec = self.task_spec(tasks)
        assert len(job.task_groups[0].task_environments) == 1
        assert job.task_groups[0].parallelism == 1
        assert job.allocation_policy.instances[0].policy.machine_type == 'n2-standard-2'
        assert (spec.compute_resource.cpu_milli, spec.compute_resource.memory_mib) == (2000, 4096)
        assert spec.max_run_duration.total_seconds() == 600
        assert 'smoke.index' not in tasks

    def test_waits_for_its_config_upload_only(self, tasks: dict[str, Any]) -> None:
        """Without a Dataproc pps step, the Dataproc entrypoint and init action are not uploaded."""
        assert tasks['smoke.job'].upstream_task_ids == {'upload_config', 'upload_pps_config_smoke'}
        assert str(tasks['upload_pps_config_smoke'].dst_uri) == f'{RUN}/config/pps/smoke.yaml'
        assert 'upload_pps_entrypoint' not in tasks
        assert 'upload_pps_init_action' not in tasks

    def test_job_has_the_pps_labels(self, tasks: dict[str, Any]) -> None:
        labels = dict(tasks['smoke.job'].labels)
        assert labels['staging_env'] == 'test'
        assert labels['pps_package'] == 'pps-smoke-polars'
        assert labels['pps_version'] == PPS_VERSION.replace('.', '-')
        assert labels['step'] == 'smoke'

    def test_mounts_the_step_configs_read_only(self, tasks: dict[str, Any]) -> None:
        """A step cannot overwrite the config of another step of the run."""
        (volume,) = self.task_spec(tasks).volumes
        assert list(volume.mount_options) == ['-o ro']

    def test_runs_as_the_service_account_of_its_definition(self, tmp_path: Path) -> None:
        extra = (
            '      service_account_email: pps-batch@open-targets-genetics-dev.iam.gserviceaccount.com\n'
            "      service_account_scopes: ['https://www.googleapis.com/auth/cloud-platform']\n"
        )
        tasks = self.build(tmp_path, BATCH_CONFIG.replace(BATCH_DEFINITION, BATCH_DEFINITION + extra))
        account = tasks['smoke.job'].job.allocation_policy.service_account
        assert account.email == 'pps-batch@open-targets-genetics-dev.iam.gserviceaccount.com'
        assert list(account.scopes) == ['https://www.googleapis.com/auth/cloud-platform']

    def test_retries_on_the_exit_codes_of_its_definition(self, tmp_path: Path) -> None:
        extra = '      max_retry_count: 2\n      exit_codes: [137]\n'
        tasks = self.build(tmp_path, BATCH_CONFIG.replace(BATCH_DEFINITION, BATCH_DEFINITION + extra))
        spec = self.task_spec(tasks)
        assert spec.max_retry_count == 2
        assert list(spec.lifecycle_policies[0].action_condition.exit_codes) == [137]

    def test_rejects_a_member_without_a_dockerfile_stage(self, tmp_path: Path) -> None:
        """pps-smoke-spark has no image: the job would fail at image pull, after a VM is provisioned."""
        pps = BATCH_PPS.replace('package: pps-smoke-polars', 'package: pps-smoke-spark').replace(
            'step: smoke_polars.write_smoke', 'step: smoke_spark.write_smoke'
        )
        with pytest.raises(
            ValueError, match=r'dag a_dag: step smoke runs on batch, but pps-smoke-spark has no stage smoke_spark'
        ):
            broken(tmp_path, config=BATCH_CONFIG, pps=pps)

    @pytest.mark.parametrize(
        'extra',
        [
            pytest.param('      job: {}\n', id='job'),
            pytest.param('      index: {}\n', id='index'),
            pytest.param('      image_uri: gentropy:4.0.0\n', id='image'),
            pytest.param("      inline_commands: ['-c', 'gentropy']\n", id='command'),
            pytest.param('      entrypoint: /bin/bash\n', id='entrypoint'),
        ],
    )
    def test_rejects_a_program_in_its_definition(self, tmp_path: Path, extra: str) -> None:
        config = BATCH_CONFIG.replace(BATCH_DEFINITION, BATCH_DEFINITION + extra)
        key = extra.strip().split(':')[0]
        with pytest.raises(
            ValueError, match=rf'dag a_dag: step smoke is in pps.yaml and also has its own definition \({key}\)'
        ):
            broken(tmp_path, config=config, pps=BATCH_PPS)

    def test_rejects_a_vm_pps_step(self, tmp_path: Path) -> None:
        config = BATCH_CONFIG.replace('kind: batch', 'kind: vm').replace(BATCH_DEFINITION, '    definition: {}\n')
        with pytest.raises(
            ValueError, match=r'dag a_dag: step smoke is of kind vm: only dataproc and batch pps steps run'
        ):
            broken(tmp_path, config=config, pps=BATCH_PPS)


def test_smoke_batch_dag_runs_the_member_image_at_its_pin() -> None:
    """The pps_smoke_batch DAG runs its pps step on Batch, in the pps-smoke-polars image of its pin."""
    config = StagingDagConfig(DAGS / 'pps_smoke_batch')
    with DAG(dag_id=config.dag_id, schedule=None, user_defined_filters=FILTERS) as dag:
        build_staging_dag(config)
    built: dict[str, Any] = {task.task_id: task for task in dag.tasks if isinstance(task, BaseOperator)}
    version = config.environment.scratchpad['pps_version']
    container = built['smoke.job'].job.task_groups[0].task_spec.runnables[0].container
    assert container.image_uri == (
        f'europe-west1-docker.pkg.dev/open-targets-genetics-dev/pps/pps-smoke-polars:{version}'
    )
    assert built['smoke.job'].project_id == 'open-targets-genetics-dev'
    assert list(container.commands) == ['-s', 'smoke', '-c', '/mnt/disks/pps/smoke.yaml']
    labels = dict(built['smoke.job'].labels)
    assert (labels['pps_package'], labels['pps_version']) == ('pps-smoke-polars', version.replace('.', '-'))
    assert config.environment.output.startswith('gs://ot_orchestration/test/')
