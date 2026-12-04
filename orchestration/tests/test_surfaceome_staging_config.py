"""Tests for the surfaceome staging pipeline config."""

from datetime import timedelta
from pathlib import Path
from typing import cast

import pytest
import yaml
from airflow.models import DagBag

from orchestration.dags.config.surfaceome_staging import SurfaceomeStagingConfig
from orchestration.operators.gce import ComputeEngineRunContainerizedWorkloadSensor

STAGING_CONFIG = (
    Path(__file__).parents[1] / 'src' / 'orchestration' / 'dags' / 'config' / 'surfaceome_staging.yaml'
)
REGISTRY = 'europe-west1-docker.pkg.dev/open-targets-eu-dev/pipeline'


@pytest.fixture(scope='module')
def config() -> SurfaceomeStagingConfig:
    """The real pipeline config, so the tests read the shipped yaml."""
    return SurfaceomeStagingConfig()


def test_steps_and_dependencies(config: SurfaceomeStagingConfig) -> None:
    assert config.steps() == ['pis_surfaceome_literature', 'pts_surfaceome_literature']
    assert config.step_definition('pts_surfaceome_literature')['depends_on'] == ['pis_surfaceome_literature']
    assert not config.step_definition('pis_surfaceome_literature').get('depends_on')


def test_both_steps_write_under_the_run(config: SurfaceomeStagingConfig) -> None:
    run = f'gs://surfaceome_staging/runs/{config.staging_version}'
    for step_name in config.steps():
        assert config.step_config(step_name)['release_uri'] == run
        assert config.config_uri(step_name) == f'{run}/etc/config/{step_name}.yaml'


def test_each_step_config_holds_only_its_step(config: SurfaceomeStagingConfig) -> None:
    assert list(config.step_config('pis_surfaceome_literature')['steps']) == ['surfaceome_literature']
    (task,) = config.step_config('pts_surfaceome_literature')['steps']['surfaceome_literature']
    assert task['transformer'] == 'surfaceome.surfaceome_literature'


def test_the_input_release_and_bucket_reach_both_applications(config: SurfaceomeStagingConfig) -> None:
    pis = config.step_config('pis_surfaceome_literature')['scratchpad']
    pts = config.step_config('pts_surfaceome_literature')['scratchpad']

    assert pis['surfaceome_input_release'] == config.input_release
    assert pis['surfaceome_input_run'] == config.input_run
    assert pts['surfaceome_input_release'] == config.input_release
    assert pts['surfaceome_staging'] == 'gs://surfaceome_staging'


def test_the_claude_step_runs_as_the_llm_account_with_the_workspace(config: SurfaceomeStagingConfig) -> None:
    step = 'pts_surfaceome_literature'

    assert config.service_account_for(step) == 'clinical-staging-llm@open-targets-eu-dev.iam.gserviceaccount.com'
    env = config.step_env_vars(step)
    assert env['PTS_STEP'] == 'surfaceome_literature'
    assert env['ANTHROPIC_GOOGLE_CLOUD_PROJECT'] == 'open-targets-eu-dev'
    assert env['ANTHROPIC_GOOGLE_CLOUD_WORKSPACE_ID'].startswith('wrkspc_')
    assert config.service_account_for('pis_surfaceome_literature') is None
    assert config.execution_timeout_for(step) == timedelta(hours=30)
    assert config.machine_type_for('pis_surfaceome_literature') == config.machine_type


def test_pts_runs_the_nlp_image(config: SurfaceomeStagingConfig) -> None:
    pts_version = yaml.safe_load(STAGING_CONFIG.read_text())['pts_version']

    assert config.step_image('pts_surfaceome_literature') == f'{REGISTRY}/pts-nlp:{pts_version}'
    assert config.step_image('pis_surfaceome_literature').startswith(f'{REGISTRY}/pis:')


def test_the_dag_runs_the_claude_step_after_its_copies(dag_bag: DagBag) -> None:
    dag = dag_bag.dags['surfaceome_staging']

    start = dag.get_task('pts_surfaceome_literature.upload_config_pts_surfaceome_literature')
    assert start.upstream_task_ids == {'pis_surfaceome_literature.end_pis_surfaceome_literature'}
    run = cast(
        ComputeEngineRunContainerizedWorkloadSensor,
        dag.get_task('pts_surfaceome_literature.run_pts_surfaceome_literature'),
    )
    assert run.execution_timeout == timedelta(hours=30)
    assert run.machine_type == 'n2d-highmem-32'
