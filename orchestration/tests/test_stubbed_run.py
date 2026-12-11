"""Tests of a pep's staging DAG run through `dag.test()` with every cloud call stubbed (see `stubbed_run`).

The DAG is the fixture `tests/fixtures/pep_dag/e2e_demo`, with a step on Dataproc, Batch and
a VM. With `STUBBED_DAG_FOLDER` set, the tests run that DAG folder instead, and with
`STUBBED_DAG_ENV` set, in that environment only: the pep e2e points them at the DAG of
its throwaway pep and the environment of its stage.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HARNESS = Path(__file__).with_name('stubbed_run.py')
"""The script that runs a DAG with its cloud calls stubbed."""
RAW = 'https://raw.githubusercontent.com/opentargets/pipeline/'
"""The GitHub prefix setup copies pep files from."""
FIXTURE = Path(__file__).parent / 'fixtures' / 'pep_dag' / 'e2e_demo'
"""The DAG of the pep e2e member, with a step on each runner and both environments filled in."""


@pytest.fixture(scope='module')
def dag_folder() -> Path:
    """The DAG folder to run: `STUBBED_DAG_FOLDER`, or the fixture DAG."""
    return Path(os.environ.get('STUBBED_DAG_FOLDER', FIXTURE))


@pytest.fixture(scope='module', params=os.environ.get('STUBBED_DAG_ENV', 'test prod').split())
def record(request: pytest.FixtureRequest, dag_folder: Path, tmp_path_factory: pytest.TempPathFactory) -> dict:
    """The record of a stubbed run of the DAG in one environment."""
    out = tmp_path_factory.mktemp('record') / 'record.json'
    subprocess.run(
        [sys.executable, str(HARNESS), str(dag_folder), request.param, str(out)],
        check=True,
        capture_output=True,
    )
    return json.loads(out.read_text())


def test_every_task_succeeds(record: dict) -> None:
    assert record['states']
    assert {task: state for task, state in record['states'].items() if state != 'success'} == {}


def test_batch_and_the_vm_run_the_image_setup_builds(record: dict) -> None:
    image = record['environment']['scratchpad'].get('image', '')
    run = [
        *(r['container']['image_uri'] for c in calls(record, 'batch') for g in c['job']['task_groups']
          for r in g['task_spec']['runnables']),
        *(c['image'] for c in calls(record, 'vm')),
    ]  # fmt: skip
    assert {c['image'] for c in calls(record, 'build')} == ({image} if image else set())
    assert {i for i in run if i.rsplit(':', 1)[0] == image.rsplit(':', 1)[0]} == ({image} if image else set())


def test_the_build_fetches_the_ref_of_the_environment(record: dict) -> None:
    ref = record['environment']['scratchpad']['pep_ref']
    revision = ref if re.fullmatch('[0-9a-f]{40}', ref) else f'refs/tags/{ref}'
    for build in calls(record, 'build'):
        assert f' {revision} && git checkout' in build['build']['steps'][0]['args'][-1]


def test_dataproc_installs_and_runs_the_files_setup_copies_at_the_ref(record: dict) -> None:
    ref = record['environment']['scratchpad']['pep_ref']
    copied = {c['destination']: c['source'] for c in calls(record, 'copy')}
    for cluster in calls(record, 'create_cluster'):
        assert cluster['config']['gce_cluster_config']['metadata']['PEP_REF'] == ref
        [install] = [a['executable_file'] for a in cluster['config']['initialization_actions']]
        assert copied[install].startswith(f'{RAW}{ref}/') and copied[install].endswith('/install.sh')
    for job in calls(record, 'dataproc_job'):
        assert copied[job['job']['pyspark_job']['main_python_file_uri']].startswith(f'{RAW}{ref}/')


def test_every_output_sits_under_the_output_folder(record: dict) -> None:
    output = record['environment']['output']
    written = re.findall(r'gs://[^\s"\']+', json.dumps(record['calls']))
    assert written
    assert [uri for uri in written if not uri.startswith(f'{output}/')] == []


def calls(record: dict, kind: str) -> list[dict]:
    """The stubbed calls of one kind."""
    return [c for c in record['calls'] if c['kind'] == kind]
