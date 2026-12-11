"""Run a staging DAG through `dag.test()` with every cloud call stubbed, and record what each call would send.

    python tests/stubbed_run.py <dag folder> <env> <record.json>

The DAG folder is copied into the DAGs folder of a new Airflow home, its `config.yaml` set
to the environment `env`, and the DAG run in this process once the home's database is
migrated. The record is
JSON: `environment`, the `output` and `scratchpad` of the selected environment; `states`,
the final state of each task (a mapped task once per map index); and `calls`, one entry
per stubbed call with the task id and the values it would send.

Each stub replaces the `execute` that reaches Google Cloud: the registry check answers
that the image is missing, so the build always runs.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any
from unittest import mock

CALLS: list[dict[str, Any]] = []
"""The stubbed calls of the run, in the order they ran."""


def stub() -> None:
    """Replace the cloud-facing `execute` of every operator a staging DAG builds."""
    # imported here: Airflow reads its home when first imported, once `run` has set it
    from airflow.providers.google.cloud.operators.cloud_batch import CloudBatchSubmitJobOperator
    from airflow.providers.google.cloud.operators.cloud_build import CloudBuildCreateBuildOperator
    from airflow.providers.google.cloud.operators.compute import ComputeEngineDeleteInstanceOperator
    from airflow.providers.google.cloud.operators.dataproc import (
        DataprocCreateClusterOperator,
        DataprocDeleteClusterOperator,
        DataprocSubmitJobOperator,
    )

    from orchestration.operators import cloud_build
    from orchestration.operators.gce import ComputeEngineRunContainerizedWorkloadSensor
    from orchestration.operators.gcs import UploadRemoteFileOperator, UploadStringOperator

    def record(kind: str, **values: Any) -> Any:
        def execute(self: Any, context: Any) -> Any:
            CALLS.append({'kind': kind, 'task_id': self.task_id, **{k: _plain(f(self)) for k, f in values.items()}})
            return kind

        return execute

    mock.patch.object(cloud_build, 'image_exists', return_value=False).start()
    CloudBuildCreateBuildOperator.execute = record('build', build=lambda o: o.build, image=lambda o: o.image)
    CloudBatchSubmitJobOperator.execute = record('batch', job=lambda o: o.job)
    DataprocCreateClusterOperator.execute = record(
        'create_cluster', cluster=lambda o: o.cluster_name, config=lambda o: o.cluster_config
    )
    DataprocSubmitJobOperator.execute = record('dataproc_job', job=lambda o: o.job)
    DataprocDeleteClusterOperator.execute = record('delete_cluster', cluster=lambda o: o.cluster_name)
    ComputeEngineRunContainerizedWorkloadSensor.execute = record(
        'vm',
        image=lambda o: o.container_image,
        command=lambda o: o.container_command,
        args=lambda o: o.container_args,
    )
    ComputeEngineDeleteInstanceOperator.execute = record('delete_vm', instance=lambda o: o.resource_id)
    UploadRemoteFileOperator.execute = record('copy', source=lambda o: o.src_url, destination=lambda o: o.dst_uri)
    UploadStringOperator.execute = record('upload', destination=lambda o: o.dst_uri)


def run(dag_folder: Path, env: str) -> dict[str, Any]:
    """The record of a stubbed run of the DAG in `dag_folder`, in the environment `env`."""
    with tempfile.TemporaryDirectory() as home:
        dags = Path(home) / 'dags'
        os.environ |= {
            'AIRFLOW_HOME': home,
            'AIRFLOW__CORE__DAGS_FOLDER': str(dags),
            'AIRFLOW__CORE__LOAD_EXAMPLES': 'False',
        }
        subprocess.run(['airflow', 'db', 'migrate'], check=True, capture_output=True)
        stub()
        folder = Path(shutil.copytree(dag_folder, dags / dag_folder.name))
        config = folder / 'config.yaml'
        config.write_text(re.sub(r'(?m)^env: .*$', f'env: {env}', config.read_text()))
        spec = importlib.util.spec_from_file_location(f'stubbed_{dag_folder.name}', folder / '__init__.py')
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        dag_run = module.dag.test()
        environment = module.config.environment
    states = {
        ti.task_id if ti.map_index < 0 else f'{ti.task_id}[{ti.map_index}]': str(ti.state)
        for ti in dag_run.get_task_instances()
    }
    return {
        'environment': {'output': environment.output, 'scratchpad': environment.scratchpad},
        'states': states,
        'calls': CALLS,
    }


def _plain(value: Any) -> Any:
    """`value` as plain JSON data: a protobuf message or a pydantic model as its dict."""
    if hasattr(value, 'model_dump'):
        return value.model_dump(mode='json')
    if hasattr(type(value), 'to_dict'):
        return type(value).to_dict(value)
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    return value if value is None or isinstance(value, str | int | float | bool) else str(value)


if __name__ == '__main__':
    folder, env, out = sys.argv[1:]
    Path(out).write_text(json.dumps(run(Path(folder), env), indent=2))
