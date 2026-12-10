"""Build the tasks of a staging DAG from its `StagingDagConfig`."""

from __future__ import annotations

from typing import TYPE_CHECKING

from airflow.providers.standard.operators.python import PythonOperator
from airflow.task.trigger_rule import TriggerRule

from orchestration.operators.dataproc import CreateClusterOperator, DeleteClusterOperator
from orchestration.operators.gcs import UploadFileOperator, UploadRemoteFileOperator, UploadStringOperator
from orchestration.utils.common import GCP_PROJECT_GENETICS, GCP_REGION
from orchestration.utils.image_build import build_image
from orchestration.utils.labels import Labels
from orchestration.utils.utils import clean_name

if TYPE_CHECKING:
    from collections.abc import Mapping

    from airflow.sdk import BaseOperator, TaskGroup

    from orchestration.dags.config.staging_pipeline import StagingDagConfig
    from orchestration.models.staging_dag.step import StagingStep

RUN_RESOURCE_SUFFIX_LENGTH = len('-abcde')
"""Length of the suffix of `run_resource_name`, the hash of the DAG run id."""


def run_resource_name(name: str) -> str:
    """Return the name of a Google Cloud resource of a DAG run, such as a cluster or a VM.

    As `resource_name` of the unified pipeline, the name ends with a hash of the DAG run id,
    rendered by Airflow with the `strhash` filter of the DAG, so the resources of concurrent
    runs are distinct, and the name is the same when tasks are cleared.

    Examples:
        >>> run_resource_name('otg_tophit')
        'otg-tophit-{{ run_id | strhash }}'
    """
    return f'{clean_name(name)}-{{{{ run_id | strhash }}}}'


def staging_labels(dag_id: str, env: str, *, pps: tuple[str, str] | None = None, **extra: str) -> Labels:
    """Return the labels of a resource of a staging DAG: the genetics labels, the DAG, its environment, and `extra`.

    `pps` is the package and the version of the pps steps of the resource, set as `pps_package` and
    `pps_version`. The operators add the `run` label, the id of the DAG run, when the resource is created.

    Examples:
        >>> labels = staging_labels('gwas_catalog_top_hits', 'prod', step='pics')
        >>> {key: labels[key] for key in ('subteam', 'created_by', 'dag', 'staging_env', 'step')}
        {'subteam': 'genetics', 'created_by': 'gentropy-pipelines', 'dag': 'gwas_catalog_top_hits', 'staging_env': 'prod', 'step': 'pics'}
        >>> staging_labels('d', 'test', pps=('pps-smoke-spark', '0.0.0.dev1'))['pps_version']
        '0-0-0-dev1'
    """  # noqa: E501
    pps_labels = {'pps_package': pps[0], 'pps_version': pps[1]} if pps else {}
    return Labels(project=GCP_PROJECT_GENETICS, extra={'dag': dag_id, 'staging_env': env, **pps_labels, **extra})


def build_staging_dag(config: StagingDagConfig) -> dict[str, TaskGroup]:
    """Create the tasks of a staging DAG, inside the DAG context.

    The DAG renders the names of the resources of a run with the `strhash` filter, so it is
    created with `user_defined_filters={'strhash': strhash}`. The runs of one config write
    to the same run folder, so it is created with `max_active_runs=1`.

    The first tasks of a run upload the rendered config into the `config/` folder of the run,
    and the `setup` files, if any, into the `bin/` folder of the run, and build the `setup`
    images missing from the registry. With pps steps, they
    also upload the one-step config of each into `config/pps/`, and, with pps steps on
    Dataproc, the pps entrypoint and init action into `bin/pps/`. Each cluster is
    created before its first steps, once the steps that all of them depend on have ended,
    and deleted after its last steps, as `<cluster>-<hash>`, a name distinct for each DAG run
    (`run_resource_name`). The first steps of a cluster are its steps with no step of the
    cluster before them, directly or indirectly, and its last steps those with no step of
    the cluster after them. A cluster whose only first step depends on a step of another
    cluster is therefore created when that step ends. A first step that depends on a step the
    other first steps do not depend on waits for it after the cluster is created, so two
    clusters that each run a step after a step of the other give no cycle. A cluster with
    steps before and after a step of another cluster stays up while that step runs, and is
    deleted by Dataproc when it is idle for longer than its `idle_delete_ttl`. A step
    without a cluster and without dependencies follows the uploads. The order of the steps
    follows `depends_on`, and the tasks of each step are the task group of
    `definition.build()`. Every resource has the labels of `staging_labels`: the labels of a
    step on the resources of the step, and the labels of a cluster on the cluster. The pps
    labels are on the resources of pps steps, and on a cluster only when all its steps are pps steps.

    Args:
        config (StagingDagConfig): The configuration of the DAG.

    Returns:
        dict[str, TaskGroup]: The task groups of the steps, by step name.
    """
    steps = config.dag.steps
    env = config.environments.env
    pps = (config.pps_package, config.pps_version) if config.pps_package and config.pps_version else None
    pps_steps = set(config.pps_steps)
    tasks = {
        name: step.definition.build(
            name, staging_labels(config.dag_id, env, pps=pps if name in pps_steps else None, step=name)
        )
        for name, step in steps.items()
    }

    setup: list[BaseOperator] = [
        UploadStringOperator(
            task_id='upload_config',
            contents=config.rendered_config(),
            dst_uri=config.config_uri,
            overwrite=True,
        ),
        *(
            UploadRemoteFileOperator(
                task_id=f'upload_bin_{clean_name(copy.file_name)}',
                src_url=copy.source,
                dst_uri=copy.to,
            )
            for copy in config.dag.copies
        ),
        *(
            PythonOperator(
                task_id=f'build_image_{clean_name(build.name)}', python_callable=build_image, op_args=[build]
            )
            for build in config.dag.builds
        ),
    ]
    if config.pps_dataproc_steps:
        setup += [
            UploadFileOperator(
                task_id='upload_pps_init_action',
                project_id=GCP_PROJECT_GENETICS,
                src_path=config.pps_init_action_source,
                dst_uri=config.pps_init_action_uri,
            ),
            UploadFileOperator(
                task_id='upload_pps_entrypoint',
                project_id=GCP_PROJECT_GENETICS,
                src_path=config.pps_entrypoint_source,
                dst_uri=config.pps_entrypoint_uri,
            ),
        ]
    setup += [
        UploadStringOperator(
            task_id=f'upload_pps_config_{name}',
            contents=config.pps_step_config(name),
            dst_uri=config.pps_step_config_uri(name),
            overwrite=True,
        )
        for name in config.pps_steps
    ]

    for name, step in steps.items():
        for upstream in step.depends_on:
            tasks[upstream] >> tasks[name]
        if not step.depends_on and not step.definition.clusters:
            setup >> tasks[name]

    before = {name: _steps_before(steps, name) for name in steps}

    for cluster_name in config.dag.infrastructure.clusters:
        on_cluster = {name for name, step in steps.items() if cluster_name in step.definition.clusters}
        create = CreateClusterOperator(
            task_id=f'create_cluster_{cluster_name}',
            project_id=GCP_PROJECT_GENETICS,
            region=GCP_REGION,
            cluster_name=run_resource_name(cluster_name),
            cluster_config=config.cluster_config(cluster_name),
            labels=staging_labels(
                config.dag_id, env, pps=pps if on_cluster and on_cluster <= pps_steps else None, cluster=cluster_name
            ),
            deferrable=True,
        )
        delete = DeleteClusterOperator(
            task_id=f'delete_cluster_{cluster_name}',
            project_id=GCP_PROJECT_GENETICS,
            region=GCP_REGION,
            cluster_name=run_resource_name(cluster_name),
            trigger_rule=TriggerRule.ALL_SUCCESS,
            deferrable=True,
        )
        setup >> create
        first = [name for name in on_cluster if not before[name] & on_cluster]
        for name in first:
            create >> tasks[name]
        # Wait only for the steps that every first step depends on: such a step cannot run
        # after a step of the cluster, so the edge cannot close a cycle.
        if first:
            for upstream in set.intersection(*(set(steps[name].depends_on) for name in first)):
                tasks[upstream] >> create
        for name in on_cluster:
            if not any(name in before[other] for other in on_cluster):
                tasks[name] >> delete
    return tasks


def _steps_before(steps: Mapping[str, StagingStep], name: str) -> set[str]:
    """Return the steps that run before the step `name`, directly or indirectly.

    Examples:
        >>> from types import SimpleNamespace
        >>> steps = {
        ...     'first': SimpleNamespace(depends_on=[]),
        ...     'second': SimpleNamespace(depends_on=['first']),
        ...     'third': SimpleNamespace(depends_on=['second']),
        ... }
        >>> sorted(_steps_before(steps, 'third'))
        ['first', 'second']
    """
    found: set[str] = set()
    pending = list(steps[name].depends_on)
    while pending:
        upstream = pending.pop()
        if upstream not in found:
            found.add(upstream)
            pending.extend(steps[upstream].depends_on)
    return found
