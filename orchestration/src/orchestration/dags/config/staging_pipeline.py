"""Configuration class for the staging DAGs."""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from orchestration.dags.config.app_config import AppConfig
from orchestration.models.staging_dag import StagingDagConfigModel, StagingEnvironments
from orchestration.models.staging_dag.placeholders import check_rendered
from orchestration.models.staging_dag.pps import PPS_VERSION_KEY, PpsConfig
from orchestration.models.staging_dag.pps_checks import (
    check_images,
    check_pin,
    check_placeholder_syntax,
    check_pps,
    check_projects,
    check_steps,
)
from orchestration.models.staging_dag.step import StepKind
from orchestration.utils.images import PPS_REGISTRY

if TYPE_CHECKING:
    from orchestration.models.staging_dag import StagingClusterConfig, StagingEnvironment

ASSETS = Path(__file__).parents[2] / 'assets'
PPS_ENTRYPOINT = 'dataproc_pps_run.py'
"""The Dataproc job file of the pps steps, in `assets/`."""
PPS_INIT_ACTION = 'install_pps_on_cluster.sh'
"""The init action of the clusters of the pps steps, in `assets/`."""
PPS_CONFIG_MOUNT = '/mnt/disks/pps'
"""Where a Batch pps step mounts the folder of the one-step configs of the run, read-only.

Batch VMs run Container-Optimized OS, where only `/mnt/disks/` is writable for mount points.
"""
PPS_ALLOCATION_KEYS = ('instance', 'service_account_email', 'service_account_scopes')
"""The infrastructure keys of a Batch pps step that go to the allocation of its job; the others go to its task."""


class StagingDagConfig:
    r"""Configuration of the staging DAG defined in `<dag_dir>/config.yaml`.

    The config is read twice with `AppConfig`: first raw, for the validation of the
    environments with `StagingEnvironments`, then rendered as text with the values of the
    selected environment (`{{input.<name>}}`, `{{output}}` and the scratchpad keys), for the
    validation of the rest of the config with `StagingDagConfigModel`. The rendered config
    contains no placeholder: the run folder, `output`, is a literal path of the config, set for
    each run of the DAG, so every path is known when the DAG is parsed.

    Every step has one definition: its own, or the step of the same name in the sibling
    `pps.yaml`. The checks of `pps_checks` reject a DAG breaking this, or the placeholder
    rules of the two files, when the DAG is parsed.

    Examples:
        >>> import tempfile
        >>> from pathlib import Path
        >>> dag_dir = Path(tempfile.mkdtemp()) / 'gwas_catalog_top_hits'
        >>> dag_dir.mkdir()
        >>> _ = (dag_dir / 'config.yaml').write_text('''
        ... description: GWAS Catalog curated associations → study index
        ... env: prod
        ... environments:
        ...   prod:
        ...     input: {gwas_catalog: gs://gwas_catalog_inputs}
        ...     output: gs://gwas_catalog_top_hits/prod/20261026T153052
        ...     scratchpad: {gentropy_version: 4.0.0-dev.1, num_workers: '4'}
        ... setup:
        ...   - from: https://raw.githubusercontent.com/opentargets/gentropy/v{{gentropy_version}}/utils/install_dependencies_on_cluster.sh
        ...     to: '{{output}}/bin/install_dependencies_on_cluster.sh'
        ...   - from: https://raw.githubusercontent.com/opentargets/gentropy/v{{gentropy_version}}/src/gentropy/cli.py
        ...     to: '{{output}}/bin/cli.py'
        ... infrastructure:
        ...   clusters:
        ...     otg-tophit-gwascatalog:
        ...       num_workers: '{{num_workers}}'
        ...       metadata: {GENTROPY_REF: 'v{{gentropy_version}}'}
        ...       init_actions_uris: ['{{output}}/bin/install_dependencies_on_cluster.sh']
        ... steps:
        ...   gwas_catalog_top_hit_ingestion:
        ...     kind: dataproc
        ...     definition:
        ...       cluster: otg-tophit-gwascatalog
        ...       main: '{{output}}/bin/cli.py'
        ...       args: |
        ...         step=gwas_catalog_top_hit_ingestion \\
        ...           "step.catalog_study_files=['{{input.gwas_catalog}}/gentroutils/20260802/gwas_catalog_download_studies.tsv']" \\
        ...           step.catalog_studies_out={{output}}/output/study_index \\
        ...           "+step.session.extended_spark_conf={spark.sql.shuffle.partitions: '100'}" \\
        ...           step.session.spark_uri=yarn
        ... ''')
        >>> config = StagingDagConfig(dag_dir)
        >>> config.dag_id, config.environments.env
        ('gwas_catalog_top_hits', 'prod')

        All placeholders are rendered on reading:

        >>> config.dag.infrastructure.clusters['otg-tophit-gwascatalog'].num_workers
        4
        >>> step = config.dag.steps['gwas_catalog_top_hit_ingestion'].definition
        >>> step.main
        'gs://gwas_catalog_top_hits/prod/20261026T153052/bin/cli.py'

        The arguments of `main` are passed as written:

        >>> for arg in step.args:
        ...     print(arg)
        step=gwas_catalog_top_hit_ingestion
        step.catalog_study_files=['gs://gwas_catalog_inputs/gentroutils/20260802/gwas_catalog_download_studies.tsv']
        step.catalog_studies_out=gs://gwas_catalog_top_hits/prod/20261026T153052/output/study_index
        +step.session.extended_spark_conf={spark.sql.shuffle.partitions: '100'}
        step.session.spark_uri=yarn

        The record of the config is in `config/`, and the setup files are copied into
        `bin/`, the location of the cluster and job files:

        >>> config.config_uri
        'gs://gwas_catalog_top_hits/prod/20261026T153052/config/gwas_catalog_top_hits.yaml'
        >>> for copy in config.dag.setup:
        ...     print(copy.to, '<-', copy.source)
        gs://gwas_catalog_top_hits/prod/20261026T153052/bin/install_dependencies_on_cluster.sh <- https://raw.githubusercontent.com/opentargets/gentropy/v4.0.0-dev.1/utils/install_dependencies_on_cluster.sh
        gs://gwas_catalog_top_hits/prod/20261026T153052/bin/cli.py <- https://raw.githubusercontent.com/opentargets/gentropy/v4.0.0-dev.1/src/gentropy/cli.py
        >>> config.cluster_config('otg-tophit-gwascatalog').init_actions_uris
        ['gs://gwas_catalog_top_hits/prod/20261026T153052/bin/install_dependencies_on_cluster.sh']
    """  # noqa: E501

    def __init__(self, dag_dir: Path) -> None:
        """Read and validate the config of the staging DAG defined in `dag_dir`."""
        self.logger = logging.getLogger(__name__)
        config_path = dag_dir / 'config.yaml'

        self.dag_id = dag_dir.name
        """The DAG id, which is the name of the DAG directory."""

        # the config is valid only once rendered with the selected environment, so the
        # environments are read from the raw config first
        self.environments = StagingEnvironments.model_validate(AppConfig.from_file(config_path).config)
        """The environments and the selected one, validated on the raw config."""

        self.app_config = AppConfig.from_file(config_path, template_context=self.environment.template_context)
        """The config, rendered with the values of the selected environment."""
        # the only placeholder check of the config: the rendered text, comments included, is
        # the source of every value and the record of the run
        check_rendered(self.app_config.rendered_config)

        pps_path = dag_dir / 'pps.yaml'
        self.pps: PpsConfig | None = None
        """The Otter config of the pps steps, `pps.yaml` next to `config.yaml`, if any."""
        if pps_path.exists():
            pps_text = pps_path.read_text()
            check_placeholder_syntax(self.dag_id, config_path.read_text(), pps_text)
            self.pps = PpsConfig.model_validate(yaml.safe_load(pps_text))
            check_pin(self.dag_id, self.pps, self.environments.env, self.environment)
            check_pps(self.dag_id, self.pps, self.environment)

        raw = {k: v for k, v in self.app_config.config.items() if k not in StagingEnvironments.model_fields}
        check_projects(self.dag_id, raw, self.pps)
        check_steps(self.dag_id, raw.get('steps') or {}, self.pps)
        check_images(self.dag_id, raw.get('steps') or {}, self.pps)
        self.dag = StagingDagConfigModel.model_validate(self._link_pps_steps(raw))
        """The validated DAG config, without the environments (validated once, above)."""
        self.logger.info(f'loaded staging dag {self.dag_id} in environment {self.environments.env}')

    @property
    def environment(self) -> StagingEnvironment:
        """The selected environment."""
        return self.environments.environment

    @property
    def config_uri(self) -> str:
        """The URI of the record of the rendered config of the run."""
        return f'{self.environment.config_root}/{self.dag_id}.yaml'

    def rendered_config(self) -> str:
        """Return the rendered config, recorded in the `config/` folder of the run.

        The record is the text of `config.yaml`, rendered, with its comments and layout.
        """
        return self.app_config.rendered_config

    def cluster_config(self, cluster_name: str) -> StagingClusterConfig:
        """Return the config of a cluster."""
        return self.dag.infrastructure.clusters[cluster_name]

    @property
    def pps_steps(self) -> list[str]:
        """The DAG steps that run a pps step: those named in `pps.yaml`."""
        return [name for name in self.dag.steps if self.pps and name in self.pps.steps]

    @property
    def pps_package(self) -> str | None:
        """The member the pps steps run, `package` of `pps.yaml`, or None without `pps.yaml`."""
        return self.pps.package if self.pps else None

    @property
    def pps_version(self) -> str | None:
        """The version of the member the pps steps run, `pps_version` of the environment, or None without `pps.yaml`."""
        return self.environment.scratchpad[PPS_VERSION_KEY] if self.pps else None

    @property
    def pps_entrypoint_source(self) -> Path:
        """The local path of the Dataproc job file of the pps steps."""
        return ASSETS / PPS_ENTRYPOINT

    @property
    def pps_entrypoint_uri(self) -> str:
        """The URI the Dataproc job file of the pps steps is uploaded to."""
        return f'{self.environment.output}/bin/pps/{PPS_ENTRYPOINT}'

    @property
    def pps_init_action_source(self) -> Path:
        """The local path of the init action that installs the member on the clusters of the pps steps."""
        return ASSETS / PPS_INIT_ACTION

    @property
    def pps_init_action_uri(self) -> str:
        """The URI the init action of the clusters of the pps steps is uploaded to."""
        return f'{self.environment.output}/bin/pps/{PPS_INIT_ACTION}'

    @property
    def pps_image(self) -> str:
        """The image of the member the Batch pps steps run, at its pinned version."""
        return f'{PPS_REGISTRY}/{self.pps_package}:{self.pps_version}'

    @property
    def pps_dataproc_steps(self) -> list[str]:
        """The pps steps that run on Dataproc."""
        return [name for name in self.pps_steps if self.dag.steps[name].kind == StepKind.DATAPROC]

    def pps_step_config_uri(self, name: str) -> str:
        """The URI of the one-step config of the pps step `name`, in the `config/` folder of the run."""
        return f'{self.environment.config_root}/pps/{name}.yaml'

    def pps_step_config(self, name: str) -> str:
        """Return the one-step Otter config of the pps step `name`: the step and the merged scratchpad."""
        if self.pps is None:
            raise ValueError(f'step {name} is not a pps step: the DAG has no pps.yaml')
        return yaml.safe_dump(self.pps.step_config(name, self.environment), sort_keys=False)

    def _link_pps_steps(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Return the raw config with each step named in `pps.yaml` running that pps step.

        The definition of a pps step on Dataproc names its cluster only: the job is the
        pps entrypoint, with the one-step config of the run. Its cluster runs the pps init
        action first, with the package ref and the member in its metadata.

        The definition of a pps step on Batch holds its infrastructure only: one job, one
        task, running `pps -s <step> -c <config>` in the member image at its pin, with the
        folder of the one-step configs of the run mounted read-only at `PPS_CONFIG_MOUNT`.
        """
        if self.pps is None:
            return raw
        linked = copy.deepcopy(raw)
        for name, step in (linked.get('steps') or {}).items():
            if name not in self.pps.steps:
                continue
            match step.get('kind'):
                case StepKind.DATAPROC:
                    self._link_dataproc_step(name, step, linked)
                case StepKind.BATCH:
                    self._link_batch_step(name, step)
                case kind:
                    raise ValueError(
                        f'dag {self.dag_id}: step {name} is of kind {kind}: only dataproc and batch pps steps run'
                    )
        return linked

    def _link_dataproc_step(self, name: str, step: dict[str, Any], linked: dict[str, Any]) -> None:
        if self.pps is None:
            return
        definition = step['definition'] = {
            **(step.get('definition') or {}),
            'main': self.pps_entrypoint_uri,
            'args': ['-s', name, '-c', f'{name}.yaml'],
            'file_uris': [self.pps_step_config_uri(name)],
        }
        clusters = (linked.get('infrastructure') or {}).get('clusters') or {}
        cluster = clusters.get(definition.get('cluster'))
        if cluster is None:
            return  # an unknown cluster is reported by the validation of the steps
        cluster['metadata'] = {
            **(cluster.get('metadata') or {}),
            'PPS_PACKAGE_REF': self.pps.package_ref(self.environment),
            'PPS_MEMBER': self.pps.package,
        }
        init_actions = cluster.get('init_actions_uris') or []
        if self.pps_init_action_uri not in init_actions:
            cluster['init_actions_uris'] = [self.pps_init_action_uri, *init_actions]

    def _link_batch_step(self, name: str, step: dict[str, Any]) -> None:
        infrastructure = step.get('definition') or {}
        task_config = {
            **{k: v for k, v in infrastructure.items() if k not in PPS_ALLOCATION_KEYS},
            'runnable_spec': {
                'image_uri': self.pps_image,
                'entrypoint': 'pps',
                'inline_commands': ['-s', name, '-c', f'{PPS_CONFIG_MOUNT}/{name}.yaml'],
            },
            'shared_volumes': {
                'mounting_points': [
                    {
                        'remote_uri': self.pps_step_config_uri(name).rpartition('/')[0],
                        'mount_point': PPS_CONFIG_MOUNT,
                        'mount_options': ['-o ro'],
                    }
                ]
            },
        }
        step['definition'] = {
            'job': {
                'job': {
                    'task_group': {
                        'parallelism': 1,
                        'task_environments': {'environments': [{}]},
                        'task_config': task_config,
                    },
                    'allocation': {
                        **{k: infrastructure[k] for k in PPS_ALLOCATION_KEYS if k in infrastructure},
                        'instance': infrastructure.get('instance') or {},
                    },
                    'logs': {},
                }
            }
        }
