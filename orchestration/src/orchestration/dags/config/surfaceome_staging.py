"""Configuration class for the surfaceome staging pipeline. Mirror of `clinical_staging.py`, with one source."""

from __future__ import annotations

import logging
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING

from orchestration.dags.config.app_config import AppConfig
from orchestration.utils.common import GCP_PROJECT_PLATFORM

if TYPE_CHECKING:
    from typing import Any


class SurfaceomeStagingConfig:
    """Configuration for the surfaceome staging pipeline.

    Loads the PIS and PTS configs, points their ``release_uri`` at ``<bucket>/runs/<staging_version>`` and
    sets the scratchpad values the ``surfaceome_literature`` steps read: the bucket, the input release and,
    for PIS, the pipeline run of the input release. The PTS step publishes its snapshot to
    ``<bucket>/<input_release>/surfaceome_literature/<tag>`` and keeps its record store under
    ``<bucket>/store``.
    """

    def __init__(self) -> None:
        self.logger = logging.getLogger(__name__)
        config_path = Path(__file__).parent

        conf = AppConfig.from_file(file_path=config_path / 'surfaceome_staging.yaml')
        self._steps = conf.get('steps')

        self.bucket: str = conf.get('bucket')
        """Bucket the input copies, the snapshots and the record store live in."""
        self.staging_version: str = conf.get('staging_version')
        """The date of the run."""
        self.input_release: str = conf.get('input_release')
        """The published release read."""
        self.input_run: str = conf.get('input_run')
        """The pipeline run that built ``input_release``."""
        self.machine_type: str = conf.get('machine_type')
        """Default machine type; a step may override it."""
        self.disk_size: int = conf.get('disk_size')
        """Work disk size in GB."""
        self.boot_disk_size: int = conf.get('boot_disk_size')
        """Boot disk size in GB. Sized for the PIS and PTS container images."""

        pis = AppConfig.from_file(file_path=config_path.parents[4] / 'pis' / 'config.yaml')
        pis.config['scratchpad']['surfaceome_input_release'] = self.input_release
        pis.config['scratchpad']['surfaceome_input_run'] = self.input_run
        pis.config['release_uri'] = self.run_uri
        pis.config['work_path'] = '/mnt/disks/work'
        pis.config['log_level'] = 'INFO'
        pis.config['pool_size'] = 16
        self.pis = pis
        """The internal configuration for PIS steps."""

        pts = AppConfig.from_file(
            file_path=config_path.parents[4] / 'pts' / 'config.yaml',
            template_context={'release_name': self.staging_version, 'snapshot': self.staging_version},
        )
        pts.config['scratchpad']['surfaceome_staging'] = self.bucket
        pts.config['scratchpad']['surfaceome_input_release'] = self.input_release
        pts.config['release_uri'] = self.run_uri
        pts.config['work_path'] = '/mnt/disks/work'
        pts.config['log_level'] = 'INFO'
        pts.config['pool_size'] = 32
        self.pts = pts
        """The internal configuration for PTS steps."""

        registry = 'europe-west1-docker.pkg.dev/open-targets-eu-dev/pipeline'
        self.images = {
            'pis': f'{registry}/pis:{conf.get("pis_version")}',
            'pts': f'{registry}/pts-nlp:{conf.get("pts_version")}',
        }
        """The image and tag used to run each stage's steps."""

        self.project_id = GCP_PROJECT_PLATFORM
        """The GCP project the steps run in."""

    @property
    def run_uri(self) -> str:
        """Where the steps of this run write their configs and input copies: ``<bucket>/runs/<staging_version>``."""
        return f'{self.bucket}/runs/{self.staging_version}'

    def steps(self) -> list[str]:
        """Return the steps in the pipeline, in the form ``{stage}_{step}``."""
        return list(self._steps.keys())

    def step_definition(self, step_name: str) -> dict[str, Any]:
        """Return the definition of a step: its dependencies, machine, service account and environment."""
        # the content can be None, which a default in the get would not replace
        return self._steps.get(step_name) or {}

    def machine_type_for(self, step_name: str) -> str:
        """Return the step's own ``machine_type`` if it declares one, else the global one."""
        return self.step_definition(step_name).get('machine_type') or self.machine_type

    def execution_timeout_for(self, step_name: str) -> timedelta | None:
        """Return the step's ``execution_timeout_hours``, or None if it declares none."""
        hours = self.step_definition(step_name).get('execution_timeout_hours')
        return timedelta(hours=hours) if hours is not None else None

    def service_account_for(self, step_name: str) -> str | None:
        """Return the step's ``service_account``, or None if it declares none."""
        return self.step_definition(step_name).get('service_account')

    def step_config(self, step_name: str) -> dict[str, Any]:
        """Return the application config to upload for a step, with only this step under ``steps``."""
        stage, step = step_name.split('_', 1)
        stage_config: AppConfig = getattr(self, stage)
        return {
            **stage_config.config,
            'steps': {step: stage_config.config.get('steps', {}).get(step, {})},
        }

    def step_image(self, step_name: str) -> str:
        """Return the container image and tag that run a step."""
        stage, _ = step_name.split('_', 1)
        return self.images[stage]

    def step_env_vars(self, step_name: str) -> dict[str, str]:
        """Return the environment variables a step's container needs, plus its ``container_env``.

        Raises:
            ValueError: If the step's ``container_env`` redefines the step or config path variable.
        """
        stage, step = step_name.split('_', 1)
        env = {
            f'{stage.upper()}_STEP': step,
            f'{stage.upper()}_CONFIG_PATH': '/config.yaml',
        }
        extra = self.step_definition(step_name).get('container_env') or {}
        clash = sorted(env.keys() & extra.keys())
        if clash:
            raise ValueError(f'{step_name} container_env redefines {", ".join(clash)}')
        return {**env, **extra}

    def config_uri(self, step_name: str) -> str:
        """Return the URI the config for a step is uploaded to."""
        return f'{self.run_uri}/etc/config/{step_name}.yaml'
