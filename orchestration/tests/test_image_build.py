"""Tests for the image builds of staging DAG setups: `setup: - build: {ref, folder, image}`."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import requests
from airflow.providers.google.cloud.operators.cloud_build import CloudBuildCreateBuildOperator
from airflow.sdk import DAG, BaseOperator
from google.auth.exceptions import TransportError
from pydantic import ValidationError

from orchestration.dags.config.staging_pipeline import StagingDagConfig
from orchestration.models.staging_dag.setup import ImageBuild
from orchestration.operators.cloud_build import BuildImageOperator, ImageRegistryError, build_spec, image_exists
from orchestration.utils import strhash
from orchestration.utils.staging import build_staging_dag

SHA = '3f9c2a1d8e7b6c5a4f3e2d1c0b9a8f7e6d5c4b3a'
IMAGE = 'europe-west1-docker.pkg.dev/open-targets-genetics-dev/pep/pep-ukb-ppp:3f9c2a1'
BUILD = ImageBuild(ref=SHA, folder='pep/pipelines/ukb_ppp', image=IMAGE)
REGISTRY = 'europe-west1-docker.pkg.dev/open-targets-genetics-dev/pep'


def image_of(ref: str) -> str:
    """The image that names `ref`: `<package>:<version>` for a release, `pep-ukb-ppp:<short SHA>` for a commit."""
    package, _, version = ref.partition('@v')
    return f'{REGISTRY}/{package}:{version}' if version else f'{REGISTRY}/pep-ukb-ppp:{ref[:7]}'


@pytest.mark.parametrize(
    ('ref', 'accepted'),
    [
        (SHA, True),
        ('pep-ukb-ppp@v2026.12.10', True),
        ('pts@v27.3.0rc10', True),
        ('3f9c2a1', False),
        ('cafe123', False),
        ('main', False),
        ('feat/pep', False),
    ],
)
def test_a_build_ref_is_a_commit_or_a_release_tag(ref: str, accepted: bool) -> None:
    folder = 'pts' if ref.startswith('pts@') else 'pep/pipelines/ukb_ppp'
    if accepted:
        assert ImageBuild(ref=ref, folder=folder, image=image_of(ref)).ref == ref
    else:
        with pytest.raises(ValidationError, match='is not a full commit SHA or a release tag'):
            ImageBuild(ref=ref, folder='pep/pipelines/ukb_ppp', image=IMAGE)


@pytest.mark.parametrize(
    ('ref', 'image', 'message'),
    [
        ('pep-ukb-ppp@v2026.12.11', 'pep-ukb-ppp:2026.12.10', 'does not name ref'),
        ('pep-ukb-ppp@v2026.12.11', 'pep-ukb-ppp:3f9c2a1', 'does not name ref'),
        ('pep-finngen@v2026.12.11', 'pep-ukb-ppp:2026.12.11', 'does not name ref'),
        (SHA, 'pep-ukb-ppp:cafe123', 'is not a prefix of commit'),
        (SHA, 'pep-ukb-ppp:3f9c', 'is not a prefix of commit'),
        (SHA, 'pep-finngen:3f9c2a1', 'is not the image of member folder'),
    ],
)
@pytest.mark.parametrize('folder', ['pep/pipelines/ukb_ppp', 'pep/pipelines/ukb_ppp/docker/batch'])
def test_an_image_that_does_not_name_the_ref_is_refused(ref: str, image: str, message: str, folder: str) -> None:
    with pytest.raises(ValidationError, match=message):
        ImageBuild(ref=ref, folder=folder, image=f'{REGISTRY}/{image}')


@pytest.mark.parametrize(
    'image',
    [
        'europe-west1-docker.pkg.dev/open-targets-genetics-dev/pep/pep-ukb-ppp',
        'europe-west1-docker.pkg.dev/open-targets-genetics-dev/pep/pep-ukb-ppp:latest',
        'ghcr.io/opentargets/pep-ukb-ppp:3f9c2a1',
        'europe-west1-docker.pkg.dev/open-targets-genetics-dev//pep-ukb-ppp:3f9c2a1',
        'europe-west1-docker.pkg.dev/open-targets-genetics-dev/pep_images/pep-ukb-ppp:3f9c2a1',
    ],
)
def test_an_image_is_an_artifact_registry_image_with_a_fixed_tag(image: str) -> None:
    with pytest.raises(ValidationError, match='is not an Artifact Registry image with a tag other than latest'):
        ImageBuild(ref=SHA, folder='pep/pipelines/ukb_ppp', image=image)


def test_a_release_tag_in_the_image_tag_is_explained() -> None:
    image = 'europe-west1-docker.pkg.dev/open-targets-genetics-dev/pep/pep-ukb-ppp:pep-ukb-ppp@v2026.12.10'
    with pytest.raises(ValidationError, match='has a tag with @, which a docker tag cannot hold'):
        ImageBuild(ref=SHA, folder='pep/pipelines/ukb_ppp', image=image)


def test_cloud_build_fetches_a_tag_as_a_tag_and_a_commit_by_its_sha() -> None:
    tagged = ImageBuild(
        ref='pep-ukb-ppp@v2026.12.10', folder='pep/pipelines/ukb_ppp', image=image_of('pep-ukb-ppp@v2026.12.10')
    )
    assert tagged.revision == 'refs/tags/pep-ukb-ppp@v2026.12.10'
    assert BUILD.revision == SHA


@pytest.mark.parametrize('folder', ['/pep/pipelines/ukb_ppp', 'pep/../ukb_ppp', '', '.', 'pep/./ukb_ppp', 'pep/'])
def test_a_folder_is_a_path_inside_the_repository(folder: str) -> None:
    with pytest.raises(ValidationError, match='is not a relative folder of the repository'):
        ImageBuild(ref=SHA, folder=folder, image=IMAGE)


@dataclass
class FakeResponse:
    status_code: int
    text: str = ''


@dataclass
class FakeSession:
    """An authorized session that answers manifest requests with one status code."""

    status_code: int
    requests: list[tuple[str, dict[str, str], float]] = field(default_factory=list)

    def get(self, url: str, headers: dict[str, str], timeout: float) -> FakeResponse:
        self.requests.append((url, headers, timeout))
        return FakeResponse(self.status_code, 'denied' if self.status_code in {401, 403} else '')


def test_an_image_exists_when_the_registry_has_its_manifest() -> None:
    session = FakeSession(200)
    assert image_exists(IMAGE, session) is True
    [(url, headers, timeout)] = session.requests
    assert timeout == 30.0
    assert url == 'https://europe-west1-docker.pkg.dev/v2/open-targets-genetics-dev/pep/pep-ukb-ppp/manifests/3f9c2a1'
    assert 'application/vnd.oci.image.index.v1+json' in headers['Accept']
    assert image_exists(IMAGE, FakeSession(404)) is False


@pytest.mark.parametrize('status', [401, 403])
def test_a_registry_error_is_not_taken_for_a_missing_image(status: int) -> None:
    with pytest.raises(ImageRegistryError, match=rf'registry answered {status} for \S+: denied'):
        image_exists(IMAGE, FakeSession(status))


@dataclass
class FlakySession:
    """An authorized session that fails with each of `failures` in turn, then answers `status_code`."""

    failures: list[int | Exception]
    status_code: int = 200
    sleeps: list[float] = field(default_factory=list)

    def get(self, url: str, headers: dict[str, str], timeout: float) -> FakeResponse:
        if not self.failures:
            return FakeResponse(self.status_code, '')
        failure = self.failures.pop(0)
        if isinstance(failure, Exception):
            raise failure
        return FakeResponse(failure, 'unavailable')


def test_a_temporary_registry_failure_is_tried_again() -> None:
    session = FlakySession([requests.ConnectionError('reset'), TransportError('metadata')], status_code=404)
    assert image_exists(IMAGE, session, sleep=session.sleeps.append) is False
    assert session.sleeps == [5.0, 10.0]


def test_a_registry_that_keeps_failing_is_an_error() -> None:
    session = FlakySession([503, 503, requests.Timeout('slow')])
    with pytest.raises(ImageRegistryError, match=r'registry failed 3 times for \S+, last with Timeout: slow'):
        image_exists(IMAGE, session, sleep=session.sleeps.append)


CONFIG = """
description: a pep on Batch
env: test
environments:
  prod:
    input: {}
    output: gs://ukb_ppp_data/prod/20261210T120000
    scratchpad: {pep_ref: pep-ukb-ppp@v2026.12.10, pep_image_tag: '2026.12.10'}
  test:
    input: {}
    output: gs://ukb_ppp_data/test/20261210T120000
    scratchpad: {pep_ref: 3f9c2a1d8e7b6c5a4f3e2d1c0b9a8f7e6d5c4b3a, pep_image_tag: 3f9c2a1}
setup:
  - build:
      ref: '{{pep_ref}}'
      folder: pep/pipelines/ukb_ppp
      image: europe-west1-docker.pkg.dev/open-targets-genetics-dev/pep/pep-ukb-ppp:{{pep_image_tag}}
steps:
  check:
    kind: vm
    definition:
      image: europe-west1-docker.pkg.dev/open-targets-genetics-dev/pep/pep-ukb-ppp:{{pep_image_tag}}
      machine_type: e2-standard-2
      command: pep-ukb-ppp --output {{output}}/output
"""


def test_the_prod_environment_builds_the_release_tag(tmp_path: Path) -> None:
    dag_dir = tmp_path / 'ukb_ppp'
    dag_dir.mkdir()
    (dag_dir / 'config.yaml').write_text(CONFIG.replace('env: test', 'env: prod'))
    [build] = StagingDagConfig(dag_dir).dag.builds
    assert build.revision == 'refs/tags/pep-ukb-ppp@v2026.12.10'
    assert build.image.endswith('pep-ukb-ppp:2026.12.10')


def test_an_invalid_build_entry_reports_its_own_errors_only(tmp_path: Path) -> None:
    dag_dir = tmp_path / 'ukb_ppp'
    dag_dir.mkdir()
    (dag_dir / 'config.yaml').write_text(CONFIG.replace('folder: pep/pipelines/ukb_ppp', 'folder: /abs'))
    with pytest.raises(ValidationError) as caught:
        StagingDagConfig(dag_dir)
    [error] = caught.value.errors()
    assert "folder '/abs' is not a relative folder" in error['msg']


def test_a_setup_build_runs_before_the_steps(tmp_path: Path) -> None:
    dag_dir = tmp_path / 'ukb_ppp'
    dag_dir.mkdir()
    (dag_dir / 'config.yaml').write_text(CONFIG)
    config = StagingDagConfig(dag_dir)
    assert config.dag.builds == [BUILD]
    assert config.dag.copies == []
    with DAG(dag_id=config.dag_id, schedule=None, user_defined_filters={'strhash': strhash}) as dag:
        build_staging_dag(config)
    tasks = {task.task_id: task for task in dag.tasks if isinstance(task, BaseOperator)}
    build: Any = tasks['build_image_pep-ukb-ppp']
    assert isinstance(build, BuildImageOperator)
    assert build.image == IMAGE
    assert 'build_image_pep-ukb-ppp' in dag.task_dict['check.run'].get_flat_relative_ids(upstream=True)


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """The builds handed to the provider's Cloud Build operator, which is kept from reaching Cloud Build."""
    builds: list[Any] = []

    def start(operator: CloudBuildCreateBuildOperator, context: Any) -> str:
        builds.append(operator.build)
        return 'deferred'

    monkeypatch.setattr(CloudBuildCreateBuildOperator, 'execute', start)
    return builds


def test_a_missing_image_starts_its_build(started: list[Any]) -> None:
    operator = BuildImageOperator(task_id='build_image_pep-ukb-ppp', image_build=BUILD, session=FakeSession(404))
    assert operator.execute({}) == 'deferred'
    assert started == [build_spec(BUILD)]


def test_an_existing_image_is_not_built_again(started: list[Any]) -> None:
    operator = BuildImageOperator(task_id='build_image_pep-ukb-ppp', image_build=BUILD, session=FakeSession(200))
    assert operator.execute({}) == IMAGE
    assert started == []


def test_the_build_is_deferred_runs_once_and_runs_in_the_genetics_project() -> None:
    operator = BuildImageOperator(task_id='build_image_pep-ukb-ppp', image_build=BUILD)
    assert (operator.deferrable, operator.retries, operator.project_id) == (True, 0, 'open-targets-genetics-dev')


def test_a_build_fetches_the_commit_then_builds_and_pushes_the_folder() -> None:
    spec = build_spec(BUILD)
    fetch, docker = spec['steps']
    assert fetch['name'] == 'gcr.io/cloud-builders/git'
    assert f'git fetch -q --depth 1 https://github.com/opentargets/pipeline {SHA} ' in fetch['args'][-1]
    assert docker == {
        'name': 'gcr.io/cloud-builders/docker',
        'dir': 'pep/pipelines/ukb_ppp',
        'args': ['build', '--tag', IMAGE, '.'],
    }
    assert spec['images'] == [IMAGE]
    assert 'source' not in spec


def test_two_builds_whose_task_ids_clash_are_rejected(tmp_path: Path) -> None:
    dag_dir = tmp_path / 'ukb_ppp'
    dag_dir.mkdir()
    clash = CONFIG.replace(
        '      image: europe-west1-docker.pkg.dev/open-targets-genetics-dev/pep/pep-ukb-ppp:{{pep_image_tag}}\nsteps:',
        '      image: europe-west1-docker.pkg.dev/open-targets-genetics-dev/pep/pep-ukb-ppp:{{pep_image_tag}}\n'
        "  - build:\n      ref: '{{pep_ref}}'\n      folder: docker/ukb_ppp\n"
        '      image: europe-west1-docker.pkg.dev/open-targets-genetics-dev/pep/pep.ukb.ppp:{{pep_image_tag}}\nsteps:',
    )
    (dag_dir / 'config.yaml').write_text(clash)
    with pytest.raises(ValidationError, match='are built more than once, as the names of their tasks'):
        StagingDagConfig(dag_dir)
