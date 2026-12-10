"""Tests for the image builds of staging DAG setups: `setup: - build: {ref, folder, image}`."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from airflow.exceptions import AirflowException
from airflow.sdk import DAG, BaseOperator
from pydantic import ValidationError

from orchestration.dags.config.staging_pipeline import StagingDagConfig
from orchestration.models.staging_dag.setup import ImageBuild
from orchestration.utils import strhash
from orchestration.utils.image_build import GoogleImages, ImageBuildError, build_image
from orchestration.utils.staging import build_staging_dag

SHA = '3f9c2a1d8e7b6c5a4f3e2d1c0b9a8f7e6d5c4b3a'
IMAGE = 'europe-west1-docker.pkg.dev/open-targets-genetics-dev/pep/pep-ukb-ppp:3f9c2a1'
BUILD = ImageBuild(ref=SHA, folder='pep/pipelines/ukb_ppp', image=IMAGE)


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
    if accepted:
        assert ImageBuild(ref=ref, folder='pep/pipelines/ukb_ppp', image=IMAGE).ref == ref
    else:
        with pytest.raises(ValidationError, match='is not a full commit SHA or a release tag'):
            ImageBuild(ref=ref, folder='pep/pipelines/ukb_ppp', image=IMAGE)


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
    tagged = ImageBuild(ref='pep-ukb-ppp@v2026.12.10', folder='pep/pipelines/ukb_ppp', image=IMAGE)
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
    assert GoogleImages(session=session, cloud_build=FakeCloudBuild()).exists(IMAGE) is True
    [(url, headers, timeout)] = session.requests
    assert timeout == 30.0
    assert url == 'https://europe-west1-docker.pkg.dev/v2/open-targets-genetics-dev/pep/pep-ukb-ppp/manifests/3f9c2a1'
    assert 'application/vnd.oci.image.index.v1+json' in headers['Accept']
    assert GoogleImages(session=FakeSession(404), cloud_build=FakeCloudBuild()).exists(IMAGE) is False


@pytest.mark.parametrize('status', [401, 403])
def test_a_registry_error_is_not_taken_for_a_missing_image(status: int) -> None:
    with pytest.raises(ImageBuildError, match=rf'registry answered {status} for \S+: denied'):
        GoogleImages(session=FakeSession(status), cloud_build=FakeCloudBuild()).exists(IMAGE)


@dataclass
class FakeOperation:
    pass


@dataclass
class FakeCloudBuild:
    """A Cloud Build hook that records the builds it is asked for, and can fail them."""

    builds: list[tuple[dict[str, Any], str]] = field(default_factory=list)
    fail: bool = False

    def create_build_without_waiting_for_result(self, build: dict[str, Any], project_id: str) -> tuple[Any, str]:
        self.builds.append((build, project_id))
        return FakeOperation(), 'b-123'

    def wait_for_operation(self, operation: Any) -> None:
        if self.fail:
            raise AirflowException('step 0 exited with 1')


def test_a_build_runs_the_dockerfile_of_the_folder_at_the_ref_and_pushes_the_image() -> None:
    cloud_build = FakeCloudBuild()
    GoogleImages(session=FakeSession(404), cloud_build=cloud_build).build(BUILD)
    [(spec, project)] = cloud_build.builds
    assert project == 'open-targets-genetics-dev'
    assert spec['source'] == {
        'git_source': {
            'url': 'https://github.com/opentargets/pipeline',
            'dir': 'pep/pipelines/ukb_ppp',
            'revision': SHA,
        }
    }
    assert spec['steps'] == [{'name': 'gcr.io/cloud-builders/docker', 'args': ['build', '--tag', IMAGE, '.']}]
    assert spec['images'] == [IMAGE]


def test_a_failed_cloud_build_names_the_build() -> None:
    images = GoogleImages(session=FakeSession(404), cloud_build=FakeCloudBuild(fail=True))
    with pytest.raises(
        ImageBuildError, match=r'Cloud Build b-123 of .*pep-ukb-ppp:3f9c2a1 failed: step 0 exited with 1'
    ):
        images.build(BUILD)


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
    assert build.op_args == [BUILD]
    assert build.retries == 0
    assert 'build_image_pep-ukb-ppp' in dag.task_dict['check.run'].get_flat_relative_ids(upstream=True)


def test_a_missing_image_is_built() -> None:
    cloud_build = FakeCloudBuild()
    assert build_image(BUILD, session=FakeSession(404), cloud_build=cloud_build) is True
    assert [spec['images'] for spec, _ in cloud_build.builds] == [[IMAGE]]


def test_an_existing_image_is_not_built_again() -> None:
    cloud_build = FakeCloudBuild()
    assert build_image(BUILD, session=FakeSession(200), cloud_build=cloud_build) is False
    assert cloud_build.builds == []


def test_a_failed_build_fails_the_task() -> None:
    with pytest.raises(ImageBuildError, match=r'Cloud Build b-123 of \S+ failed'):
        build_image(BUILD, session=FakeSession(404), cloud_build=FakeCloudBuild(fail=True))


def test_two_builds_whose_task_ids_clash_are_rejected(tmp_path: Path) -> None:
    dag_dir = tmp_path / 'ukb_ppp'
    dag_dir.mkdir()
    clash = CONFIG.replace(
        '      image: europe-west1-docker.pkg.dev/open-targets-genetics-dev/pep/pep-ukb-ppp:{{pep_image_tag}}\nsteps:',
        '      image: europe-west1-docker.pkg.dev/open-targets-genetics-dev/pep/pep-ukb-ppp:{{pep_image_tag}}\n'
        "  - build:\n      ref: '{{pep_ref}}'\n      folder: pep/pipelines/ukb_ppp\n"
        '      image: europe-west1-docker.pkg.dev/open-targets-genetics-dev/pep/pep.ukb.ppp:{{pep_image_tag}}\nsteps:',
    )
    (dag_dir / 'config.yaml').write_text(clash)
    with pytest.raises(ValidationError, match='are built more than once, as the names of their tasks'):
        StagingDagConfig(dag_dir)
