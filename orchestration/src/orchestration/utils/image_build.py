"""Image builds of the staging DAG setups: build an image at a ref, unless the registry has it.

`build_image` is the callable of the setup task of each `ImageBuild`. It asks `Images`, the
registry and the builder, whether the image exists, and builds it only when it does not.
`GoogleImages` answers from Artifact Registry and builds with Cloud Build, from the git
repository at the ref, so the build needs no checkout.

The task runs once, without retries: a retry would start a second build while the first
one runs on. Two DAG runs that build the same missing image at once both push it, with
the same content.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

import google.auth
from airflow.exceptions import AirflowException
from airflow.providers.google.cloud.hooks.cloud_build import CloudBuildHook
from google.auth.transport.requests import AuthorizedSession

from orchestration.utils.common import GCP_PROJECT_GENETICS

if TYPE_CHECKING:
    from orchestration.models.staging_dag.setup import ImageBuild

REPOSITORY_URL = 'https://github.com/opentargets/pipeline'
"""The git repository the images are built from."""
DOCKER_BUILDER = 'gcr.io/cloud-builders/docker'
"""The Cloud Build step image that runs `docker build`."""
MANIFEST_TYPES = ', '.join([
    'application/vnd.oci.image.index.v1+json',
    'application/vnd.oci.image.manifest.v1+json',
    'application/vnd.docker.distribution.manifest.list.v2+json',
    'application/vnd.docker.distribution.manifest.v2+json',
])
"""The manifest types a registry may hold for an image, accepted when asking for one."""
REGISTRY_TIMEOUT = 30.0
"""Seconds to wait for the registry to answer whether an image exists."""
CLOUD_PLATFORM_SCOPE = 'https://www.googleapis.com/auth/cloud-platform'
"""The OAuth scope of the registry requests."""


class Response(Protocol):
    """An HTTP response: its status code and body."""

    status_code: int
    text: str


class Session(Protocol):
    """An authorized HTTP session."""

    def get(self, url: str, headers: dict[str, str], timeout: float) -> Response:
        """Send a GET request."""
        ...


class CloudBuild(Protocol):
    """The Cloud Build calls of `CloudBuildHook` a build makes."""

    def create_build_without_waiting_for_result(self, build: dict[str, Any], project_id: str) -> tuple[Any, str]:
        """Start a build; return its operation and its id."""
        ...

    def wait_for_operation(self, operation: Any) -> Any:
        """Wait for a build to end; raise `AirflowException` when it fails."""
        ...


class ImageBuildError(Exception):
    """A failed image build, or a registry that cannot tell whether an image exists.

    >>> raise ImageBuildError('Cloud Build b-123 of pep-ukb-ppp:3f9c2a1 failed')
    Traceback (most recent call last):
    orchestration.utils.image_build.ImageBuildError: Cloud Build b-123 of pep-ukb-ppp:3f9c2a1 failed
    """


class Images(Protocol):
    """A registry of images, and a builder that pushes to it."""

    def exists(self, image: str) -> bool:
        """Whether the registry holds `image`, a full image reference with its tag."""
        ...

    def build(self, build: ImageBuild) -> None:
        """Build the image of `build` and push it; raise `ImageBuildError` when the build fails."""
        ...


def build_image(build: ImageBuild, images: Images | None = None) -> bool:
    """Build the image of `build` unless the registry holds it; return whether it was built.

    `images` is the registry and builder; the default is `GoogleImages`, created when the
    task runs.
    """
    images = images or GoogleImages()
    if images.exists(build.image):
        return False
    images.build(build)
    return True


class GoogleImages:
    """Artifact Registry and Cloud Build in the genetics project.

    `session` is an authorized HTTP session and `cloud_build` a Cloud Build client; the
    defaults use the application default credentials of the task that creates them.
    """

    def __init__(
        self,
        session: Session | None = None,
        cloud_build: CloudBuild | None = None,
        project_id: str = GCP_PROJECT_GENETICS,
    ) -> None:
        self.session = session or AuthorizedSession(google.auth.default(scopes=[CLOUD_PLATFORM_SCOPE])[0])
        self.cloud_build = cloud_build or CloudBuildHook()
        self.project_id = project_id

    def exists(self, image: str) -> bool:
        """Whether Artifact Registry holds `image`: it answers 200 for its manifest, and 404 without it.

        Raises:
            ImageBuildError: If the registry answers anything else.
        """
        repository, tag = image.rsplit(':', 1)
        host, path = repository.split('/', 1)
        response = self.session.get(
            f'https://{host}/v2/{path}/manifests/{tag}', headers={'Accept': MANIFEST_TYPES}, timeout=REGISTRY_TIMEOUT
        )
        match response.status_code:
            case 200:
                return True
            case 404:
                return False
            case status:
                raise ImageBuildError(f'registry answered {status} for {image}: {response.text[:200]}')

    def build(self, build: ImageBuild) -> None:
        """Build the Dockerfile of `build.folder` at `build.ref` with Cloud Build, and push `build.image`.

        Raises:
            ImageBuildError: If the build fails.
        """
        spec = {
            'source': {'git_source': {'url': REPOSITORY_URL, 'dir': build.folder, 'revision': build.revision}},
            'steps': [{'name': DOCKER_BUILDER, 'args': ['build', '--tag', build.image, '.']}],
            'images': [build.image],
        }
        operation, build_id = self.cloud_build.create_build_without_waiting_for_result(
            build=spec, project_id=self.project_id
        )
        try:
            self.cloud_build.wait_for_operation(operation)
        except AirflowException as e:
            raise ImageBuildError(f'Cloud Build {build_id} of {build.image} failed: {e}') from e
