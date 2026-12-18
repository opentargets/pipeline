"""Container images built with Cloud Build in a staging DAG's setup, unless the registry holds them.

`BuildImageOperator` is the setup task of each `ImageBuild`. It asks Artifact Registry
whether the image exists and, when it does not, runs the provider's Cloud Build operator
on `build_spec`: a git step fetches the repository at the ref, and a docker step builds
the folder's Dockerfile and pushes the image. The task is deferred while the build runs,
so it holds no worker slot.

The task runs once, without retries: a retry would start a second build while the first
one runs on. Two DAG runs that build the same missing image at once both push it, with
the same content.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol, cast

import google.auth
import requests
from airflow.providers.google.cloud.operators.cloud_build import CloudBuildCreateBuildOperator
from google.auth.exceptions import RefreshError, TransportError
from google.auth.transport.requests import AuthorizedSession

from orchestration.utils.common import GCP_PROJECT_GENETICS

if TYPE_CHECKING:
    from airflow.sdk import Context

    from orchestration.models.staging_dag.setup import ImageBuild

REPOSITORY_URL = 'https://github.com/opentargets/pipeline'
"""The git repository the images are built from."""
GIT_BUILDER = 'gcr.io/cloud-builders/git'
"""The Cloud Build step image that fetches the repository."""
DOCKER_BUILDER = 'gcr.io/cloud-builders/docker'
"""The Cloud Build step image that runs `docker build`."""
BUILD_TIMEOUT = '3600s'
"""The longest a build runs before Cloud Build stops it."""
MANIFEST_TYPES = ', '.join([
    'application/vnd.oci.image.index.v1+json',
    'application/vnd.oci.image.manifest.v1+json',
    'application/vnd.docker.distribution.manifest.list.v2+json',
    'application/vnd.docker.distribution.manifest.v2+json',
])
"""The manifest types a registry may hold for an image, accepted when asking for one."""
REGISTRY_TIMEOUT = 30.0
"""Seconds to wait for the registry to answer whether an image exists."""
REGISTRY_ATTEMPTS = 3
"""Tries of the registry check, the first included."""
REGISTRY_WAIT = 5.0
"""Seconds before the second try of the registry check; the third waits twice as long."""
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


class ImageRegistryError(Exception):
    """A registry that cannot tell whether an image exists.

    >>> raise ImageRegistryError('registry answered 403 for europe-west1-docker.pkg.dev/p/pep/pep-x:1: denied')
    Traceback (most recent call last):
    orchestration.operators.cloud_build.ImageRegistryError: registry answered 403 for europe-west1-docker.pkg.dev/p/pep/pep-x:1: denied
    """  # noqa: E501


class BuildImageOperator(CloudBuildCreateBuildOperator):
    """The Cloud Build of an `ImageBuild`, skipped when Artifact Registry holds its image.

    `session` reaches the registry; the default uses the application default credentials
    of the task, and ignores `gcp_conn_id` and `impersonation_chain`, which the build itself
    uses. The task returns the image when it was there, and the build when it ran.
    """

    def __init__(self, *, image_build: ImageBuild, session: Session | None = None, **kwargs: Any) -> None:
        super().__init__(
            build=build_spec(image_build),
            project_id=GCP_PROJECT_GENETICS,
            deferrable=True,
            retries=0,
            **kwargs,
        )
        self.image = image_build.image
        self.session = session

    def execute(self, context: Context) -> Any:
        """Skip the build when the registry holds the image; otherwise start it and defer until it ends."""
        if image_exists(self.image, self.session):
            self.log.info('%s is in the registry: no build', self.image)
            return self.image
        return super().execute(context)


def build_spec(build: ImageBuild) -> dict[str, Any]:
    """The Cloud Build of `build`: fetch the repository at the ref, then build and push the folder's image.

    >>> from orchestration.models.staging_dag.setup import ImageBuild
    >>> spec = build_spec(ImageBuild(
    ...     ref='pep-ukb-ppp@v2026.12.10',
    ...     folder='pep/pipelines/ukb_ppp',
    ...     image='europe-west1-docker.pkg.dev/open-targets-genetics-dev/pep/pep-ukb-ppp:2026.12.10',
    ... ))
    >>> spec['steps'][0]['args'][-1]
    'git init -q && git fetch -q --depth 1 https://github.com/opentargets/pipeline refs/tags/pep-ukb-ppp@v2026.12.10 && git checkout -q FETCH_HEAD'
    >>> spec['steps'][1]['dir'], spec['images']
    ('pep/pipelines/ukb_ppp', ['europe-west1-docker.pkg.dev/open-targets-genetics-dev/pep/pep-ukb-ppp:2026.12.10'])
    """  # noqa: E501
    fetch = f'git init -q && git fetch -q --depth 1 {REPOSITORY_URL} {build.revision} && git checkout -q FETCH_HEAD'
    return {
        'steps': [
            {'name': GIT_BUILDER, 'entrypoint': 'bash', 'args': ['-c', fetch]},
            {'name': DOCKER_BUILDER, 'dir': build.folder, 'args': ['build', '--tag', build.image, '.']},
        ],
        'images': [build.image],
        'timeout': BUILD_TIMEOUT,
    }


def image_exists(image: str, session: Session | None = None, sleep: Callable[[float], None] = time.sleep) -> bool:
    """Whether Artifact Registry holds `image`: it answers 200 for its manifest, and 404 without it.

    A lost connection, a timeout, a failed refresh of the credentials, a 429 or a 5xx is tried
    again, `REGISTRY_ATTEMPTS` times in
    all, `sleep` waiting between tries; the build that may follow runs once.

    Raises:
        ImageRegistryError: If the registry answers anything else, or keeps failing.
    """
    registry = session or cast('Session', AuthorizedSession(google.auth.default(scopes=[CLOUD_PLATFORM_SCOPE])[0]))
    repository, tag = image.rsplit(':', 1)
    host, path = repository.split('/', 1)
    url = f'https://{host}/v2/{path}/manifests/{tag}'
    for attempt in range(1, REGISTRY_ATTEMPTS + 1):
        try:
            response = registry.get(url, headers={'Accept': MANIFEST_TYPES}, timeout=REGISTRY_TIMEOUT)
        except (requests.ConnectionError, requests.Timeout, TransportError, RefreshError) as e:
            failure = f'{type(e).__name__}: {e}'
        else:
            match response.status_code:
                case 200:
                    return True
                case 404:
                    return False
                case 429 | 500 | 502 | 503 | 504 as status:
                    failure = f'{status}: {response.text[:200]}'
                case status:
                    raise ImageRegistryError(f'registry answered {status} for {image}: {response.text[:200]}')
        if attempt < REGISTRY_ATTEMPTS:
            sleep(REGISTRY_WAIT * attempt)
    raise ImageRegistryError(f'registry failed {REGISTRY_ATTEMPTS} times for {image}, last with {failure}')
