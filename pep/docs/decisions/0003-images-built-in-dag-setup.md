+++
id = 3
title = "A DAG builds a pep image in its setup, from a fixed ref"
status = "accepted"
date = 2026-12-10

[scope]
paths = ["orchestration/src/orchestration/models/staging_dag/setup.py", "orchestration/src/orchestration/operators/cloud_build.py", "pep/pipelines/*/Dockerfile"]

[[evidence]]
id = "spec-build"
source = "vault: Projects/pre-pipeline-stage/PRD/2026-12-10-pep.md, Decision 4"
claim = "A generic setup build entry builds a pep's own Dockerfile at a git ref, pushes it to Artifact Registry tagged by commit SHA, and skips the build when the image exists; a Dockerfile is optional per pep; the task resolves the ref to a commit."

[[evidence]]
id = "user-tag-scheme"
source = "design discussion of 2026-12-10, after the PRD: the implementer builds the image with a version scheme of their own and puts it into Artifact Registry through setup"
claim = "The image tag is the implementer's choice."

[[evidence]]
id = "fetch-refs"
source = "orchestration/src/orchestration/models/staging_dag/setup.py; orchestration/src/orchestration/operators/cloud_build.py (the build fetches the ref with git fetch)"
claim = "Cloud Build fetches a commit by its full SHA only, so a build ref is a 40-character SHA or a release tag, sent as refs/tags/<tag>."

[[evidence]]
id = "spec-ci"
source = "vault: Projects/pre-pipeline-stage/PRD/2026-12-10-pep.md, Decision 5"
claim = "CI tags and tests, and builds no images."
+++

## Context

A Batch or VM step runs an image. Images built in CI on tags only would need a dev tag for every experiment.

## Decision

A setup entry `build: {ref, folder, image}` builds the Dockerfile of `folder` at `ref` with Cloud Build and pushes `image`, unless the registry holds it [spec-build]. Its task is an Airflow operator built on the provider's Cloud Build operator, deferred while the build runs. The ref is a full commit SHA or a release tag, so it cannot move and an existing image is the image of that ref [fetch-refs]. The implementer names the image and its tag, and the step uses the same string [user-tag-scheme]. This departs from the PRD, which tags every image by commit SHA and resolves the ref when the task runs [spec-build]: a tag of the implementer's own, such as the release version for prod, keeps the scheme in their hands, and a static ref needs no resolution. CI builds no images [spec-ci]. A pep has a Dockerfile only when one of its steps runs in a container.

## Consequences

A test run can use an image of an unmerged commit. The first run of a ref pays for the build. The DAG's service account needs Cloud Build and Artifact Registry write access.
