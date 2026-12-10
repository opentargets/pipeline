+++
id = 3
title = "A DAG builds a pep image in its setup, from a fixed ref"
status = "accepted"
date = 2026-12-10

[scope]
paths = ["orchestration/src/orchestration/models/staging_dag/setup.py", "orchestration/src/orchestration/utils/image_build.py", "pep/pipelines/*/Dockerfile"]

[[evidence]]
id = "spec-build"
source = "vault: Projects/pre-pipeline-stage/PRD/2026-12-10-pep.md, Decision 4"
claim = "A generic setup build entry builds a pep Dockerfile at a git ref, pushes it to Artifact Registry and skips the build when the image exists; a Dockerfile is optional per pep."

[[evidence]]
id = "spec-ci"
source = "vault: Projects/pre-pipeline-stage/PRD/2026-12-10-pep.md, Decision 5"
claim = "CI tags and tests, and builds no images."
+++

## Context

A Batch or VM step runs an image. pps built member images in CI on tags only, so every experiment needed a dev tag.

## Decision

A setup entry `build: {ref, folder, image}` builds the Dockerfile of `folder` at `ref` with Cloud Build and pushes `image`, unless the registry holds it [spec-build]. The ref is a full commit SHA or a release tag, so it cannot move and an existing image is the image of that ref. The implementer names the image and its tag, and the step uses the same string. CI builds no images [spec-ci]. A pep has a Dockerfile only when one of its steps runs in a container.

## Consequences

A test run can use an image of an unmerged commit. The first run of a ref pays for the build. The DAG's service account needs Cloud Build and Artifact Registry write access.
