---
id: 6
title: Members are released automatically with date versions
status: accepted
date: 2026-12-09
supersedes: []
superseded_by: null
scope:
  paths:
  - scripts/pr.py
  - scripts/tag.py
  - .github/workflows/bump.yaml
  - .github/workflows/tag.yaml
  - .github/workflows/publish.yaml
  - pps/Dockerfile
  - pps/uv.lock
  - pps/sources/*/pyproject.toml
  - orchestration/src/orchestration/utils/images.py
  members: []
evidence:
- id: spec-problem
  source: 'vault: Projects/pre-pipeline-stage/PRD/2026-12-09-pps-foundations.md, Problem Statement'
  claim: A single release version per package does not fit throwaway, per-source code.
- id: fact-member-versions
  source: 'vault: Projects/pre-pipeline-stage/PRD/2026-12-09-pps-foundations.md, Further Notes (fact verified in the design grill of 2026-12-09)'
  claim: Workspace member versions are recorded in the lockfile and updated in one step, while lockfile exports omit member versions.
- id: agents-releases
  source: AGENTS.md, Releases
  claim: 'rc versions come from CI: bump.yaml runs scripts/pr.py on every push to main, which bumps, commits, tags and pushes each changed package; tags name the package.'
- id: spec-releases
  source: 'vault: Projects/pre-pipeline-stage/PRD/2026-12-09-pps-foundations.md, Implementation Decisions: Release scripts; User Stories 44-51'
  claim: A member is released when its folder, a member it depends on, its own lockfile export (last tag vs HEAD) or its Dockerfile stage changed; docs, skills and Markdown are ignored; date versions with a same-day suffix are written only by the script with the lockfile in one step; tags pps-<member>@v<version> on one bump commit; no rc numbers, finals or GitHub releases; members are discovered from the workspace; dev versions and dev tags on feature branches.
- id: spec-images
  source: 'vault: Projects/pre-pipeline-stage/PRD/2026-12-09-pps-foundations.md, User Stories 14-15'
  claim: An image is built only for a released member with a Dockerfile stage, and member images are published to Artifact Registry only.
- id: decision-genetics-registry
  source: 'vault: Projects/pre-pipeline-stage/PRD/2026-12-10-pps-member-image-registry.md, Requirements'
  claim: Member images are published to a new Artifact Registry repository pps in open-targets-genetics-dev, europe-west1, as pps-<member>:<version>, and no longer to open-targets-eu-dev/pipeline; core pps images and the images of the other packages are unchanged.
- id: pps-registry
  source: orchestration/src/orchestration/utils/images.py
  claim: PPS_REGISTRY is europe-west1-docker.pkg.dev/open-targets-genetics-dev/pps, the registry the DAG builder runs Batch pps steps from.
- id: manual-retag
  source: pps/README.md, Re-tagging a member release by hand
  claim: When the tree or lockfile at a member's last release tag is unusable, scripts/pr.py fails the bump; a person then sets the next date version with uv version in a PR and tags its merge commit by SHA.
- id: tag-workflow
  source: .github/workflows/tag.yaml
  claim: The publish-member job pushes the member image and its build cache to europe-west1-docker.pkg.dev/open-targets-genetics-dev/pps, authenticated as github-actions@open-targets-eu-dev through workload identity.
---

# Members are released automatically with date versions

## Context

A single release version per package does not fit throwaway, per-source code [spec-problem].
Workspace member versions are recorded in the lockfile and updated in one step, while lockfile exports omit member versions [fact-member-versions].
`bump.yaml` runs `scripts/pr.py` on every push to `main`, which bumps, tags and pushes each changed package [agents-releases].

## Decision

A member is released when one of four things changed since its last tag [spec-releases]:
its folder, a member it depends on, its own lockfile export (`uv export --frozen --package`, compared at the last tag and at HEAD), or its Dockerfile stage.
Changes to `docs/`, `.agents/` and Markdown files never release a member.
A member version is the UTC date `YYYY.M.D`, PEP 440 normalised, with a `.N` suffix for further releases on the same day.
Only `scripts/pr.py` writes member versions, together with their lockfile entries.
The one exception is the manual re-tag: when the tree or lockfile at a member's last release tag is unusable, `scripts/pr.py` fails the bump, and a person writes the next date version in a PR and tags its merge commit [manual-retag].
One push releases every affected member in a single bump commit, with one tag `pps-<member>@v<version>` each.
Members have no rc numbers, finals or GitHub releases, and the release scripts find members from the workspace.
An image is built only for a released member with a Dockerfile stage, and published to Artifact Registry only [spec-images].
The member image is `pps-<member>:<version>` in the Artifact Registry repository `pps` of `open-targets-genetics-dev`, in `europe-west1`, the project every pps step runs in (decision 4) [decision-genetics-registry] [tag-workflow].
Batch pps steps run the member image from that repository [pps-registry].
Feature branches use per-member dev versions and dev tags [spec-releases].

## Consequences

A pin moves only when the source's code or its resolved third-party dependencies changed.
A dependency bump in one member releases only the members whose export changed, since the shared lockfile is not a trigger [fact-member-versions].
Approval PRs that touch only docs cut no release.
