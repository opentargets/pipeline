+++
id = 4
title = "CI tests the peps a PR touches and tags each changed pep with the date"
status = "accepted"
date = 2026-12-10

[scope]
paths = ["scripts/pr.py", ".github/workflows/**", "pep/tools/pyproject.toml"]

[[evidence]]
id = "spec-ci"
source = "vault: Projects/pre-pipeline-stage/PRD/2026-12-10-pep.md, Decisions 5, 6 and 8"
claim = "A merge that changes a pep folder tags pep-<name>@v<date>; a PR lints and tests only the peps it touches; peps are exempt from the repository-wide tool-version check; there are no dev versions; pep-tools takes rc and final versions like pis and pts."
+++

## Context

A pep runs rarely and is often left as it is after hand-off.

## Decision

A PR lints and tests only the peps whose folder it touches, each in its own environment [spec-ci]. A merge that changes a pep folder, outside Markdown, tags `pep-<kebab-name>@v<date>`, with `.1`, `.2` for later releases the same day. A test run uses a pushed commit, so there are no dev versions. Peps keep the ruff and ty versions and the ruff rules they were written with, and Renovate leaves them as they are. pep-tools follows the rc and final cycle of pis and pts, with no image.

## Consequences

An idle pep costs no CI time. A pep picks up newer tools only when someone next works on it.
