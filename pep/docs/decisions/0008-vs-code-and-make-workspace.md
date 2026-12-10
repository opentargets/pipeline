+++
id = 8
title = "The VS Code workspace and Make targets hold the peps together"
status = "accepted"
date = 2026-12-10

[scope]
paths = ["pipeline.code-workspace", "pep/makefile"]

[[evidence]]
id = "spec-workspace"
source = "vault: Projects/pre-pipeline-stage/PRD/2026-12-10-pep.md, Decision 2"
claim = "Each pep is a root folder in the repository VS Code workspace, and Make targets install, test and lint one pep or all of them, each in its own environment."
+++

## Context

Separate locks leave no uv workspace to install or open the peps together.

## Decision

Each pep is a root folder of `pipeline.code-workspace`, added by `pep scaffold`, so the editor resolves its own environment [spec-workspace]. `make -C pep dev|test|lint [PEP=<name>]` installs, tests and lints one pep, or all peps and pep-tools, each in its own `.venv`.

## Consequences

Opening the repository opens every pep with its own interpreter. The workspace file is edited as text, so its comments survive.
