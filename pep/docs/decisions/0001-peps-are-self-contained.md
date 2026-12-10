+++
id = 1
title = "A pep is a self-contained package with its own lock"
status = "accepted"
date = 2026-12-10

[scope]
paths = ["pep/pipelines/**", "pep/docs/*/**"]

[[evidence]]
id = "spec-problem"
source = "vault: Projects/pre-pipeline-stage/PRD/2026-12-10-pep.md, Problem Statement"
claim = "A shared core package, shared engines and one shared lock couple every pipeline to every other."

[[evidence]]
id = "spec-one-lock"
source = "vault: Projects/pre-pipeline-stage/PRD/2026-12-10-pep.md, Decisions 1 and 12"
claim = "Each pep is its own uv project with its own lock, with no workspace, core package, engines or shared code; its folder, DAG folder and docs folder are <name>, its distribution pep-<name> and its import package pep_<name>."

[[evidence]]
id = "scaffold-layout"
source = "pep/tools/src/pep_tools/scaffold.py"
claim = "pep scaffold writes the module of a pep to pep/pipelines/<name>."

[[evidence]]
id = "fact-pts-tag"
source = "vault: Projects/pre-pipeline-stage/PRD/2026-12-10-pep.md, Further notes"
claim = "A standalone project resolves pts from a git tag with the @ percent-encoded, taking ot-datamodels from the same commit."
+++

## Context

A shared core package, shared engines and one lock across the pipelines would let one pipeline block another, and a release of the core would release all of them [spec-problem].

## Decision

A pep is a uv project of its own, with its own `uv.lock`, dependencies and tests [spec-one-lock], in `pep/pipelines/<name>/` [scaffold-layout]. There is no workspace, no core and no shared code. A pep that reuses pts depends on it from a git tag [fact-pts-tag]. The folder, docs folder and DAG folder are the snake_case `<name>`; the distribution is `pep-<kebab-name>`; the import package is `pep_<name>`. Each pep keeps its own copy of the ruff rules.

## Consequences

A pep can be changed or removed without touching another. Code two peps need is copied, or comes from a released package such as pts. Each pep chooses its own Python version.
