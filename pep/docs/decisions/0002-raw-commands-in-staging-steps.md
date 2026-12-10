+++
id = 2
title = "Staging steps run a pep with raw commands, and orchestration holds no pep code"
status = "accepted"
date = 2026-12-10

[scope]
paths = ["orchestration/src/orchestration/**", "pep/pipelines/**"]

[[evidence]]
id = "spec-raw-commands"
source = "vault: Projects/pre-pipeline-stage/PRD/2026-12-10-pep.md, Decision 3"
claim = "Steps carry raw commands; there is no pep.yaml, no runner and no Otter requirement."

[[evidence]]
id = "spec-no-pep-code"
source = "vault: Projects/pre-pipeline-stage/PRD/2026-12-10-pep.md, Goals"
claim = "Orchestration holds no pep-specific code."
+++

## Context

The staging DAGs already run arbitrary Dataproc jobs, Batch jobs and VMs; a run contract of pep's own would have to be mirrored in orchestration.

## Decision

A pep DAG is an ordinary staging DAG. Its steps carry the commands the implementer writes: the pep's own command line, install script or image [spec-raw-commands]. Orchestration has no pep-specific code [spec-no-pep-code]; the only addition is the generic setup `build` entry (decision 3). A pep may use Otter, and is encouraged to.

## Consequences

Nothing checks a step against the pep it runs before the test run. A pep needs no convention beyond what its DAG calls.
