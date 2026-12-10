---
id: 3
title: Runtime config lives in the DAG folder
status: accepted
date: 2026-12-09
supersedes: []
superseded_by: null
scope:
  paths:
  - orchestration/src/orchestration/dags/*/config.yaml
  - orchestration/src/orchestration/dags/*/pps.yaml
  - orchestration/src/orchestration/dags/config/staging_pipeline.py
  members: []
evidence:
- id: spec-problem
  source: 'vault: Projects/pre-pipeline-stage/PRD/2026-12-09-pps-foundations.md, Problem Statement'
  claim: Staging DAGs run only gentropy steps with runtime config and infrastructure mixed in hand-written args, and reading step config from the Airflow checkout while running pinned code lets config and code drift apart, as already happens for pts.
- id: staging-config
  source: orchestration/src/orchestration/dags/config/staging_pipeline.py
  claim: StagingDagConfig reads <dag_dir>/config.yaml and renders its {{...}} placeholders with the values of the selected environment.
- id: spec-dag-folder
  source: 'vault: Projects/pre-pipeline-stage/PRD/2026-12-09-pps-foundations.md, User Stories 23-28'
  claim: A staging DAG folder holds config.yaml for infrastructure and pps.yaml for runtime config; kind stays the infrastructure kind; pps.yaml declares its member; a DAG without pps steps needs no pps.yaml.
- id: spec-no-registry
  source: 'vault: Projects/pre-pipeline-stage/PRD/2026-12-09-pps-foundations.md, Implementation Decisions'
  claim: pps no longer ships a step registry; runtime step definitions live in each DAG folder pps.yaml, and a member ships only code, settings models, tests and its settings schema.
- id: spec-tuning
  source: 'vault: Projects/pre-pipeline-stage/PRD/2026-12-09-pps-foundations.md, User Story 38'
  claim: Generic methods are tuned per datasource through settings in that DAG's pps.yaml, so a datasource does not need wrapper code for a shared method.
- id: spec-pin
  source: 'vault: Projects/pre-pipeline-stage/PRD/2026-12-09-pps-foundations.md, User Story 52; Goals'
  claim: A pin bump and its pps.yaml change go in the same orchestration PR, after the pps PR has merged and released; a merged pps change cannot affect a production DAG until its pin moves.
---

# Runtime config lives in the DAG folder

## Context

Staging DAGs mix runtime config and infrastructure in hand-written `args`, and reading step config from the Airflow checkout while running pinned code lets config and code drift apart [spec-problem].
`StagingDagConfig` reads `<dag_dir>/config.yaml` and renders its `{{…}}` placeholders from the selected environment [staging-config].

## Decision

A staging DAG folder `orchestration/src/orchestration/dags/<dag>/` holds `config.yaml` and an optional sibling `pps.yaml` [spec-dag-folder].
`config.yaml` holds the infrastructure and the environments in the existing `StagingDagConfig` format, and its `kind` stays the infrastructure kind (`dataproc`, `batch`).
`pps.yaml` holds the runtime config of the DAG's pps steps in Otter format: `package`, the member it runs; `scratchpad` defaults; and `steps`.
A DAG with no pps step needs no `pps.yaml`.
pps ships no step registry, and a member ships only code, settings models, tests and its settings schema [spec-no-registry].
A generic method of a shared member is tuned for a datasource through the settings in that DAG's `pps.yaml`, with no wrapper code in the datasource's member [spec-tuning].
A pin bump and its `pps.yaml` change go in one orchestration PR, opened after the pps PR has merged and released [spec-pin].

## Consequences

Infrastructure and runtime config are separate files versioned together in one folder.
Existing gentropy DAGs keep working without a `pps.yaml`.
A merged pps change reaches a production DAG only when that DAG's pin moves [spec-pin].
