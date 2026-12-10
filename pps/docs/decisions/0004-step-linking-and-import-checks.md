---
id: 4
title: DAG steps link to pps.yaml by name and fail at import when inconsistent
status: accepted
date: 2026-12-09
supersedes: []
superseded_by: null
scope:
  paths:
  - orchestration/src/orchestration/dags/*/config.yaml
  - orchestration/src/orchestration/dags/*/pps.yaml
  - orchestration/src/orchestration/dags/config/staging_pipeline.py
  - orchestration/src/orchestration/utils/staging.py
  - orchestration/src/orchestration/models/staging_dag/**
  - pps/src/pps/step.py
  members: []
evidence:
- id: step-module
  source: pps/src/pps/step.py
  claim: resolve_step maps a <member>.<function> reference to the function in pps_<member>.steps and returns its pydantic settings model, rejecting malformed references and unannotated settings.
- id: spec-linking
  source: 'vault: Projects/pre-pipeline-stage/PRD/2026-12-09-pps-foundations.md, User Stories 25-26'
  claim: A step whose name exists in pps.yaml runs that pps step; steps not in pps.yaml keep their own definitions (main/args, Batch commands).
- id: spec-import-checks
  source: 'vault: Projects/pre-pipeline-stage/PRD/2026-12-09-pps-foundations.md, User Stories 29-32'
  claim: DAG import fails when a step is in pps.yaml and has its own definition, when a step is in neither, when pps.yaml defines a step no DAG step uses, and when pps.yaml calls a function outside its member and the member declared workspace dependencies.
- id: spec-five
  source: 'vault: Projects/pre-pipeline-stage/PRD/2026-12-09-pps-foundations.md, Implementation Decisions; Testing Decisions'
  claim: 'The builder links steps to pps.yaml by name and runs the five import-time checks: both definitions, neither, dead step, out-of-scope function, and an unresolved or default-less placeholder; the wrong placeholder syntax per file is tested beside them.'
- id: spec-placeholders
  source: 'vault: Projects/pre-pipeline-stage/PRD/2026-12-09-pps-foundations.md, User Stories 35-36'
  claim: '{{…}} is allowed only in config.yaml and ${…} only in pps.yaml; a DAG import fails when a ${…} used by a step has no value after the merge, or has no local default.'
- id: spec-testing
  source: 'vault: Projects/pre-pipeline-stage/PRD/2026-12-09-pps-foundations.md, Testing Decisions'
  claim: Orchestration unit tests cover each import-time check with a broken config, and a DagBag-style test covers a DAG mixing pps and standalone steps.
- id: decision-genetics-project
  source: 'vault: Projects/pre-pipeline-stage/PRD/2026-12-10-pps-member-image-registry.md, Requirements'
  claim: Every pps step, on Dataproc or Batch, runs in open-targets-genetics-dev, the project of the member images; a pps step whose cluster or Batch job is in another project fails DAG import, naming the DAG, the step and the rule; standalone steps are unaffected.
- id: check-projects
  source: orchestration/src/orchestration/models/staging_dag/pps_checks.py
  claim: check_projects rejects a Dataproc pps step whose cluster project_id is not open-targets-genetics-dev and a Batch pps step whose definition names project_id or project; a Batch job runs in the operator default project, open-targets-genetics-dev.
- id: check-images
  source: orchestration/src/orchestration/models/staging_dag/pps_checks.py
  claim: check_images rejects a Batch pps step whose member has no stage named after its folder in the workspace Dockerfile, since the member image is built only from that stage.
- id: check-pin
  source: orchestration/src/orchestration/models/staging_dag/pps_checks.py
  claim: check_pin rejects a DAG with a pps.yaml whose selected environment has no pps_version in its scratchpad, naming the DAG and the environment.
---

# DAG steps link to pps.yaml by name and fail at import when inconsistent

## Context

A typo in a step name, a step defined twice, dead config and a call into code that is not installed each pass silently unless DAG import rejects them [spec-import-checks].
The member images live in `open-targets-genetics-dev`, and a pps step is to run in that project [decision-genetics-project].
Step resolution maps `<member>.<function>` to the function in `pps_<member>.steps` and validates its settings model [step-module].

## Decision

A DAG step whose name is a step of `pps.yaml` runs that pps step on the infrastructure that `config.yaml` names.
Any other DAG step keeps its own definition, such as `main` and `args` or Batch commands [spec-linking].
A task in `pps.yaml` names its function as `<member>.<function>`, which resolves to `pps_<member>.steps.<function>`, and its settings are validated before any work starts [step-module].
The builder runs the five import-time checks of the PRD [spec-five]. DAG import fails when:

- a step is in `pps.yaml` and also has its own definition [spec-import-checks];
- a step is neither in `pps.yaml` nor defined itself [spec-import-checks];
- a step of `pps.yaml` is used by no DAG step [spec-import-checks];
- a function lies outside the member that `pps.yaml` declares and that member's workspace dependencies [spec-import-checks];
- a `${…}` used by a step has no value after the merge, or has no default in `pps.yaml` [spec-placeholders].

DAG import also enforces the placeholder rules of decision 5: `{{…}}` only in `config.yaml`, and `${…}` only in `pps.yaml` [spec-placeholders].

Three checks were added after the PRD. DAG import also fails when:

- a Batch pps step runs a member with no stage in the workspace `Dockerfile`, the stage its image is built from [check-images];
- a pps step runs outside `open-targets-genetics-dev`, the project of the member images: a Dataproc pps step on a cluster in another project, or a Batch pps step whose definition names a project [decision-genetics-project] [check-projects];
- the selected environment of a DAG with a `pps.yaml` has no `pps_version` [check-pin].

The project check applies to pps steps only.

## Consequences

Each DAG step has exactly one definition, and a DAG can mix pps steps with standalone steps [spec-linking].
Orchestration tests reject a deliberately broken config for each check [spec-testing].
