---
id: 2
title: Core is Spark-free and pps-spark holds the Spark code
status: accepted
date: 2026-12-09
supersedes: []
superseded_by: null
scope:
  paths:
  - pps/Dockerfile
  members:
  - pps
  - pps-spark
evidence:
- id: spec-problem
  source: 'vault: Projects/pre-pipeline-stage/PRD/2026-12-09-pps-foundations.md, Problem Statement'
  claim: One shared environment carries pyspark, delta-spark, hail and polars, and tests need a Spark session.
- id: spec-core
  source: 'vault: Projects/pre-pipeline-stage/PRD/2026-12-09-pps-foundations.md, Implementation Decisions: Core; User Stories 7-10'
  claim: Core holds the Otter runner and command line interface and step resolution; pps-spark holds the session, its assets and the pyspark task; task types come from an entry-point group of installed members; a gentropy shared member is reserved but stays empty.
- id: cleanup
  source: 'vault: Projects/pre-pipeline-stage/PRD/2026-12-10-pps-cleanup.md, Requirements: Decisions'
  claim: The transfer I/O package is removed as unused, and the connector settings move into pps-spark, their only reader.
- id: spark-entry-point
  source: pps/sources/spark/pyproject.toml
  claim: pps-spark declares its task package pps_spark.tasks in the pps.tasks entry-point group, and depends on delta-spark, hail, pandas, pydantic and pyspark.
- id: spec-spark-stories
  source: 'vault: Projects/pre-pipeline-stage/PRD/2026-12-09-pps-foundations.md, User Stories 7-8'
  claim: Core is free of Spark, so polars-only members never install a JVM stack; the Spark session and the pyspark task are in a shared pps-spark member, so only Dataproc members carry pyspark, delta-spark and hail.
- id: core-test
  source: pps/tests/test_core.py
  claim: test_core_imports_without_spark imports every core module and asserts that no pyspark, delta or hail module is loaded.
- id: check-java
  source: .github/workflows/check.yaml
  claim: The pps CI job installs Java only for a member whose lockfile export contains pyspark.
- id: spec-images
  source: 'vault: Projects/pre-pipeline-stage/PRD/2026-12-09-pps-foundations.md, User Stories 12-13; Implementation Decisions: The Dockerfile'
  claim: 'The Dockerfile is multi-stage: a base stage with core, plus a stage per container-run member that installs only that member, so system packages such as Java or R are added only to the members that need them; there is no Spark stage while Spark runs only on Dataproc.'
- id: spec-goals
  source: 'vault: Projects/pre-pipeline-stage/PRD/2026-12-09-pps-foundations.md, Goals'
  claim: No gentropy code is brought into pps.
---

# Core is Spark-free and pps-spark holds the Spark code

## Context

One shared environment carries pyspark, delta-spark, hail and polars, and tests need a Spark session [spec-problem].
pps-spark declares its tasks in the `pps.tasks` entry-point group [spark-entry-point].

## Decision

Core holds the Otter runner and command line interface, step resolution, local runs and the tooling [spec-core] [cleanup].
Core depends on none of pyspark, delta-spark and hail [spec-spark-stories].
The member `pps-spark`, in `pps/sources/spark/`, holds the Spark session, its storage connector settings (`pps_spark.connectors`), its log4j asset and the pyspark task [spec-core] [cleanup].
It carries pyspark, delta-spark, hail and pandas [spark-entry-point].
Otter task types are registered from the `pps.tasks` entry points of the installed distributions, so an environment without `pps-spark` has no pyspark task [spark-entry-point].
A shared member for generic Spark methods is reserved and stays empty, and no gentropy code enters pps [spec-goals].
`pps/Dockerfile` is one multi-stage Dockerfile: a base stage with core, plus a named stage per container-run member that installs only that member [spec-images].
System packages such as Java or R go only into the stages of the members that need them.
The Dockerfile has no Spark stage while Spark runs only on Dataproc.

## Consequences

Only members depending on `pps-spark` install pyspark, delta-spark and hail, and CI installs Java only for them [check-java].
A core test fails when importing a core module loads a Spark module [core-test].
