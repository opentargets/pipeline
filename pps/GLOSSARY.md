# pps: Pre-Pipeline Stage

The stage of the Open Targets data pipeline that turns datasources needing heavy
preprocessing into inputs of the unified pipeline, maintained by agents under human approval.

## Code

**Core**:
The root package `pps` of the workspace, which every member depends on.
_Avoid_: PPS main module, base package

**Member**:
A package of the pps workspace, named by one name in three spellings: folder `smoke_spark`, distribution `pps-smoke-spark`, module `pps_smoke_spark`.
_Avoid_: subpackage, source package, package (for the member itself)

**Shared member**:
A member that holds code other members depend on, and no datasource.
_Avoid_: library member, shared source

**Engine**:
The shared member a member's step functions run on, `pps-polars` or `pps-spark`, which provides their task type and session.
_Avoid_: backend, runtime

**Task type**:
A kind of Otter task that an engine provides, `polars` or `pyspark`.
_Avoid_: runner type

**Session**:
The execution context a task type hands to a step function.
_Avoid_: context, spark (for the wrapper)

**Step function**:
A function of a member that takes a session and its settings, and does one unit of pps work.
_Avoid_: step (alone), job, transformer

**Step reference**:
The name of a step function in runtime config, written `<member folder>.<function>`.
_Avoid_: step path, function path

**Settings model**:
The typed definition of the settings a step function accepts.
_Avoid_: config class, parameters

**Settings schema**:
The published description of every settings model a member can run, carried by each release of the member.
_Avoid_: steps schema, JSON schema (alone)

## Configuration

**DAG folder**:
The folder of one staging DAG, holding its infrastructure config and, when it runs pps steps, its runtime config.
_Avoid_: DAG dir, staging folder

**Infrastructure config**:
The part of a DAG folder that names environments, clusters, machines and DAG steps.
_Avoid_: DAG config (alone)

**Runtime config**:
The part of a DAG folder that names the member, the scratchpad defaults and the pps steps.
_Avoid_: Otter config, pps config, step registry

**Environment**:
A named set of inputs, output and scratchpad values in the infrastructure config, such as `prod` or `test`.
_Avoid_: profile, stage

**Scratchpad**:
The flat set of named values that placeholders in runtime config are filled from.
_Avoid_: variables, context

**Flattening**:
Turning the selected environment into scratchpad entries with the names used in the infrastructure config.
_Avoid_: rendering, merging (alone)

**One-step config**:
The runtime config of one pps step, filled with the values of one environment, as a single run reads it.
_Avoid_: step config, uploaded config

**DAG step**:
A node of a staging DAG, defined in the infrastructure config.
_Avoid_: task (for the DAG node)

**pps step**:
A DAG step that runs step functions of a member, linked to runtime config by its name.
_Avoid_: linked step, Otter step

**Local run**:
A pps step run on a workstation, with the runtime config defaults or with the values of one environment.
_Avoid_: dev run, laptop run

## Releases

**Release**:
A published version of a member, cut automatically when the member changes.
_Avoid_: rc (for members), build

**Dev version**:
A member version set by hand on a feature branch to run unmerged code on test.
_Avoid_: dev build, snapshot

**Pin**:
The member version an environment of a DAG folder runs.
_Avoid_: pps version (as a concept), tag

**Production pin**:
The pin of the prod environment, recorded in the status file once the datasource runs in production.
_Avoid_: pin (when only prod is meant)

**Member image**:
The container image of a release of a member that runs in containers.
_Avoid_: pps image (for a member)

## Process

**Datasource**:
One source of data carried through the ingestion process, made of a member, a docs folder and a DAG folder.
_Avoid_: source, dataset, input

**Datasource kind**:
Whether a datasource is ingested once (`one-time`) or repeatedly (`incremental`).
_Avoid_: kind (alone), type

**Ingestion process**:
The six steps that carry a datasource from its publication to a unified-pipeline input: verify, approval, develop on test, test run, production run, hand-off.
_Avoid_: workflow, lifecycle

**Phase**:
The position of a datasource in the ingestion process.
_Avoid_: state, stage, step

**Status file**:
The one record per datasource of its kind, phase, member, DAG folder, production pin and approval history.
_Avoid_: status (alone), state file

**Approval PR**:
A pull request whose merge by a person moves a datasource one phase forward.
_Avoid_: gate PR, step's PR, checkpoint PR

**Stop**:
The point in the ingestion process where work waits for a person to merge an approval PR.
_Avoid_: gate, checkpoint, pause

**Hand-off**:
The final step that adds the outputs of a datasource as pis or pts inputs.
_Avoid_: integration PR, promotion

## Decisions

**Decision record**:
A versioned statement of one design decision, with its context, the decision and its consequences, accepted by merging its PR.
_Avoid_: ADR (in prose), design doc

**Evidence**:
A cited source behind a claim of a decision record.
_Avoid_: reference, footnote

**Scope**:
The paths and members a decision record governs.
_Avoid_: coverage, applies-to

**Record status**:
Whether a decision record is proposed, accepted or superseded.
_Avoid_: status (alone)

**Supersede**:
To replace an accepted decision record with a new one that names it.
_Avoid_: amend, edit, deprecate
