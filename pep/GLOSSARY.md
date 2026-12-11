# pep: Platform Ephemeral Pipelines

The pipelines that turn datasources needing heavy preprocessing into inputs of the unified
pipeline, built by agents and approved by people.

## Pipelines

**pep**:
One self-contained pipeline: a pep module, the staging DAG that runs it and its docs folder, all named after it.
_Avoid_: member, datasource (for the pipeline), source package

**pep module**:
The code of a pep: a uv project with its own lock, dependencies and tests.
_Avoid_: subpackage, workspace member

**pep-tools**:
The package that scaffolds peps and checks their status files and decision records.
_Avoid_: pep core

**up**:
The unified-pipeline packages, pis, pts and datamodels, with pep-tools among them: libraries a pep may depend on, and which never depend on a pep.
_Avoid_: core, shared code

**Strongly maintained**:
Of functionality reused across peps and kept working for as long as it exists, which therefore lives in up.
_Avoid_: shared (alone), core

**Loosely maintained**:
Of code that runs at least once and is fixed only when it is needed again, which therefore lives in its pep.
_Avoid_: throwaway, legacy

**Datasource**:
A source of data a pep ingests, such as a publication or a catalogue.
_Avoid_: source (alone), dataset, input

**Hand-off**:
The step that adds the outputs of a pep as inputs of pis or pts.
_Avoid_: integration PR, promotion

## Runs

**Staging DAG**:
The Airflow DAG of a pep, whose steps run the pep's own commands on Dataproc, Batch or a VM.
_Avoid_: pep DAG config, runner

**Setup build**:
The building of a pep's image from its folder at a ref, before the steps of a run, skipped when the image exists.
_Avoid_: CI image, image publish

**Ref**:
The commit or release tag of the repository a run builds and installs a pep from.
_Avoid_: version (for a commit), branch

**Pin**:
The ref the prod environment of a pep runs, always a release tag.
_Avoid_: version (for a pin), tag (alone)

**Test run**:
A run of a pep's DAG on the test environment, at a pushed commit.
_Avoid_: dev run, dev build

**Release**:
A date-versioned tag of a pep, `pep-<kebab-name>@v<date>`, cut when a merge changes the pep.
_Avoid_: rc, dev version

## Process

**Ingestion process**:
The four steps that carry a pep from a datasource to an input of the unified pipeline: verify, develop and test, production, hand-off.
_Avoid_: workflow, lifecycle

**Approval PR**:
A pull request whose merge by a person moves a pep one phase forward.
_Avoid_: gate PR, checkpoint PR

**Phase**:
The position of a pep in the ingestion process: verifying, approved, tested, production or integrated.
_Avoid_: state, stage

**Cycle**:
One pass of a pep through steps 2 to 4; a rerun starts a new cycle from integrated.
_Avoid_: iteration, refresh

**Status file**:
The record of a pep's phase, pin and approval history, `pep/docs/<name>/status.toml`.
_Avoid_: state file, status (alone)

**Stop**:
The point in the ingestion process where work waits for a person to merge an approval PR.
_Avoid_: gate, pause

## Decisions

**Decision record**:
A statement of one judgement call a pep makes about its data, with its context, the decision, its consequences and cited evidence, accepted by merging the PR of the step that makes it.
_Avoid_: ADR (in prose), design doc

**Evidence**:
A cited source behind a claim of a decision record.
_Avoid_: reference, footnote

**Supersede**:
To replace an accepted decision record with a new one that names it.
_Avoid_: amend, edit
