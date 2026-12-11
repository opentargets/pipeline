# pep: Platform Ephemeral Pipelines

The pipelines that turn datasources needing heavy preprocessing into inputs of the unified
pipeline, built by agents and approved by people.

## Members

**Member**:
One self-contained pipeline of pep: a folder `pep/pipelines/<member>/` holding its facts, decisions, status, code and tests, and the staging DAG that runs it.
_Avoid_: pep (for one pipeline), datasource (for the pipeline), source package

**pep-tools**:
The package that scaffolds members, checks their structure and phases, and cuts and checks their release tags.
_Avoid_: pep core

**up**:
The unified-pipeline packages, pis, pts and datamodels, with pep-tools among them: libraries a member may depend on, and which never depend on a member.
_Avoid_: core, shared code

**Strongly maintained**:
Of functionality reused across members and kept working for as long as it exists, which therefore lives in up.
_Avoid_: shared (alone), core

**Loosely maintained**:
Of code that runs at least once and is fixed only when it is needed again, which therefore lives in its member.
_Avoid_: throwaway, legacy

**Datasource**:
A source of data a member ingests, such as a publication or a catalogue.
_Avoid_: source (alone), dataset, input

## Records

**Facts**:
What is known about a member's datasource, as facts: the study, its publications, its data, and whether it can be ingested; kept in `facts.md`, with collected metadata as structured files in `data/`.
_Avoid_: summary, metadata JSON, notes

**Decisions**:
The dated log of the calls a member makes on its data, each with its reason and evidence, kept in `decisions.md`, newest last.
_Avoid_: decision record, ADR

**Status file**:
The record of a member's phase and the moves that led there, `status.toml`.
_Avoid_: state file, status (alone)

**Contract**:
The rules every member meets and CI checks, the core points of `pep/AGENTS.md`; everything else is guidance.
_Avoid_: process (for the rules), spec

## Process

**Phase**:
The position of a member: due-diligence, development, test or prod.
_Avoid_: state, stage, step

**Due diligence**:
The investigation of a datasource that opens a member and produces its facts.
_Avoid_: verify, discovery

**Approval PR**:
A pull request whose merge by a person moves a member to a phase.
_Avoid_: gate PR, checkpoint PR

**Return**:
A move of a member from prod back to an earlier phase, for a new source release, a code fix or a DAG change.
_Avoid_: rerun (for the move), rollback

## Runs

**Staging DAG**:
The Airflow DAG of a member, whose steps run the member's own commands on Dataproc, Batch or a VM.
_Avoid_: pep DAG config, runner

**Setup build**:
The building of a member's image from its folder at a ref, before the steps of a run, skipped when the image exists.
_Avoid_: CI image, image publish

**Ref**:
The commit or release tag of the repository a run builds and installs a member from.
_Avoid_: version (for a commit), branch

**Release**:
A date-versioned tag of a member, `pep-<kebab>@v<date>`, cut by its agent after a development merge; the test and prod phases run the latest one.
_Avoid_: rc, dev version, pin

**Test run**:
A run of a member's DAG on the test environment.
_Avoid_: dev run, dev build
