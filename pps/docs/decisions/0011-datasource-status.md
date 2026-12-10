---
id: 11
title: Each datasource has one status file moved only by approval PRs
status: accepted
date: 2026-12-09
supersedes: []
superseded_by: null
scope:
  paths:
  - pps/docs/sources/*/status.yaml
  members: []
evidence:
- id: spec-problem
  source: 'vault: Projects/pre-pipeline-stage/PRD/2026-12-09-pps-foundations.md, Problem Statement'
  claim: No mechanism records decisions, approvals or the phase a datasource is in.
- id: issue-09-phases
  source: 'vault: Projects/pre-pipeline-stage/Issues/2026-12-09-issue-09-datasource-status-and-scaffold.md, What to build'
  claim: 'Each datasource has one status file: kind (one-time or incremental), phase, member, DAG, pin and approval history; phases follow the six-step process: verifying, approved, developing, tested, production, integrated, plus frozen for one-time sources.'
- id: spec-status
  source: 'vault: Projects/pre-pipeline-stage/PRD/2026-12-09-pps-foundations.md, User Stories 65-68; Implementation Decisions: Docs and decisions'
  claim: Each datasource has one status file (kind, phase, member, DAG, pin, approval history); the phase changes only by merged approval PRs, one step forward at a time, with append-only history; status files are validated for forward-only phases, append-only history and pin consistency once in production; a summary command lists every phase; each datasource has a GitHub label; the harness refuses the next step until the previous approval PR is merged.
- id: status-check
  source: pps/src/pps/status.py
  claim: 'pps status check --base <rev> rejects a history that is rewritten or grows by more than one entry since <rev>, a removed or renamed status file, and a status file new since <rev> unless it is at verifying with no history or holds exactly the one entry approved.'
- id: agents-process
  source: pps/AGENTS.md
  claim: 'The ingestion process ends each step that needs an approval with a Stop marker: the work ends until a person merges its PR; the verify PR creates the status file with the one entry approved; the develop PR appends developing and the test-run PR appends tested.'
- id: check-workflow
  source: .github/workflows/check.yaml
  claim: CI runs pps status check against the PR base on PRs changing a datasource docs folder or a DAG config.yaml, and on PRs changing the pps.yaml or config.yaml of a pps DAG validates its pps.yaml against the settings schema of the member at each pinned tag.
---

# Each datasource has one status file moved only by approval PRs

## Context

No mechanism records approvals or the phase a datasource is in [spec-problem].
The phase of each datasource is to be readable from one file, and the record of approvals is to be trustworthy [spec-status].

## Decision

Each datasource has one status file, `pps/docs/sources/<name>/status.yaml`, naming its kind, phase, member, DAG, pin and approval history [spec-status].
The phases follow the six-step ingestion process in this order: `verifying`, `approved`, `developing`, `tested`, `production` and `integrated` [issue-09-phases].
Developing on test and the test run are two PRs: the develop PR appends `developing`, and the test-run PR appends `tested` [agents-process].
A one-time source can also be in the phase `frozen`.
The phase changes only through a merged approval PR, one step forward at a time, and the history only grows [spec-status].
A new status file starts at `verifying` with no history, or holds exactly the one entry `approved` when the verify PR creates it and its merge approves it [status-check].
A core check rejects a backward phase move, a rewritten history and, once the datasource is in production, a pin that disagrees with its DAG.
Against the PR base, it also rejects more than one new history entry per PR and a removed or renamed status file [status-check].
`pps status` summarises the phase of every datasource, and each datasource has a GitHub label on its PRs and issues.
The next step waits for the merge of the previous approval PR [spec-status] through two mechanisms: the **Stop** markers of the ingestion process in `pps/AGENTS.md` end the work until a person merges the step's PR [agents-process], and CI runs the status check and the pin check on each PR [check-workflow].

## Consequences

The phase of every datasource is visible in the terminal and on GitHub [spec-status].
Approvals cannot be skipped, and their history stays in git.
