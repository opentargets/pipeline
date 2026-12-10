+++
id = 5
title = "Four approval PRs carry a pep from verification to hand-off, and a pep can rerun"
status = "accepted"
date = 2026-12-10

[scope]
paths = ["pep/docs/*/status.toml", "pep/tools/src/pep_tools/status.py"]

[[evidence]]
id = "spec-process"
source = "vault: Projects/pre-pipeline-stage/PRD/2026-12-10-pep.md, Decision 7"
claim = "The steps are verify, develop and test, production and hand-off, each ending in an approval PR; phases verifying, approved, tested, production, integrated; a rerun is a new cycle from integrated back to tested; the pep and its DAG stay after hand-off."
+++

## Context

People approve the work of agents by merging PRs, and a pep may need to run again with changes.

## Decision

Each pep has a status file, `pep/docs/<name>/status.toml`. Each merged approval PR appends one history entry: `approved` (verify), `tested` (develop and test, whose merge releases the pep), `production` (the pin) and `integrated` (hand-off) [spec-process]. A rerun appends `tested` after `integrated`. The pin is the release tag prod runs; it appears with the first `production` entry and changes only with a new one. The DAG folder is the pep's name, so the status file holds no DAG field, and the prod `pep_ref` of the DAG config equals the pin by hand, since pep-tools reads no YAML. `pep status check` enforces the order against the PR base.

## Consequences

Every run of a pep in production follows an approved, recorded cycle. The pep and its DAG stay in the repository, ready for a rerun.
