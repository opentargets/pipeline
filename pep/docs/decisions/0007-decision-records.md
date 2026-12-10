+++
id = 7
title = "Decisions are records with TOML frontmatter and cited evidence"
status = "accepted"
date = 2026-12-10

[scope]
paths = ["pep/docs/decisions/**", "pep/docs/*/decisions/**", "pep/tools/src/pep_tools/decisions.py"]

[[evidence]]
id = "spec-records"
source = "vault: Projects/pre-pipeline-stage/PRD/2026-12-10-pep.md, Decisions 8 and 9"
claim = "pep-tools checks decision records with TOML frontmatter."
+++

## Context

Agents and people need the reasons behind pep in the repository, next to the code.

## Decision

A decision is a record `NNNN-<slug>.md` in `pep/docs/decisions/` or `pep/docs/<name>/decisions/`, with TOML frontmatter between `+++` lines (id, title, status, date, supersedes, superseded_by, scope paths, evidence) and the sections Context, Decision and Consequences [spec-records]. Every bracketed citation names an evidence entry. A record is replaced by a new record that supersedes it, both naming each other. `pep decisions check` enforces this.

## Consequences

A record is accepted by merging its PR. Editing an accepted record in place is reserved for records not yet on main.
