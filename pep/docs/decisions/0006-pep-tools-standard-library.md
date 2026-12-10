+++
id = 6
title = "pep-tools uses the standard library only, and its records are TOML"
status = "accepted"
date = 2026-12-10

[scope]
paths = ["pep/tools/**"]

[[evidence]]
id = "spec-tools"
source = "vault: Projects/pre-pipeline-stage/PRD/2026-12-10-pep.md, Decisions 8 and 9"
claim = "pep-tools uses the standard library and argparse only, with no runtime dependencies; status files and decision frontmatter are TOML, read with tomllib."
+++

## Context

The tools run from the checkout, in CI and by agents, and must stay cheap to keep.

## Decision

pep-tools declares no runtime dependency; pytest, ruff and ty are dependency groups [spec-tools]. Status files and decision frontmatter are TOML, which the standard library reads. The tools write the YAML files of orchestration from templates and never read them.

## Consequences

Adding a runtime dependency to pep-tools is a CI failure. Hand-edited TOML is checked as strictly as generated TOML.
