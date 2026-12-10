---
name: pps-tooling
description: Look up a pps make target or `pps` command (adr, schema, status, scaffold, a step run) and what it checks.
---

# pps make targets and commands

Two entry points run every pps check: the make targets, from the repository root, and the
`pps` console script, from `pps/`. Each command below is
covered by `pps/tests/test_agent_guidance.py`. The ingestion process is in
[pps/AGENTS.md](../../../AGENTS.md).

## Make targets

From the repository root:

- `make dev-pps` installs every member's environment and the pre-commit hook. Run it
  first in a fresh worktree.
- `make lint-pps` and `make test-pps` lint and test core and every member.
- `make versions` checks that ruff, ty and uv are pinned to one version everywhere.

The targets of `pps/makefile` run with `-C pps`. `MEMBER=<name>` picks a member, and no
`MEMBER` picks core. Each member has its own environment, `sources/<name>/.venv`. Always
name a target: the default target of `pps/makefile` is `build`.

- `make -C pps sync MEMBER=<name>` installs the member and its dependencies.
- `make -C pps lint MEMBER=<name>` runs ruff and ty.
- `make -C pps test MEMBER=<name>` runs every test tier; add
  `MARKERS='not spark and not network'` for the default tier only.
- `make -C pps schema MEMBER=<name>` writes `steps.schema.json`;
  `make -C pps schema-check MEMBER=<name>` fails when it is stale.
- `make -C pps sync-all`, `make -C pps lint-all` and `make -C pps test-all` run core and
  every member.
- `make -C pps build MEMBER=<name>` pushes the dev tag of the member's dev version
  (`pps-dag-run`).

## pps commands

From `pps/`. Run `adr`, `status` and `scaffold` in core's environment, as
`uv run --frozen pps adr check`. Run `schema` and step runs in the member's environment:
core's has neither the member's settings models nor its task types. Use
`make -C pps schema MEMBER=<name>` and `make -C pps schema-check MEMBER=<name>`, or put
`sources/<name>/.venv/bin` first on `PATH` (`pps-dag-run`).

- `pps adr check` validates every decision record; `pps adr for <path>` lists the
  accepted decisions covering a path (relative to the working directory);
  `pps adr export` prints every frontmatter as JSON.
- `pps scaffold <name> --kind one-time|incremental|shared --engine polars|spark` creates a member
  (`pps-subpackages`).
- `pps schema --package pps-<name>` writes the member's settings schema; with `--check`
  it fails when the committed schema is stale.
- `pps status` lists the phase of every datasource; `pps status check --base origin/main`
  validates the status files against the base branch. CI runs it on PRs with
  `--base HEAD^1`, the base parent of the merge commit.
- `pps -c <pps.yaml> -s <step>` runs a step with the Otter runner; `--env test` takes the
  values of an environment of the sibling `config.yaml` (`pps-dag-run`).

`pps <command> -h` prints the options of each command.

## Report

End with a report of three items: files changed, commands run (with their results), PR
opened (its URL, or none).
