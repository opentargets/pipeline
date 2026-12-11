# pep

pep (Platform Ephemeral Pipelines) holds the pipelines that ingest and harmonise
datasources needing heavy preprocessing before they become pis or pts inputs. Agents
build and run them; people approve each step by merging a PR. Terms are defined in
[GLOSSARY.md](GLOSSARY.md).

## Core

1. [pep] A pep is one self-contained pipeline: its own uv project in `pep/pipelines/<name>/`, its staging DAG, and its docs in `pep/docs/<name>/`.
2. [pep-up] A pep may depend on up (pis, pts, datamodels, pep-tools) from a release tag; up never depends on a pep and changes only for reused functionality.
3. [phases] The phases are verifying, approved, tested, production, integrated; a rerun moves integrated to tested.
4. [approval] Each step ends with an approval PR whose merge moves the pep one phase forward in `status.toml`, written by `pep status advance <name> --pr <n>`.
5. [release] Every merge that changes a pep's folder outside Markdown releases it as `pep-<kebab-name>@v<date>`.
6. [pin] Prod runs a release tag, the pin, set in the production step and kept equal in the DAG config and `status.toml`.
7. [records] Decision records hold the judgement calls one pep makes about its data, with evidence, in `pep/docs/<name>/decisions/`, each started by `pep decisions new <name> "<title>"`.
8. [rerun] A pep's dependencies move only in a rerun, which refreshes its lock; Renovate leaves peps alone.
9. [tools] pep-tools runs on the Python standard library alone.
10. [snapshot] The core points of this guide and the `pep-run` skill are pinned in `pep/EXPECTATIONS`; a change to one runs `pep expectations --write` in the same PR.

## What a pep is

A **pep** is one pipeline, in three folders named after it. Its name, `<name>`, is
snake_case (`ukb_ppp`); its distribution and release tags use the kebab-case spelling,
`pep-<kebab-name>` (`pep-ukb-ppp`).

- `pep/pipelines/<name>/`: a uv project of its own, with its own `uv.lock`, ruff rules,
  distribution `pep-<kebab-name>` and package `pep_<name>`. It shares no code with any other pep; it may
  depend on released packages, pts included, from their git tags.
- `orchestration/src/orchestration/dags/<name>/`: an ordinary staging DAG that runs it.
- `pep/docs/<name>/`: its summary, metadata, decision records and `status.toml`.

`pep/tools/` holds pep-tools, the command `pep`: `scaffold`, `status [check | advance]`,
`decisions [check | new]` and `expectations`. It runs on the Python standard library alone; a runtime dependency
fails CI.

## pep and up

**up** is the unified-pipeline packages: pis, pts and datamodels, with pep-tools among
them. They are libraries with strong opinions, maintained for as long as their features
exist; a pep is short-lived code. Dependencies go one way, from a pep to up:

- A pep may depend on an up package from its release tag (`pep scaffold <name> --add-pts`). An
  up package never depends on a pep; a test in `scripts/tests` fails when one does.
- Up changes only for functionality that is reused. A pep that needs something new
  implements it in its own code. The one change a pep brings to up is the config that
  adds its outputs as pis or pts inputs, at hand-off.
- Where code goes depends on how strongly it is maintained. Strongly maintained,
  reusable methods go to up, where every pep can reuse them: the GWAS Catalog methods of
  gentropy (harmonisation, clumping, SuSiE, PICS) belong in pts. Loosely maintained code
  stays in its pep: the ingestion of deCODE or of UKB PPP runs at least once and is
  maintained only when it runs again.

## Commands

From the repository root:

```sh
uv run --frozen --project pep/tools pep scaffold <name> [--add-pts] [--runs-on dataproc|batch|vm]
uv run --frozen --project pep/tools pep status check --base origin/main
uv run --frozen --project pep/tools pep status advance <name> --pr <n> [--pin <tag>]
uv run --frozen --project pep/tools pep decisions check
uv run --frozen --project pep/tools pep decisions new <name> "<title>"
uv run --frozen --project pep/tools pep expectations [--check | --write]
make -C pep dev|test|lint PEP=<name>     # one pep, in its own .venv
make -C pep dev|test|lint                # pep-tools and every pep
make pep-e2e [KEEP=1]                    # the process end to end on a throwaway pep
```

`pep scaffold <name>` writes the three folders, an empty DAG `config.yaml`, a status file at
`verifying`, and the pep's folder in `pipeline.code-workspace`. `--add-pts` adds pts at
its latest release tag; each `--runs-on` adds a working example step on that runner (see the
`pep-run` skill). The DAG folder holds an `.airflowignore`, which keeps Airflow
off the skeleton until `config.yaml` is filled in.

## Ingestion process

Each step ends with a PR. A step that says **Stop** waits until a person merges it, and
the merge is the approval. Each approval PR appends one `[[history]]` entry to
`status.toml` (`phase`, `pr`, `merged`) and sets `phase` to it: open the PR, then run
`pep status advance <name> --pr <n>` with its number and push the change to it.
`--merged <date>` sets the merge day when it differs from today.

| Step | Phase while working | Phase the PR appends |
| ---- | ------------------- | -------------------- |
| 1. Verify | `verifying` | `approved` |
| 2. Develop and test | `approved` | `tested` |
| 3. Production | `tested` | `production` |
| 4. Hand-off | `production` | `integrated` |

1. **Verify.** Run `pep scaffold <name>`. Fetch the publication and the source tables
   with code in the pep. Write a summary and a metadata JSON (tables, row counts,
   columns, versions) in `pep/docs/<name>/`, and a decision record for each judgement
   call about the source, started with `pep decisions new <name> "<title>"`. Append
   `approved` and open a PR. **Stop.**
2. **Develop and test.** On a branch, write the pep's code and its DAG with the `pep-run`
   skill, and run the DAG on the `test` environment at the pushed commit. Write a
   decision record for each judgement call about the data. Report the results against the step-1 metadata in the PR and append
   `tested`. **Stop.** Its merge releases the tested code as `pep-<kebab-name>@v<date>`;
   every merge that changes the pep folder, outside Markdown, cuts such a release.
3. **Production.** Set `pep_ref` of the `prod` environment to that release tag, append
   `production` with the same tag as the pin (`pep status advance <name> --pr <n> --pin <tag>`),
   and open a PR. **Stop.** After the merge, run
   the DAG on prod and report the results and the cost in the PR's issue.
4. **Hand-off.** When a person asks for it, open a PR adding the outputs as pis or pts
   inputs, and append `integrated`.

A **rerun** starts a new cycle at step 2: refresh the pep's lock
(`uvx uv@0.13.13 lock --upgrade` in its folder) and its tests, change the pep on a branch,
test it, and append `tested` after `integrated`. A pep's dependencies move only in a rerun:
Renovate leaves peps alone, as an update would release a pep no one runs. The pep and its DAG stay in the repository.

`pep status check --base <PR base>` enforces these rules:

- the history moves one phase per approval PR, in merge order, and only grows;
- a new status file starts at `verifying`, or at `approved` by its own PR, and a status
  file stays once added;
- the pin is an existing release tag of the pep, set with the first `production` entry
  and changed only with a new one;
- the DAG folder exists, and from `tested` on it holds no `.airflowignore`.

The prod `pep_ref` of the DAG config and the `pin` of the status file are kept equal by
hand.

## Building a pep

Use the `pep-run` skill to write a pep's command line, ship it for Dataproc, Batch or a
VM, wire its DAG and run it on test.

## Decision records

A decision record states one judgement call a pep makes about its data, with the
evidence behind it: which release of the source it ingests, how it maps a column, which
rows it drops and why, which genome build it harmonises to. The records of a pep live in
`pep/docs/<name>/decisions/`, are written in the step that makes the call (verify, or
develop and test), and are approved by that step's PR. `pep decisions check` validates
them.

A record is `NNNN-<kebab-slug>.md`, numbered within the pep: TOML frontmatter between
`+++` lines (`id`, `title`, `status`, `date`, `[scope] paths`, `[[evidence]]` entries of
`id`, `source`, `claim`), then the sections `## Context`, `## Decision` and
`## Consequences`. The body cites each claim as `[<evidence id>]`; an evidence source is
the publication, the source's documentation, or a count or sample of its data. A later
call replaces a record with a new one: the new record lists the old in `supersedes`, and
the old one turns `superseded`, naming the new in `superseded_by`.

## Rules

- A pep holds its own code. Code two peps need is copied, or comes from a released
  package such as pts.
- A pep keeps the ruff and ty pins it was scaffolded with; CI lints and tests a pep only
  when a PR changes its folder.

## Changing the process

The process is written three times: as prose in this guide and the `pep-run` skill, as
behaviour in pep-tools and the pep jobs of `.github/workflows/check.yaml`, and as the
stages of the e2e, `scripts/pep_e2e.py`. A change to one changes the others in the same PR:

- A changed core point runs `pep expectations --write`; the pep-tools tests in
  `pep/tools/tests/test_core.py` check the core points that name code values.
- A change to pep-tools, the pep skills or the pep jobs runs `make pep-e2e` before the PR
  opens. It walks the pep `e2e_demo` through every step in a temporary copy of HEAD, with
  act running the pep jobs after each merge and the DAG run through a stubbed
  `dag.test()`, and needs gh, act and a running Docker. Each stage names the core points it
  exercises; a stage that exercises a new one names it.
