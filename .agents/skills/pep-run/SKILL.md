---
name: pep-run
description: Use when working with pep (Platform Ephemeral Pipelines): a member in pep/pipelines/, its staging DAG, pep-tools, or make pep-e2e.
---

# pep

## What pep is

pep turns a datasource that needs heavy preprocessing into an input of the unified pipeline.

```
datasource → member (pep) → outputs in GCS → pis input → pts → pos
```

- One pipeline is one **member**: a folder `pep/pipelines/<member>/` and a staging DAG in orchestration.
- A member is short-lived code. It runs at least once and is fixed only when it runs again.

## The three parts

| Part | What it is | Rule |
| --- | --- | --- |
| **member** | The code that ingests one datasource. | Loosely maintained. Holds all its own code; code two members need is copied. |
| **up** | pis, pts, datamodels and pep-tools. | Dependencies flow one way: a member may depend on up, from a release tag. Up never depends on a member. |
| **pep-tools** | The `pep` command, in `pep/tools/`. | Keeps the contract of every member: scaffolds, checks, releases. |

Reusable, strongly maintained methods go to up (e.g. harmonisation in pts). Ingestion code stays in its member.

## The contract

CI checks only these. Everything else is your choice. The full text is in `pep/AGENTS.md`.

- Every member has `facts.md`, `decisions.md` and `status.toml`, in every phase.
- Phases: `due-diligence` → `development` → `test` → `prod`.
  - One phase forward per approved PR.
  - From `prod`, back to any earlier phase.
- From `development` on, the member has a `Makefile` with `dev`, `test` and `lint`. CI runs them.
- After a development PR merges, the agent runs `pep release cut <member>`.
- The `test` and `prod` phases run the member's latest release tag.

## The flow

Each phase ends with a PR. A person approves it by merging.

1. **due-diligence.** Run `pep scaffold <member> --runs-on <runner>`. Investigate the source. Write the facts into `facts.md`. Save collected metadata (from publications, supplements) in `data/` as TSV, CSV, JSON or Parquet.
2. **development.** Write the code and its tests. Run `make -C pep/pipelines/<member> dev test lint`. Move the status: `pep status advance <member> development --pr <n>`. After the merge, run `pep release cut <member>`.
3. **test.** Wire the DAG at the latest release tag. Run it stubbed, then on the test environment. Put the report in the PR. Move the status to `test`.
4. **prod.** Point the prod environment at the same tag. Move the status to `prod`. After the merge, run on prod. Report the results and the cost.
5. **After prod.** Data checks, docs, output promotion and the pis or pts change land in PRs that keep the status at `prod`.

Returning from `prod`:

- a new source release → `due-diligence`;
- a code fix or a lock refresh → `development`;
- a DAG change → `test`.

Log every call you make on the data in `decisions.md`: date, decision, why, evidence.

**Worked example:** `make pep-e2e` runs this whole flow on a throwaway member, `e2e_demo` (`scripts/pep_e2e.py`). Read its stages to see each step as commands.

## Member layout

```
pep/pipelines/<member>/
├── facts.md          # the due diligence: source, publications, data, feasibility
├── decisions.md      # dated log of the calls made on the data, newest last
├── status.toml       # pep = "<member>", phase = "<phase>"
├── readme.md
├── Makefile          # dev, test, lint (CI runs them)
├── pyproject.toml    # distribution pep-<kebab>; with uv.lock and ruff.toml
├── src/pep_<member>/ # the package; __main__.py is the command line
├── test/
├── docs/             # any further docs
├── assets/
├── data/             # small structured data
└── Dockerfile        # Batch or VM; install.sh for Dataproc
```

- `<member>` is snake_case (`ukb_ppp`). Distribution and tags use kebab case (`pep-ukb-ppp`).

## DAG layout

```
orchestration/src/orchestration/dags/<member>/
├── __init__.py       # builds the staging DAG from config.yaml
├── config.yaml       # environments, setup, clusters, steps
└── .airflowignore    # hides the DAG until config.yaml is filled; delete it before test
```

`config.yaml`, in short:

```yaml
env: test
environments:
  test:
    output: gs://<bucket>/test/<timestamp>          # a new, empty folder per run
    scratchpad: {pep_ref: <tag or full SHA>, image: <registry>/pep-<kebab>:<tag>}
  prod: {...}
setup:            # copies (Dataproc) or a build (Batch, VM)
infrastructure:
  clusters: {}    # Dataproc only
steps:            # kind: dataproc | batch | vm
```

## What you can build with

- **Templates.** `pep scaffold <member> --runs-on dataproc|batch|vm` writes a working example step per runner. Replace it with your own.
- **Runners.**

  | Runner | Ships with the member | Setup does |
  | --- | --- | --- |
  | Dataproc | `install.sh` (init action) | copies `install.sh` and the job file from GitHub at `pep_ref` |
  | Batch | `Dockerfile` | builds the image at `pep_ref`, skipped if it exists |
  | VM | `Dockerfile` | same as Batch |

  Dataproc: use image 3.0 (Spark 4.1, Python 3.12). The cluster installs the member at the ref in metadata key `PEP_REF`.
- **Dependencies.** Any package in the member's own lock. Up packages from a release tag (`pep scaffold <member> --add-pts`).
- **Refs and images.**
  - `pep_ref`: the latest release tag in `test` and `prod` (`git tag --list 'pep-<kebab>@v*'`). Before that, any pushed commit by full SHA, quoted in YAML.
  - Image tag: the release's date version, or a commit's short SHA. A tag is built once: new code needs a new tag.
- **Loops.**
  - `make -C pep/pipelines/<member> dev test lint`: what CI runs.
  - Stubbed DAG run, no cloud: `cd orchestration && STUBBED_DAG_FOLDER=<dag folder> STUBBED_DAG_ENV=test uv run --frozen pytest -q tests/test_stubbed_run.py`.
  - Real test run: the `staging-dag-run` skill. Done when every task succeeded and no cluster or VM is left.

## Commands

From the repository root, prefixed with `uv run --frozen --project pep/tools`:

```sh
pep scaffold <member> [--add-pts] [--runs-on dataproc|batch|vm]
pep status check --base origin/main
pep status advance <member> <phase> [--pr <n>]
pep release cut <member>
pep release check <tag>
pep expectations [--check | --write]
```

```sh
make -C pep/pipelines/<member> dev test lint
make pep-e2e [KEEP=1]
```
