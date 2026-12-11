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

1. **due-diligence.** Run `pep scaffold <member>`. Investigate the source. Write the facts into `facts.md`. Save collected metadata (from publications, supplements) in `data/` as TSV, CSV, JSON or Parquet.
2. **development.** Write the code and its tests. Run `make -C pep/pipelines/<member> dev test lint`. Move the status: `pep status advance <member> development --pr <n>`. After the merge, run `pep release cut <member>`.
3. **test.** Write the staging DAG (see *DAG layout*) at the latest release tag. Run it stubbed, then on the test environment. Put the report in the PR. Move the status to `test`.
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
└── Dockerfile        # or setup.sh: what the runner needs, added by you
```

- `<member>` is snake_case (`ukb_ppp`). Distribution and tags use kebab case (`pep-ukb-ppp`).

## DAG layout

```
orchestration/src/orchestration/dags/<member>/
├── __init__.py       # builds the staging DAG from config.yaml
└── config.yaml       # environments, setup, clusters, steps
```

You write the DAG. The scaffold does not. Follow an existing staging DAG:

- `orchestration/src/orchestration/dags/bigbrain_ingestion/`: Dataproc and VM steps, an install script copied in setup. Its `__init__.py` is the module to copy.
- `orchestration/src/orchestration/models/staging_dag/`: the config schema (setup, clusters, steps of each kind).

`config.yaml`, in short:

```yaml
env: test
environments:
  test:
    output: gs://<bucket>/test/<timestamp>          # a new, empty folder per run
    scratchpad: {pep_ref: <tag or full SHA>, image: <registry>/pep-<kebab>:<tag>}
  prod: {...}
setup:            # copy files from the repo, or build an image
infrastructure:
  clusters: {}    # Dataproc only
steps:            # kind: dataproc | batch | vm
```

## What you can build with

- **Two ways to get the member onto a runner**, both set up in the DAG's `setup`:
  - **Copy a script from the repo.** Put a `setup.sh` (or `install.sh`) in the member. A setup copy entry fetches it at the ref:

    ```yaml
    setup:
      - from: https://raw.githubusercontent.com/opentargets/pipeline/{{pep_ref}}/pep/pipelines/<member>/setup.sh
        to: '{{output}}/bin/setup.sh'
    ```

    On Dataproc it is the cluster's init action (`init_actions_uris`). Pass the ref in cluster `metadata` (e.g. `PEP_REF: '{{pep_ref}}'`) so the script installs the member at it. Copy the job's main file the same way. Use image 3.0 (Spark 4.1, Python 3.12).
  - **Build an image.** Put a `Dockerfile` in the member. A setup build entry builds it with Cloud Build at the ref, and skips it when the image exists:

    ```yaml
    setup:
      - build:
          ref: '{{pep_ref}}'
          folder: pep/pipelines/<member>
          image: '{{image}}'
    ```

    Batch and VM steps run that `{{image}}`.
- **Dependencies.** Any package in the member's own lock. Up packages from a release tag (`pep scaffold <member> --add-pts`).
- **Worked example.** `scripts/tests/fixtures/e2e_demo/` (member code with `install.sh` and a `Dockerfile`) and `orchestration/tests/fixtures/pep_dag/e2e_demo/` (its DAG, a step on Dataproc, Batch and a VM). These are test fixtures, not templates.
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
pep scaffold <member> [--add-pts]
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
