---
name: pep-run
description: Use when working with pep (Platform Ephemeral Pipelines): a member in pep/pipelines/, its staging DAG, pep-tools, or make pep-e2e.
---

# Working on a pep member

What pep is, the contract and the terms: `pep/AGENTS.md`. This skill is how to do the work.

## Per phase

Each phase ends with a PR. A person approves it by merging.

1. **due-diligence**
   - `pep scaffold <member>`.
   - Investigate the datasource. Write what you find in `facts.md`.
   - Save metadata collected from publications or supplements in `data/` as TSV, CSV, JSON or Parquet. Link it from `facts.md`.
2. **development**
   - Write the code in `src/pep_<member>/` and its tests in `test/`.
   - `make -C pep/pipelines/<member> dev test lint` until it passes.
   - Open the PR, then add the move with its number: `pep status advance <member> development --pr <n>`.
   - After the merge: `pep release cut <member>`. It tags the newest merge that changed the member while it was at development, so a fix merged in a second PR is released too; other PRs' commits are left out.
3. **test**
   - Write the staging DAG (see *Writing the DAG*), with `pep_ref` set to the latest release tag.
   - Run it on the test environment.
   - Put the run's report in the PR. `pep status advance <member> test --pr <n>`.
   - A fix found in the test run, or a release forgotten: move back to `development`, fix it, cut a new release.
4. **prod**
   - In the DAG config, set `env: prod`, the prod `pep_ref` and `image` to the same release as test, and the prod `output` to a new, empty folder.
   - `pep status advance <member> prod --pr <n>`.
   - After the merge, run on prod. Report the results and the cost.
5. **After prod:** data checks, docs, output promotion and the pis or pts change, in PRs that keep the status at `prod`.

In every phase, log each call you make on the data in `decisions.md`:

```markdown
## 2026-12-11 Ingest release 131650
Decision: <what>.
Why: <reason>, citing <a link, a count, a sample, or facts.md>.
```

Worked example: `make pep-e2e` runs every phase on a throwaway member, `e2e_demo` (`scripts/pep_e2e.py`).

## Member layout

```
pep/pipelines/<member>/
├── facts.md
├── decisions.md
├── status.toml       # member = "<member>", phase = "<phase>"
├── readme.md
├── Makefile          # dev, test, lint
├── pyproject.toml    # with uv.lock and ruff.toml
├── src/pep_<member>/ # __main__.py is the command line
├── test/
├── docs/
├── assets/
├── data/
└── Dockerfile        # or install.sh: what the runner needs, added by you
```

The scaffold writes all but the last line.

## Writing the DAG

```
orchestration/src/orchestration/dags/<member>/
├── __init__.py       # builds the staging DAG from config.yaml
└── config.yaml       # environments, setup, clusters, steps
```

The scaffold writes no DAG. Copy the shape of an existing one:

- `orchestration/src/orchestration/dags/bigbrain_ingestion/`: Dataproc and VM steps, a script copied in setup. Copy its `__init__.py` as is.
- `orchestration/src/orchestration/models/staging_dag/`: the config schema.

`config.yaml` in short:

```yaml
env: test
environments:
  test:
    output: gs://<bucket>/test/<timestamp>   # a new, empty folder per run
    scratchpad: {pep_ref: <tag or full SHA>, image: <registry>/pep-<kebab>:<tag>}
  prod: {...}
setup: []         # copies from the repo, or image builds
infrastructure:
  clusters: {}    # Dataproc only
steps: {}         # kind: dataproc | batch | vm
```

### Getting the member onto a runner

Both are `setup` entries.

- **Copy a script from the repo** (Dataproc). Put `install.sh` in the member:

  ```yaml
  setup:
    - from: https://raw.githubusercontent.com/opentargets/pipeline/{{pep_ref}}/pep/pipelines/<member>/install.sh
      to: '{{output}}/bin/install.sh'
  ```

  - Use it as the cluster's init action (`init_actions_uris`).
  - Pass the ref in cluster `metadata`, e.g. `PEP_REF: '{{pep_ref}}'`, so the script installs the member at it.
  - Copy the job's main file the same way.
  - Use Dataproc image 3.0 (Spark 4.1, Python 3.12).
- **Build an image** (Batch, VM). Put a `Dockerfile` in the member:

  ```yaml
  setup:
    - build:
        ref: '{{pep_ref}}'
        folder: pep/pipelines/<member>
        image: '{{image}}'
  ```

  - Cloud Build builds it at the ref, and skips it when the image exists.
  - Batch and VM steps run `{{image}}`.
  - Install git in the image when the lock pins git sources, as an up package does: `uv sync` fetches them.
  - Sync the runtime dependencies only: `uv sync --frozen --no-default-groups`.

Example of both, with a step on each runner: `scripts/tests/fixtures/e2e_demo/` (member code) and `scripts/tests/fixtures/e2e_demo_dag/` (its DAG). Copy their shape; they are test fixtures.

### Refs and images

| When | `pep_ref` | Image tag |
| --- | --- | --- |
| Before `test` | a pushed commit, full SHA, quoted | its short SHA |
| `test` and `prod` | the latest release tag, `pep release latest <member>` | the tag's date version |

- The image is named after the member, `pep-<kebab>`; the build refuses an image that does not name its ref.
- An image tag is built once: new code needs a new commit or release.
- CI checks that a member at `test` or `prod` runs its latest release in that environment. It reads the `pep_ref` key of `environments: <env>: scratchpad:`, written one key per line with two-space indents, as above.

## Environment and dependencies

Work inside the member folder, in its own environment, with the uv the repository pins (the
`uv_build` lower bound in `pep/tools/pyproject.toml`, today 0.13.13):

```sh
cd pep/pipelines/<member>
make dev                                   # uv sync: the member's own .venv
uvx uv@0.13.13 add polars                  # a package, into the member's lock
uvx uv@0.13.13 add "pts @ git+https://github.com/opentargets/pipeline@pts%40v<version>#subdirectory=pts"   # an up package
uv run python -m pep_<member> --help
```

## Test loops

- `make -C pep/pipelines/<member> dev test lint`: what CI runs.
- The DAG loads: `cd orchestration && uv run --frozen pytest -q tests/test_dag_validation.py`.
- Real test run: the `staging-dag-run` skill. Done when every task succeeded and no cluster or VM is left.

## Commands

From the repository root, prefixed with `uv run --frozen --project pep/tools`:

```sh
pep scaffold <member> [--add-pts]
pep status check --base origin/main
pep status advance <member> <phase> [--pr <n>]
pep release cut <member>
pep release latest <member>
pep release check <tag>
pep expectations [--check | --write]
```

```sh
make -C pep/pipelines/<member> dev test lint
make pep-e2e [KEEP=1]
```
