# pep

pep (Platform Ephemeral Pipelines) holds the pipelines that ingest and harmonise
datasources needing heavy preprocessing before they become pis or pts inputs. Agents
build and run them; people approve each step by merging a PR. Terms are defined in
[GLOSSARY.md](GLOSSARY.md), and the design decisions in [docs/decisions/](docs/decisions/).

A **pep** is one pipeline, in three folders named after it. Its name, `<name>`, is
snake_case (`ukb_ppp`); its distribution and release tags use the kebab-case spelling,
`pep-<kebab-name>` (`pep-ukb-ppp`).

- `pep/pipelines/<name>/`: a uv project of its own, with its own `uv.lock`, ruff rules,
  distribution `pep-<kebab-name>` and package `pep_<name>`. It shares no code with any other pep; it may
  depend on released packages, pts included, from their git tags.
- `orchestration/src/orchestration/dags/<name>/`: an ordinary staging DAG that runs it.
- `pep/docs/<name>/`: its summary, metadata, decision records and `status.toml`.

`pep/tools/` holds pep-tools, the command `pep`: `scaffold`, `status [check]` and
`decisions check`. It runs on the Python standard library alone; a runtime dependency
fails CI.

## pep and up

**up** is the unified-pipeline packages: pis, pts and datamodels, with pep-tools among
them. They are libraries with strong opinions, maintained for as long as their features
exist; a pep is short-lived code. Dependencies go one way, from a pep to up
([decision 0009](docs/decisions/0009-dependencies-go-from-pep-to-up.md)):

- A pep may depend on an up package from its release tag (`pep scaffold --add-pts`). An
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
uv run --frozen --project pep/tools pep scaffold <name> [--add-pts]
uv run --frozen --project pep/tools pep status check --base origin/main
uv run --frozen --project pep/tools pep decisions check
make -C pep dev|test|lint PEP=<name>     # one pep, in its own .venv
make -C pep dev|test|lint                # pep-tools and every pep
```

`pep scaffold` writes the three folders, an empty DAG `config.yaml`, a status file at
`verifying`, and the pep's folder in `pipeline.code-workspace`. `--add-pts` adds pts at
its latest release tag. The DAG folder holds an `.airflowignore`, which keeps Airflow
off the skeleton until `config.yaml` is filled in.

## Ingestion process

Each step ends with a PR. A step that says **Stop** waits until a person merges it, and
the merge is the approval. Each approval PR appends one `[[history]]` entry to
`status.toml` (`phase`, `pr`, `merged`) and sets `phase` to it.

| Step | Phase while working | Phase the PR appends |
| ---- | ------------------- | -------------------- |
| 1. Verify | `verifying` | `approved` |
| 2. Develop and test | `approved` | `tested` |
| 3. Production | `tested` | `production` |
| 4. Hand-off | `production` | `integrated` |

1. **Verify.** Run `pep scaffold <name>`. Fetch the publication and the source tables
   with code in the pep. Write a summary and a metadata JSON (tables, row counts,
   columns, versions) in `pep/docs/<name>/`. Append `approved` and open a PR. **Stop.**
2. **Develop and test.** On a branch, write the pep's code and its DAG (below), push the
   branch, and run the DAG on the `test` environment at the pushed commit. Delete the
   `.airflowignore`. Report the results against the step-1 metadata in the PR and append
   `tested`. **Stop.** Its merge releases the tested code as `pep-<kebab-name>@v<date>`;
   every merge that changes the pep folder, outside Markdown, cuts such a release.
3. **Production.** Set `pep_ref` of the `prod` environment and `pin` in `status.toml` to
   that release tag, the same in both, append `production`, and open a PR. **Stop.** After the merge, run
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

A pep's DAG is a staging DAG whose steps carry raw commands. Three examples run on test:
[smoke_dataproc](pipelines/smoke_dataproc), [smoke_batch](pipelines/smoke_batch) and
[smoke_vm](pipelines/smoke_vm), with their DAG folders of the same names.

- **On Dataproc.** The pep ships an init action (`install.sh`) that installs it, at the
  ref in the cluster metadata key `PEP_REF`, into the Python PySpark jobs run under; its
  job is a Python file of the pep. The DAG's `setup` copies both from
  `https://raw.githubusercontent.com/opentargets/pipeline/{{pep_ref}}/pep/pipelines/<name>/…`
  into the run's `bin/`.
- **On Batch or a VM.** The pep ships a `Dockerfile` in its folder, the build context.
  The DAG's `setup` builds it before the steps and skips the build when the image exists:

  ```yaml
  setup:
    - build:
        ref: '{{pep_ref}}'
        folder: pep/pipelines/<name>
        image: '{{image}}' # europe-west1-docker.pkg.dev/open-targets-genetics-dev/pep/pep-<kebab-name>:<tag>
  ```

  The build is a Cloud Build task, deferred while it runs. The step names the same
  `{{image}}`, a scratchpad value of each environment. A VM step runs its `command` in the
  image as the container's command. A Batch runnable runs `/bin/bash` with its
  `inline_commands`, e.g. `[-c, 'python -m pep_<name> --output {{output}}/output']`.

`pep_ref` is a full 40-character commit SHA, quoted in YAML (an all-digit SHA is read as
a number), or a release tag. A Docker tag holds no `@`, so the tag of `image` is the
short SHA on test and the date version on prod. Each test run writes to a new, empty `output`
folder ending in `date -u +%Y%m%dT%H%M%S`. Run a DAG as the `staging-dag-run` skill
describes.

## Rules

- A pep holds its own code. Code two peps need is copied, or comes from a released
  package such as pts.
- A pep keeps the ruff and ty pins it was scaffolded with; CI lints and tests a pep only
  when a PR changes its folder.
- Decisions about pep are records in `docs/decisions/`; those of one pep are in
  `pep/docs/<name>/decisions/`. Replace an accepted record with a new one that
  supersedes it.
