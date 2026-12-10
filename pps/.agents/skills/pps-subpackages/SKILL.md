---
name: pps-subpackages
description: Create or change a pps workspace member (`pps/sources/<name>/`) - its steps, dependencies, tests, settings schema or version.
---

# pps workspace members

A **member** is a package of the uv workspace `pps/`: folder `sources/<name>/`,
distribution `pps-<name>`, import package `pps_<name>`, with its own `pyproject.toml`,
`src/` and `tests/`. **Core** is the root package `pps`: the CLI, the Otter runner, step
resolution, local runs and the tooling. The workspace
has one lockfile, `uv.lock`. The ingestion process is in
[pps/AGENTS.md](../../../AGENTS.md). Run the commands below from the repository root.

## Creating a member

1. From `pps/`, run `uv run --frozen pps scaffold <name> --kind one-time|incremental|shared --engine polars|spark`.
   It writes the member with an example step, its test and its settings schema, relocks
   `uv.lock`, and for a datasource (`one-time`, `incremental`) writes
   `docs/sources/<name>/`. A `shared` member holds code that other members depend on.
2. Install its environment with `make -C pps sync MEMBER=<name>`.

**Done when** `make -C pps test MEMBER=<name>` passes on the example step.

## Steps

A step is a function in `pps_<name>/steps.py` that takes a session and a pydantic settings
model. A task of `pps.yaml` names it `<name>.<function>`. The session belongs to the task
type that runs the step, so the member depends on the member of that task:

- `pps-polars` for a `polars` task, run in-process (Google Batch or local), with
  `pps_polars.session.Session`;
- `pps-spark` for a `pyspark` task, run on Dataproc, with `pps_spark.session.Session`.

`--engine` of the scaffold makes the member depend on `pps-polars` or `pps-spark`, and a
polars member also gets its stage in `pps/Dockerfile`. The example step takes `session: Any`
and writes with `pathlib`, to local paths only: a `gs://` destination becomes a local `gs:/`
folder. Give the step the session type of its engine, and write through polars or fsspec,
which accept `gs://` paths; the member declares the one it imports.

## Dependencies

- A workspace member goes in `dependencies` by name (`"pps-polars"`), and in
  `[tool.uv.sources]` as `pps-polars = { workspace = true }`, with no version constraint.
- Relock from `pps/` with the uv of `Dockerfile`: `uvx uv@0.13.13 lock`.
- A step function imports only from its own member and the members it declares; the DAG
  import checks reject any other step.
- Core imports no pyspark, delta-spark, hail or pandas. Spark code lives in `pps-spark` or
  in a member that depends on it.
- A member run on Google Batch needs a stage in `Dockerfile` named after its folder,
  before the last, unnamed `FROM base`:

  ```dockerfile
  FROM base AS <name>
  RUN uv sync --frozen --no-dev --package pps-<name>
  ```

## Tests and tiers

Tests live in `sources/<name>/tests/` and check the external behaviour of the steps. Each
test belongs to one tier:

- the default unit tier: no JVM, no network;
- `spark`: the test starts a JVM;
- `network`: the test reads the package index (core only).

A real step run against the test environment is a DAG run (`pps-dag-run`), not a test.

There are two entry points:

- `make -C pps test MEMBER=<name>` runs every tier, in the member's own environment, as
  CI does. Leave out `MEMBER` for core.
- `make -C pps test MEMBER=<name> MARKERS='not spark and not network'` runs the default
  tier only. For core, `uv run --frozen pytest` from `pps/` runs it too.

## Settings schema

`sources/<name>/steps.schema.json` holds the JSON Schema of the settings of every step the
member can run. Write it with `make -C pps schema MEMBER=<name>` after any change to a
settings model, and commit it with the code. `make -C pps schema-check MEMBER=<name>`
fails when it is stale; member CI runs it on PRs. Orchestration CI validates a DAG's
`pps.yaml` against the schema at the DAG's pin (`pps-dag-config`).

## Versions

- Merging a PR that changes a member releases it with a date version, `YYYY.M.D` (UTC),
  `.N` for a later release on the same day, tagged `pps-<name>@v<version>`.
  `scripts/pr.py` writes it in CI: the `version` in `pyproject.toml` is otherwise only
  set by hand for a dev build (`pps-dag-run`).
- A member is released when its folder, a member it depends on, its lockfile export or its
  `Dockerfile` stage changed since its last tag. Docs, `.agents/` and Markdown never
  release it.
- A member with a `Dockerfile` stage gets an image at each release, in the Artifact
  Registry repository `pps` of `open-targets-genetics-dev`:
  `europe-west1-docker.pkg.dev/open-targets-genetics-dev/pps/pps-<name>:<version>`.
- Core `pps` follows the rc/final versions of the other packages and is bumped only by
  core changes. A change only to core's tests, `pps/tests/`, releases nothing.

## Checks before a PR

Run, for each changed member:

```sh
make -C pps lint MEMBER=<name>
make -C pps test MEMBER=<name>
make -C pps schema-check MEMBER=<name>
```

**Done when** all three pass.

## Report

End with a report of three items: files changed, commands run (with their results), PR
opened (its URL, or none).
