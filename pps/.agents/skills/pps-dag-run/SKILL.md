---
name: pps-dag-run
description: Run a pps step locally, build a member dev version, or run a pps staging DAG on test or prod and check its output.
---

# Running a pps DAG

A pps DAG is a staging DAG whose folder has a `pps.yaml` (`pps-dag-config`). Its pps steps
run the member version pinned by `pps_version`: a Dataproc cluster installs the member from
its git tag (init action `install_pps_on_cluster.sh`), and a Google Batch step runs the member image of that tag, from
`europe-west1-docker.pkg.dev/open-targets-genetics-dev/pps/pps-<name>:<version>`. Every pps
step runs in `open-targets-genetics-dev`. The root skill
[`staging-dag-run`](../../../../.agents/skills/staging-dag-run/SKILL.md) covers the generic
parts: logins, quota, running `dag.test()` from a laptop, watching Dataproc jobs and
deleting clusters. This skill adds the pps parts. The ingestion process is in
[pps/AGENTS.md](../../../AGENTS.md).

## Local run

A local run executes one pps step from the member's environment. From the repository root:

```sh
make -C pps sync MEMBER=<name>
cd pps
export PATH="$PWD/sources/<name>/.venv/bin:$PATH"   # Spark workers need the same Python
pps -c ../orchestration/src/orchestration/dags/<dag>/pps.yaml -s <step>
pps -c ../orchestration/src/orchestration/dags/<dag>/pps.yaml -s <step> --env test
```

- Without `--env`, the step runs with the `pps.yaml` defaults (local paths).
- With `--env test`, it runs with the values of the `test` environment of `config.yaml`,
  as on the cluster, and writes under `<env output>/local/<UTC timestamp>`, printed when
  the run starts. GCS access uses the gcloud application default credentials.

**Done when** the run ends without `step <step> failed` and its output exists.

## Dev build

A **dev version** is `<version>.dev<N>` in the member's `pyproject.toml`; its tag is
`pps-<name>@v<version>.dev<N>.<branch>.<sha>`. On a feature branch:

1. From `pps/`, run `uvx uv@0.13.13 version --no-sync --package pps-<name> 0.0.0.dev<N>`.
   Commit `pyproject.toml` and `uv.lock`, and push the branch: the build refuses an
   unpushed commit.
2. From the repository root, run `make -C pps build MEMBER=<name>` and answer `y`. It pushes the tag, and the tag
   workflow checks the member and, for a member with a `Dockerfile` stage, publishes its
   image to the `pps` repository of `open-targets-genetics-dev`.
3. Set `pps_version` of the `test` environment to `0.0.0.dev<N>.<branch>.<sha>`, as the
   tag printed it.

**Done when** the tag workflow run is green
(`gh run list --workflow tag.yaml --limit 5`).

## Running on test or prod

1. Set `env` in `config.yaml` to the environment to run. For a test run, set its `output`
   to a new, empty folder (`pps-dag-config`).
2. Run the DAG as in the root skill, from `orchestration/`.

The labels `pps_package` and `pps_version` find the resources of a run:

```sh
gcloud dataproc clusters list --project open-targets-genetics-dev --region europe-west1 --filter="labels.pps_package=pps-<name>"
gcloud batch jobs list --project open-targets-genetics-dev --location europe-west1 --filter="labels.pps_package=pps-<name>"
gcloud batch jobs describe <job> --project open-targets-genetics-dev --location europe-west1
```

A Batch job that fails names the cause in its `status.statusEvents`; its task logs are in
Cloud Logging under the job's `uid`. A pps step on Dataproc fails as in the root skill.

**Done when** every task ended `success` and no cluster or VM of the run is left.

## Checking the output

1. List the run folder: `gcloud storage ls "<output>/**"`.
2. Read a sample of each dataset with `duckdb` or polars, on a local copy.
3. Compare tables, row counts, columns and versions with the metadata JSON of the
   verify step in `docs/sources/<name>/`.

**Done when** every dataset exists and each difference from the metadata JSON is
explained in the report.

## Report

End with a report of three items: files changed, commands run (with their results), PR
opened (its URL, or none).
