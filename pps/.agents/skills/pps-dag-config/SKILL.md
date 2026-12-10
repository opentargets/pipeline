---
name: pps-dag-config
description: Write or change the DAG folder of a pps staging DAG - `config.yaml` and `pps.yaml`, step linking, `pps_version` pins, labels and the import checks.
---

# pps DAG configuration

A **pps DAG folder** is `orchestration/src/orchestration/dags/<dag>/` with three files:

- `__init__.py` builds the DAG; copy it from `pps_smoke/` and change its docstring.
- `config.yaml` holds the infrastructure, read by `StagingDagConfig`: environments,
  clusters and the steps with where they run.
- `pps.yaml` holds the Otter config of the pps steps: `package`, scratchpad defaults and
  steps.

`pps_smoke/` (a `pyspark` step on Dataproc) and `pps_smoke_batch/` (a `polars` step on
Google Batch) are working examples. The ingestion process is in
[pps/AGENTS.md](../../../AGENTS.md).

## config.yaml

- `env` names the environment a run uses. Each `environments.<env>` has `input` (named
  input roots), `output` (the run folder) and `scratchpad`, which holds the pin
  `pps_version`.
- Each environment writes under its own output root, in a new run folder named with
  `date -u +%Y%m%dT%H%M%S`. The smoke DAGs use `gs://ot_orchestration/test/<dag>/test/`
  as the `test` root; a datasource sets its own `test` and `prod` roots.
- `infrastructure.clusters.<name>` defines the Dataproc clusters.
- `steps.<name>` has `kind` (`dataproc`, `batch` or `vm`), `definition` and `depends_on`.
- Placeholders are `{{name}}` (e.g. `{{output}}`), filled by the DAG builder.

## pps.yaml

```yaml
package: pps-<name>
scratchpad:
  output: work/<dag>        # default for local runs
steps:
  <step>:
    - name: polars <description>   # the task type comes first: polars or pyspark
      step: <name>.<function>
      settings:
        destination: ${output}/output/<dataset>
```

Placeholders are `${name}` or `$name`. Every placeholder has a default in `scratchpad`.

## Linking

A step of `config.yaml` whose name is a step of `pps.yaml` runs that pps step. Its
`definition` holds only where it runs:

- `kind: dataproc`: `cluster`, a cluster in `open-targets-genetics-dev` (no `project_id`,
  or that project). The cluster runs the init action `install_pps_on_cluster.sh` first,
  which installs the member from the metadata keys `PPS_PACKAGE_REF` (its tag) and
  `PPS_MEMBER`;
- `kind: batch`: `instance_resource_spec` (required), and any of `instance`,
  `service_account_email`, `service_account_scopes`, `max_run_duration`,
  `max_retry_count`, `exit_codes`. The member needs its `Dockerfile` stage
  (`pps-subpackages`). The job runs `pps -s <step> -c /mnt/disks/pps/<step>.yaml` in the
  member image, with the folder of the one-step configs of the run mounted read-only at
  /mnt/disks/pps, a writable mount point on the Container-Optimized OS of Batch VMs.

Every other step of `config.yaml` has its own definition (`main`/`args`, `index`/`job`,
`image`/`command`).

At run time the environment becomes scratchpad keys over the `pps.yaml` defaults:
`input.<name>` for each input root, `output`, and each `scratchpad` key as it is, every
value a string. A key only in the environment is passed through.

## Pins

`pps_version` in each environment pins the member version the DAG runs: a released date
version, or a dev version (`<version>.<branch>.<sha>`, from `pps-dag-run`) while
developing. CI validates the `pps.yaml` of a changed DAG folder against
`steps.schema.json` at the tag `pps-<name>@v<pps_version>` of every environment, `prod`
included, so each pin names an existing tag holding `steps.schema.json`. The check closes
the schema: it rejects a settings key that the step's settings model does not declare, as a
renamed or removed setting. This is stricter than a run, where pydantic ignores the key. Until the
production run, pin `prod` to the same dev or date version as `test`. From the
`production` phase on, the `prod` pin equals `pin` in the status file.

## Labels

The DAG builder sets `staging_env` on every resource of a staging DAG, and `pps_package`
and `pps_version` on each Dataproc job and Batch job of a pps step. A cluster carries the
pps labels only when every step on it is a pps step. `config.yaml` sets none of them.

## Checks

Parsing the DAG fails, naming the DAG, the step and the rule, when:

- a step is in `pps.yaml` and also has its own definition;
- a step is neither in `pps.yaml` nor defined itself;
- a step of `pps.yaml` is used by no step of `config.yaml`;
- `package` is no workspace member, or a step function lies outside it and its workspace
  dependencies;
- a `${…}` has no value after the merge, or no default in the `pps.yaml` scratchpad;
- `pps.yaml` contains `{{`, or `config.yaml` contains `${`;
- the selected environment has no `pps_version`;
- a `batch` pps step runs a member with no `Dockerfile` stage;
- a pps step runs outside `open-targets-genetics-dev`: a `dataproc` pps step on a cluster
  with another `project_id`, or a `batch` pps step whose definition names `project_id` or
  `project`. The cluster model already restricts every staging cluster, pps or not, to
  `open-targets-genetics-dev`; this check adds an error naming the pps step. A Batch job
  runs in `open-targets-genetics-dev` already.

Run the checks from `orchestration/`, after `make dev-orchestration` from the repository
root (pytest is in the `test` group):

```sh
uv run --frozen python -c "from orchestration.dags.<dag> import dag; print(dag.dag_id, sorted(dag.task_ids))"
uv run --frozen pytest tests/test_dag_validation.py -q
git fetch --tags
uv run --frozen --all-groups python -m orchestration.utils.pps_pins src/orchestration/dags/<dag>
```

**Done when** the DAG imports, `test_dag_validation.py` passes and `pps_pins` reports the
DAG valid at its pins.

## Report

End with a report of three items: files changed, commands run (with their results), PR
opened (its URL, or none).
