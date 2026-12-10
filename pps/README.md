# PPS — Open Targets Pre-Pipeline Stage

This is the part of the Open Targets Data Pipeline that ingests and harmonises the
datasources which need heavy preprocessing (deCODE, eQTL Catalogue, FinnGen, UKB-PPP,
GWAS Catalog, …) before they become inputs to a run of the pipeline.


## Summary

This application uses the [Otter](http://github.com/opentargets/otter) library to
define the steps of the staging pipeline.

PPS is a uv workspace. Core (the runner, step resolution and transfer I/O) lives in
`src/pps/`, and each member in `sources/<name>/` as package `pps-<name>`, e.g. the
Spark session and pyspark task in `sources/spark/`. `make test MEMBER=<name>` and
`make lint MEMBER=<name>` check one member in its own environment (no `MEMBER` for core).

A member's `steps.schema.json` holds the JSON Schema of the settings of every step it
can run, its own and those of its workspace dependencies. Commit it with the code:
`make schema MEMBER=<name>` writes it, and member CI fails when it is stale. Orchestration
CI validates each DAG's `pps.yaml` against the schema at the DAG's pin.

`uv run pps scaffold <name> --kind one-time|incremental|shared` creates the member
`sources/<name>/` with an example step, its test and its schema, and relocks the
workspace. A datasource also gets `docs/sources/<name>/`: `status.yaml` in phase
`verifying` and an empty `decisions/` folder. The DAG folder comes later, once the member
has a released version to pin: the pin check reads the schema from that version's tag.

`status.yaml` records the kind, phase, member, DAG, production pin and approval history of
a datasource. `uv run pps status` lists every datasource; `uv run pps status check
--base origin/main` fails on a skipped or backward phase, a rewritten history, or a
production pin that differs from the DAG's prod `pps_version`. CI runs it when a PR
changes `docs/sources/`.


## Running

PPS uses [UV](https://docs.astral.sh/uv/) as its package manager. It is compatible
with PIP, so you can also fall back to it if you feel more comfortable.


```sh
uv run pps -h
```

A staging DAG's pps step runs locally from the member's environment, with the
`pps.yaml` defaults, or with `--env <name>`, the values of that environment of the
sibling `config.yaml`, flattened and merged as in the config uploaded to Dataproc:

```sh
make sync MEMBER=smoke_spark
PATH="$PWD/sources/smoke_spark/.venv/bin:$PATH"  # the Spark workers need the same Python
pps -c ../orchestration/src/orchestration/dags/pps_smoke/pps.yaml -s smoke
pps -c ../orchestration/src/orchestration/dags/pps_smoke/pps.yaml -s smoke --env test
```

With `--env`, `output` becomes `<env output>/local/<UTC timestamp>`, printed when the
run starts, so a local run never overwrites the output of a DAG run. A Session that
starts its own JVM adds the GCS connector, with your gcloud application default
credentials unless `GCS_AUTH_TYPE` is set.

> [!TIP]
> You can also use PPS with [Make](https://www.gnu.org/software/make/). Always name a
> target: running `make` without one runs `build`, which creates and pushes a tag.


### Running with Docker

You can also launch PPS with Docker:
```sh
docker run ghcr.io/opentargets/pps:latest -h
```

To build your own Docker image, run the following command from this `pps/` folder,
the build context the tag workflow uses:

```sh
docker build -t pps .
```

The Dockerfile holds core in its `base` stage and, for each member run in a container
(a Google Batch step), a stage named after the member folder that installs only that
member on core:

```sh
docker build --target smoke_polars -t pps-smoke-polars .
```

The tag workflow publishes a member image to the Artifact Registry repository `pps` of
`open-targets-genetics-dev`, as
`europe-west1-docker.pkg.dev/open-targets-genetics-dev/pps/pps-<name>:<version>`. Every pps
step, on Dataproc or Batch, runs in `open-targets-genetics-dev`, and a staging DAG whose pps
step runs in another project fails to import.


## Development

> [!IMPORTANT]
> Remember to run `make dev` in the root of the repository before starting development.
> This will set up a pre-commit checks and install dependencies.

> [!TIP]
> Take a look at the [Otter docs](https://opentargets.github.io/otter), it is a
> very helpful guide when developing new tasks.


## Copyright

Copyright 2014-2026 EMBL - European Bioinformatics Institute, Genentech, GSK,
MSD, Pfizer, Sanofi and Wellcome Sanger Institute

This software was developed as part of the Open Targets project. For more
information please see: http://www.opentargets.org

Licensed under the Apache License, Version 2.0 (the "License"); you may not use
this file except in compliance with the License. You may obtain a copy of the
License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
