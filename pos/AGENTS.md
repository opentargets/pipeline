## pos

`pos` (Platform Output Support, the Pipeline Output Stage) loads the release datasets
the pipeline wrote into the Platform's backends (OpenSearch, ClickHouse, BigQuery) and
publishes the release (GCS, FTP, AWS, tarballs, Croissant). It is a bare
[Otter](https://opentargets.github.io/otter) application, like `pis` and `pts`:
`src/pos/core.py` builds a `Runner` and registers `pos.tasks`; `config/config.yaml`
declares the steps.

It runs from an image (`pos/Dockerfile`, built from the repo root) and talks to
ClickHouse and OpenSearch over `localhost`. It starts no servers and creates no
infrastructure.

## Running

```sh
pos -s <step> -r <release_uri> -w <work> -p <pool>   # -l <level> optional
cd pos && uv run pos -s <step> -r <release_uri> -w ../work
cd pos && uv run --frozen pytest -rxs
cd pos && uv run --frozen ruff check . && uv run --frozen ty check
```

`release_uri` names the run: its last segment must be `<product>-YYMM-N[-suffix]`
(`gs://.../platform-2612-3`; `parse_release_uri` also takes a local path, for tests,
but otter's `-r` needs a scheme and host). `pos.run` derives product,
release, `database_namespace` and the product's fixed values (buckets, BigQuery
datasets, the Hugging Face repo) from it. A task with `products: [...]` runs only for those products.

## Steps

| Step | Does | Needs |
| --- | --- | --- |
| `backend_clickhouse` | syncs `view/` to the work dir, creates and loads the ClickHouse database | ClickHouse `:8123` on an empty disk: it fails if the database has tables |
| `backend_opensearch` | syncs `output/` and `search/` to the work dir, writes `croissant.json` to `release_uri`, creates and loads the OpenSearch indices | OpenSearch `:9200` on an empty disk: it fails if an index exists; a complete `output/` (every dataset another dataset references must be present, or croissant generation fails) |
| `tarballs` | streams `/mnt/clickhouse` and `/mnt/opensearch` through tar, pigz and `rclone rcat` to `<release_uri>/disk_images/<x>.tgz.partial`, moved to `<x>.tgz` once every stage exited 0; on a failure it deletes the `.partial` and leaves an earlier `<x>.tgz` as it was (`rcat` commits whatever it got at EOF) | the two disks, restored from snapshots |
| `bigquery` | loads every modelled output into `platform_staging`, then swaps each table into `platform` (Platform only) | BigQuery access |
| `gcs_sync` | `rclone sync` of `<release_uri>` to `<release_gcs_bucket>/<release>/`, except `view/` and `*.partial`: the release folder ends up holding the run, so the files an earlier publish of the release left that the run lacks are deleted (`max_delete` 5000, then it fails). Nothing else writes there but `publish_manifest`'s `manifest.json`, which every run also holds | |
| `aws_sync` | `rclone sync` to S3 of only what `config/aws_sync.txt` lists: `croissant.json`, `output/`, `manifest.json` and `release_data_integrity*`; no `view/`, `search/`, `disk_images/` or anything else (Platform only) | `AWS_SHARED_CREDENTIALS_FILE` |
| `ftp_sync` | manual, from a workstation: `uv run pos -s ftp_sync -r <release_uri>`; over SSH to the EBI cluster, where `gcloud` runs; leaves out `view/` and `excluded/` (Platform only) | SSH key for `$USER` (unset in a container, so paramiko would log in as root) |
| `huggingface` | after `gcs_sync` and `aws_sync`: publishes the run's L2G model to `opentargets/locus_to_gene`: a version branch, checked, then `main` and a release tag (Platform only; see Hugging Face) | `HF_TOKEN` or `HF_TOKEN_PATH`: the bot token with write access to the repo |
| `publish_manifest` | last, after every other step: copies `<release_uri>/manifest.json` to the release bucket and S3 (S3 Platform only) | `AWS_SHARED_CREDENTIALS_FILE` |
| `scratch_cleanup` | scratch mode only: drops the scratch BigQuery datasets (Platform only; for PPP it does nothing and exits 0) | BigQuery access |

- `backend_opensearch` writes nothing to the release buckets besides `croissant.json`.
- Every rclone call goes through `pos.rclone` (`copy`, `sync`, `copyto`, `moveto`, `deletefile`, `rcat_command`), the only place that
  knows rclone's flags, `config/rclone.conf` and its remote syntax. Tasks and `config.yaml` pass plain `gs://`
  or `s3://` URIs, or local paths; `tests/test_rclone.py` pins the command lines.
- The two backend steps are independent, each needs only its own server: run them on separate VMs or one after the other on one.
- `bigquery` tables are the `ot_datamodels` datasets whose model lists the run's product (`products`); each must
  have a `*.parquet` directly under `<release_uri>/output/<name>/`, and an output of a dataset the product does not
  publish fails the step too, both before anything is loaded. A folder with no model is left out with a WARNING.
  It leaves prod untouched if any staging load fails or is empty. The swap copies `ot_release` only after every
  data table's copy succeeded, then drops prod tables it did not publish (retired datasets). Rerun it after a
  failed swap: staging stays complete, and prod `ot_release` still names the previous release.
- The ClickHouse tables are declared on the served view models (ClickHouse landing tables, below), and the
  OpenSearch indices on the search models (OpenSearch indices, below).
  `config/clickhouse/` holds the server config (`config.d/`, `users.d/`) and nothing else;
  `config/opensearch/` the index mappings and settings.

## OpenSearch indices

Every model in `ot_datamodels.search` declares `opensearch = Indexed(mappings=...)`: one index named after its
`dataset_name`, prefixed with `database_namespace`, loaded from the JSON lines pts writes to
`search/<dataset_name>` and created from `config/opensearch/<mappings>.json` (`pos.opensearch_indices`).
Croissant's metadata is pos's own: one document with `_id` `croissant` in the `downloads` index.
`open_search_load_indices` generates one `open_search_load` per index of the product, between
`open_search_prepare` (refuses a cluster holding any of them, turns query insights off) and `open_search_finish`.
`pos.opensearch_load.load_index(client, index, prefix, files)` is the whole load, from one read of the mappings file:
it creates the index with `refresh_interval` -1 (failing if it exists), bulk-loads the files, puts the file's own
`refresh_interval` back (none: the server default) and refreshes; the task only finds the files and connects.
`THREAD_COUNT` (4) threads each take the next `CHUNK_SIZE` (2000) documents and send them as one bulk request. The
first failed request stops the load: no thread takes another chunk, so at most the `THREAD_COUNT - 1` chunks other
threads had already taken are sent after it. A request with a document the server rejects logs its first
`LOGGED_FAILURES` (10) failures with the server's reason, and `OpenSearchLoadError` gives that request's failure
count, the index and the first reason. A request that fails as a whole raises `OpenSearchLoadError` naming the
index. Either way the index keeps refresh off.

## ClickHouse landing tables

Every ClickHouse table is built from a landing table with an `ot_datamodels` model
(`discover_models()`: the outputs and the `view/` models in `ot_datamodels.views`):
`clickhouse_load` builds the landing table from the model at load time, loads it, builds the served tables and
dictionaries from it, then drops it. `pos.clickhouse_ddl.load_sql(model)` is that whole sequence as SQL (the only
place that branches on the engine), and `pos.clickhouse_serving.load_view(client, model, files)` runs it; the task
only finds the files and connects.

**Served views** are declared on their models, and every ClickHouse table is one. A view model with
`clickhouse = Serving(...)` (`ot_datamodels.serving`) is one served table named after its `dataset_name`, built
from the whole view: `Serving` holds only the engine (`rocksdb` or `mergetree`), a MergeTree's `order_by`,
the dictionaries built from the table (`ClickHouseDictionary`, which reads the view's own table) and
`low_cardinality`, the string primitives served as `LowCardinality(String)` by `spec.walk` path (`columns()` fails
on a path that is not a string primitive of the view). pos parses no type string: a primitive's landing type is
its dtype's (a `Float32` is served as `Float32`, a polars Enum as `Enum8`), LowCardinality where declared; an
integer `Literal` is an `Enum8` labelled by its values; another integer's type comes from its bounds: unsigned when
`ge >= 0` (or the dtype is unsigned), and the narrowest width holding `ge` and `le`, else the dtype's width.
Everything else is derived (`pos.clickhouse_ddl`, `served_views()`): the input folder `view/<dataset_name>`, the
landing table `<dataset_name>_log`, the RocksDB key (the model's one `PrimaryKey`) and the products (the model's).
Every view model has a `Serving` (datamodels `tests/test_serving.py`); an output model with `clickhouse` set
fails `served_views()`. A table cut from another (rows filtered, columns chosen) is a view pts writes, with
`copy_view` and `drop_nulls` (the evidence index views, the clinical splits); pos never filters. Evidence is one
table per source (`evidence_<source>_view` and its index views, `datamodels` `views/evidence_views.py`): nothing
builds a union, and the API chooses tables from the datasource ids.

A load drops and creates the landing table, inserts the parquet files (on an error it truncates and inserts
them all once more), checks a RocksDB key is unique in the landing table, builds the table (`allow_nullable_key`
when an `order_by` column is nullable, `OPTIMIZE FINAL` on a MergeTree) and its dictionaries, then drops the
landing table. A view with no parquet fails its load, and so does a parquet without one of the view's columns
(`INSERT_SETTINGS` sets `input_format_parquet_allow_missing_columns` to 0; ClickHouse's default 1 would load it as
the type's default). pts writes every column: each `view/` writer validates against its model (`@writes`, or
`copy_view`'s `validate`), and no view model has an optional column. `load_view` raises `ClickhouseLoadError` naming the view, the
file and the generated landing table when the retry fails too.

**Load order** (`config/config.yaml`): `clickhouse_load_views load served views` appends one `clickhouse_load
clickhouse load <dataset_name>` per served view whose model lists the run's product, so a PPP-only view
(`association_timeseries_view`, `otar_view`, the `encore`, `ot_crispr` and `ot_crispr_validation` evidence views)
loads for PPP alone (`test_the_served_views_each_product_loads` pins both lists). No load is written by hand.
Platform loads 83 served views and PPP 91 (`test_every_clickhouse_load_builds_with_the_product`). A RocksDB table
is filled in `ROCKSDB_BUCKETS` (16) inserts, one per `cityHash64(key) % 16` bucket: a single insert of
colocalisation or europepmc needs more than 55 GiB, and 16 buckets bound the largest to about 31 GiB. Every landing table is dropped after its load
(`test_serving_sql`).

Print the generated DDL:

```sh
cd pos && uv run pos-ddl disease_view
cd pos && uv run pos-ddl evidence_eva_view
cd pos && uv run pos-ddl --all --product ppp
```

## Hugging Face

The `huggingface` step publishes the L2G model of a Platform run to the Hub repo
`huggingface_repo`, on its branch `huggingface_base_branch` (both Platform values in
`PRODUCTS`); PPP models are not published. Its one task,
`huggingface_publish`, works in phases; each is a module of `pos.huggingface`:

1. **Build** (`Bundle.build`) copies the run files named in `files:` (a path without a suffix is a
   directory holding one parquet file) and renders `config.json`, `requirements.txt` and the card
   with the renderer the model's asset names (`renderers/l2g.py`). It fails before any Hub call when
   an input is missing.
2. **Plan** (`Planner.plan`) reads the repo (the base branch's commit and files, the branches, the
   release's tags) and returns a `Plan`: a list of operations (`ops.py`) and a teardown. It deletes
   the release's leftover branches first. When the base branch holds the files and a release tag
   points at it the list holds nothing more; when it holds them untagged, a tag. Otherwise it creates
   a version branch, commits the files to it, verifies them, commits the same files onto the base
   branch (refused when it moved), verifies that commit and tags it; the teardown deletes the
   version branch.
3. **Publish** (`Publisher.publish`) runs the operations in order, then the teardown whatever
   happens. `Verify` and `Tag` without a revision act on the last commit an operation made.
4. **Validate** checks the tag exists and points at the commit the task tagged.

Versions come from tags alone: the first publish of a release is `26.12`, the next `26.12.1`. A
release adds or overwrites its own files and leaves every other file on `main` as it is.

`HfHubApi.run` retries each operation under the step's `retry:` policy (`pos.retry.RetryPolicy`): timeouts,
dropped connections, 408, 429 and 5xx answers are retried with jittered exponential waits, honouring
`Retry-After`; other errors fail at once. `pos.retry` is generic: a classifier next to a service's
code decides what is transient for it.

A write that reached the Hub before its reply was lost counts once: branches and tags are created
with `exist_ok`, deleting a branch that is already gone is done, and a commit refused because the
branch moved is accepted when the branch head sits on the expected parent and holds the release's
files. Anyone else's change fails the step.

The engine (`pos.huggingface`) knows no particular model. A model's asset directory
(`config/huggingface/locus_to_gene/`) holds `model.yaml`, which names its renderer and the model and
states the facts the renderer needs, and the renderer's templates. The renderer
(`pos.huggingface.renderers`, here `l2g`) turns the files copied from the run into the generated
files: `config.json`, `requirements.txt` and the card. Another model adds an asset directory and a
step entry, and a renderer only when its run files or card differ. The card states only what the
run's files show; the exact values live in `config.json` and `metrics.json`.

The card's usage example is `usage.py` in the asset directory, included verbatim with its
`REPO_ID` line set to the repo published to. It needs the model's libraries, which pos does not
install, so pts runs it (`pts/tests/test_l2g_usage_snippet.py`) against a model pts trains and checks
it reproduces pts's scores. A pos test keeps `model.yaml`'s pinned libraries equal to `pts/uv.lock`.

Run it by hand with the bot token from Secret Manager:

```sh
cd pos && HF_TOKEN="$(gcloud secrets versions access latest --secret=pos-huggingface --project open-targets-eu-dev)" \
  uv run pos -s huggingface -r gs://open-targets-pipeline-runs/<prefix>/platform-2612-3
```

## Scratch mode

`POS_SCRATCH=1` runs a step against scratch destinations (unset or empty is normal mode;
any other value fails), for test runs that must not touch the public release:

- The run location moves from `release_uri` to
  `gs://open-targets-pos-scratch/runs/<prefix>-<run>`, so the manifest and every
  `release_uri` output go there. Inputs (`data_source`) are still read from
  `release_uri`. The scratchpad key `run_location` holds the effective location in
  both modes.
- `release_gcs_bucket` becomes `gs://open-targets-pos-scratch/<product>`; BigQuery
  goes to `open-targets-eu-dev`, datasets `platform_scratch` and
  `platform_scratch_staging` (`SCRATCH_PRODUCTS` in `src/pos/run.py`).
- `huggingface_repo` becomes the private `opentargets/locus_to_gene_scratch`.
- There is no FTP or AWS address: `aws_sync`, `ftp_sync` and the S3 copy in
  `publish_manifest` are `scratch: skip`, and `aws_sync` and `ftp_sync` refuse to run.
- `scratch_cleanup` (`scratch: only`) drops the scratch datasets; it refuses any
  project but `open-targets-eu-dev` and any dataset not ending in `_scratch` or
  `_scratch_staging`.
- A `SCRATCH MODE` warning, after otter's start-up lines, lists the swapped values.
- A task gated with `scratch: skip|only` runs only outside or only in scratch mode.
- An image without scratch mode ignores the variable: orchestration refuses scratch on
  older images.

## Image contract (phase 4)

- **Command:** `pos -s <step> -r <release_uri> -w /mnt/disks/work -p <pool>`, with
  `-l <level>` optional.
- **Network:** ClickHouse on `localhost:8123` and OpenSearch on `localhost:9200`, so the
  pos container needs host networking or an equivalent.
- **Mounts:**
  - `backend_clickhouse` and `backend_opensearch`: the work disk, plus the step's data disk
    mounted into its server container. pos itself only talks to the server over HTTP.
  - `tarballs`: `/mnt/clickhouse` and `/mnt/opensearch` from disks restored from
    snapshots.
- **ClickHouse config:** the image ships `config.d/` and `users.d/` at
  `/app/config/clickhouse/`. Extract them and write them to the ClickHouse data disk
  root before starting ClickHouse, so `tarballs` contains them. pos loads as `default`; the `readonly` user
  has the `readonly` profile (`readonly` 2: no writes or DDL, per-query settings allowed, as the API's client
  sends them; `tests/test_clickhouse_users.py`). The Platform deployment mounts its own `users.xml`.
- **Secrets:** `AWS_SHARED_CREDENTIALS_FILE` for `aws_sync` and `publish_manifest`, and
  `HF_TOKEN_PATH` (the Hugging Face bot token) for `huggingface`, each as a file mount
  from Secret Manager; the service account reads the secret for the mount.
- **Exit code:** non-zero on failure.
- **Outputs:**
  - `backend_clickhouse`: the ClickHouse data disk.
  - `backend_opensearch`: the OpenSearch data disk, plus `croissant.json` under `release_uri`.
  - `tarballs`: `<release_uri>/disk_images/`.
  - `gcs_sync`: the release bucket.
  - `aws_sync`: S3.
  - `huggingface`: `opentargets/locus_to_gene`: `main` and a release tag.
  - `bigquery`: BigQuery.
  - `publish_manifest`: the manifest in the release bucket and S3; in scratch mode, the
    scratch bucket only.
  - `scratch_cleanup`: drops the scratch BigQuery datasets.
  - Every step: the manifest, except a PPP `scratch_cleanup`, a no-op that writes none.
- **Retries:** a backend step cannot be retried in place. A retry needs fresh or wiped disks;
  the rerun guard refuses otherwise.
- **BigQuery datasets:** created only if missing (`get_dataset` first), so the prod account
  needs no project-level dataset create; an existing dataset is never deleted or recreated.
- **Concurrency:** never run two `bigquery` steps at once; they share
  `platform_staging`.
- **Ordering:** `tarballs` must finish before `gcs_sync`; `publish_manifest` last. The
  public tarballs reach the release bucket only through `gcs_sync`.
- **Service account:** read `open-targets-pipeline-runs`; write the release buckets
  (`open-targets-data-releases`, `open-targets-ppp-data-releases`); create datasets and
  write tables in BigQuery `open-targets-prod` (EU). Scratch mode: write
  `gs://open-targets-pos-scratch`; create, write and delete datasets in BigQuery
  `open-targets-eu-dev`.
- **Labels:** `tool=pos`, `step=<step>`.

## Building a release

- `pos@v26.12.0rc3`, the last tag with `pos remote` and Terraform, cannot build 26.12:
  its `backend` tasks `require:` names that exist only as explode children, and otter
  26.9.1 `load_specs` exits with EINVAL on them.
- The `release_candidate` and `release` DAGs (`orchestration/`) build and publish a
  release from a run; setup and operation are in `orchestration/docs/pos_release.md`.
- Fallback by hand, on an `n2d-highmem-96` (256 GB runs ClickHouse out of memory) with
  400 GB pd-ssd disks at `/mnt/clickhouse` and `/mnt/opensearch` and a work disk at
  `/mnt/disks/work`. The exact server command lines are `server_lines` in
  `orchestration/src/orchestration/operators/gce_backend.py`:
  1. Copy `config.d` and `users.d` from `/app/config/clickhouse/` in the image
     (`docker create` + `docker cp`) into `/mnt/clickhouse`; make `data/` on both disks
     and `chown 1000:1000 /mnt/opensearch/data`.
  2. Start the stock servers (`clickhouse/clickhouse-server:26.8.2.7`,
     `opensearchproject/opensearch:3.5.0`) on the host network, data on the disks.
     ClickHouse takes `--ulimit nofile=262144:262144`. For OpenSearch run
     `sysctl -w vm.max_map_count=262144` first, pass `--ulimit memlock=-1:-1
     --ulimit nofile=65536:65536`, and set `OPENSEARCH_JAVA_OPTS='-Xms31g -Xmx31g'`,
     `discovery.type=single-node`, `DISABLE_SECURITY_PLUGIN=true`,
     `bootstrap.memory_lock=true`, `thread_pool.write.queue_size=-1` and the three
     `search.insights.top_queries.{latency,cpu,memory}.enabled=false`.
  3. Run `docker run --rm --network host -v /mnt/disks/work:/mnt/disks/work <pos-image>
     -s backend_clickhouse -r gs://<bucket>/platform-2612-N -w /mnt/disks/work -p 8`, and
     the same with `-s backend_opensearch` (each step needs only its own server; one VM may
     run both), then stop the servers before snapshotting the disks.
  4. Run `tarballs` (disks also mounted into the pos container), `bigquery`, `gcs_sync`
     and `aws_sync`; delete the VM and disks.

  The DAG builds ClickHouse on 400 GB and copies it onto 250 GB before snapshotting; a
  manual build may snapshot the build disk.

## Tests

`tests/test_contract.py` checks that every dataset a served view or an index loads from
`output/`, `view/` or `search/` is a `destination:` of a step in `pts/config.yaml`, and that every
`evidence_*` output pts writes has its `evidence_<source>_view`. A dataset pts stops writing fails it. Keep
the view and search models and `pts/config.yaml` in step in the same PR.

`tests/test_serving_sql.py` loads every served view through `load_view`, in `requires:` order, from a parquet of
generated rows (RocksDB keys unique), on a live ClickHouse (`POS_TEST_CLICKHOUSE`, default
`localhost:8123`; CI starts one and sets `POS_REQUIRE_CLICKHOUSE=1`; without a server it
skips). Locally: `docker run -d --rm --name pos-test-clickhouse -p 8123:8123 -e
CLICKHOUSE_SKIP_USER_SETUP=1 clickhouse/clickhouse-server:26.8.2.7`. It also loads polars-written
Enum parquet (top level, list, struct) into generated `Enum8` landing tables.

`tests/test_opensearch_live.py` loads every index of each product through `load_index` on a live OpenSearch
(`POS_TEST_OPENSEARCH`, default `localhost:9200`; CI starts one and sets `POS_REQUIRE_OPENSEARCH=1`; without a
server it skips), under a prefix unique to the test, deleted afterwards: each search model's `example` under five
ids, and croissant's descriptor built over every output dataset. It checks the mapping (against an empty index made
from the same file), the count, the restored `refresh_interval` and that each document is found, and that a document
the mapping rejects fails the load with `OpenSearchLoadError`, the other documents loaded, and that at most
`THREAD_COUNT` one-document requests (one of slack) start after the rejected one returns. Locally: `docker run -d --rm --name pos-test-opensearch
-p 9200:9200 -e discovery.type=single-node -e DISABLE_SECURITY_PLUGIN=true opensearchproject/opensearch:3.5.0`.

The live tests run on the servers the release deploys: `tests/test_server_images.py` fails unless every OpenSearch and
ClickHouse image in `check.yaml`, this file and orchestration's `test_gce_backend.py` is the one in its `release.yaml`.
Renovate bumps all of them in one draft PR per server (`.github/renovate.json5`; ClickHouse only to an LTS, `.3` or
`.8`), whose CI runs the live tests on the new version.

## Schema audit (phase 5)

The phase-5 audit (`scripts/schema_drift.py`, the change register and `scripts/build_register.py`) is in git
history. `docs/api_follow_ups.csv` (`dataset, field, follow_up`) lists the API changes still open.

## Croissant

`pos.croissant` (`src/pos/croissant/`, script `ot_croissant`) builds the
[Croissant](https://docs.mlcommons.org/croissant/docs/croissant-spec.html) descriptor
(`croissant.json`) for a release: one file set per output dataset folder and one record
set describing its fields. Both come from the dataset's `ot_datamodels` output model
(`discover_datasets()`, `dataset_spec`); no parquet is read, only the folder names
(`<column>=<value>` hive partitions set the file set's `includes`).

`pos.croissant.descriptor` is the one entry point: `descriptor(release, output_dir)` returns
the JSON-LD and `write` writes it, indented as `croissant.json` or on one line as the NDJSON
of the `downloads` index. `Release.of_run` takes the product, version and addresses from the
run (`Run.output_addresses`: GCS is the scratch bucket in scratch mode, FTP and AWS stay the
real ones). The `ot_croissant` task (`pos/tasks/ot_croissant.py`, in `backend_opensearch`) and
the `ot_croissant` CLI only call it.

| Croissant | From the model |
| --- | --- |
| file set `name` | `dataset_title` |
| record set `description` | `dataset_description`, then `dataset_tags` as `[Tag, Tag]` |
| record set `key` | the `PrimaryKey` columns |
| field `description` | the field's `description`, then ` [bioregistry:<prefix>]` for a `Bioregistry` value |
| field `references` | the value's `Reference` (on a list, its element's) as `<dataset>/<column>` |
| field `dataType` | the polars dtype (`TYPE_DICT` in `constants.py`; an Enum is Text) |

- A list is `repeated`, a struct has `subField`s, a list of lists is flattened with a WARNING.
- A dataset folder with no output model is left out with a WARNING; views are never described.
- A field with no description fails the build (and pos's tests).
- `assets/instance.json` (model `InstanceAnnotation`) is the only curation left: the name, description,
  url and licence of each product's release (platform, ppp), keyed by the run's `product`.

So a pts change that adds, renames or removes an output column changes croissant through its
model; there is nothing to edit in pos. A `Reference` to a dataset the release lacks makes the
descriptor fail mlcroissant validation.

```sh
cd pos && uv run ot_croissant --help
cd pos && uv run --frozen pytest tests/croissant -rxs
```

The tests (`tests/croissant/`) build record sets from fixture models (types, shapes, keys,
references, file sets of a flat and a partitioned folder, a folder with no model) and from every
output model (a description on every field, keys and references matching the models, every
reference pointing at an existing field), and validate the result with mlcroissant.

## Cut-over

- 26.12 is built from the monorepo `pos/`, by the DAGs (`orchestration/docs/pos_release.md`), or the VM fallback above.
- pos is not ruff-formatted tree-wide: never run `ruff format` over it. Only
  `ruff check` and `ty check` are enforced.

## Syncing from `opentargets/pos`

New commits on the standalone repo reach the monorepo by rewriting it into a `pos/`
subdirectory and merging the result. Save this as `pos-rewrite.sh`:

```sh
#!/usr/bin/env bash
# Rewrite opentargets/pos into a pos/ subdirectory for the pipeline monorepo.
# Usage: pos-rewrite.sh <clone-path>   (path must not exist yet)
set -euo pipefail

dest=${1:?usage: pos-rewrite.sh <clone-path>}
keep=(main 2612-schema-updates api-rewrite)

/usr/bin/git clone --quiet https://github.com/opentargets/pos.git "$dest"
for b in "${keep[@]}"; do
  [ "$b" = main ] || /usr/bin/git -C "$dest" branch --quiet "$b" "origin/$b"
done
/usr/bin/git -C "$dest" checkout --quiet main
/usr/bin/git -C "$dest" tag -l | xargs -r /usr/bin/git -C "$dest" tag -d >/dev/null
/usr/bin/git -C "$dest" remote remove origin
/usr/bin/git -C "$dest" for-each-ref --format='%(refname:short)' refs/heads |
  while read -r b; do
    case " ${keep[*]} " in *" $b "*) ;; *) /usr/bin/git -C "$dest" branch -D --quiet "$b" ;; esac
  done

(cd "$dest" && git-filter-repo --force \
  --to-subdirectory-filter pos \
  --message-callback '
import re
return re.sub(rb"(?<![\w/#])#(\d+)(?!\w)", rb"opentargets/pos#\1", message)
')

/usr/bin/git -C "$dest" tag -l | xargs -r /usr/bin/git -C "$dest" tag -d >/dev/null
/usr/bin/git -C "$dest" for-each-ref --format='%(refname)'
```

Then, in a monorepo worktree:

1. `bash pos-rewrite.sh <new-clone-path>` (the path must not exist).
2. `git fetch <new-clone-path> main`, then check `git merge-base HEAD FETCH_HEAD`
   finds the previously merged tip. The rewrite is deterministic, so the old commits
   keep their ids and `git merge FETCH_HEAD` brings in only the new ones. If there is
   no merge base, stop and ask.
3. Resolve conflicts in `pos/` in favour of the monorepo's package conventions
   (`pyproject.toml`, `uv.lock`, `Makefile`, `AGENTS.md`), then relock with the pinned
   uv.
4. David pushes; do not push from a session.

The import used git-filter-repo a40bce548d2c. The same SHAs need the same
filter-repo version and options.
