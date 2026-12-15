# AGENTS.md

`api/` is the Open Targets Platform GraphQL API (Rust), imported with its history from
[`opentargets/platform-api-nextgen`](https://github.com/opentargets/platform-api-nextgen).
`README.md` covers building, running and configuring it.

Phases 1 and 2 of the move (wiring into the monorepo, then reading the pos `*_view` tables) are
built on the `api-integration` branch, which merges into `main` once the API serves the current
pos.

## Commands

Rust 1.99.0 is pinned in `rust-toolchain.toml`; rustup picks it up for every `cargo` command here.
Exactly one product feature is enabled per build: `product-platform` or `product-ppp`.

```sh
make dev-api    # from the root: the pinned nightly rustfmt, the crates, the commit hook
make lint-api   # rustfmt (pinned nightly), clippy -D warnings for both products
make test-api   # cargo test for both products
cd api && cargo run --features product-platform
```

The root `make dev`, `lint`, `test` and `clean` include api only when `cargo` is on PATH, so a
Python-only checkout needs no Rust. The nightly is pinned twice: `RUST_NIGHTLY` in the root
`Makefile` and in `check.yaml`.

Pass `--locked` to every cargo command in CI and scripts: `Cargo.lock` is authoritative.
The root commit hook regenerates and stages `schema.graphql` when a file under `api/` changes, so
committing API changes needs the toolchain installed. CI fails when `schema.graphql` is stale.

CI (`.github/workflows/check.yaml`, read-only token): `Test api (platform)` and `Test api (ppp)` run
clippy and the tests. `Check api` checks the version's form, rustfmt, and cargo-deny bans, licenses
and sources. `Test api` reports both as one check. RustSec advisories only warn there, since they
appear without a code change and would fail every PR; `.github/workflows/api.yaml` fails on them
weekly (with a trivy scan of the runtime base image) and on every push to `api/` on the base branch.
That push also saves the Rust caches, which PRs only restore.

## Contract tests

`tests/contract.rs` runs the API against pos's own test bed, so the API and pos share one DDL path:
`pos-ddl --create --product P --rows 30` (every served view, generated rows, dictionaries) and
`pos-ddl --indices --product P` (the OpenSearch indices, empty). It replaces the database
`<product>9901` and its indices, then runs every query in `tests/contract/queries/<product>/`
with every id `id-0`, which the fixture rows give each view.

- The GraphQL errors are compared with `tests/contract/known_errors/<product>.txt`, a ratchet: a
  new error fails, and so does a listed error that no longer happens. Fixing a group removes its
  lines; a root field's fix can uncover errors in fields below it, which then join the list.
  `API_CONTRACT_BLESS=1` rewrites the list from the current errors.
- **Shape check.** With the `shape-check` feature (CI and `make contract-api` turn it on), every
  fetch records its SQL and row type (`src/datasource/shape.rs`, through the `Query` wrapper in
  `src/datasource/clickhouse.rs`). The test `DESCRIBE`s each one and compares it with the type traced
  by serde-reflection: column and tuple-element order and names, widths, `Nullable` against
  `Option`, and `Enum8`/`Enum16` against `i8`/`i16`. Rows decode positionally with validation off
  (clickhouse-rs#351), so these misreads are otherwise silent, or show up only as "string is not
  valid utf8". Its problems join the list as `shape: ` lines. It checks only the fetches the queries
  reach: a root that fails hides the loaders below it.
- `make contract-api` (root) runs both products against ClickHouse on `:8123` and OpenSearch on
  `:9200`, the versions CI uses. CI's `Test api (<product>)` starts both and requires the test.
- The queries are generated from each product's schema by
  `bash api/scripts/generate-contract-queries.sh` (`tests/contract/generate_queries.py`, ported
  from upstream's `pos-phase5`); CI fails when they are stale.

## GraphQL change register

`docs/graphql_changes.csv` lists every breaking or dangerous change to a product's schema since
the import from platform-api-nextgen (`docs/graphql/baseline/<product>.graphql`), one row each:
`product,change,consumer_action,pr`, where `change` is graphql-core's sentence for it, verbatim.
CI's `Test api (<product>)` runs `uv run scripts/check-graphql-changes.py <product> <schema>`, which fails on a
change without a row (printing the row to fill in) and on a row that is no longer a change. The
register is what the front end and other consumers read before a release with the API.

## Versions and images

The version lives in `Cargo.toml` as SemVer, on the pipeline's release base, in one of three forms:
`27.3.0-dev.N` on branches, `27.3.0-rc.N` cut by `bump.yaml` on `main`, `27.3.0` final. Other SemVer
(`-beta.1`, `-dev.my-feature`, an rc plus a dev part) is refused by CI and by the scripts. `scripts/pr.py` and
`scripts/tag.py` read and write it (`CARGO_PACKAGES`), and tags keep the SemVer form:
`api@v27.3.0-rc.1`. A datamodels change also bumps `api`.

- **Dev image:** set `version = "27.3.0-dev.<N>"` in `Cargo.toml` and in the `platform-api` entry of
  `Cargo.lock`, commit, push, then `make build` in `api/`. It tags
  `api@v27.3.0-dev.<N>.<branch>.<sha>`.
- `.github/workflows/publish-api.yaml` builds both products from that tag, amd64 only, into
  `europe-west1-docker.pkg.dev/open-targets-eu-dev/pipeline/api` and `.../api-ppp` (dev images
  also as `27.3.0.<branch>`), scans them with trivy, and on finals pushes to GHCR and attests.
- The API reports the tag's version through the `APP_VERSION` build argument.

Not carried over from upstream: `.github/` (its checks moved into the root workflows; SARIF upload
to the Security tab and the release tag's verify job were not),
`release.toml` and the `justfile` (cargo-release and the dev-build recipes; the root mechanics
replace them) and the per-repo `.pre-commit-config.yaml` (now a root hook). `scripts/check-graphql-schema-ci.sh`
and `scripts/release-schema-notes.sh` still assume the old repo layout; they are re-targeted with the
GraphQL change register.

## Upstream

- Imported from upstream `main` at `9475f67639fe2f1d5227d53200a9c940b331e144` (2026-12-03),
  260 commits, rewritten to `542fa38693b3e58cda11ea2512ebc3d536f2fe2c`.
- Upstream keeps developing. Changes reach `api/` as hand-made ports that cite the upstream SHAs,
  not by re-merging: list them with `git log 9475f6763..main` in an upstream clone.

## Rewriting the upstream history

Save this as `api-rewrite.sh`:

```sh
#!/usr/bin/env bash
# Rewrite opentargets/platform-api-nextgen into an api/ subdirectory for the pipeline monorepo.
# Usage: api-rewrite.sh <clone-path>   (path must not exist yet)
set -euo pipefail

dest=${1:?usage: api-rewrite.sh <clone-path>}
filter_repo=(uvx --from git-filter-repo==2.47.0 git-filter-repo)

/usr/bin/git clone --quiet --single-branch --branch main https://github.com/opentargets/platform-api-nextgen.git "$dest"
/usr/bin/git -C "$dest" tag -l | xargs -r /usr/bin/git -C "$dest" tag -d >/dev/null
/usr/bin/git -C "$dest" remote remove origin

(cd "$dest" && "${filter_repo[@]}" --force \
  --to-subdirectory-filter api \
  --message-callback '
import re
return re.sub(rb"(?<![\w/#])#(\d+)(?!\w)", rb"opentargets/platform-api-nextgen#\1", message)
')

/usr/bin/git -C "$dest" tag -l | xargs -r /usr/bin/git -C "$dest" tag -d >/dev/null
/usr/bin/git -C "$dest" for-each-ref --format='%(refname) %(objectname)'
```

The rewrite is deterministic: the same upstream commit, filter-repo version (2.47.0, which
reports `a40bce548d2c`, as the pos import) and options give the same SHAs. To check the import,
run it on a fresh path and compare the result with the second parent of the import merge.
