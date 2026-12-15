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
make dev-api    # from the root: fetch the crates, install the commit hook
make lint-api   # rustfmt (pinned nightly), clippy -D warnings for both products
make test-api   # cargo test for both products
cd api && cargo run --features product-platform
```

Pass `--locked` to every cargo command in CI and scripts: `Cargo.lock` is authoritative.
The root commit hook regenerates and stages `schema.graphql` when a file under `api/` changes, so
committing API changes needs the toolchain installed. CI fails when `schema.graphql` is stale.

CI (`.github/workflows/check.yaml`): `Test api (platform)` and `Test api (ppp)` run clippy and the
tests, `Check api` runs rustfmt and cargo-deny, and `Test api` reports both as one check.

## Versions and images

The version lives in `Cargo.toml` as SemVer, on the pipeline's release base: `27.3.0-dev.N` on
branches, `27.3.0-rc.N` cut by `bump.yaml` on `main`, `27.3.0` final. `scripts/pr.py` and
`scripts/tag.py` read and write it (`CARGO_PACKAGES`), and tags keep the SemVer form:
`api@v27.3.0-rc.1`. A datamodels change also bumps `api`.

- **Dev image:** set `version = "27.3.0-dev.<N>"` in `Cargo.toml` and in the `platform-api` entry of
  `Cargo.lock`, commit, push, then `make build` in `api/`. It tags
  `api@v27.3.0-dev.<N>.<branch>.<sha>`.
- `.github/workflows/publish-api.yaml` builds both products from that tag, amd64 only, into
  `europe-west1-docker.pkg.dev/open-targets-eu-dev/pipeline/api` and `.../api-ppp` (dev images
  also as `27.3.0.<branch>`), scans them with trivy, and on finals pushes to GHCR and attests.
- The API reports the tag's version through the `APP_VERSION` build argument.

Not carried over from upstream: `.github/` (its checks moved into the root workflows),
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
