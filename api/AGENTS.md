# AGENTS.md

`api/` is the Open Targets Platform GraphQL API (Rust), imported with its history from
[`opentargets/platform-api-nextgen`](https://github.com/opentargets/platform-api-nextgen).
`README.md` covers building, running and configuring it.

Phases 1 and 2 of the move (wiring into the monorepo, then reading the pos `*_view` tables) are
built on the `api-integration` branch, which merges into `main` once the API serves the current
pos. Until the wiring lands, the root `Makefile`, CI, `scripts/pr.py` and `scripts/tag.py` do not
know about `api/`, and the files under `api/.github/` are inert.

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
