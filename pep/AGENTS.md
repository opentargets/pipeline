# pep

pep (Platform Ephemeral Pipelines) holds the pipelines that ingest and harmonise
datasources needing heavy preprocessing before they become pis or pts inputs. Each
pipeline is a **member**. Agents investigate, build and run members; people approve each
phase by merging a PR. Terms are defined in [GLOSSARY.md](GLOSSARY.md).

The core points below are the contract, pinned in `pep/EXPECTATIONS`. Everything else in
this guide and in the `pep-run` skill is guidance: how a member is built, documented and
tested is the agent's choice.

## Core

1. [member] A member is one uv project in `pep/pipelines/<member>/`, run by a staging DAG in `orchestration/src/orchestration/dags/<member>/`.
2. [up] A member may depend on up (pis, pts, datamodels, pep-tools) from a release tag; up never depends on a member and changes only for reused functionality.
3. [files] `facts.md`, `decisions.md` and `status.toml` exist in every member, in every phase.
4. [phases] The phases are due-diligence, development, test and prod, each reached by its own approved PR; from prod a member may return to any earlier phase.
5. [makefile] From development on, a member has a `Makefile`, and CI runs its `dev`, `test` and `lint` targets on every PR that touches it.
6. [release] After a development PR merges, the agent runs `pep release cut <member>`, which tags main's commit `pep-<kebab>@v<date>`; CI checks every pushed member tag.
7. [refs] The test and prod phases run the member's latest release tag; work before them may run any pushed commit by its full SHA.
8. [tools] pep-tools runs on the Python standard library alone.

## A member

A member's name, `<member>`, is snake_case (`ukb_ppp`). Its distribution and release
tags use the kebab-case spelling, `pep-<kebab>` (`pep-ukb-ppp`), and its package is
`pep_<member>`. `pep scaffold <member>` writes this layout, and the agent keeps what the
member needs:

```
pep/pipelines/<member>/
├── facts.md          # the due diligence: source, publications, data, feasibility
├── decisions.md      # the calls made on the data, a dated log, newest last
├── status.toml       # the phase
├── readme.md
├── Makefile          # dev, test and lint, which CI runs
├── pyproject.toml    # with uv.lock and ruff.toml
├── src/pep_<member>/
├── test/
├── docs/             # further documentation
├── assets/
├── data/             # small structured data, e.g. metadata collected from publications
└── Dockerfile        # or install.sh, for the runner a step uses
```

- **`facts.md`** holds what is known about the source, as facts: what the study is,
  where its data lives, its tables or files with their size, format and genome build,
  whether ingestion is feasible, and what is still open. Metadata collected from
  publications or supplements goes into `data/` as structured files (TSV, CSV, JSON,
  Parquet), which `facts.md` links to and summarises.
- **`decisions.md`** logs each call made on the data, newest last: a dated heading, the
  decision, why, and its evidence (a link, a count, a sample, or a pointer into
  `facts.md`).
- **`status.toml`** names the member and its phase, with an optional `[[history]]` of
  the moves (`phase`, `pr`, `merged`).

The member's staging DAG lives in `orchestration/src/orchestration/dags/<member>/`.
`pep/tools/` holds pep-tools, the command `pep`.

## pep and up

**up** is the unified-pipeline packages: pis, pts and datamodels, with pep-tools among
them. They are libraries with strong opinions, maintained for as long as their features
exist; a member is short-lived code. Dependencies go one way, from a member to up:

- A member may depend on an up package from its release tag (`pep scaffold <member> --add-pts`).
  An up package never depends on a member; a test in `scripts/tests` fails when one does.
- Up changes only for functionality that is reused. A member that needs something new
  implements it in its own code. The one change a member brings to up is the config that
  adds its outputs as pis or pts inputs.
- Where code goes depends on how strongly it is maintained. Strongly maintained,
  reusable methods go to up, where every member can reuse them: the GWAS Catalog methods
  of gentropy (harmonisation, clumping, SuSiE, PICS) belong in pts. Loosely maintained
  code stays in its member: the ingestion of deCODE or of UKB PPP runs at least once and
  is maintained only when it runs again.

## Commands

From the repository root:

```sh
uv run --frozen --project pep/tools pep scaffold <member> [--add-pts] [--runs-on dataproc|batch|vm]
uv run --frozen --project pep/tools pep status check --base origin/main
uv run --frozen --project pep/tools pep status advance <member> <phase> [--pr <n>]
uv run --frozen --project pep/tools pep release cut <member>
uv run --frozen --project pep/tools pep release check <tag>
uv run --frozen --project pep/tools pep expectations [--check | --write]
make -C pep/pipelines/<member> dev test lint
make pep-e2e [KEEP=1]                    # the process end to end on a throwaway member
```

## Phases

| Phase | The member's PR brings |
| ----- | ---------------------- |
| `due-diligence` | `facts.md`, `decisions.md`, `status.toml`: the investigation of the source |
| `development` | the code, its tests and the `Makefile`; after the merge, the release tag |
| `test` | the DAG, run on the test environment at the release tag, with its report |
| `prod` | the DAG on the prod environment at the same tag, run after the merge, with its report |

Each phase is reached by its own PR, which a person approves by merging it; the PR moves
the status with `pep status advance <member> <phase>`. A member moves one phase forward
at a time. From prod it may return to any earlier phase: to due-diligence for a new
source release, to development for a code fix or a lock refresh, to test for a DAG
change. A member's dependencies move only then, so Renovate leaves members alone.

After the prod run, the data checks, the cost, the documentation, the promotion of the
outputs and the pis or pts change that consumes them land in PRs that keep the member at
prod.

`pep status check --base <PR base>` checks the contract: the three files in every member,
a known phase, each move one phase forward or back from prod, a new member at
due-diligence, and a `Makefile` from development on. It checks nothing in the files.

## Releases and refs

A member is released by its agent. After a development PR merges, the agent runs
`pep release cut <member>`: it tags the remote's main `pep-<kebab>@v<YYYY.M.D>` (UTC),
with `.N` for a later release the same day, checks the tag and pushes it. The check
refuses a tag off main, or one where the member is not at development; CI runs it again
on every pushed member tag. The test and prod phases run the member's latest release tag, found with
`git tag --list 'pep-<kebab>@v*'`; before them, a test run may use any pushed commit by
its full SHA. The `pep-run` skill covers building, wiring the DAG and running it.

## Rules

- A member holds its own code. Code two members need is copied, or comes from a
  released package such as pts.
- A member keeps the ruff and ty pins it was scaffolded with.

## Changing the process

The process is written three times: as the contract in this guide, as behaviour in
pep-tools and the pep jobs of `.github/workflows/check.yaml`, and as the stages of the
e2e, `scripts/pep_e2e.py`. A change to one changes the others in the same PR:

- A changed core point runs `pep expectations --write`; the pep-tools tests in
  `pep/tools/tests/test_core.py` check the core points that name code values.
- A change to pep-tools, the pep skills or the pep jobs runs `make pep-e2e` before the PR
  opens. It walks the member `e2e_demo` through every phase in a temporary copy of HEAD,
  with act running the pep jobs after each merge and the DAG run through a stubbed
  `dag.test()`, and needs gh, act and a running Docker. Each stage names the core points
  it exercises.
