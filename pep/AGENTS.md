# pep

pep (Platform Ephemeral Pipelines) turns datasources that need heavy preprocessing into
inputs of the unified pipeline.

```
datasource → member (pep) → outputs in GCS → pis input → pts → pos
```

- Each pipeline is a **member**: a folder `pep/pipelines/<member>/` and a staging DAG in
  `orchestration/src/orchestration/dags/<member>/`.
- Agents investigate, build and run members. People approve each phase by merging a PR.
- The core points below are the contract, checked by pep-tools and CI. Everything
  else is the agent's choice.

**How to do the work** (scaffold, write, test, release, run): the `pep-run` skill,
`.agents/skills/pep-run/SKILL.md`.

## Core

1. [member] A member is one uv project in `pep/pipelines/<member>/`, run from the test phase on by a staging DAG in `orchestration/src/orchestration/dags/<member>/`.
2. [up] Dependencies flow one way, from a member to up (pis, pts, datamodels, pep-tools) at a release tag; up changes only for reused functionality.
3. [files] `facts.md`, `decisions.md` and `status.toml` exist in every member, in every phase.
4. [phases] The phases are due-diligence, development, test and prod, each reached by its own approved PR; from test a member may return to development, and from prod to any earlier phase.
5. [makefile] From development on, a member has a `Makefile`, and CI runs its `dev`, `test` and `lint` targets on every PR that touches it.
6. [release] After a development PR merges, the agent runs `pep release cut <member>`, which tags the member's newest development merge on main `pep-<kebab>@v<date>`; CI checks every pushed member tag, and that test and prod run the latest release as `pep_ref`.
7. [tools] pep-tools runs on the Python standard library alone.

## The three parts

| Part | What it is | Rule |
| --- | --- | --- |
| **member** | The code that ingests one datasource. | Loosely maintained. Holds all its own code; code two members need is copied. |
| **up** | pis, pts, datamodels and pep-tools. | Dependencies flow one way: member → up. |
| **pep-tools** | The `pep` command, in `pep/tools/`. | Keeps the contract of every member: scaffolds, checks, releases. |

## Phases

| Phase | What the member holds when its PR merges |
| --- | --- |
| `due-diligence` | `facts.md`, `decisions.md`, `status.toml`: the investigation of the datasource. |
| `development` | The code, its tests and the `Makefile`. A release is cut after the merge. |
| `test` | The staging DAG at the latest release (`pep release latest <member>`), run on the test environment. |
| `prod` | The same release on the prod environment, run after the merge. |

- One phase forward per approved PR.
- From `test`, back to `development`: a fix found in the test run, or a release forgotten.
- From `prod`, back to any earlier phase: a new datasource release → `due-diligence`; a code
  fix or a lock refresh → `development`; a DAG change → `test`.
- Work after the prod run (data checks, cost, docs, output promotion, the pis or pts
  change) lands in PRs that keep the member at `prod`.
- A member's dependencies move only on a return from `prod`. Renovate leaves members alone.

## pep and up

- **up** is the unified-pipeline packages: pis, pts and datamodels, with pep-tools. They
  are libraries, maintained for as long as their features exist.
- A member may depend on an up package from its release tag. Dependencies flow member →
  up only; a test in `scripts/tests` fails when an up package depends on a member.
- Up changes only for reused functionality. A member that needs something new writes it
  in its own code. The one change a member brings to up is the config that adds its
  outputs as pis or pts inputs.
- Strongly maintained, reusable methods go to up: the GWAS Catalog methods of gentropy
  (harmonisation, clumping, SuSiE, PICS) belong in pts. Loosely maintained ingestion code
  stays in its member: deCODE or UKB PPP runs at least once and is fixed only when it
  runs again.

## Glossary

**Member**:
One pipeline of pep: a folder `pep/pipelines/<member>/` and the staging DAG that runs it. Its name is snake_case (`ukb_ppp`); its distribution and tags are `pep-<kebab>` (`pep-ukb-ppp`); its package is `pep_<member>`.
_Avoid_: pep (for one pipeline), source package

**up**:
The unified-pipeline packages a member may depend on: pis, pts, datamodels and pep-tools.
_Avoid_: core, shared code

**pep-tools**:
The package behind the `pep` command, which keeps the contract of the members.
_Avoid_: pep core

**Contract**:
The core points above: what every member meets and CI checks.
_Avoid_: process (for the rules), spec

**Datasource**:
A source of data a member ingests, such as a publication or a catalogue.
_Avoid_: source (alone), dataset, input

**Facts**:
What is known about a member's datasource, as facts: the study, its publications, its data and whether it can be ingested. Kept in `facts.md`; collected metadata in `data/` as structured files.
_Avoid_: summary, notes

**Decisions**:
The dated log of the calls a member makes on its data, each with its reason and evidence. Kept in `decisions.md`, newest last.
_Avoid_: decision record, ADR

**Status file**:
`status.toml`: the member's phase and the moves that led there.
_Avoid_: state file

**Phase**:
The position of a member: due-diligence, development, test or prod.
_Avoid_: state, stage, step

**Due diligence**:
The investigation of a datasource that opens a member and produces its facts.
_Avoid_: verify, discovery

**Approval PR**:
A pull request whose merge by a person moves a member to a phase.
_Avoid_: gate PR

**Return**:
A move from test back to development, or from prod back to any earlier phase.
_Avoid_: rerun (for the move), rollback

**Release**:
A date-versioned tag of a member, `pep-<kebab>@v<date>`, cut by its agent after a development merge.
_Avoid_: rc, pin

**Ref**:
The commit or release tag a run builds and installs a member from.
_Avoid_: version (for a commit), branch

**Staging DAG**:
The Airflow DAG of a member, whose steps run the member's commands on Dataproc, Batch or a VM.
_Avoid_: runner

**Setup**:
The tasks of a staging DAG that run before its steps: copies of files from the repository, and image builds.
_Avoid_: CI image, image publish

**Strongly maintained**:
Of functionality reused across members and kept working for as long as it exists; it lives in up.
_Avoid_: shared (alone)

**Loosely maintained**:
Of code that runs at least once and is fixed only when it is needed again; it lives in its member.
_Avoid_: throwaway, legacy

## Changing the process

The process is written three times: as the contract here, as behaviour in pep-tools and
the pep jobs of `.github/workflows/check.yaml`, and as the stages of the e2e,
`scripts/pep_e2e.py`. A change to one changes the others in the same PR.

- A changed core point runs `pep expectations --write`. The tests in
  `pep/tools/tests/test_core.py` check core points and documented commands against the code.
- A change to pep-tools, the pep skill or the pep jobs runs `make pep-e2e` before the PR
  opens. It walks the member `e2e_demo` through every phase, and each of its stages names
  the core points it exercises.
