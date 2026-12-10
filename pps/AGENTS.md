# pps

pps (Pre-Pipeline Stage) ingests and harmonises datasources that need heavy
preprocessing before they become unified-pipeline inputs. Agents maintain pps: an agent
carries a datasource from its publication to a unified-pipeline input, and people approve
at the stops of the ingestion process.

A **datasource** is one source of data with three parts: a workspace member
`sources/<name>/` (package `pps-<name>`, kind `one-time` or `incremental`), its docs folder
`docs/sources/<name>/`, and a staging DAG folder
`orchestration/src/orchestration/dags/<dag>/`. Its **status file**,
`docs/sources/<name>/status.yaml`, records its phase and the approval PRs that moved it.
Its **issue** is the GitHub issue that tracks it.
`GLOSSARY.md` defines the vocabulary of pps; use its terms in code, docs and PRs.

Run the `pps` tooling commands `adr`, `status` and `scaffold` from this folder, as
`uv run --frozen pps adr …`. `schema` and step runs need the member's environment: run
them as `make -C pps schema MEMBER=<name>` and `make -C pps schema-check MEMBER=<name>`,
or with the member's `.venv` first on `PATH` (`pps-dag-run`).

## Ingestion process

A step that says **Stop** ends the work until a person merges its approval PR. Each approval PR
appends one entry to `history` in the status file, with the keys `phase` (from the table),
`pr` (its number) and `merged` (the date), and sets `phase` to the same value. Merging the
PR is the approval. A new status file starts at `verifying` with an empty `history`, or,
in the verify PR, with the one entry `approved`.
`uv run --frozen pps status check --base origin/main` fails on a skipped or backward
phase. Label each PR with the datasource by hand
(`gh pr edit <pr> --add-label pps:<name>`); no tooling checks the label.

| Step | Phase while working | Phase the PR appends |
| ---- | ------------------- | -------------------- |
| 1. Verify | `verifying` | `approved` |
| 2. Approval | `verifying` | (none: a person merges) |
| 3. Develop on test | `approved` | `developing` |
| 4. Test run | `developing` | `tested` |
| 5. Production run | `tested` | `production` |
| 6. Hand-off | `production` | `integrated` |

A one-time source moves from `integrated` to `frozen` when a person asks for it.

1. **Verify.** Create the member and the docs folder with
   `uv run --frozen pps scaffold <name> --kind one-time|incremental --engine polars|spark`. Fetch the publication
   and the source tables with code in the member. Write a summary and a metadata JSON
   (tables, row counts, columns, versions) in the docs folder. In the new status file,
   append the entry `approved` and set `phase: approved`. Open a PR. **Stop.**
2. **Approval.** A person reviews and merges the verify PR.
3. **Develop on test.** Write the member steps and the DAG folder that produce the
   unified-pipeline inputs, running on the `test` environment at a dev build of the
   member. Open a PR. **Stop.** Merging it releases the member version that the next
   steps pin.
4. **Test run.** Pin that version in the `test` environment and run the DAG on test.
   Report the results against the step-1 metadata in a PR. **Stop.**
5. **Production run.** Pin the merged version in the `prod` environment and in `pin` of
   the status file, in a PR. **Stop.** A prod run costs money: start it only after a
   person merges the pin PR. Then run the DAG on prod and report the results and the
   cost in the datasource's issue.
6. **Hand-off.** When a person asks for it, open a PR adding the outputs as pis or pts
   inputs.

## Rules

- A datasource changes only its member (with its tests), its docs folder and its DAG
  folder, plus its entries in `uv.lock` and its stage in `Dockerfile`. The hand-off PR
  (step 6) is the one exception: it also changes the pis or pts inputs. Any other change
  is a separate PR.
- Before changing a path, run `uv run --frozen pps adr for <path>` and follow the
  accepted decisions it lists.
- Every pps step, on Dataproc or Batch, runs in the project `open-targets-genetics-dev`.
  Member images are published there, to the Artifact Registry repository `pps`
  (`europe-west1-docker.pkg.dev/open-targets-genetics-dev/pps/pps-<name>:<version>`).
  A pps step on a cluster in another project, or a Batch pps step that names a project,
  fails DAG import.

## Skills

The skills in `.agents/skills/` hold the mechanics:

- `pps-members`: members, dependencies, tests and tiers, schema, versions.
- `pps-dag-config`: `config.yaml` and `pps.yaml`, linking, pins, labels and checks.
- `pps-dag-run`: dev builds, triggering a DAG run, monitoring it and checking its output.
- `pps-tooling`: make targets and `pps` commands.
