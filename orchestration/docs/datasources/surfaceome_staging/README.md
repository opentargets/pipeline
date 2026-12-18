# Surfaceome staging

This document was written on 2026-12-04. Nothing described here has been run yet.

The `surfaceome_staging` DAG asks Claude whether the literature places each candidate gene's protein at
the cell surface. The method is adapted from accessible-surfaceome; what changed is listed in
`pts/src/pts/transformers/surfaceome/AMENDMENTS.md`. The DAG runs outside the release, writes to
`gs://surfaceome_staging`, and a release copies a pinned snapshot (the `target_surface_accessibility` steps
of `pis/config.yaml` and `pts/config.yaml`, not yet in the `unified_pipeline` DAG). That release step writes
`target_surface_accessibility`, the call of each source (UniProt, HPA, GO; SURFY, CSPA and the Deliverome triage
and deep dive, from Deliverome; and this extraction) on
each target, and `target_surface_accessibility_evidence`, the evidence behind each call.

| Pinned in | Names |
| --- | --- |
| `staging_version` in `surfaceome_staging.yaml` | the run directory: step configs and input copies |
| `input_release`, `input_run` in `surfaceome_staging.yaml` | the published release read, and the pipeline run that built it; set into the pis and pts scratchpads |
| `model`, `effort` in the pts `surfaceome_literature` step | the Claude model and effort; with the prompt, schema, keywords and limits they make the tag |

## Layout

```{bash}
gs://surfaceome_staging/store/surfaceome_literature/runs/<run_id>/          # record store, shared across releases
gs://surfaceome_staging/store/surfaceome_literature/batches/<input_release>-<tag>.json  # Claude batch ids
gs://surfaceome_staging/runs/<staging_version>/etc/config/                  # the config each step ran with
gs://surfaceome_staging/runs/<staging_version>/input/surfaceome/<input_release>/{match,target,uniprot_locations.tsv.gz}
gs://surfaceome_staging/<input_release>/surfaceome_literature/<tag>/        # data, claims, genes .parquet + metadata.json
gs://surfaceome_staging/<input_release>/surfaceome_literature/<tag>-n<genes>-<sha8>/  # a run limited by target_ids or sample_size
```

## The DAG

Each step runs on its own short-lived GCE VM, as in `clinical_staging`.

1. `pis_surfaceome_literature` copies the literature match and target dataset of `input_release`
   (requester pays, billed to `open-targets-eu-dev`) and `uniprot_locations.tsv.gz` of `input_run`.
2. `pts_surfaceome_literature` (n2d-highmem-32, service account `clinical-staging-llm`, at most 30 hours):
   - Candidates: targets UniProt, HPA or GO place at the cell surface.
   - Sentences: keyword-filtered match sentences, per gene the 5 best papers of each keyword category and
     3 sentences per paper.
   - Claude: one Message Batches request per gene whose sentences the store does not hold.
   - Quote check, then publish.

## Record store and tags

- A gene's record is keyed by its id and the hash of its selected sentences.
- The revision is the tag `<model>-p<sha8>`. The digest covers the effort, prompt, response schema, keyword
  file, selection limits and a logic version.
- A gene whose sentences did not change is not sent again.
- A gene whose new sentences include no direct surface assay (a weight-3 keyword category) keeps its
  previous answer, if every document that answer cites is still selected.
- Changing the model, prompt or schema changes the tag, so every gene is sent again.

## Runs

- Test runs: Haiku 5.5 on a sample (`sample_size: 50`, `max_compute: 100` in `pts/config.yaml`), to check
  the pipeline end to end. The first one ran on 2026-12-10.
- The full run is Haiku 5.5 too (decided 2026-12-08), without `sample_size` and with `max_compute` raised
  to the candidate count. Sonnet and Opus stay allowed by the settings.

## Evaluation

A command line harness, not part of the DAG, scores a model and prompt against accessible-surfaceome's
reference files (`pts/src/pts/transformers/surfaceome/evaluation.py`). The files are theirs at e7a1497
(CC0), pinned once in the bucket:

```{bash}
gs://surfaceome_staging/eval/e7a1497/triage_benchmark_v1.tsv          # SurfaceBench, 147 genes
gs://surfaceome_staging/eval/e7a1497/whole_proteome_catalog.tsv       # their release verdicts
gs://surfaceome_staging/eval/e7a1497/deep_dive_concordance_v1/        # 50 genes x 3 record sets
```

Copy that directory to a local `<ref>`, and the input release's `match`, `target` and
`uniprot_locations.tsv.gz` to local paths, then run the stages in order with one `--run-dir`:

```{bash}
uv run python -m pts.transformers.surfaceome genes --run-dir <run> --reference <ref> --snapshot <snapshot uri>
uv run python -m pts.transformers.surfaceome requests --run-dir <run> --match <match> --target <target> --uniprot-slterms <tsv>
uv run python -m pts.transformers.surfaceome extract --run-dir <run> --model claude-haiku-5-5 --replicates 3
uv run python -m pts.transformers.surfaceome judge --run-dir <run>        # Opus 5.5
uv run python -m pts.transformers.surfaceome evaluate --run-dir <run>     # metrics.tsv, pairs.tsv, report.md
```

- Genes: SurfaceBench, their 50 replicate genes, and 100 genes where the snapshot and their release
  disagree (only with `--snapshot`).
- `extract` and `judge` need `ANTHROPIC_GOOGLE_CLOUD_WORKSPACE_ID` and the Claude credentials, like the
  staging step; `--limit` sends only the first genes, and `--cached-only` calls no model.
- `insufficient_evidence` counts as an abstention: it lowers coverage, not accuracy over answered genes.
- The report puts their own numbers beside ours as baselines: their release scored against SurfaceBench
  (`surfacebench_their_release`), their release against their published replicate run, and their published
  run against their other two runs.
