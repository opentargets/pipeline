# Surfaceome pipeline: one-page walkthrough

Written 2026-12-11. Numbers are from the first full run on release 26.12.

## In one sentence

Between two releases, a separate staging run asks Claude what the literature says about each surface
candidate and saves the answers. The next release copies those saved answers into a dataset of its own,
`target_surface_accessibility`, without calling any model.

## Part 1: staging (`surfaceome_staging` DAG, once per release)

It reads a **published** release N and runs on two short-lived Google Cloud VMs, which are deleted at the end.

1. **Copy the inputs (pis).** It copies release N's target dataset, its literature sentences (the Europe
   PMC match, 600 files) and UniProt's location vocabulary to
   `gs://surfaceome_staging/runs/<date>/input/`.
2. **Pick the candidates (pts).** A candidate is a target that UniProt, HPA or GO places at the cell
   surface. All three come from the target dataset. That gave 6,553 candidates.
3. **Pick the sentences.** Keyword categories find sentences about location and topology. For each
   category the step keeps the 5 best papers, and 3 sentences from each. 5,761 genes had at least one
   sentence; 792 had none.
4. **Skip what is already answered.** Each gene's sentences get a fingerprint. If a gene's fingerprint
   matches an earlier run, the step reuses that answer instead of sending the gene again. If the sentences
   changed, the gene is sent again only if a new sentence names a direct surface assay, or a paper the
   earlier answer cites is no longer selected; otherwise the earlier answer is reused. The first run sent
   everything.
5. **Ask Claude.** Haiku 5.5 reads each gene's sentences and returns: the verdict, the reason, the topology,
   restrictions, risks, confidence and claims. Each claim names a paper and quotes a sentence. Genes are
   sent in batches of 1,000, one batch after another.
6. **Check the quotes.** A claim is dropped if its quote is not in the sentence shown, or if it cites a
   paper that was not shown. If no claim is left, the verdict becomes `insufficient_evidence`. 482 of
   27,960 claims were dropped, and 11 verdicts were demoted.
7. **Save a snapshot.** The step writes
   `gs://surfaceome_staging/<release N>/surfaceome_literature/<tag>/` once and never overwrites it. The tag
   names the model and the prompt, so changing either gives a new folder.

Genes that fail on content are retried, and a gene refused every time is left out (14 on 26.12). Genes
that fail for system reasons (timeouts, overload) are resent on a rerun.

## Part 2: the release (in `unified_pipeline`, release N+1)

1. **Pin.** `pis/config.yaml` names the snapshot to use: `surfaceome_release: '26.12'` and
   `surfaceome_tag: 'claude-haiku-5-5-pe3954a6d'`.
2. **Copy (pis).** The release copies that snapshot.
3. **Build (pts).** The `target_surface_accessibility` step keeps the targets that are in the release's own
   target dataset and writes `output/target_surface_accessibility`: one row per candidate, with no copy of
   the UniProt, HPA or GO data. Croissant metadata comes from its datamodel.

## When, who, cost

| | |
|---|---|
| When | After release N is published and before N+1 is built. The answers ship one release later (the ID lag). |
| Who | Not decided. In the precedent, clinical staging (MoA), one person stages the data and pins it in a PR. That person was David Ochoa, and he does it when new inputs are worth it, not automatically every release. |
| Steps for whoever runs it | 1. Set `input_release`, `input_run` and the date in `surfaceome_staging.yaml`. 2. Trigger the DAG. 3. Check the snapshot (counts, agreement with the last run). 4. Pin the tag in a PR. |
| Cost | First full run: about $9 ($4 Claude, $5 VMs) and 2.5 hours. Later runs send only genes whose sentences changed, so they should cost less. A new model or prompt costs about $9 again. |

## What is not done yet

- The next round in `SURFACEOME_FULL_RUN_PLAN.md` section 5: the `sentences` count in the output, a
  triage gate that adds non-candidate genes, the post-check rules R1 and R2, and an Opus judge on the
  remaining `dual_localization` answers.
- Add the release step to the `unified_pipeline` DAG (a separate follow-up PR).
- Rerun staging to check that nothing is resent (about $1).
- Decide who runs it, then open the PR.
