# Surfaceome: review and plan for the full run

Branch `feature/surfaceome-staging`, 2026-12-08. Not committed. The change log is `pts/src/pts/transformers/surfaceome/AMENDMENTS.md`.

## 1. The concept in one paragraph

For every gene that UniProt, HPA or GO already places at the cell surface (6,553 candidates), we pick sentences about it from the Open Targets literature match. The selection uses their keywords, paper gate and per-category budget. We add the gene's UniProt lines and ask Claude one structured question: can a binder reach this protein from outside the cell (yes / contextual / no / insufficient_evidence)? The answer carries a reason, topology, restrictions, risks and claims. Each claim quote is checked against the sentences it cites. The step runs in its own staging DAG and writes a snapshot. A release step turns the snapshot into `target_surface_accessibility`, published without quotes.

## 2. Where we stand

| | Result |
|---|---|
| SurfaceBench, best run (run 5, Haiku) | 133/146 verdicts right on answered genes (91.1%); their release 92.5% |
| Agreement with their release, all candidates (Haiku) | 79%, kappa 0.67 |
| Our own repeat runs | kappa 0.90–0.95 (about 1 gene in 20 changes answer) |
| Candidates with sentences | 5,761 of 6,553 (792 get no answer) |
| Cost so far per full Haiku run | about $4 |

## 3. Weak points

1. **Too many "contextual" calls for proteins inside the cell.** 443 candidates their release calls "no" get our contextual verdict, 369 of them as dual_localization. The model reads "at the plasma membrane" as a surface pool even when the protein is on the inside face. Run 6 fixed many of these but turned three true surface proteins contextual, so it scored lower on SurfaceBench.
2. **Haiku only.** Every evaluation, and now the full run, uses Haiku. A larger model might do better, but it was not tested (decided 2026-12-08).
3. **Claims are only half right in detail.** The judge says the claims are fully faithful for 71 of 139 genes. The verdict is usually still supported (133 of 139). The faults are per-claim: a wrong evidence type, or a quote about another protein. The release publishes these claims, without quotes.
4. **Thin evidence for many genes.** 1,065 candidates have no sentence from a surface assay, so their verdict rests on UniProt lines and review statements (confidence "low"). 792 candidates have no sentences at all and get no row.
   - Checked 2026-12-09 against the 26.12 match. Only 28 of the 792 are absent from it. The rest are named in papers (median 14), but in gene lists (GWAS hits, expression signatures) with no statement of where the protein sits. In a 5% sample, 3,109 of their sentences gave 36 keyword hits, all false (for example "MMP" in a gene list), and the paper gate removed them correctly. Mostly olfactory receptors (345), Ig/TCR segments (about 180), GAGE and ZNF.
   - Their release did answer 559 of the 792 (142 yes, mostly ORs as `multipass_with_exposed_loops`; 245 contextual; 172 no). We send no request without a literature sentence, so this is a coverage gap against theirs, not a filter bug.
   - The 1,060 without a surface-assay sentence are well studied (median 131 papers), but their papers describe them only as intracellular or by topology. Most are not surface proteins (CYP2C9, POLE, ADH1B, PEX5) and were pulled in by HPA-only or broad GO calls. Their release says `no` for 577 of them.
   - None of the 147 SurfaceBench genes is in either group, so our scores do not cover them.
5. **The staging step has never run end to end.** Every run so far used the evaluation harness, which shares its request code with the step. The step's record store, carry-forward, snapshot publishing, DAG and release step are tested only in unit tests.
6. **Placeholders are still open.** The input release and run, the pts image, and the snapshot tag the release copies.
7. **The yardsticks are limited.** SurfaceBench has 147 genes (an interval of about ±5 points). Their release is another model's output, not ground truth.

## 4. Plan for the full run

Decided 2026-12-08: run 5's prompt (reverted run 6's, commit `d344861f`), Haiku 5.5 for the full run, with no Opus check (commit `eed87e87`). No more prompt tests.

Each step that spends money or creates cloud resources still needs your go-ahead.

1. **(Done 2026-12-10, `fef063d0`, `b168eabd`.) Fill the placeholders.** Set the input release (26.12) and its pipeline run, as the evaluation used. Set the pis version, and build a pts image from this branch.
2. **(Done 2026-12-10, 50 genes, all tasks succeeded; see AMENDMENTS 2.6.) Small staging run of the real step** on about 20 genes with `max_compute` set (cents). This checks the record store, carry-forward, quote check, snapshot layout, and the release step on that snapshot.
3. **(Done 2026-12-10.) Run the `validate-pipeline-step` checklist** on the step and the release dataset. Fix what it finds.
4. **(Done 2026-12-10, about $9; 14 genes refused, kept as a known gap.) Full run** in the `surfaceome_staging` DAG on Haiku, with `max_compute` about 6,000. It should cost about $4–5, and the batches take about 1 hour.
5. **(Done 2026-12-10: 79.4%, kappa 0.67.) Check the snapshot.** Run the harness `evaluate` against it (release agreement, verdict mix, demoted verdicts, dropped claims). It should match the Haiku candidate run of 2026-12-08 (79% agreement, kappa 0.67).
6. **(Pinned and built 2026-12-10; PR not opened.) Pin and hand over.** Pin the snapshot tag in `pis/config.yaml`, then build `target_surface_accessibility` and its Croissant entry. Open the PR when you ask. Wiring into `unified_pipeline` follows in a separate PR, as agreed.

Known limits to state in the PR and docs, not to fix now: the inside-face misreading (weak point 1), per-claim faults (weak point 3), the genes with no sentences, and the one-release ID lag (D13).

## 5. Next round (decided 2026-12-11; run 2026-12-14, see AMENDMENTS)

1. **Output: add `sentences`.** The count of sentences read per gene, so the page tells "no literature found"
   from "literature inconclusive". Already in the snapshot; release step and datamodel only
   (`SURFACEOME_OUTPUT_OPTIONS.md`).
2. **Widen the gene set with a triage gate.** One model call per protein-coding gene that is not a database
   candidate (about 13,500), from its gene summary only, no papers. Its `yes` and `contextual` genes join
   the candidates for the literature step. The triage verdict never enters the dataset. First run on Haiku
   (about $35–50 in all), the second on Sonnet 5.5 (about $130–230) to compare.
   Coded 2026-12-14 (`triage.py`, settings `triage`, `triage_model`, `max_triage`): 13,888 genes on 26.12.
   Run 2026-12-14 on Haiku: 1,833 pass (theirs 1,105; 539 shared); 993 have sentences; 65.7% agreement with
   their release on these. Sonnet triage not run yet.
3. **Two free post-check rules, next to the quote check** (tested 2026-12-11 on run 5 and the full
   snapshot, no model call):
   - **R1:** a `yes` or `contextual` answer with no claim that supports surface becomes
     `insufficient_evidence`. 224 genes on 26.12 (their release: 180 `no`).
   - **R2:** a `contextual` answer with reason `dual_localization` becomes `insufficient_evidence` (changed
     from `no` on 2026-12-14: after R1, their release says `no` for only 69 of R2's 128) unless a supporting claim
     is an intact-cell surface assay (`flow_cytometry`, `surface_biotinylation`, `mass_spec_surfaceome`)
     or the topology crosses or faces out of the membrane (single or multi pass, GPCR, GPI-anchored,
     tetraspanin, peripheral outer). 299 genes on 26.12 (their release: 214 `no`).
   - Neither changes any SurfaceBench verdict (still 133 of 146). Agreement with their release goes from
     79.4% to about 82% for each. They change the published answer, so they need a new snapshot tag;
     the tag is also the record store's key, so the new tag resends every gene (about $4 on Haiku). They
     ship with the widened Haiku run (item 2), adding about $4 to it.
4. **Make the verdict and reason agree** (decided 2026-12-14). In the full run 12 of 5,747 answers have a
   reason their verdict does not allow (7 `no` with `lysosomal_exocytosis`), so the pinned 26.12 snapshot
   fails the dataset's `reason_fits_verdict` check. The model writes the verdict, then a reason, and the
   output schema checks each against its own list but not the pair.
   - **Enforce the pair in the extraction schema:** one shape per verdict, each with its own reason list,
     so a mismatched pair cannot be produced. First confirm that Claude structured outputs accept this
     schema. A schema change gives a new tag; it ships with the next Haiku run (item 2).
   - **Safety net in staging:** a reason the verdict does not allow becomes `other`, keeping the verdict;
     the model's reason stays in the snapshot (`modelReason`). Next to the quote check, R1 and R2.
5. **Judge the remaining dual_localization answers.** After R2, Opus 5.5 judges every `contextual` answer
   with reason `dual_localization` (407 on 26.12, about $11); one it finds unsupported becomes
   `insufficient_evidence`, as a failed quote check does. This targets the inside-face misreading (weak
   point 1). The judge moves from the evaluation harness into the staging step for these genes only.
   Coded 2026-12-14 as a narrow judge (`outward_judge.py`): one question, whether a sentence shows part
   of the protein reachable from outside the cell; `not_shown` demotes, `unclear` keeps the answer.
   Run 2026-12-14: 486 judged, 70 demoted, 15 refused. Candidates now agree with their release 84.3%
   (79.4% before); SurfaceBench 120 of 129 answered. Pinned and built the same day: 8,368 rows, valid.
