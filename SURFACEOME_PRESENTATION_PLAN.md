# Surfaceome pipeline: presentation plan

Plan only; no slides are built yet. Revised 2026-12-14 after Polina's feedback. When built, the deck
follows the `minimal-ot-deck` skill (Open Targets deck, so Roboto; schemas of filled boxes, OTME palette).

## The talk

| | |
|---|---|
| Audience | The platform coordinator and the informatics director |
| Length | 10 minutes: 5 content slides between the title and the summary, backup after |
| Ends on | A status update. No decision is asked for. |
| Detail | High level, with real examples from the 26.12 run. The rest goes to backup. |

**Primary message.** Database flags alone cannot say which targets a binder can reach. Deliverome's
literature method can, and it now runs inside the Open Targets pipeline. On their benchmark it comes close
to their own results, a run costs about $9, and the output can sit on the target page next to UniProt and HPA.

**Titles read alone, in order.**

1. Surfaceome in the Open Targets pipeline: status, December 2026
2. UniProt, HPA and GO disagree on which proteins sit at the cell surface, and Deliverome's literature method can settle it
3. We keep Deliverome's evidence rules and verdicts, and feed them Open Targets literature and checks
4. On SurfaceBench we get 91% of verdicts right, against their 92.5%; on all genes we agree on 79%
5. A full run takes 2.5 hours and about $9; reaching every protein-coding gene adds about $35–50
6. On the target page, a Surface tab would sit beside UniProt and HPA and bring all four calls together
7. The pipeline runs end to end; the next round fixes the main error and widens it to all protein-coding genes

## Slide order

| # | Point | Figure | Time |
|---|---|---|---|
| 1 | Title. | Title only. | 0:15 |
| 2 | Left: the three sources overlap poorly. Right: Deliverome's solution, which we integrate and run over every protein-coding gene. | Left: UpSet plot (bars with dots below), in the style of their paper (F1). Right: one sand box for the solution. | 1:30 |
| 3 | How it works, from literature to verdict. Open Targets parts in blue, Deliverome parts in dark red. One real CD19 sentence travels through the flow. | Flow schema (F2). | 2:00 |
| 4 | Benchmark results, and why the two agreement numbers differ. | SurfaceBench bars (F3) and our-against-theirs verdict matrix (F4). Three short "why" boxes. | 2:00 |
| 5 | Run specifics: models, judge, time, cost, today and for all protein-coding genes. | Dashboard of tiles (skill rule for organisational detail). | 1:15 |
| 6 | Mock target page: a new Surface tab in the Subcellular Location section. | Mock-up (F5): designs A and B side by side. | 1:30 |
| 7 | Summary: done, next, open, contact. | Three columns of boxes. | 0:30 |

Total about 9 minutes, leaving 1 minute of slack.

## Slide content and numbers

Sources: W = `SURFACEOME_PIPELINE_WALKTHROUGH.md`, P = `SURFACEOME_FULL_RUN_PLAN.md`, O =
`SURFACEOME_OUTPUT_OPTIONS.md`, A = `pts/src/pts/transformers/surfaceome/AMENDMENTS.md`. **D** marks
numbers read on 2026-12-14 from the 26.12 data, read-only: the full-run snapshot
`gs://surfaceome_staging/26.12/surfaceome_literature/claude-haiku-5-5-pe3954a6d/`, the 26.12 target
dataset staged in `gs://surfaceome_staging/runs/2026-12-04/input/`, and their files in
`gs://surfaceome_staging/eval/e7a1497/`. The source calls use the step's own `candidates()` code.

### Slide 2: the problem and the solution

**Left: UpSet plot of surface calls over protein-coding genes (D).** 20,107 protein-coding genes in 26.12;
6,219 have at least one surface call.

| Set | Genes |
|---|---|
| GO | 5,157 |
| UniProt | 3,607 |
| HPA | 2,275 |

| Intersection | Genes |
|---|---|
| GO + UniProt | 2,516 |
| GO only | 1,312 |
| GO + HPA + UniProt | 961 |
| HPA only | 932 |
| GO + HPA | 368 |
| UniProt only | 116 |
| HPA + UniProt | 14 |

- Only 961 genes have all three flags.
- Our candidate list has 6,553 targets: these 6,219 plus 334 that are not protein-coding, mostly Ig and TCR
  segments (D).
- Their catalogue uses other definitions for the same three flags (UniProt 3,092, GO 1,998, HPA 2,050 over
  19,324 genes; D). So the bars will not match their paper's figure. Say this in the footnote.
- Optional callout, kept out of the plot: HPA alone flags 933 candidates, and the literature calls 614 of
  them `no` and 13 `yes` (O).

**Right: the solution box (sand).**

- Deliverome's Accessible Surfaceome reads the literature for each gene and decides whether a binder can
  reach it from outside the cell: `yes`, `contextual` or `no`, with a reason.
- We integrate it into the Open Targets pipeline. Today it runs on the 6,553 database candidates (W).
- Next round: a triage gate adds the other protein-coding genes, about 13,500 (P section 5).

`[Gap: their UpSet figure]`. Polina will send the plot from their paper; F1 copies its layout with our data.

### Slide 3: how it works

Flow, left to right, with the colour of each box. Blue = Open Targets, dark red = Deliverome.

| Step | What | Colour |
|---|---|---|
| Literature | Europe PMC sentences in the Open Targets literature match. NER grounding decides which gene a sentence is about (A 1.1). | Blue |
| Candidates | Targets UniProt, HPA or GO place at the surface, from the target dataset (A 1.2). | Blue |
| Keywords | 11 keyword categories, their patterns, copied verbatim, and their paper gate. We add an `intracellular` category (A 2.1). | Dark red, with a small blue part |
| Sentence selection | Their section weights and budget: 5 best papers per category, 3 sentences each; their title filter (A 2.2). | Dark red |
| UniProt block | The gene's UniProt locations and function text, quotable (A 1.6). | Blue |
| Claude | One structured call per gene. The prompt is condensed from their three prompts (A 1.6). | Blue box, dark red prompt label |
| Verdict | Their verdicts, 19 reasons, topology, risks, claim and evidence types (A 1.3–1.5). We add `insufficient_evidence`. | Dark red, with a small blue part |
| Quote check | Every quote must be in a sentence shown; else the claim is dropped (A 1.5). | Blue |
| Snapshot and release | Write-once snapshot, reruns resend only changed genes, release copies the pinned answers (W). | Blue |

**Worked example on the diagram: CD19 (D).** 78 sentences read; the verdict rests on 6 checked claims.
Show one sentence under the Literature box and follow it to the Verdict box:

- Sentence (PMID 33563755, results, 2021): "The proteins with higher cell surface abundance include the
  IgM-BCR and CD19…"
- Its claim: `surface_expression`, `supports`, evidence `mass_spec_surfaceome`.
- Verdict: `yes`, `classical_surface_receptor`, `single_pass_T1`, confidence `high`, restricted to
  B-lineage cells, risk `co_receptor`.

### Slide 4: results

**SurfaceBench (147 curated genes)**

| | Right | Differ | Score | Source |
|---|---|---|---|---|
| Ours, run 5, all 147 asked | 133 of 146 answered | 13 | 91.1% (85.4–94.7) | A 2.6 |
| Their release | 136 of 147 | 11 | 92.5% | A 2.5 |
| Ours, full run, the 122 that are candidates | 112 of 122 | 10 | 91.8% | D |

- The 10 that differ in the full run: CD74, GPNMB, BDKRB1 (truth `yes`, ours `contextual`); JAK2, TYK2,
  PRAME, ITPR1, APOB (truth `no`, ours `contextual`); DLL3, ALPG (truth `contextual`, ours `yes`) (D).
- 25 SurfaceBench genes are not database candidates, so the full run never asked about them (D).
  This is what the triage gate is for.

**All genes: ours against their release, both answered (D).** 4,038 of 5,088 agree, 79.4%, kappa 0.67 (A).
1,050 differ.

| Ours ↓ / theirs → | no | contextual | yes |
|---|---|---|---|
| no | 1,862 | 180 | 41 |
| contextual | **421** | 338 | 206 |
| yes | 37 | 165 | 1,838 |

- The largest cell: their `no`, our `contextual`, 421 genes, 350 of them `dual_localization` (D).

**Why the two numbers differ (three boxes).**

1. SurfaceBench is small and its genes are well studied, with clear literature. The whole proteome is not.
   Its interval is about ±5 points (P).
2. Their release is another model's answer, not ground truth (P). Their release agrees with their own
   published replicate run on 33 of 49 genes, kappa 0.48 (A 2.5).
3. Our main error: the model reads "at the plasma membrane" as a surface pool even when the protein sits on
   the inner face (P weak point 1). The next round targets it.

### Slide 5: run specifics

Dashboard tiles:

| Tile | Entries |
|---|---|
| Models | Extraction: Claude Haiku 5.5. Judge: Opus 5.5, in evaluations today; on about 465 `dual_localization` answers next round. Triage gate: Haiku, then Sonnet 5.5 to compare (A 2.3, P 5). |
| Run today | 6,553 candidates; 2.5 hours: the sentence pass, then 6 batches of about 20 minutes (A). |
| Cost today | About $9: $4 Claude, $5 VMs (W). Reruns resend only changed genes; a new model or prompt costs about $9 again (W). |
| All protein-coding genes | Triage gate on about 13,500 more genes: Haiku about $35–50 in all; Sonnet about $130–230. R1 and R2 resend every gene, about $4. Opus judge about $12 (P 5). |
| When | Between releases, on a published release; answers ship one release later (W). |
| Who | Not decided. The MoA precedent: one person stages and pins in a PR (W). |

`[Gap: time for the whole protein-coding run]`. The docs give no time for it.

### Slide 6: mock target page

The real Subcellular Location section (checked on CD19, 2026-12-14): a SwissBioPics cell drawing on the
left; one tab per source with data (UniProt, HPA); the locations listed on the right. GO is a separate
section further down the page.

The mock adds a **Surface** tab next to UniProt and HPA. It brings together the three sources the platform
already has and the pipeline's answer. Real data for CD19 (D):

| Part | CD19 |
|---|---|
| UniProt | surface (Cell membrane; Membrane raft) |
| HPA | no surface call |
| GO | surface |
| Literature | `yes`, `classical_surface_receptor`, confidence `high` |
| Topology | `single_pass_T1` |
| Restriction | cell type: "B-lineage cells; plasma cells lack surface CD19" |
| Risk | `co_receptor` |
| Evidence | 6 claims from 5 papers; 78 sentences read |

Decided 2026-12-14: show both designs side by side, for the platform team to react to:

- **A. Source strip and verdict card.** Four rows (UniProt, HPA, GO, literature), each with a surface
  mark. Below them, the verdict card and the claims as a table of PMID, section, year, evidence type.
- **B. Membrane drawing and card.** A small drawing of the topology showing which part faces outside, the
  verdict card beside it, and the four sources as a row of marks.

A second example for a contrast, if wanted: CALR. Only GO flags it, and the literature says `contextual`,
`cell_state_induced`, on dying cells (D).

### Slide 7: summary

- Done: full staging run on every candidate (2026-12-10); snapshot pinned; release dataset built (A).
- Next: R1 and R2, the Opus judge, the triage gate to all protein-coding genes, `sentences` in the output;
  then the release step in `unified_pipeline` (P 5, W).
- Open: who runs it each release; the PR, once the pipeline is settled (W).
- Contact: `[Gap: contact email]`.

## Backup slides

| # | Title | Content |
|---|---|---|
| B1 | Backup: how our pipeline differs from Deliverome's, and why | Table below. |
| B2 | Backup: the dataset as it will be on the platform and in downloads | Field schema, with CD19's row and one claim traced to its sentence. |
| B3 | Backup: what yes, contextual and no mean, with real genes | Three examples below. |
| B4 | Backup: where we and Deliverome disagree | Three examples below. |
| B5 | Backup: known limits and the next round | Below. |

### B1: differences and reasons (A 1.1–2.3)

| | Theirs | Ours | Why |
|---|---|---|---|
| Text | Full-text clips from Europe PMC and PubTator searches | Sentences from the Open Targets literature match | Reuse what the pipeline already has; no search per gene |
| Background knowledge | Triage may use the model's trained knowledge | Sentences only; knowledge helps read, never supplies a fact | Every verdict traces to a citable sentence |
| Agents | Planner, trim, select, builders, synthesizer | One structured call per gene | Cost: about $4 per full run on Haiku |
| Verdicts | `yes`, `contextual`, `no` | Plus `insufficient_evidence` | Sentence-only input would otherwise force a guess |
| Quotes | Copied from the clip by code | Written by the model, then checked | The model writes its quotes, so they are checked |
| Database lines | No UniProt location in triage | UniProt location and function lines, quotable | Fixed most `no` errors on kinases and ER proteins (run 2 to run 5) |
| Gene set | Every gene | Database candidates; triage gate next round | Cost and noise; the gate closes the gap |

### B2: dataset schema (O, decision of 2026-12-11)

Fields: `targetId`, `verdict`, `reason`, `topology`, `restrictions`, `risks`, `confidence`, `claims`
(pmid, pmcid, section, year, claimType, direction, evidenceType; no quote text), and the new `sentences`.

CD19 row (D): `ENSG00000177455`, `yes`, `classical_surface_receptor`, `single_pass_T1`, restriction
B-lineage, risk `co_receptor`, `high`, 6 claims, 78 sentences.

Trace one claim to where a reader finds it: claim `pmid 27089853`, `results`, 2016,
`surface_expression`, `supports`, `immunofluorescence`. The sentence, in that paper's results: "CD38 and
CD19 were expressed on the surface of the plasma membranes of all of these three cell lines…" The release
publishes the pointer, not the quote.

`[Gap: sentences field status]`. Decided 2026-12-11; another session is changing the release step now.
Check it is built before showing it.

### B3: what yes, contextual and no mean (D)

| Verdict | Gene | Answer | One sentence |
|---|---|---|---|
| `yes` | CLDN18 | `multipass_with_exposed_loops`; restricted to gastric tumour cells with membranous CLDN18.2 | "Claudin-18 has four transmembrane domains, a cytoplasmic tail, and two extracellular loops." (PMID 42932274) |
| `contextual` | CALR | `cell_state_induced`, on dying cells (apoptosis) | Flow cytometry on cells with an intact membrane shows it moving from the ER to the surface (PMID 36291841) |
| `no` | CYP2C9 | `endomembrane_resident`; HPA alone calls it surface | "CYP2C9 localizes to the endoplasmic reticulum…" (PMID 23840633) |

All three agree with their release (D). CLDN18 and CALR also agree with SurfaceBench; CYP2C9 is not in it.

### B4: disagreements (D)

| Gene | SurfaceBench | Theirs | Ours | Why |
|---|---|---|---|---|
| TYK2 | `no` | `no` | `contextual`, `dual_localization` | Membrane staining in breast tissue read as a surface pool; a kinase on the inner face (the main error) |
| CD74 | `yes` | `yes` | `contextual`, `dual_localization` | Sentences stress an intracellular pool and surface on activated T cells |
| ITPR1 | `no` | `no` | `contextual`, `cell_state_induced` | One sentence on cells expressing HIV-1 Gag |

### B5: known limits and the next round (P 3, P 5, A)

- Inner-face misreading: their `no`, our `contextual`, 421 genes (D). Fix: R2 (299 genes) and the Opus judge
  (about 465 answers, about $12).
- A positive answer with no supporting claim: R1, 224 genes.
- R1 and R2 change no SurfaceBench verdict; each lifts agreement with their release to about 82%.
- 792 candidates with no sentences get no answer; their release answers 559 of them, mostly olfactory
  receptors and Ig/TCR segments.
- 14 genes refused on every attempt, mostly virus entry receptors.

## Figures still to make

| Id | Slide | What | Data | Kind |
|---|---|---|---|---|
| F1 | 2 | UpSet plot of UniProt, HPA, GO surface calls over protein-coding genes | Slide 2 tables (D) | Chart, in their paper's style |
| F2 | 3 | Flow from literature to verdict, blue and dark red, CD19 sentence | Slide 3 table | Schema, native shapes |
| F3 | 4 | SurfaceBench: ours against theirs, with intervals | Slide 4 table | Chart |
| F4 | 4 | Ours-by-theirs verdict matrix, the 421 cell highlighted | Slide 4 matrix (D) | Table or heatmap |
| F5 | 6 | Mock Subcellular Location section with a Surface tab, CD19 | Slide 6 table (D); a screenshot of the real section | Mock-up |
| F6 | B2 | Dataset schema with the CD19 row | B2 | Schema |

## Open points before building

- `[Gap: their UpSet figure]`: Polina sends it.
- `[Gap: Deliverome colour]`: take their dark red from Deliverome's website or paper at build time. The
  skill keeps text black and fills light, so the blue and dark red go on box fills as light tints, with a
  legend. The skill's red `961714` stays for draft gaps, so it should not also mean Deliverome.
- `[Gap: interval for their 92.5%]`: compute the Wilson interval for 136 of 147 with the harness code.
- `[Gap: time for the whole protein-coding run]`.
- `[Gap: contact email]`.
- Copyright: the slides quote at most one short sentence per gene, as the pipeline's own claims do.
