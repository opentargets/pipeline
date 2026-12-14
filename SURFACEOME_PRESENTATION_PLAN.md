# Surfaceome pipeline: presentation plan

Plan only; no slides are built yet. Revised 2026-12-14 after Polina's feedback, then for the full run with
triage and judge of the same day. When built, the deck
follows the `minimal-ot-deck` skill (Open Targets deck, so Roboto; schemas of filled boxes, OTME palette).

## The talk

| | |
|---|---|
| Audience | The platform coordinator and the informatics director |
| Length | 10 minutes: 5 content slides between the title and the summary, backup after |
| Ends on | A status update. No decision is asked for. |
| Detail | High level, with real examples from the 26.12 run. The rest goes to backup. |

**Primary message.** Database flags alone cannot say which targets a binder can reach. Deliverome's
literature method can, and it now runs inside the Open Targets pipeline over every protein-coding gene. On
their benchmark it matches their own results, a run takes about 3 hours, and the output can sit on the target
page next to UniProt and HPA.

**Titles read alone, in order.**

1. Surfaceome in the Open Targets pipeline: status, December 2026
2. UniProt, HPA and GO disagree on which proteins sit at the cell surface, and Deliverome's literature method can settle it
3. We keep Deliverome's evidence rules and verdicts, and feed them Open Targets literature and checks
4. On SurfaceBench we get 135 of 147 right, against their 136; on all genes we agree with them on 82%
5. A run over every protein-coding gene took 3 hours; the next should take about 1
6. On the target page, a Surface tab would sit beside UniProt and HPA and bring all four calls together
7. The pipeline runs end to end on every protein-coding gene; next, pin the run and compare a second triage model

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
**D2** marks numbers read on 2026-12-14 from the full run with triage and judge, read-only:
`gs://surfaceome_staging/26.12/surfaceome_literature/claude-haiku-5-5-pa3ca4ded/` (8,368 genes; not
pinned yet, so the release still copies the D snapshot). Slides 4, 5 and B4, B5 use D2. The examples on
slides 3, 6 and B2, B3 still come from D (see Open points).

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
- We integrate it into the Open Targets pipeline. It reads the literature for the 6,553 database
  candidates (W).
- A triage gate checks the other 13,888 protein-coding genes from their gene summary; 1,833 pass and are
  read too (A, D2).

`[Gap: their UpSet figure]`. Polina will send the plot from their paper; F1 copies its layout with our data.

### Slide 3: how it works

Flow, left to right, with the colour of each box. Blue = Open Targets, dark red = Deliverome.

| Step | What | Colour |
|---|---|---|
| Literature | Europe PMC sentences in the Open Targets literature match. NER grounding decides which gene a sentence is about (A 1.1). | Blue |
| Candidates | Targets UniProt, HPA or GO place at the surface, from the target dataset (A 1.2). | Blue |
| Triage | Every other protein-coding gene, from its gene summary alone; `yes` and `contextual` join the candidates. Prompt adapted from their surface triage prompt (A). | Dark red, with a small blue part |
| Keywords | 11 keyword categories, their patterns, copied verbatim, and their paper gate. We add an `intracellular` category (A 2.1). | Dark red, with a small blue part |
| Sentence selection | Their section weights and budget: 5 best papers per category, 3 sentences each; their title filter (A 2.2). | Dark red |
| UniProt block | The gene's UniProt locations and function text, quotable (A 1.6). | Blue |
| Claude | One structured call per gene. The prompt is condensed from their three prompts (A 1.6). | Blue box, dark red prompt label |
| Verdict | Their verdicts, 19 reasons, topology, risks, claim and evidence types (A 1.3–1.5). We add `insufficient_evidence`. | Dark red, with a small blue part |
| Quote check | Every quote must be in a sentence shown; else the claim is dropped (A 1.5). | Blue |
| Rules and judge | R1: a positive answer needs a supporting claim. R2: `dual_localization` needs an intact-cell assay or an outward topology. Opus judges the `dual_localization` answers left. Each failure gives `insufficient_evidence` (A). | Blue |
| Snapshot and release | Write-once snapshot, reruns resend only changed genes, release copies the pinned answers (W). | Blue |

**Worked example on the diagram: CD19 (D).** 78 sentences read; the verdict rests on 6 checked claims.
Show one sentence under the Literature box and follow it to the Verdict box:

- Sentence (PMID 33563755, results, 2021): "The proteins with higher cell surface abundance include the
  IgM-BCR and CD19…"
- Its claim: `surface_expression`, `supports`, evidence `mass_spec_surfaceome`.
- Verdict: `yes`, `classical_surface_receptor`, `single_pass_T1`, confidence `high`, restricted to
  B-lineage cells, risk `co_receptor`.

### Slide 4: results

**SurfaceBench (147 curated genes), full run of 2026-12-14 (D2)**

| | Right | Differ or no answer | Score (95% interval) | Source |
|---|---|---|---|---|
| Ours, all 147, a triage `no` counted as `no` | 135 of 147 | 12 | 91.8% (86.3–95.3) | A, D2 |
| Ours, the 129 answered | 120 of 129 | 9 | 93.0% (87.3–96.3) | A, D2 |
| Their release | 136 of 147 | 11 | 92.5% (87.1–95.8) | A 2.5, D |

Intervals are Wilson intervals, computed on 2026-12-14. Show the first and last rows; they overlap almost
completely. On the 2026-12-10 run it was 112 of 122 answered (D).

- The 9 answered that differ: PRAME, ATG9A, LYN, ITPR1, ITPR3 (truth `no`, ours `contextual`); GPNMB
  (truth `yes`, ours `contextual`); DLL3, TGFB1, ALPG (truth `contextual`, ours `yes`). 6 of the 9 are
  `contextual`, `dual_localization` (D2).
- The 3 more that count against us over 147: KLK2 (truly `contextual`, triaged `secreted_only`), EFNA4
  (refused), TYK2 (`insufficient_evidence` by rule R2) (A, D2).
- 16 SurfaceBench genes are not database candidates and triage rejects them; 15 of these are truly `no` (A).

**All genes: ours against their release, both answered (D2).** 4,384 of 5,341 agree, 82.1%, kappa 0.71.
On the database candidates alone, 84.3% (A), up from 79.4% on 2026-12-10. 957 differ.

| Ours ↓ / theirs → | no | contextual | yes |
|---|---|---|---|
| no | 2,102 | **314** | 52 |
| contextual | **198** | 352 | 144 |
| yes | 45 | 204 | 1,930 |

- Their `no`, our `contextual`: 198 genes, 119 of them `dual_localization` (D2). This was 421 on
  2026-12-10 (D): rules R1 and R2 and the judge took most of them.
- Their `contextual`, our `no`: 314 genes, now the largest cell. Our reasons: `secreted_only` 109,
  `endomembrane_resident` 79, `cytoplasmic` 73 (D2). 131 of the 314 are triage genes, where agreement is only
  65.7% (A).

**Why the two numbers differ (three boxes).**

1. SurfaceBench is small and its genes are well studied, with clear literature. The whole proteome is not.
   Its interval is about ±5 points.
2. Their release is another model's answer, not ground truth (P). Their release agrees with their own
   published replicate run on 33 of 49 genes, kappa 0.48 (A 2.5).
3. Our main remaining error: the model reads "at the plasma membrane" as a surface pool even when the
   protein sits on the inner face (P weak point 1). Rules and the judge cut it from 421 genes to 198; it
   still causes 6 of our 9 SurfaceBench misses.

### Slide 5: run specifics

Dashboard tiles:

| Tile | Entries |
|---|---|
| Models | Triage and extraction: Claude Haiku 5.5. Judge: Opus 5.5. A Sonnet 5.5 triage run to compare is proposed, not approved (A). |
| Genes | 20,107 protein-coding genes: 13,888 triaged, 1,833 pass. 8,368 read in the literature step: 6,737 answered, 18 refused, mostly pathogen entry receptors (TMPRSS2, LDLR, NPC1, SV2A) (A, D2). |
| Checks | Quote check: 30,591 claims valid, 164 dropped. Rule R1: 286 genes. Rule R2: 187. Judge: 486 judged; 340 shown, 61 unclear, 70 not shown and so demoted, 15 refused (A). |
| Time | 3 h 16 min on 2026-12-14: triage 16 min, the sentence pass 36 min, 7 extraction batches of about 21 min one after another, then the judge. With 5,000 genes per batch, the next run should take about 1 hour (A). |
| Cost | Not measured; estimated $20–25 before the run (A). Reruns resend only changed genes (W). |
| When | Between releases, on a published release; answers ship one release later (W). |
| Who | Not decided. The MoA precedent: one person stages and pins in a PR (W). |

Verdicts over all 8,368 genes read (D2): `yes` 2,233, `contextual` 701, `no` 2,474, `insufficient_evidence`
2,960 (839 of these are triage genes with no sentences). A small bar under the tiles if there is room.

`[Gap: measured cost]`. Read the billing for 2026-12-14 before the talk; otherwise say "estimated".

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

- Done: full run on every candidate (2026-12-10), pinned, release dataset built. Full run on every
  protein-coding gene with triage, rules and the Opus judge (2026-12-14) (A).
- Next: pin the 2026-12-14 run; a Sonnet triage run to compare, if approved; `sentences` in the output;
  then the release step in `unified_pipeline` (A, P 5, W).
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
| Agents | Planner, trim, select, builders, synthesizer | One structured call per gene, then rules and an Opus judge on `dual_localization` | Cost: about $4 of Claude for the candidates on Haiku (2026-12-10, W) |
| Verdicts | `yes`, `contextual`, `no` | Plus `insufficient_evidence` | Sentence-only input would otherwise force a guess |
| Quotes | Copied from the clip by code | Written by the model, then checked | The model writes its quotes, so they are checked |
| Database lines | No UniProt location in triage | UniProt location and function lines, quotable | Fixed most `no` errors on kinases and ER proteins (run 2 to run 5) |
| Gene set | Every gene, Sonnet triage | Database candidates, plus genes a Haiku triage passes | Cost and noise. The two triages pass different genes: 539 both, 761 only ours, 566 only theirs (A) |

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

### B4: disagreements (D2)

| Gene | SurfaceBench | Theirs | Ours | Why |
|---|---|---|---|---|
| LYN | `no` | `no`, `inner_leaflet_anchored` | `contextual`, `dual_localization`, low | A Src kinase on the inner leaflet. One flow cytometry sentence reports extracellular LYN in K562 cells; the model reads it as a surface pool (the main error) |
| ITPR1 | `no` | `no`, `endomembrane_resident` | `contextual`, `dual_localization`, low | Reviews say surface localization "has been reported" in some cell types; UniProt says ER membrane |
| DLL3 | `contextual` | `yes` | `yes`, restricted to small cell lung cancer cells | Both pipelines say `yes` from flow cytometry on tumour cells; SurfaceBench says `contextual`, as normal cells keep it in the Golgi. Here the benchmark, not the method, sets the score |

Fixed since 2026-12-10, a line under the table: TYK2 (kinase, was `contextual`) is now
`insufficient_evidence` by rule R2; CD74 (was `contextual`) is now `yes`, as in SurfaceBench (D2).

### B5: known limits and the next round (A, D2)

- Inner-face misreading remains: their `no`, our `contextual`, 198 genes, 119 of them `dual_localization`
  (421 on 2026-12-10). It causes 6 of our 9 SurfaceBench misses.
- The judge demoted 70 answers; their release says `no` for 36 of them, `yes` for 17 and `contextual` for 17.
- Triage: ours (Haiku) passes 1,833 genes, theirs (Sonnet) 1,105; they share only 539. Of the 993 of ours
  with sentences, 445 end `no`. Agreement on triage genes is 65.7%. Next: a Sonnet triage run to compare,
  not approved yet.
- `insufficient_evidence` is 2,960 of 8,368 genes (D2): 1,631 have no sentences (839 triage genes, 792
  candidates), 786 are the model's own answer, 286 come from R1, 187 from R2, 70 from the judge. None comes
  from the quote check now.
- 18 genes refused, mostly pathogen entry receptors (TMPRSS2, LDLR, NPC1, SV2A).
- Not pinned yet: the release still copies the 2026-12-10 snapshot.

## Figures still to make

| Id | Slide | What | Data | Kind |
|---|---|---|---|---|
| F1 | 2 | UpSet plot of UniProt, HPA, GO surface calls over protein-coding genes | Slide 2 tables (D) | Chart, in their paper's style |
| F2 | 3 | Flow from literature to verdict, blue and dark red, CD19 sentence | Slide 3 table | Schema, native shapes |
| F3 | 4 | SurfaceBench: ours (135 of 147) against theirs (136 of 147), with intervals | Slide 4 table (D2) | Chart |
| F4 | 4 | Ours-by-theirs verdict matrix, the 198 and 314 cells highlighted | Slide 4 matrix (D2) | Table or heatmap |
| F5 | 6 | Mock Subcellular Location section with a Surface tab, CD19 | Slide 6 table (D); a screenshot of the real section | Mock-up |
| F6 | B2 | Dataset schema with the CD19 row | B2 | Schema |

## Open points before building

- `[Gap: their UpSet figure]`: Polina sends it.
- `[Gap: Deliverome colour]`: take their dark red from Deliverome's website or paper at build time. The
  skill keeps text black and fills light, so the blue and dark red go on box fills as light tints, with a
  legend. The skill's red `961714` stays for draft gaps, so it should not also mean Deliverome.
- `[Gap: measured cost]` of the 2026-12-14 run; estimated $20–25.
- Examples come from the pinned 2026-12-10 snapshot (D). If the 2026-12-14 run is pinned before the talk,
  re-read them: CD19 keeps `yes`, `classical_surface_receptor`, `single_pass_T1`, `high`, `co_receptor`,
  but now has 4 claims (UniProt and 3 papers), restriction "B cells", and neither example sentence (PMID
  33563755, 27089853). A replacement: PMID 38850533, results, 2024, `functional_assay`, "Properly folded CD19
  is trafficked to the cell surface by forming a complex with the tetraspanin CD81" (D2). CLDN18, CALR and CYP2C9 keep their verdicts (D2).
- `[Gap: contact email]`.
- Copyright: the slides quote at most one short sentence per gene, as the pipeline's own claims do.
