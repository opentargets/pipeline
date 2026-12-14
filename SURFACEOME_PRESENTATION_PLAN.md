# Surfaceome pipeline: presentation plan

Plan only; no slides are built yet. Last revised 2026-12-14, for Polina's decisions on the pinned full run.
When built, the deck follows the `minimal-ot-deck` skill: Roboto, schemas of filled boxes, OTME palette,
black text.

## The talk

| | |
|---|---|
| Audience | The platform coordinator and the informatics director |
| Length | 10 minutes: 5 content slides between the title and the summary, backup after |
| Ends on | A status update. No decision is asked for. |
| Detail | High level, one idea per slide, real examples from the pinned 26.12 run. The rest goes to backup. |

**Primary message.** Database flags alone cannot say which targets a binder can reach. Deliverome's
literature method can. It now runs inside the Open Targets pipeline over every protein-coding gene, scores
as well as theirs on their benchmark, and its answer can sit on the target page next to UniProt and HPA.

**Titles read alone, in order.**

1. Surfaceome in the Open Targets pipeline: status, December 2026
2. UniProt, HPA and GO disagree on which genes sit at the cell surface, and Deliverome's literature method can settle it
3. We keep Deliverome's evidence rules and verdicts, and feed them Open Targets literature and checks
4. On SurfaceBench we get 135 of 147 right, against their 136; on all genes we agree with them on 82%
5. A run over every protein-coding gene took 3 hours; the next should take about 1
6. On the target page, a Surface tab would sit beside UniProt and HPA and bring all four calls together
7. The pipeline runs end to end on every protein-coding gene; next, a second triage model and the release pipeline

## Slide order

| # | One idea | Figure | Time |
|---|---|---|---|
| 1 | Title. | Title only. | 0:15 |
| 2 | The three sources overlap poorly; Deliverome's method settles it, and we run it on every protein-coding gene. | Left: UpSet plot (F1). Right: one sand box. | 1:30 |
| 3 | How it works, and which parts are ours and which are Deliverome's. | Flow schema with one CD19 sentence (F2). | 2:00 |
| 4 | How good it is. | SurfaceBench bars (F3), verdict matrix (F4), three "why" boxes. | 2:00 |
| 5 | What a run takes. | Dashboard of tiles and one verdict bar. | 1:15 |
| 6 | What users would see. | Mock-up, designs A and B side by side (F5). | 1:30 |
| 7 | Summary: done, next, open. | Three columns of boxes. | 0:30 |

Total about 9 minutes, leaving 1 minute of slack.

## Sources

- W = `SURFACEOME_PIPELINE_WALKTHROUGH.md`, P = `SURFACEOME_FULL_RUN_PLAN.md`,
  A = `pts/src/pts/transformers/surfaceome/AMENDMENTS.md` (the full run is its last entry, 2026-12-14).
- **S** = the pinned snapshot, read on 2026-12-14, read-only:
  `gs://surfaceome_staging/26.12/surfaceome_literature/claude-haiku-5-5-pa3ca4ded/` (full run of
  2026-12-14, 8,368 genes). Every example comes from it.
- **T** = the 26.12 target dataset (`gs://surfaceome_staging/runs/2026-12-04/input/`), with the source calls
  made by the step's own `candidates()` code; and their files in `gs://surfaceome_staging/eval/e7a1497/`
  (their release and SurfaceBench).
- Comparisons with "2026-12-10" use the earlier full run, `claude-haiku-5-5-pe3954a6d`. It was never
  released: it failed `reason_fits_verdict`, and the release config had placeholders until the 2026-12-14
  pin.

## Main slides

### Slide 2: the problem and the solution

**Left: F1, an UpSet plot of surface calls over the 20,107 protein-coding genes in 26.12 (T).** 6,219
genes have at least one surface call; only 961 have all three. Numbers and layout are in F1 below.

Footnote: "Source calls as in the pipeline's candidates step. Deliverome's figure uses five databases and
other definitions, so its numbers differ." (Their UniProt, GO and HPA flags: 3,092, 1,998 and 2,050.)

**Right: the solution box (sand).**

- Deliverome's Accessible Surfaceome reads the literature for each gene and decides whether a binder can
  reach it from outside the cell: `yes`, `contextual` or `no`, with a reason.
- We run it inside the Open Targets pipeline: on the 6,553 database candidates (A), and on the other
  13,888 protein-coding genes through a triage step (A).

### Slide 3: how it works

Flow, left to right. Fill colours are in F2 below.

| Step | What | Whose |
|---|---|---|
| Literature | Europe PMC sentences from the Open Targets literature match (A 1.1). | Ours |
| Candidates | Targets UniProt, HPA or GO place at the surface (A 1.2). | Ours |
| Triage | Every other protein-coding gene, judged from its gene summary; `yes` and `contextual` go on (A). | Theirs, adapted from their triage prompt |
| Keywords | Their 11 categories and patterns, copied verbatim, and their paper gate (A 2.1). | Theirs; our `intracellular` category beside it |
| Sentence selection | Their section weights and budget: 5 papers per category, 3 sentences each (A 2.2). | Theirs |
| Claude | One structured call per gene, with the UniProt location and function lines (A 1.6). | Ours; the prompt condensed from their three |
| Verdict | Their 3 verdicts and 19 reasons, topology, risks, claim and evidence types (A 1.3–1.5). | Theirs; our `insufficient_evidence` beside it |
| Checks | The quote check, rules R1 and R2, and an Opus judge; a failure gives `insufficient_evidence` (A). | Ours |
| Snapshot and release | Write-once snapshot; reruns resend only changed genes; the release copies the pinned snapshot (W). | Ours |

**CD19 travels through the flow (S).** 78 sentences read; the verdict rests on 4 checked claims: 3 papers and
the UniProt location line.

- Under Literature, the sentence (PMID 38850533, results, 2024): "…CD19 is trafficked to the cell surface
  by forming a complex with the tetraspanin CD81."
- Under Checks, its claim: `surface_expression`, `supports`, evidence `functional_assay`; quote found.
- Under Verdict: `yes`, `classical_surface_receptor`, `single_pass_T1`, confidence `high`, restricted to
  B cells, risk `co_receptor`.

### Slide 4: results

**Left: F3, SurfaceBench (147 curated genes).**

| | Right | Score (95% Wilson interval) | Source |
|---|---|---|---|
| Ours, all 147; a triage `no` counts as `no` | 135 of 147 | 91.8% (86.3–95.3) | A; interval computed |
| Their release | 136 of 147 | 92.5% (87.1–95.8) | A 2.5; interval computed |

Footnote: "Of our 147: 129 answered, 120 right (93.0%); 15 triaged `no` correctly; 3 count against us
without a wrong answer (KLK2 triaged out, EFNA4 refused, TYK2 `insufficient_evidence`)" (A, S).

**Right: F4, ours against their release, the 5,341 genes both answered (S).** 4,384 agree, 82.1%, kappa
0.71. On the database candidates alone, 84.3% (A).

| Ours ↓ / theirs → | no | contextual | yes |
|---|---|---|---|
| no | 2,102 | **314** | 52 |
| contextual | **198** | 352 | 144 |
| yes | 45 | 204 | 1,930 |

The two shaded cells are the main disagreements: 198 genes they call `no` and we call `contextual`, and
314 they call `contextual` and we call `no`.

**Below: why the two scores differ, three boxes.**

1. SurfaceBench is small and its genes are well studied. Its interval is about ±5 points.
2. Their release is another model's answer, not ground truth. It agrees with their own published replicate
   run on 33 of 49 genes, kappa 0.48 (A 2.5).
3. Our main error: the model reads "at the plasma membrane" as a surface pool when the protein sits on the
   inner face (P). Rules and the judge cut it from 421 genes on 2026-12-10 to 198 (S). It still causes 6 of
   our 9 wrong answers on SurfaceBench (S).

### Slide 5: run specifics

Dashboard tiles (A unless marked):

| Tile | Entries |
|---|---|
| Models | Triage and extraction: Claude Haiku 5.5. Judge: Claude Opus 5.5. |
| Genes | 6,553 database candidates, plus 1,833 of 13,888 other protein-coding genes that pass triage. 18 refused, mostly pathogen entry receptors. |
| Checks | 30,591 claims pass the quote check, 164 do not. Rules R1 and R2 and the judge move 543 answers to `insufficient_evidence` (286, 187, 70). |
| Time | 3 h 16 min, all tasks succeeded. The 7 extraction batches ran one after another, about 21 min each; with 5,000 genes per batch the next run should take about 1 hour. |
| Cost | Estimated $20–25; not measured. Reruns resend only genes whose sentences changed (W). |
| When | Between releases, on a published release; answers ship one release later (W). |
| Who | Not decided. The MoA precedent: one person stages and pins in a PR (W). |

Under the tiles, one bar of the 8,368 genes in the snapshot (S): `yes` 2,233, `contextual` 701, `no` 2,474,
`insufficient_evidence` 2,960.

### Slide 6: mock target page

The real Subcellular Location section (checked on CD19, 2026-12-14): a SwissBioPics cell drawing on the
left, one tab per source with data (UniProt, HPA), the locations listed on the right. GO is a separate
section further down.

The mock adds a **Surface** tab beside UniProt and HPA. It brings together the three sources the platform
already has and the pipeline's answer. CD19 (T for the sources, S for the rest):

| Part | CD19 |
|---|---|
| UniProt | surface (Cell membrane; Membrane raft) |
| HPA | no surface call |
| GO | surface |
| Literature | `yes`, `classical_surface_receptor`, confidence `high` |
| Topology | `single_pass_T1` |
| Restriction | cell type: B cells |
| Risk | `co_receptor` |
| Evidence | 4 claims: 3 papers and UniProt; 78 sentences read |

Decided 2026-12-14: both designs side by side, for the platform team to react to.

- **A. Source strip and verdict card.** Four rows (UniProt, HPA, GO, literature), each with a surface mark.
  Below them, the verdict card and the claims as a table of PMID, section, year, evidence type.
- **B. Membrane drawing and card.** A small drawing of the topology showing which part faces outside, the
  verdict card beside it, and the four sources as a row of marks.

### Slide 7: summary

Three columns:

- **Done.** Full run on every protein-coding gene with triage, rules and the Opus judge (2026-12-14);
  pinned; release dataset `target_surface_accessibility` rebuilt from it (A).
- **Next.** A Sonnet triage run to compare with Haiku's, if approved (A); then the release step in
  `unified_pipeline` (P, W).
- **Open.** Who runs it each release; the PR, once the pipeline is settled (W).

Decided 2026-12-14: no contact email, though the skill's closing rule asks for one.

## Backup slides

| # | Title | Holds |
|---|---|---|
| B1 | Backup: how our pipeline differs from Deliverome's, and why | The design differences. |
| B2 | Backup: the dataset as it will be on the platform and in downloads | Field schema, CD19's row, one claim traced to its paper. |
| B3 | Backup: what yes, contextual and no mean, with real genes | One gene per verdict. |
| B4 | Backup: where we and Deliverome disagree | Our SurfaceBench misses and three examples. |
| B5 | Backup: known limits | What the numbers on slides 4 and 5 hide. |

### B1: differences and reasons (A 1.1–2.3)

| | Theirs | Ours | Why |
|---|---|---|---|
| Text | Full-text clips from Europe PMC and PubTator searches | Sentences from the Open Targets literature match | Reuse what the pipeline has; no search per gene |
| Background knowledge | Triage may use the model's trained knowledge | Sentences only; knowledge helps read, never supplies a fact | Every verdict traces to a citable sentence |
| Agents | Planner, trim, select, builders, synthesizer | One structured call per gene, then rules and a judge | Cost and run time |
| Verdicts | `yes`, `contextual`, `no` | Plus `insufficient_evidence` | Sentence-only input would otherwise force a guess |
| Quotes | Copied from the clip by code | Written by the model, then checked | The model writes its quotes, so they are checked |
| Database lines | No UniProt location in triage | UniProt location and function lines, quotable | Fixed most `no` errors on kinases and ER proteins (run 2 to run 5) |
| Gene set | Every gene, Sonnet triage | Database candidates, plus genes a Haiku triage passes | Cost and noise |

### B2: dataset schema (O = `SURFACEOME_OUTPUT_OPTIONS.md`, decision of 2026-12-11)

Fields: `targetId`, `verdict`, `reason`, `topology`, `restrictions`, `risks`, `confidence`, `claims`
(pmid, pmcid, section, year, claimType, direction, evidenceType; no quote text), and `sentences`.

CD19 row (S): `ENSG00000177455`, `yes`, `classical_surface_receptor`, `single_pass_T1`, restriction
B cells, risk `co_receptor`, `high`, 4 claims, 78 sentences.

One claim traced to where a reader finds it (S): `pmid33446559`, `abstract`, 2021, `surface_expression`,
`supports`, `cryo_em`. The abstract reports "a 3.8-angstrom structure of the CD19-CD81 complex bound to a
therapeutic antigen-binding fragment". The release publishes the pointer, not the quote.

### B3: what yes, contextual and no mean (S)

| Verdict | Gene | Answer | One sentence |
|---|---|---|---|
| `yes` | CLDN18 | `multipass_with_exposed_loops`, confidence `moderate`; restricted to gastric tumour cells | "Claudin-18 has four transmembrane domains, a cytoplasmic tail, and two extracellular loops." (PMID 42932274) |
| `contextual` | CALR | `cell_state_induced`; on dying cells after immunogenic cell death inducers | Flow cytometry shows it moving from the ER to the surface of cells with an intact membrane (PMID 36291841, paraphrased) |
| `no` | CYP2C9 | `endomembrane_resident`, confidence `high`; HPA alone calls it surface | "CYP2C9 localizes to the endoplasmic reticulum…" (PMID 23840633) |

All three agree with their release (T). CLDN18 and CALR also agree with SurfaceBench; CYP2C9 is not in it.

### B4: disagreements (S, T)

Our 9 wrong answers on SurfaceBench: PRAME, ATG9A, LYN, ITPR1, ITPR3 (truth `no`, ours `contextual`);
GPNMB (truth `yes`, ours `contextual`); DLL3, TGFB1, ALPG (truth `contextual`, ours `yes`).

| Gene | SurfaceBench | Theirs | Ours | Why |
|---|---|---|---|---|
| LYN | `no` | `no`, `inner_leaflet_anchored` | `contextual`, `dual_localization`, low | A Src kinase on the inner leaflet. One flow cytometry sentence reports extracellular LYN in K562 cells; the model reads it as a surface pool (the main error) |
| ITPR1 | `no` | `no`, `endomembrane_resident` | `contextual`, `dual_localization`, low | Reviews say surface localization has been reported in some cell types; UniProt says ER membrane |
| DLL3 | `contextual` | `yes` | `yes`, restricted to small cell lung cancer cells | Both pipelines say `yes` from flow cytometry on tumour cells; SurfaceBench says `contextual`, as normal cells keep it in the Golgi |

Fixed since 2026-12-10: TYK2, a kinase we called `contextual`, is now `insufficient_evidence` by rule R2;
CD74 is now `yes`, as in SurfaceBench.

### B5: known limits (A, S)

- The inner-face error remains: of the 198 genes they call `no` and we call `contextual`, 119 are
  `dual_localization`.
- The judge may be too strict: of the 70 answers it demoted, their release says `no` for 36, `yes` for 17,
  `contextual` for 17.
- The two triages pass different genes: both pass 539, only ours 761, only theirs 566. On triage genes we
  agree with their release on 65.7%. This is why a Sonnet triage run is proposed.
- `insufficient_evidence` is 2,960 of 8,368 genes (S): 1,631 have no sentences (839 from triage, 792
  candidates), 786 are the model's own answer, 286 come from R1, 187 from R2, 70 from the judge.

## Figures to make

### F1: UpSet plot (slide 2), copying their figure's layout

Their figure: set-size bars on the left growing leftwards, with a dashed average line; columns on top
grouped by how many databases list the protein, with dashed separators and the group number above; a dot
matrix below, one row per database, filled dots joined by a line for members and grey dots otherwise,
alternating row shading; a two-line caption under the matrix.

Ours, with the same layout and three sources (T):

- **Rows, top to bottom:** UniProt, GO, HPA (their order, less SURFY and CSPA).
- **Set-size bars, leftwards:** GO 5,157, UniProt 3,607, HPA 2,275. Dashed line at the average, 3,680,
  labelled "average source size 3,680". Axis ticks 5,000 and 0; label "Set size".
- **Columns, left to right, three groups:**

  | Group | Columns |
  |---|---|
  | 3 | all three 961 |
  | 2 | GO + UniProt 2,516; GO + HPA 368; HPA + UniProt 14 |
  | 1 | GO 1,312; HPA 932; UniProt 116 |

  Within a group, largest first, as theirs. Value above each bar. Y axis 0 to 2,500 in steps of 500,
  labelled "Genes found in only these sources". The columns add up to 6,219.
- **Caption:** "Grouped by how many of the three sources list the gene (each column counts genes found in
  that source or combination of sources, and no others)".
- **Colours, from their figure (sampled from the image), checked against the skill:**

  | Element | Theirs | Ours |
  |---|---|---|
  | UniProt bar and dots | `BC3C4C` | `BC3C4C` |
  | GO bar and dots | `3D6B60` | `3D6B60` |
  | HPA bar and dots | `F4AA28` | `F4AA28` |
  | All-sources column | `E03131` | `E03131` |
  | Other columns, member lines | `1F1718` | `1F1718` |
  | Non-member dots | `E4DAD6` | `E4DAD6` |
  | Row shading | warm light grey | `F4F6F9`, the skill's panel grey |
  | Database names, group numbers, values | in the database's colour | black: the skill allows no coloured text |

  Their colours stay so the slide reads as their figure with our data. Black text, light fills and white
  background keep it within the skill. The skill's gap red `961714` is far enough from `E03131` and
  `BC3C4C` not to be confused, and gaps are text, not bars.

### F2: flow schema (slide 3)

- **Ours:** mid blue `9AC4E4`, the skill's box-header blue.
- **Deliverome's:** a light tint of their dark red `6E1428` (CSPA in their figure), 25% on white: `DBC4C9`.
  Black text stays readable on it, as the skill requires. The skill's gap red `961714` stays for gaps.
- **Mixed steps** (Triage, Keywords, Claude, Verdict): the skill bans stripes and edge bars inside boxes,
  so draw Deliverome's box and put a small separate blue box beside it for our part (`+ intracellular`,
  `+ insufficient_evidence`, "condensed prompt", "adapted prompt").
- Legend: two small filled squares, "Open Targets" and "Deliverome".
- CD19's sentence, claim and verdict as small grey `F4F6F9` boxes under their steps.

### F3 to F6

| Id | Slide | What | Data | Kind |
|---|---|---|---|---|
| F3 | 4 | SurfaceBench, ours against theirs, with intervals | Slide 4 table | Two bars with interval whiskers |
| F4 | 4 | Ours-by-theirs verdict matrix, the 198 and 314 cells shaded sand | Slide 4 matrix | Table |
| F5 | 6 | Mock Subcellular Location section with a Surface tab, CD19, designs A and B | Slide 6 table; a screenshot of the real section | Mock-up |
| F6 | B2 | Dataset schema with CD19's row | B2 | Schema |

## Open points before building

- Cost: say "estimated $20–25" unless the billing for 2026-12-14 is read first.

Building rule: quote at most one short sentence per gene, as the pipeline's own claims do.
