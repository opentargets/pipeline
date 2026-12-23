# How this step differs from accessible-surfaceome

What we changed from the original pipeline ([accessible-surfaceome](https://github.com/Deliverome-Project/accessible-surfaceome),
commit `e7a1497`, MIT licence in `SURFACEOME_LICENSE`). Both kinds of change are listed: technical (how it
runs) and conceptual (what the extraction is asked to decide).

Status: **done** means the code is on `feature/surfaceome-staging`. **Planned** means it was agreed at a
checkpoint but has not been written yet. Nothing has been run.

## 1. Conceptual changes to the extraction

### 1.1 What the model reads (done)

| | Theirs | Ours |
|---|---|---|
| Source of text | Europe PMC and PubTator searches per evidence category; full-text paper bodies split into clips | Sentences from Open Targets literature match (`intermediate/literature/match`), one input release |
| Which gene a sentence is about | Their gene gazetteer and subject check (`sentence_subject`) drops sentences about a different gene | Open Targets NER grounding: `type == 'GP'`, `isValid`, `mappedId` is the target |
| Unit of quote | A clip, up to 600 characters (about 3 sentences) | One sentence (30 to 1,200 characters) |
| Background knowledge | The triage agent reaches a verdict "from trained knowledge"; synthesis uses the gathered ledger | Sentences only: knowledge may help read a sentence, never supply a fact; the HPA and GO calls are context and cannot alone give `yes` or `contextual` |
| Database annotation | Triage gets HGNC names, gene groups, CD designation and the NCBI summary, and deliberately no UniProt location | The gene's UniProt locations (all, inside the cell included) and function text, as a citable block `Doc: uniprot:<accession>`; weaker than a direct assay, and a `yes` from it alone has low confidence |
| Agents | Planner → Haiku trim → Sonnet select (A1 surface, A2 biological context) → block builders → synthesizer | One structured-output call per gene, then a judge call |

The A2 biological-context ledger (tissue panels, expression levels) is not reproduced.

### 1.2 Which genes are asked about (done)

Only candidate genes: a target that UniProt, HPA or GO already places at the cell surface
(`candidates.py`, terms in `data/surface_terms.json`):

- UniProt and HPA: a location at or below "Cell membrane" (the rule `target_prioritisation` uses) or
  "Cell surface" (SL-0310) in the UniProt location vocabulary. HPA counts only from `HPA_main` and
  `HPA_additional`.
- GO: a direct cellular component annotation to GO:0005886, GO:0009986 or GO:0009897, any evidence code.
- The HPA and GO calls (source, isoform, location) are passed to the model as context. UniProt's are in the
  UniProt block instead (section 1.6), with every other UniProt location of the gene.
- Ids come from the input release's target dataset, so they can lag the release being built by one.
- A candidate with no selected sentence is not sent to the model (decided 2026-12-09). It is published as
  `insufficient_evidence`, reason `other`, confidence `low`, with no claims and a null model verdict, and
  marked `no_sentences` in `genes.parquet`. Theirs sent every gene, so their release answers most of these
  from the model's own knowledge. In 26.12 they are 792 of 6,553 candidates: only 28 are absent from the
  literature match; the rest are named only in gene lists (GWAS hits, expression signatures), mostly
  olfactory receptors (345) and Ig/TCR gene segments (about 180). Their release answers 559 of them
  (142 `yes`, 245 `contextual`, 172 `no`); this is a coverage gap against theirs, stated in the docs.

### 1.3 Verdict (done)

- Added a fourth verdict, `insufficient_evidence`, for a gene whose sentences do not settle the question.
  Theirs has `yes`, `contextual` and `no`. Without it, sentence-only input would force a guess.
- `insufficient_evidence` allows only the reason `other`.
- Reasons are theirs unchanged (`TriageReason` in `_triage.py`, including `extracellular_face_protein`,
  which their triage prompt does not list).
- Their model rejects a reason that does not fit the verdict, which forces a retry. Ours accepts it and
  QC flags it (`reason_fits_verdict`), so a mismatch costs no retry.

### 1.4 Fields of the answer (done, `schemas.py`)

| Field | Theirs | Ours |
|---|---|---|
| `topology` | `Subcategory`: single_pass_T1, single_pass_T2, multi_pass, GPCR, GPI_anchored, tetraspanin, other | Theirs plus `peripheral_outer`, `secreted_form`, `unknown` |
| `confidence` | Triage: low/medium/high; record: high/moderate/low | high/moderate/low (their record-level `Confidence`) |
| `restrictions` | Spread over several block-builder fields | One list of `{kind: cell_type/tissue/cell_state, context, trigger}`; `trigger` is their `CellStateTrigger` |
| `risks` | Detailed risk blocks (shed form, co-receptor, epitope masking…) | A list of their `HeadlineRisk` values only |
| `verdict_reasoning`, `key_uncertainty` | Free text, up to 1,250 and 300 characters | Dropped |

### 1.5 Claims (done)

Each claim keeps their `claim_type` (5 values), `direction` (3) and `evidence_type` (21), unchanged.

Changes:

- `source_id` (`PMID:…`) becomes `doc` (`pmid<id>`, or the PMC id when there is no PMID).
- Dropped: `evidence_id`, `claim` (prose), `evidence_tier`, per-claim `confidence`, `assay_context`,
  `section` and `figure_or_table_id`.
- In theirs, the orchestrator copies the quote from the clip, so it matches by construction. In ours, the
  model writes the quote, and the step checks that it is part of one given sentence of the cited document
  (up to whitespace). The step then fills `pmid`, `pmcid`, `section` and `year` from that sentence
  (`grounding.py`).
- A claim may quote a line of the UniProt block (`evidenceType` `db_annotation`). Its `pmid`, `pmcid` and
  `year` are null and its `section` is `uniprot_location` or `uniprot_function`.
- A failing claim is dropped and counted. A `yes`, `contextual` or `no` verdict with no valid claim left is
  published as `insufficient_evidence` (reason `other`); the model's verdict and reason are kept beside it.
- The cited document id is matched loosely (`grounding.same_doc`, 2026-12-14): a `Doc:` label or a
  `(2017)` / `(UniProt annotation)` suffix copied from the request header is ignored, and a bare PubMed
  number or UniProt accession names its document. The claim then takes the shown id. The quote must still
  be in that document's sentences. Carry-forward matches cited documents the same way.

### 1.6 Prompts (done, `prompts/extract.txt`, `prompts/judge.txt`, `request.py`)

- Their triage (860 words), A1 select (2,690) and synthesizer (5,550) prompts are condensed into one
  extraction prompt of about 2,000 words. A header names the source of each part; `load_prompt` strips it.
- Kept: verdict and reason definitions; the rule before `no` ("no" is the costliest error, check each
  contextual reason, an antibody on intact cells means at least `contextual`, a shed TM precursor is
  surface accessible, "contextual beats no"); claim types, directions and evidence types with the
  method-word rule; topology and headline-risk definitions, including "EV cargo is not `secreted_form`";
  the overexpression signal-peptide rule; one claim per distinct finding.
- Changed:
  - Absence of surface sentences gives `insufficient_evidence`, not `no`.
  - Their "name each contextual reason in `verdict_reasoning`" becomes an instruction only, since there
    is no reasoning field.
  - A foreign signal peptide makes a claim `ambiguous` (theirs caps `evidence_tier`, which we dropped).
  - The claim budget is about 20, at most 30 (theirs: 20 to 30, past 35 cut).
  - After the first Haiku run (section 2.6): `tissue_restricted_surface` is only for germline, gamete and
    reproductive-tract proteins or an internal store exposed by a specialised event. A stably anchored
    protein of one somatic lineage, tissue or tumour type is `yes` with a restriction. Theirs says "use
    this over yes even when the anchor is clear", but their own SurfaceBench labels such genes `yes`.
  - Also after that run: a sentence naming the protein's compartment or kind ("a cytosolic kinase",
    "a circulating plasma protein") is enough for `no`; no localisation assay is needed. The examples
    in the prompt are generic on purpose, so they do not name SurfaceBench genes.
  - Tried after the second run and reverted: a contextual verdict needing a surface assay on intact,
    non-permeabilised cells expressing the human protein from its own gene. It cost more answers than
    it fixed (run 3 in section 2.6), mostly by excluding stable_surface_attachment proteins.
  - Tried after the candidate run and reverted: `dual_localization` needing a pool on the outer face,
    shown by a surface assay on intact cells or a transmembrane protein with an extracellular part, and
    "at the plasma membrane" alone read as the inner face. It moved 165 candidates their release calls
    `no` from `contextual` to `no`, but turned stable transmembrane surface proteins `contextual` and
    lowered SurfaceBench (run 6 in section 2.6). The full run uses run 5's prompts; the inner-face
    misreading stays a known limit.
- Dropped: everything about clips, ledgers, block builders, A2, `llm_family`, `has_known_ligand`,
  `evidence_tier`, antibody clones and pairing rules for downstream builders.
- Request text: gene symbol and id, other names, UniProt accession, the names the NER matched, the HPA and
  GO surface calls (labelled "context, not evidence"), then the UniProt block and one block per publication
  (`Doc: <id> (year)`, sentences prefixed with their section). The layout follows the MoA literature input.
- After the second run, the UniProt block was added (`request.uniprot_lines`): `Doc: uniprot:<first
  Swiss-Prot accession> (UniProt annotation)`, one `[uniprot_location]` line per UniProt location of the
  target dataset (with its isoform) and one `[uniprot_function]` line per function text, PubMed and ECO
  references removed. Its lines can be quoted. Rules in the prompt: a direct assay outranks them; "Cell
  membrane" or "Membrane" does not say which face, so it gives `yes` only with an extracellular part shown;
  a verdict resting on UniProt alone has confidence `low`; a UniProt location or function line naming a
  compartment or kind is enough for `no`, like a sentence. Before, UniProt function text was not sent and
  most `no` errors were kinases and ER proteins with no sentence naming their compartment. Membrane
  topology (transmembrane spans, "Single-pass type I") is not in the target dataset, so it is not shown.
- Only genes with at least one selected sentence get a request, so the block never answers alone for a gene
  the literature is silent on. The release's `sentences` count is of publication sentences only.

### 1.7 Judge (done: schema and prompt; runs only in the evaluation harness)

- A second call (Opus) checks an extraction against the same sentences. It runs when a model or prompt is
  evaluated (checkpoint 11), not in the release staging run, as in the MoA step. It answers yes/no/unclear on
  four points (verdict, topology, restrictions, claims faithful), plus `missed_evidence` and a rationale
  (`JudgeVerdict`).
- This is ours. Theirs evaluates against SurfaceBench and has no per-gene judge.

## 2. Technical changes

### 2.1 Keyword filter (done, `keywords.py`, `data/keywords.json`)

- Their 11 categories' `hallmark_patterns` are copied verbatim from `_evidence_retrieval_catalog.py`.
  The patterns moved from the `evidence_retrieval.py` lines named in the brief.
- Theirs uses the patterns to pull sentences out of fetched full text. Ours uses them to choose which
  match sentences reach the model. A sentence must match at least one category.
- Added a 12th category, `intracellular` (4 patterns, ours), so sentences that argue against the surface
  are kept too.
- The patterns are stored as JSON package data with their source and licence, not as Python.
- Each category's patterns are joined into one case-insensitive Polars (Rust) regex.
- Their discovery is kept as a paper gate (theirs, copied verbatim: `query_clauses` and `pubtator_terms`
  of each category). They run the patterns only on papers a search found for the gene and the category:
  Europe PMC with the gene AND every query clause, or PubTator with the gene as an entity and the terms
  (`_evidence_retrieval_discovery.py`). We have no search, so a sentence counts for a category only when its
  paper passes: every clause matches one of the paper's sentences in the match file (any sentence with the
  paper's id, whatever it tagged), or every PubTator term does. A paper's sentences are spread over many
  match files (the match step shuffles rows by label), so the gate is built in three passes: candidate
  sentences from every file, then each candidate paper's clause and term hits from every file, combined, then
  the gated selection. A quoted phrase matches its word tokens in
  order with any punctuation between, as Europe PMC matches phrases. Ours `intracellular` has no gate.
- Differences that remain: the match holds only sentences where the NER tagged something, so the gate sees
  less of a paper than Europe PMC's full-text index and is stricter; PubTator's relevance search is read as
  "every term appears".
- Why: without the gate, their patterns ran over every sentence naming the gene. 40% of the run 2 sentences
  matched mass spectrometry alone ("LC-MS/MS" in drug assays, "CSC" for cancer stem cells), most others
  shedding alone (gene lists naming an MMP). In theirs, "CSC" can only fire in a paper the search found on
  "surfaceome" or "cell-surface capture". A first fix after run 2 used word lists of ours; it was replaced
  by their own queries before any run.
- Topic anchors (theirs, copied verbatim from `_TOPIC_TERMS` in `_gene_literature_topics.py`): three more
  categories, `topology`, `structure` and `ptm`, each a list of phrases matched like a quoted Europe PMC
  phrase. Theirs uses them as extra searches (`topic_search`) for papers on the gene's topology, structure
  and modifications, which reach the model through the same trim. They have no gate, as theirs runs them as
  plain gene AND term searches. Their six standing axes (expression, regulation, disease, ...) are left out:
  terms such as "liver" or "activated" match most sentences, and theirs relies on the Haiku trim to drop the
  noise, which we do not have. For the same reason their other two always-run topic searches are left out:
  surface expression with the surface methods ("cell surface", "plasma membrane", "IHC", "FACS") and
  shedding ("circulating", "serum level"). Their topic searches return 25 papers each before the trim; our
  topic categories keep 5 (the per-category budget, section 2.2).
- Their ptm term "phosphorylation" is left out, for the same reason: in the request scan of 2026-12-07 it
  matched 32,401 of 183,824 sentences, almost all on signalling ("phosphorylation of components in the
  EGFR-ERK1/2 pathway"), and made ptm the largest category. The other ptm terms (glycosylation,
  lipidation, palmitoylation) bear on surface proteins and stay.
- Dropped from theirs: `accepts_paper_level_evidence`, and the "target mentioned" score boost (every match
  sentence names the target, so it would add 2 to all).
- Keyword file v7 (ours, after the 2026-12-16 diagnosis of the Haiku run; recorded under `amendments` in the
  file). Their gate let two of their patterns through on noise, and refused a few plain surface statements:
  - `shedding`: their bare `MMP<n>` is removed. It matched any sentence naming an MMP, mostly gene lists:
    4,924 of the 12,934 sent shedding sentences (1,579 genes) matched on it alone, and 506 of the 538
    gate-refused shedding sentences.
  - `mass_spec_surfaceome`: their bare `CSC` is removed (117 of the 212 gate-refused mass spec sentences
    used it for cancer stem cells), and LC-MS or mass spectrometry counts only with surface, plasma
    membrane or biotinylation in the same sentence (176 sent sentences named mass spectrometry with none).
    "Cell-surface capture", "surfaceome" and "surface proteome" still match alone.
  - `ungated_patterns` (new key, on `surface_expression`): a sentence saying "surface expression" or
    "(cell) surface localisation", or "surface <word> expression/levels", matches whatever its paper gate.
    Of the 311 genes whose location sentences the gate refused in the Haiku run, 11 get a sentence back;
    6 are real surface evidence for the gene (DPEP3, OR2L13, PCDHGA3, PCDHGB1, TRGC2, XG), the others
    name another protein's surface expression and are left to the model.
  - On the Haiku run's sent sentences, 3,392 of 137,468 match no category any more; 3 genes lose all their
    sentences (APOBR, NCMAP, SRRM3), each on a gene list naming an MMP. The output tag changes with the file,
    so the pinned Haiku snapshot no longer matches the code until the next run replaces it.

### 2.2 Sentence score and budget (done, `sentences.py`)

Theirs, as in their snippet path (`_evidence_retrieval_snippets.py`), per category:

- Score: the category's section weight + its pattern hits, capped at 2. The weights are theirs, copied
  verbatim per category (for example IHC: figure legend 3, methods 2, results 1.5, discussion 0.5,
  introduction 0.25). Europe PMC section labels map onto their names (`discuss` and `concl` to discussion,
  `figure` to figure legends). Sections theirs does not list, title, abstract and table among them, get
  their default 0.5. The topic categories and `intracellular` have no section weights, so every section
  gets 0.5.
- Our category weights (3 for the direct surface assays, 2 for surface expression, overexpression, structure
  with ECD, topology, structure and intracellular, 1 for shedding, other and ptm) now serve only to mark a
  sentence as strong for the carry-forward rule (section 2.3).
- Ties: the newer year, then a fixed hash.
- Budget: per gene and category, the 5 best papers (`max_papers`) and 3 sentences per paper
  (`max_snippets_per_paper`), their defaults. A paper's rank is its best sentence. A sentence kept for two
  categories is sent once, under the first in file order. Replaced our cap of 60 sentences per gene and our
  section ranks (abstract first, methods last) after run 2; the new limit is up to about 15 categories x 5
  papers x 3 sentences, to be measured on the full match before any run.
- Title filter (theirs, `pretrim_filter.py`, on by default): a gene with at least 50 papers loses the papers
  whose title matches their drug-review or atlas patterns (copied verbatim). The title is read from the
  match's title sentences in the gate pass, so a paper whose title tagged nothing is kept. Their third rule,
  reviews outside high-quality journals, is left out: the match has no publication type or journal. Their
  hard cap of 160 papers per gene is left out too; the per-category budget already bounds a gene.
- A repeated sentence text is kept once per gene.
- A sentence with neither a PubMed nor a PMC id is left out. The match stores a Europe PMC preprint's `PPR`
  id as its `pmid`; that is not a PubMed id, and the release's `pmid` must be digits, so it is treated as
  missing and a preprint-only sentence is left out (304 of the run 2 sentences were). Their discovery skips
  preprints too (`PPR records do not carry numeric PMIDs`). The MoA step keeps them.

### 2.3 Running the model (done, `staging.py`, `surfaceome_literature.py`)

- One request per gene through the Message Batches API, reusing `run_batch_cached` from the clinical MoA
  step (Vertex AI, the `clinical-staging-llm` service account and workspace).
- Structured output against `SurfaceExtraction` replaces their fenced JSON and validator retries.
- Model: Haiku 5.5, for the tests and the full run (decided 2026-12-08). The plan was a final run on Opus
  5.5 (about $190 on the candidate requests); it was dropped without an Opus evaluation, as Haiku on all
  candidates costs about $4 and scores 91% of answered SurfaceBench verdicts (their release: 92.5%).
  Sonnet and Opus stay allowed by the settings. Judge: Opus 5.5, in the evaluation harness only.
- Incremental cache: a gene is sent again only when its sentence set changes (`content_key` = target id +
  hash of the sorted sentence and UniProt line hashes) or when the model, effort, prompt, schema,
  keywords or selection limits change (the output tag, `<model>-p<sha8>`).
- Carry-forward: a changed selection keeps the gene's previous answer when none of its new sentences has
  a weight-3 category (UniProt lines never do, so a changed UniProt annotation alone is carried) and every document the answer cites is still selected (the MoA rule, with
  "strong keyword" in place of the MoA mechanism cue).
- Test runs: `target_ids` and `sample_size` limit the genes; `max_compute` aborts before any batch. A
  limited run publishes under its own suffixed snapshot path.
- Output: `data.parquet` (one row per candidate), `claims.parquet` (every claim, valid or not, with its
  source sentence) and `genes.parquet` (every candidate: extracted, failed or no_sentences, carried or
  not).

### 2.4 Where it runs (done: pis and pts config; planned: DAG)

- Its own staging DAG, `surfaceome_staging`, and its own bucket, `gs://surfaceome_staging`. Not in the
  release pipeline.
- Inputs are copied by pis from the latest published release (`surfaceome_literature` step):
  literature match, target, and `uniprot_locations.tsv.gz` from that release's pipeline run. Set to
  release 26.12 and run `do/platform-2612-3`, the inputs of the evaluation runs (2026-12-09).
- The DAG runs pts dev image `26.12.0.dev1.surfaceome-staging.9ab6f8f`, built by the tag workflow from
  `pts@v26.12.0.dev1.surfaceome-staging.9ab6f8f` (2026-12-14; before it `fef063d`, 2026-12-10). A code
  change to the step needs a new tag.
- Release (written and pinned; not yet in the `unified_pipeline` DAG): pis copies the pinned snapshot
  (`surfaceome_release`, `surfaceome_tag`; its `claims.parquet` to its own directory) and the Deliverome
  1.4.0 triage and deep dive tiers from Zenodo (`deliverome_record`), and
  `surfaceome.target_surface_accessibility` checks the snapshot's tag and writes two datasets, as
  `interaction` and `interaction_evidence` are written (2026-12-18, Polina's list of 2026-12-17, item 4):
  - `target_surface_accessibility`: one row per target and source (`uniprot`, `hpa`, `go`, `surfy`, `cspa`,
    `deliverome_triage`, `deliverome_deep_dive`, `evidence_extraction`; the Deliverome four since the split
    below) with data, and a `call`: `surface`, `contextual`, `not_surface` or `unclear`.
    A source with nothing on a target has no row, so `not_surface` means it locates the protein elsewhere.
    UniProt is `unclear` when its only non-surface hint is a membrane with no compartment; the extraction
    is `unclear` for `insufficient_evidence`. Deliverome and the extraction add reason and confidence; the
    extraction adds topology, restrictions, risks and sentences read; the deep dive adds its tier and
    evidence grade.
  - `target_surface_accessibility_evidence`: every UniProt and HPA location and GO cellular component
    annotation, surface or not (GO with evidence code and reference), Deliverome's triage reasoning, and
    every valid claim of the extraction with its sentence verbatim.
  A candidate with no sentence has no `evidence_extraction` row (it was `insufficient_evidence` before).
  Targets not in the release's target dataset are dropped. Both have Croissant records from their dataset
  models; neither is served yet (pos has no view for them).
- The release steps go into the `unified_pipeline` DAG in a follow-up PR, once the full snapshot is staged
  and pinned, so no release fails on a placeholder.
- The pts step runs as the existing `clinical-staging-llm@open-targets-eu-dev` service account, which needs
  write access to `gs://surfaceome_staging`.
- Five small helpers of the clinical MoA code (`_guarded`, `_exists`, `_write_parquet`, `_atomic_write`,
  `_parquet_files`) are copied into `storage.py` rather than imported by their private names.

### 2.5 Evaluation (done, `evaluation.py`, `__main__.py`; runs in section 2.6)

- A command line harness, `python -m pts.transformers.surfaceome`, in stages like the MoA one:
  `genes -> requests -> extract -> judge -> evaluate`. It is not part of the DAG.
- Reference files are theirs at e7a1497, pinned in `gs://surfaceome_staging/eval/e7a1497` (CC0):
  SurfaceBench `triage_benchmark_v1.tsv` (147 genes), the release verdicts `whole_proteome_catalog.tsv`
  (it has the Ensembl ids `triage_verdicts.tsv` lacks) and the three 50-gene record sets of
  `deep_dive_concordance_v1` (published, full rerun, fixed-evidence replay).
- Their record sets have no yes/contextual/no field. We read the verdict from `surface_call_reason`,
  which belongs to one verdict for every reason except `other`; `other` gives no verdict.
- Genes: SurfaceBench, the 50 replicate genes, and 100 genes (hash sample) where our snapshot and their
  release give different answered verdicts. Requests are built exactly as in staging, including for
  SurfaceBench genes that are not candidates (`candidates(..., all_targets=True)`), so the extractor is
  scored on all 147 and on the candidates alone.
- Abstentions (`insufficient_evidence`, a failed request, no sentences) are reported apart: coverage,
  accuracy over answered genes, and accuracy over all genes with abstentions counted wrong.
- Comparisons: SurfaceBench (verdict, surface-or-not, reason), their release (agreement and Cohen's kappa
  over genes both answered, for the evaluation genes and the whole snapshot), their replicates (our first
  answer against each of their runs, beside their own run-to-run agreement) and our own stability (the
  replicate genes asked 3 times, each replicate with its own cache). Wilson 95% intervals throughout.
- The Opus judge reads the first answer of the SurfaceBench and disagreement genes. On SurfaceBench its
  `verdictSupported` is tabulated against whether our verdict matches the benchmark, as in MoA.
- Baselines in the same report, scored by the same code: their release against SurfaceBench (on their
  files it scores 136/147 verdicts, 142/147 surface-or-not, 128/147 reasons), their release against their
  own published replicate run (33/49, kappa 0.48), and their published run against their full rerun
  (kappa 0.80) and fixed-evidence replay (kappa 0.84).
- Theirs scores triage against SurfaceBench with Sonnet replicates and reports deep-dive replicate kappa on
  several fields; we score the one answer we publish, on the verdict.

### 2.6 Evaluation runs

Run 1, 2026-12-04: Haiku 5.5 extraction (3 replicates on the replicate genes), Opus 5.5 judge, code
`551b2ffa`, release 26.12 inputs. Results in `gs://surfaceome_staging/eval/runs/2026-12-04-haiku-551b2ffa/`.

- SurfaceBench: 136/147 answered; verdict 114/136 (83.8%) on answered genes, surface-or-not 94.1%,
  reason 71.3%. Their release on the same code: 92.5%, 96.6%, 87.1%.
- Main errors: 14 of 68 true `yes` called `contextual`, mostly `tissue_restricted_surface` on lineage
  restricted receptors; 10 of 48 true `no` answered `insufficient_evidence`, mostly cytosolic kinases
  and two plasma proteins whose sentences named what they are but held no localisation assay.
- Cost about $3.80 (first-party Batch prices), most of it the judge.

Run 2, 2026-12-04: the two prompt rules in section 1.6 changed (extraction and the judge's summary of
the rules); same genes and requests as run 1, code `80ec47a3`, run from a laptop with user credentials.
Results in `gs://surfaceome_staging/eval/runs/2026-12-04-haiku-80ec47a3/`.

- SurfaceBench: 141/147 answered; verdict 128/141 (90.8%, 84.9-94.5) on answered genes, 87.1% over all
  genes, surface-or-not 93.6%, reason 78.7%. 18 genes fixed, 4 broken (DLL3 and ALPG now `yes`, C3 now
  `no`, BRAF now `insufficient_evidence`).
- Still wrong: 7 true `no` called `contextual` (`dual_localization` on ITPR1, RPN1, ATG9A, LYN, PRAME,
  AKT2; HNRNPK `cell_state_induced`) and 5 true `no` abstained (JAK1, JAK2, JAK3, HDAC6, BRAF).
- Agreement with their release rose to kappa 0.78 (0.69); our replicates 0.87, 0.80, 0.94. Our first
  answer against their published deep dive fell to kappa 0.61 (0.74): their deep dive calls somatic
  lineage-restricted proteins (LILRA4, CNGB1) `tissue_restricted_surface`, as their prompt says, while
  SurfaceBench calls them `yes`. We follow SurfaceBench.
- Judge: `verdictSupported` yes for 127 of 142 (115 of 144 in run 1); 5 refusals.
- Cost about $3.80 again, most of it the judge.

Run 3, 2026-12-04: the contextual evidence bar in section 1.6 added; same genes and requests, code
`1470eaaf`. Results in `gs://surfaceome_staging/eval/runs/2026-12-04-haiku-1470eaaf/`.

- SurfaceBench: 134/147 answered; verdict 122/134 (91.0%, 85.0-94.8) on answered genes, 83.0% over all
  genes, surface-or-not 94.0%, reason 74.6%. No better than run 2 on answered genes and worse over all.
- Fixed: AKT2, RPN1, BRAF, C3. Broken: the three `stable_surface_attachment` genes (TGFB1, FN1, CRISP1,
  now insufficient_evidence: the bar asks for the protein "from its own gene", which a protein made by
  another cell fails), TGOLN2 and TMED10 (now `no`), HMGB1, GFRA1, and LGR5, FZD10 and LRRK2 now
  abstaining. The genes the bar was aimed at with real surface assays (ATG9A, LYN, PRAME, HNRNPK) did
  not move.
- Their release kappa 0.75 (run 2: 0.78); our replicates 0.93, 1.00, 0.93. Judge `verdictSupported` yes
  for 122 of 140; 7 refusals. Cost about $3.70.


Request scan, 2026-12-07: every candidate's request built with code `79f76075` (their paper gate across all
match files, per-category budget, topic anchors, title filter), no model call. Results in
`gs://surfaceome_staging/eval/runs/2026-12-07-scan-79f76075/`, with the evaluation genes' requests in
`run-haiku-4/`.

- 6,553 candidates; 5,836 have sentences. Sentences per gene: median 26, 90th percentile 68, max 152.
  Request text 60.3 million characters in all (mean 10,300 per gene; run 2's evaluation genes: 15,400).
- Evaluation genes: 189 of 196 have sentences, median 54; 3.3 million characters (run 2: 3.0 million).
- 4,788 gene-paper pairs dropped by the title filter.
- Sentences by category: ptm 36,113, topology 27,816, structure 21,025, intracellular 19,272, then the
  surface categories (surface_expression 16,698 down to western_blot_paired 991). 1,140 of 5,870 genes
  have no sentence in a surface category.
- The ptm topic adds noise: 32,401 of the 183,824 sentences mention phosphorylation, mostly signalling
  (for example "phosphorylation of components in the EGFR-ERK1/2 pathway"). Theirs reads these papers
  through the Haiku trim; we do not. Fixed after the scan: "phosphorylation" dropped from the ptm terms
  (section 2.1). The evaluation genes' requests in `run-haiku-4/` predate the fix.

Evaluation requests rebuilt, 2026-12-08, code `1ef1b24d` (without "phosphorylation"), no model call.
Results in `gs://surfaceome_staging/eval/runs/2026-12-08-requests-1ef1b24d/run-haiku-5/`.

- 189 of 196 evaluation genes have sentences, median 52 (before: 54), max 121.
- Request text 3.18 million characters (before: 3.28 million).
- Mentions of phosphorylation in the requests: 474 (before: 1,680). The rest come from sentences picked
  for other categories and from UniProt function text.

Run 5, 2026-12-08: Haiku 5.5 extraction and Opus 5.5 judge on the rebuilt requests above (run 2's
prompts, the new sentence selection and UniProt block), code `1ef1b24d`, run from a laptop. Results in
`gs://surfaceome_staging/eval/runs/2026-12-08-haiku-1ef1b24d/`.

- SurfaceBench: 146/147 answered; verdict 133/146 (91.1%, 85.4-94.7) on answered genes, 90.5% over all
  genes (run 2: 87.1%; their release: 92.5%), surface-or-not 94.5%, reason 78.1%.
- Fixed against run 2: the abstentions on JAK1, JAK2, JAK3, HDAC6, BRAF and DSG4, and AKT2, C3, ROS1.
  Broken: CD74 (`yes` called `contextual`), EREG (`contextual` called `yes`), ITPR3 (`no` called
  `contextual`), SCAP (`no` abstained).
- Still wrong: 7 true `no` called `contextual`, mostly `dual_localization` (ATG9A, HNRNPK, ITPR1, ITPR3,
  LYN, PRAME, RPN1).
- Agreement with their release kappa 0.77 (run 2: 0.78); our replicates 0.95, 1.00, 0.90.
- Judge: `claimsFaithful` yes for 71 of 139 (run 2: 51 of 142), `verdictSupported` yes for 133 of 139
  (127 of 142); 8 refusals.
- Tokens about the same as run 3, so cost about $3.80, most of it the judge.

Request scan, 2026-12-08: every candidate's request rebuilt with code `1ef1b24d` (without
"phosphorylation"), no model call. Results in `gs://surfaceome_staging/eval/runs/2026-12-08-scan-1ef1b24d/`
(`requests_candidates.parquet`, `picked.parquet`, `scan_stats.json`).

- 5,761 of 6,553 candidates have sentences (before: 5,836; the 75 lost had only phosphorylation
  sentences). Sentences per gene: median 22, 90th percentile 66, max 149. Request text 55.6 million
  characters (before: 60.3 million).
- ptm sentences 18,067 (before: 36,113); topology is now the largest category. 1,065 of 5,795 genes have
  no sentence in a surface category (before: 1,140 of 5,870). Some ptm sentences are still gene lists
  ("defective glycosylation (PGM3)").
- Estimated cost of one Haiku answer per candidate, from run 5's tokens per character and per gene and
  Anthropic's list prices with the Batch discount (which give run 5's $3.85): about 24 million input,
  37 million cached and 13.5 million output tokens, about $5. The same requests on Opus: about $190.

Candidate run, 2026-12-08: one Haiku 5.5 answer per candidate (`extract --replicates 1`) on the scan's
requests, from the laptop. Results in `gs://surfaceome_staging/eval/runs/2026-12-08-candidates-haiku-1ef1b24d/`.
The 155 evaluation genes whose request is unchanged reuse run 5's replicate-1 answers.

- 5,759 of 5,761 answered; 2 refused (ENSG00000134769, ENSG00000185046). Verdicts: yes 2,097, no 2,063,
  contextual 1,012, insufficient_evidence 587. 428 claims dropped, 27,616 kept.
- Tokens: 24.6 million input, 37.8 million cached, 10.1 million output; about $3.9 at Batch list
  prices, inside the $5 estimate.
- Against their release: both answered 5,107 genes; verdicts agree on 79% (kappa 0.67), lower than on
  the evaluation genes (85%, kappa 0.77). The largest disagreement is their "no", our contextual: 443
  genes, 369 of them for dual_localization (their reasons: cytoplasmic 175, endomembrane_resident 101,
  inner_leaflet_anchored 96). This is run 5's main error at full scale.

dual_localization check, 2026-12-08, on the candidate run above, no model call. 764 genes are
`contextual` with `dual_localization`: their release calls 369 of them `no`, 234 `contextual`, 161 `yes`.
636 of the 764 have confidence `low`.

- 180 of the 369 have no claim that supports a surface pool; their claims are refuting or ambiguous.
  The model reads "at the plasma membrane" as a surface pool when the sentences place the protein on
  the inner face: PDK1 binding PIP3 at the membrane, TSG101 near the plasma membrane, FGD1 in a
  membrane fraction, MYO5B at the apical membrane. The prompt's dual_localization ("a plasma membrane
  pool beside a dominant other compartment") does not say the pool must face outward; only the UniProt
  rule says "Cell membrane" can be the inner leaflet.
- Every SurfaceBench `dual_localization` gene in run 5 (B4GALT1, TYRP1, ATP5F1B, EREG, CD68, TGOLN2,
  STIM1, TMED10, PMEL, VDAC1) has either a surface assay on intact cells (flow cytometry, surface
  biotinylation, cell surface capture) or a transmembrane topology.
- Rule proposed: dual_localization needs a surface assay on intact cells or a transmembrane protein
  with an extracellular part; a plasma membrane location alone (membrane fraction, recruitment,
  staining after permeabilisation) is the inner face. Unlike run 3's rule it touches only
  dual_localization. Counting genes on the candidate run that meet neither condition: 221 of the 369
  their-`no`, 63 of the 234 their-`contextual`, 16 of the 161 their-`yes`.
- The rule does not reach ITPR1, RPN1, LYN and PRAME: each has a surface assay sentence.

Run 6, 2026-12-08: the dual_localization rule (section 1.6), code `b1baaf82`; Haiku 5.5 extraction and
Opus 5.5 judge on run 5's requests, and one Haiku answer for the 772 candidates the candidate run called
`dual_localization`. Results in `gs://surfaceome_staging/eval/runs/2026-12-08-haiku-b1baaf82/` and
`.../2026-12-08-dual-haiku-b1baaf82/`. Cost about $3.80 and $0.62.

- SurfaceBench: verdict 130/146 (89.0%, 82.9-93.1) on answered genes (run 5: 133/146), reason 75.3%
  (78.1%), surface-or-not 94.5% (same). Their release on the evaluation genes: kappa 0.72 (0.77).
- Fixed: EREG, SCAP, BDKRB1, SRC (`contextual`). Broken: GPNMB, NRROS, MC1R (`yes` now `contextual`
  with `dual_localization`), APOB, TGFB1, IZUMO1, TYK2. ITPR1 and ITPR3 stay `contextual`, now
  `cell_state_induced`; ATG9A now `dual_localization`. Replicates kappa 0.95, 1.00, 0.95.
- The 772 candidates: of the 369 their release calls `no`, 165 now `no` (before: 0) and 147 still
  `dual_localization`; of the 234 their `contextual`, 166 still `contextual`, 31 now `no`; of the 161
  their `yes`, 32 now `yes`. Agreement with their release on these genes: 363 (before: 234).
- Reading: the inner-face rule works on the candidates it targets, but naming "a transmembrane
  protein with an extracellular part" as evidence for `dual_localization` pulls stable transmembrane
  surface proteins (GPNMB, NRROS, MC1R) to `contextual`. The 772 genes cannot show that side effect,
  since they were all `contextual` before. Judge: `verdictSupported` yes for 132 of 139 (run 5: 133).
- Decision, 2026-12-08: the rule is reverted and prompt tests stop here. The full run uses run 5's prompts.

Staging run, 2026-12-10: the real step in the `surfaceome_staging` DAG, code `fef063d0` (pts image
`26.12.0.dev1.surfaceome-staging.fef063d`, pis `26.12.0rc17`), Haiku 5.5, `sample_size: 50`,
`max_compute: 100`. Run with `airflow dags test` from the orchestration environment (a scratch Airflow
home with a sqlite database, after `airflow dags reserialize`): this laptop's Docker has no compose plugin.
Snapshot `gs://surfaceome_staging/26.12/surfaceome_literature/claude-haiku-5-5-pe3954a6d-n50-1e1ac76c/`.
The pis copy took 2 minutes and the pts step 12 minutes; both VMs were deleted. Cost under $1.

- Every task succeeded: pis copied the 26.12 inputs, pts wrote 45 records to the store, the batch id file,
  and the snapshot (`data`, `claims`, `genes`, `metadata.json`).
- 45 genes sent, 5 published as `no_sentences` (GAGE1, OR2G6, OR4S2, TRAV16, TRBV12-3). Claims: 244 of 245
  pass the quote check (1 `quote_not_in_sentence`); no verdict demoted.
- The step's requests equal the scan's: all 45 content keys match the 2026-12-08 scan (`1ef1b24d`).
  Verdicts agree with the candidate run for 42 of 45; CGAS, SH2B1 and MAS1L differ, the run-to-run
  spread seen in the replicates.
- Not yet exercised: carry-forward and a second run over the same store.

Checklist, 2026-12-10 (`validate-pipeline-step`, on the 50-gene staging snapshot and the 26.12 inputs):

- Release step on real data: `target_surface_accessibility` on the snapshot and the 26.12 target dataset
  writes 50 rows, one per `targetId`, all in the target dataset (foreign key resolves); every enum value
  is in its vocabulary; UniProt claims (50) have no pmid; only the 5 `no_sentences` rows have no claims.
- Candidates: the UniProt rule follows `is a` and `part of` down from Cell membrane (22 terms, all plasma
  membrane subregions); GO uses direct annotations only; NOT-qualified GO rows are dropped upstream in
  `target` (#215, in the pts that built 26.12).
- `section` can hold several Europe PMC labels (`results,discuss`, 2 of 244 claims): the column's
  description now says so.
- Not measurable yet: targets dropped for the one-release id lag (D13), since 26.12 is the newest run.
- Kept as designed: claims nested in one row per target (D7; replaced 2026-12-18 by the evidence dataset,
  section 2.4); `topology` `unknown` and `reason` `other`
  are their vocabulary values, not placeholders turned into null.
- Open for review: the step reuses MoA helpers (`read_parquet_dir`, `clean_quote`, `wilson`, the batch
  runner) from `clinical_mira.moa`, and copies five of their private helpers into `storage.py`; moving them
  to `pts/transformers/utils/` would change MoA code, so it is left to the reviewers.
- Main merges without conflicts (trial merge on `origin/main` cb49a218); main did not change the shared
  code the step imports or the pis sources of its inputs.
- Tests: pts 5,338 passed, 172 skipped; pis 22; orchestration DAG validation and staging config 20;
  pos Croissant 25; datamodels 2,072. Ruff check clean; four branch files reformatted.

Full run, 2026-12-10: the `surfaceome_staging` DAG on every candidate, code `0a3bcf5a` (pts image
`26.12.0.dev1.surfaceome-staging.fef063d`), Haiku 5.5, `max_compute: 6000`. Snapshot
`gs://surfaceome_staging/26.12/surfaceome_literature/claude-haiku-5-5-pe3954a6d/`. The pts step took
2.5 hours: the sentence pass, then six batches of up to 1,000 genes, about 20 minutes each, sent one
after another. Cost about $9 (Haiku about $4, the VM about $5); both VMs were deleted.

- 6,539 rows: 5,747 answered, 792 `no_sentences`. 14 genes are missing: every attempt (53 in all)
  ended in a refusal. They are TYRO3, CLEC4M, STX2, EFNB2, LDLR, THBS1, PCDH10, SV2A, PDPN, LDLRAD3,
  CLEC4G, TMPRSS2, PSG5 and EFNA4, mostly virus entry receptors. The candidate run of 2026-12-08 answered
  all 14 from the same requests, model, prompt and effort.
- Verdicts: 2,087 `no`, 2,086 `yes`, 974 `contextual`, 1,392 `insufficient_evidence` (792 never sent);
  11 demoted by the quote check. Claims: 27,478 of 27,960 kept (256 `doc_not_shown`, 226
  `quote_not_in_sentence`).
- Against the candidate run: 5,190 of 5,745 verdicts agree (90.3%), the run-to-run spread.
- Against their release, answered genes: 4,038 of 5,088 agree (79.4%), kappa 0.67, as in the candidate
  run (79%, 0.67).
- The snapshot is write-once, so a rerun that answers the 14 genes conflicts with it.
- Decision, 2026-12-10: the snapshot is kept as is. The 14 refused genes are a known gap, listed in the
  PR and the docs.

Pinned and built, 2026-12-10: `pis/config.yaml` pins `surfaceome_release: '26.12'` and
`surfaceome_tag: 'claude-haiku-5-5-pe3954a6d'` (the full run). `target_surface_accessibility` built from
it on the 26.12 target dataset, run locally:

- 6,539 rows, one per target, all in the target dataset; the columns equal the snapshot's. The tag pts
  computes for its settings (Haiku 5.5, medium) matches the pinned one.
- Every enum value is in its vocabulary; every pmid is digits; every literature claim has a pmid or a pmcid.
  888 rows have no claims, all `insufficient_evidence` (792 never sent, 96 the model's own).
- One of 223 cell state restrictions has no trigger: the trigger description now allows it.
- After merging main (`e1a38636`): the release output is identical; pts 5,436 passed, 171 skipped;
  orchestration DAG validation and staging config 20; pos Croissant 35; pis 22; datamodels 2,080.
  The staging image `fef063d` predates the merge, so the next staging run needs a new pts tag.

Decisions, 2026-12-11 (nothing built or run; details in the full run plan, section 5, and
the output options note, both planning notes kept outside this repo):

- No PR until the pipeline is settled.
- Output schema: the extraction fields as now plus `sentences` (sentences read; 0 when no literature was
  found). No UniProt, HPA or GO fields: all three come from the target dataset.
- Gene set: a triage gate (one call per non-candidate protein-coding gene, gene summary only, no papers)
  adds its `yes` and `contextual` genes to the database candidates. The triage verdict is never published.
  First run on Haiku, the second on Sonnet 5.5.
- Post-check rules R1 (a positive answer with no supporting claim becomes `insufficient_evidence`) and R2
  (a `contextual` `dual_localization` answer without an intact-cell surface assay or an outward topology
  becomes `no`). Tested on run 5 and the full snapshot with no model call: no SurfaceBench verdict changes;
  224 and 299 genes change on 26.12; agreement with their release 79.4% to about 82% each.
- An Opus 5.5 judge on the `contextual` `dual_localization` answers left after R2 (about 465, about $12);
  an unsupported one becomes `insufficient_evidence`.

`sentences` in the release, 2026-12-14: `target_surface_accessibility` publishes `sentences` (Int32, the
publication sentences read; the snapshot already held it as `UInt32`), with the row check
`no_sentences_no_answer` (0 sentences means `insufficient_evidence` and no claims). No snapshot change, no
model run. Rebuilt locally from the full snapshot on the 26.12 target dataset: 6,539 rows; 792 with 0
sentences; 96 `insufficient_evidence` rows with no claims have sentences (the model's own abstentions).

- Found while validating that rebuild against the full model (not done on 2026-12-10, when only the
  enums were checked): 12 rows break the existing row check `reason_fits_verdict`. They are the 12 with
  `reasonFitsVerdict` false in the snapshot: the model gave a reason its verdict does not allow (7 `no`
  with `lysosomal_exocytosis`, MPDZ and KCNK15 `contextual` with `stable_complex_partner`, CFB
  `contextual` with `secreted_only`, KCNT1 `no` with `multipass_with_exposed_loops`, CTNND1 `yes` with
  `stable_surface_attachment`). The pinned 26.12 snapshot therefore fails validation in a release.
  Decided 2026-12-14: the extraction schema enforces the pair (one shape per verdict, each with its own
  reasons), and staging turns any reason the verdict does not allow into `other`, keeping the verdict.
  Both ship with the next Haiku run (the full run plan (planning notes, kept outside this repo) section 5, item 4).

Verdict-reason pair enforced, 2026-12-14 (plan section 5, item 4; no model call): the extraction's
`verdict` and `reason` become one field, `verdictAndReason`, an `anyOf` of four objects, one per verdict,
each with the verdict as a `const` and only the reasons it allows. Structured outputs accept `anyOf` and
`$ref` (not `oneOf`); the root stays an object, as no example shows a root `anyOf`. Constrained decoding
can then not produce a mismatched pair. `extraction.verdict` and `extraction.reason` still read the pair,
and an answer stored flat (every record and cache so far) loads into it; a stored mismatch loads as
`UncheckedAnswer`, so grounding still reports it. The schema is part of the tag, which moves from
`claude-haiku-5-5-pe3954a6d` to `claude-haiku-5-5-pa3ca4ded`: the next run resends every gene, and
`pis/config.yaml` is unpinned until it exists. Not yet checked against the API; the 50-gene run will.

Post-check rules coded, 2026-12-14 (plan section 5, items 3 and 4; no model call): `grounding.post_check`
applies, in order, the quote check (`no_valid_claim`), R1 (`no_supporting_claim`), R2
(`dual_localization_unsupported`) and the reason safety net (`reason_not_allowed`); the new snapshot column
`postCheck` names the rule that changed an answer. The same code over the 26.12 snapshot's answers and
valid claims:

- 11 `no_valid_claim`, 224 R1, 128 R2, 12 `reason_not_allowed`. R2 changes 128, not 299 as tested
  alone, because R1 now takes the 171 with no supporting claim at all first.
- Their release on R2's 128: 69 `no`, 47 `contextual`, 11 `yes` (among them ABCG4, SLC27A1, SLC36A2:
  transporters the model left at topology `unknown`). 127 of the 128 have confidence `low`.
- Agreement with their release: 79.4% to 82.8% (R2 to `no`, as decided); 83.6% if R2 gave
  `insufficient_evidence` instead. SurfaceBench (run 5): 133 of 145 answered (was 133 of 146); ITPR3, a
  true `no` called `contextual`, becomes `insufficient_evidence` under R1.
- 407 `contextual` `dual_localization` answers remain for the judge (not 465).
- Decided 2026-12-14: R2 gives `insufficient_evidence`, not `no`. On R2's 128 their release says `no` for
  only 69, and a false `no` is the costliest error. Agreement with their release: 83.6%.

Triage gate and staging judge coded, 2026-12-14 (plan section 5, items 2 and 5; no model call):

- Triage (`triage.py`, prompt `triage.txt` adapted from their surface triage prompt, schema `TriageAnswer`).
  With `triage: true`, every protein-coding target no database places at the surface is sent its target
  record alone: symbol, name, other symbols and names, UniProt accession and UniProt function text.
  13,888 genes on 26.12 (2,898 with no function text). The answer is `verdictAndReason` (yes, contextual,
  no, each with its own reasons, as in the extraction) and `confidence`, with no free-text reasoning.
  `yes` and `contextual` genes join the candidates; the answers are written to `triage.parquet` beside the
  snapshot, never into the release. Its run is cached in the work directory only: a new run triages
  again (about $2-3 on Haiku). `max_triage` stops a run that would triage more.
- Judge (`outward_judge.py`, prompt `outward.txt`, schema `OutwardJudgement`). With `judge: true`, every
  answer still `contextual` with reason `dual_localization` after the post-check rules goes to Opus with
  the extractor's input and answer, and one question: do the sentences show part of the protein reachable
  from outside an intact cell (`shown`, `not_shown`, `unclear`)? `not_shown` makes the answer
  `insufficient_evidence` with `postCheck` `judge_not_shown`; `shown`, `unclear` and an unjudged gene keep
  it. The answers are written to `judge.parquet`. Not stored in the record store, so every run judges
  again (407 genes on 26.12, about $11). `max_judge` stops a run that would judge more.
- The snapshot metadata records the triage and judge model, effort and prompt digest. Neither is part of
  the tag, so a run with them on and one with them off write different data to the same path: the
  write-once snapshot refuses the second (`SnapshotConflictError`).
- `pts/config.yaml`: triage and judge on, `max_compute` 6,000 to 9,000, `max_triage` 14,500, `max_judge`
  1,000.

Cited-id fix, 2026-12-14 (`grounding.py`, `staging.py`; no model call). The prompt says to give the id
"exactly as written after Doc:", and the header writes `Doc: pmid123 (2017)`, so the model often copied the
year or `(UniProt annotation)`. The quote check took these as documents not shown.

- Full run of 2026-12-10, its claims rechecked against the scan's requests (`1ef1b24d`, the same content):
  249 of the 256 `doc_not_shown` claims now pass; the 7 left cite PubMed ids not shown or no id at all. No
  claim that passed before fails. All 11 verdicts the quote check demoted keep valid claims, among them
  SLC2A2 and ORAI1 (`yes`).
- Run 5: SCAP, the one SurfaceBench gene left unanswered, had all 5 claims dropped this way. It now keeps
  the model's `no`, the SurfaceBench answer.
- Carry-forward compared the raw cited ids with the selection, so an answer citing `pmid123 (2017)` was
  never carried; it now uses the same match.
- Takes effect in the next snapshot; the pinned one is unchanged.

Test run, 2026-12-14: the `surfaceome_staging` DAG, code `9ab6f8fe` (pts image
`26.12.0.dev1.surfaceome-staging.9ab6f8f`), Haiku 5.5 extraction and triage, Opus 5.5 judge, on 50 chosen
genes (`target_ids`): 10 left for the judge after the rules on the 26.12 full run, 20 other candidates, 8
non-candidates their catalogue calls `yes` or `contextual`, 12 other non-candidates. Snapshot
`gs://surfaceome_staging/26.12/surfaceome_literature/claude-haiku-5-5-pa3ca4ded-n33-7f086bad/`. The pis
copy took 2 minutes and the pts step 21 minutes; both VMs were deleted. Cost under $1.

- Every task succeeded. The API accepted all three schemas (the extraction's verdict-reason `anyOf`, the
  triage answer, the judge answer): no request failed, no refusal.
- Triage: 20 genes, 3 passed (LRIT3 `yes`; SPACA5, ZPBP2 `contextual`). The 12 other non-candidates are
  all `no`, as in their catalogue. Of the 8 their catalogue calls surface, Haiku passed 3; the other 5 it
  calls `secreted_only` (WFDC3, LYG1, PROK2, BPIFB6) or `nuclear_envelope` (ALOX5AP, FLAP). Haiku's
  triage is stricter than theirs (Sonnet).
- Extraction: 33 genes sent (30 candidates, 3 from triage), all answered; claims 167 of 168 valid.
  Rules: CGAS by R1, CD2AP by R2. 16 of the 20 other candidates keep their full-run verdict; VSIG10 and
  MAS1L go from `insufficient_evidence` to `yes`, CGAS and CD2AP are the two rule changes. Of the
  triage genes, LRIT3 is `contextual` (`dual_localization`), SPACA5 and ZPBP2 `no` (`secreted_only`).
- Judge: 10 genes (9 of the 10 chosen, now that OXER1 answered `yes`, plus LRIT3): 9 `shown`, 1
  `unclear` (EXTL3), none `not_shown`, so nothing demoted. Its rationales cite intact-cell assays (flow
  cytometry, surface biotinylation, non-permeabilised staining) for GAPDH, HSPD1, HSPB1 and ANXA2.
  R2 already leaves only answers with such an assay or an outward topology, so the judge has little left
  to reject; on these 10 it demotes nothing.
- `pts/config.yaml` is back to the full-run settings after the test.

Shard size, 2026-12-14: `shard_size` in `pts/config.yaml` goes from the default 1,000 to 5,000 genes.
Shards are computed one after another and each is one Claude batch, so the full run with triage waited
for 7-9 batches of 10-20 minutes each; extraction took most of its 3 hours. At 5,000 (as
`moa_literature`, and the requests one batch may hold) the full run needs one or two. A crash loses at
most one shard's records, and that shard's submitted batch is still collected from the state file, not
paid for again. Not in the tag, so no gene is sent again; takes effect from the next run.

Full run with triage and judge, 2026-12-14: the `surfaceome_staging` DAG, code `9ab6f8fe` (pts image
`26.12.0.dev1.surfaceome-staging.9ab6f8f`), Haiku 5.5 triage and extraction, Opus 5.5 judge, 1,000 genes
per shard. Snapshot `gs://surfaceome_staging/26.12/surfaceome_literature/claude-haiku-5-5-pa3ca4ded/`
(8,368 genes; `triage.parquet`, `judge.parquet` beside it). 14:56-18:12: pis 2 minutes, triage 16, the
sentence pass 36, seven extraction shards of about 21 minutes each, then the judge. Both VMs deleted.
Every task succeeded. Pinned the same day (below).

- Triage: 13,888 genes, no failure. 1,833 pass (81 `yes`, 1,752 `contextual`; 1,010 of them with reason
  `other`). Against their catalogue (Sonnet) on the same genes: both pass 539, only ours 761, only theirs
  566 (they pass 1,105). The two triages pass different genes as much as they share them.
- Triage genes in the literature step: 839 of 1,833 have no sentences (`insufficient_evidence`); of the
  993 read, 68 `yes`, 144 `contextual`, 445 `no`, the rest `insufficient_evidence`. Agreement with their
  release on these, both answered: 65.7% (428 of 651).
- Extraction: 6,737 genes answered, 18 refused (the 14 of 2026-12-10 less CLEC4M, PDPN, CLEC4G, plus GYPC,
  NPC1, SV2B, TPCN2, ADCY1, RPSA, GP2: mostly pathogen entry receptors). Claims 30,591 valid, 164 dropped
  (256 on 2026-12-10, before the cited-id fix). `reasonFitsVerdict` true for every answer.
- Rules: R1 (`no_supporting_claim`) 286, R2 (`dual_localization_unsupported`) 187.
- Judge: 486 genes (73 from triage). 340 `shown`, 61 `unclear`, 70 `not_shown` (demoted), 15 refused
  (TMEM106B, SV2C, CTSL...; they keep their answer). Of the 70 demoted, their release says `no` 36,
  `yes` 17, `contextual` 17.
- Verdicts, all 8,368: `insufficient_evidence` 2,960, `no` 2,474, `yes` 2,233, `contextual` 701.
- Candidates against the 2026-12-10 snapshot: 5,663 of 6,533 keep their verdict. Most changes are to
  `insufficient_evidence` (343 from `contextual`, 154 from `no`, 36 from `yes`); 78 go from
  `insufficient_evidence` to `yes`.
- Agreement with their release, both answered: candidates 84.3% (3,956 of 4,690; 79.4% on 2026-12-10);
  with the triage genes 82.1% (4,384 of 5,341).
- SurfaceBench: 120 of 129 answered right (112 of 122 on 2026-12-10). 17 genes have no row: 16 not
  candidates and rejected by triage (15 truly `no`; KLK2, truly `contextual`, triaged `secreted_only`)
  and EFNA4, refused. Counting a triage `no` as `no`, 135 of 147.
- Not measured: the cost (estimated $20-25 before the run).

Pinned and built, 2026-12-14: `pis/config.yaml` pins `surfaceome_release: '26.12'` and
`surfaceome_tag: 'claude-haiku-5-5-pa3ca4ded'` (the full run with triage and judge; it held placeholders
since the 2026-12-10 snapshot failed `reason_fits_verdict`). `target_surface_accessibility` built from it on
the 26.12 target dataset, run locally:

- 8,368 rows, every one in the target dataset, nothing dropped; the tag pts computes for its settings
  (Haiku 5.5, medium) matches the pinned one. The validation report is empty: every field, enum and both
  row checks (`reason_fits_verdict`, `no_sentences_no_answer`) pass, the primary key is unique.
- 1,631 rows have no sentence read and 1,770 no claim, all `insufficient_evidence`. `sentences` is in the
  dataset.
- The dataset description now names the triage genes among the candidates (`ot_datamodels`).
- Tests: datamodels 2,080; pis 22; pos 447 passed, 41 skipped; pts surfaceome and config 682 passed;
  orchestration surfaceome and DAG 221 passed.

UniProt "Cell surface" counts as a surface call, 2026-12-14 (no model call, not run in the pipeline):

- The vocabulary does not place "Cell surface" (SL-0310) under "Cell membrane", so a UniProt "Cell surface"
  location was not a surface call (CALR: "Cell surface" with experimental evidence, called not surface).
  `surface_terms.json` now has `uniprot_roots: ["Cell membrane", "Cell surface"]`; `candidates()` takes the
  terms at or below either. Test: `test_a_uniprot_cell_surface_location_counts`.
- On the 26.12 target dataset: 78 protein-coding genes have UniProt "Cell surface"; 51 were not UniProt
  surface calls. 49 of them were candidates already through HPA or GO (their `sources` gain `uniprot`).
  2 become candidates, C1R and C1QB; both were triaged `contextual` and read, so no verdict changes.
- Candidates 6,553 to 6,555 (protein-coding 6,219 to 6,221); triage genes 13,888 to 13,886, passing
  1,833 to 1,831. UniProt surface set 3,607 to 3,658. Agreement with their release on candidates:
  3,957 of 4,691 (84.4%), kappa 0.74.
- The pinned snapshot predates this rule; a rerun would send C1R and C1QB as candidates instead of
  through triage; not checked whether their requests change.

Run options after the first full run, 2026-12-15 (no model call, not run in the pipeline). Agreed with Polina
after the 2026-12-14 run: spend less on reruns, and lose fewer genes, without moving away from theirs.

- Caches in the store. The triage, judge and new knowledge answers were cached only in the work directory,
  so every run triaged all 13,886 genes again (about $2-3 on Haiku) and judged again (about $11). Their
  caches are now pulled from and pushed to `<store>/surfaceome_literature/caches/<kind>_cache.jsonl`
  (`storage.pull_cache`, `push_cache`); a cache key is the request, prompt, schema and model, so only a
  changed request is sent. The extraction records were already in the store.
- Cost per run (`cost.py`). Each run sums the token usage of the answers it received, priced at
  Anthropic's list prices with the batch discount, per stage (triage, knowledge, extraction, fallback,
  recheck, judge); logs it, returns it as `cost_usd` and writes `<store>/surfaceome_literature/costs/<run
  id>.json`. The 2026-12-14 run's cost was never measured.
- Triage on Sonnet 5.5 (`pts/config.yaml`), as theirs. Haiku and their Sonnet triage passed different genes
  as much as the same ones (both 539, only ours 761, only theirs 566); KLK2 was lost at our triage.
- Fallback model (`fallback_model`, set to Opus 4.8). A gene the extraction model leaves unanswered after
  `max_attempts` (18 on 2026-12-14, mostly pathogen entry receptors, all refusals) is asked on it, as its own
  records at its own tag. Opus 4.8 has not been called from the Google Cloud workspace yet; the next 50-gene
  test run checks it.
- Recheck (`recheck_model` Sonnet 5.5, `recheck_confidence` low, `max_recheck` 3,000). Two identical Haiku
  runs agreed on 90.3% of verdicts. Every answer with confidence `low` (about 2,400 genes with sentences on
  2026-12-14) is asked again on Sonnet, whose answer replaces Haiku's before the quote check, the rules and
  the judge. Stored as Sonnet records, so a gene is re-asked only when its sentences change.
  `genes.parquet` gains `model`: the model whose answer is published.
- Knowledge answers (`knowledge`). 1,631 genes had no sentence (mostly olfactory receptors) and stay
  `insufficient_evidence` in the release; theirs answers such genes from the model's knowledge. Each gene
  with no sentence now gets an answer from its target record alone: a triage gene keeps its triage answer,
  a database candidate is asked with the `knowledge` prompt (the triage prompt with its own purpose
  paragraph, `schemas.KNOWLEDGE_PURPOSE`) on the triage model. Written beside the snapshot as
  `knowledge.parquet` with `source` (`triage` or `knowledge`); never published, as every published verdict
  cites a quote. Whether to publish it is a separate decision (a release schema change).
- Snapshot path. The tag names only the extraction model and request, so with any of fallback, recheck or
  knowledge on, the snapshot path gains `-x` and the first 8 hex of the triage, judge, fallback, recheck
  and knowledge metadata; a run without them keeps its path. The next run so does not conflict with the
  pinned 2026-12-14 snapshot, and `pis/config.yaml` pins the suffixed tag once it exists.
- Estimated cost of the next full run (from the 2026-12-14 run's tokens; not measured): Haiku extraction
  about $5, less for genes the store already holds; Sonnet triage of 13,886 genes about $40-60; Sonnet
  recheck of about 2,400 genes about $30; Opus 4.8 fallback on about 20-30 genes about $1; knowledge on
  about 800 candidates about $3; Opus judge about $11 the first time, then cached. About $90-110 in all. A
  full Sonnet extraction in place of Haiku and recheck would be about $90-110 for the extraction alone.
- Tests: `tests/surfaceome/test_run_options.py` (11); surfaceome 190 passed; config tests pass; ruff clean.
- Review fixes (2026-12-16):
  - Opus 4.8 thinks only when the request asks, unlike every other model the step uses; the request
    (`clinical_mira.moa.claude._params`) now sends adaptive thinking for it alone, so the fallback answers
    are not weaker than the rest. MoA never uses Opus 4.8, so its requests are unchanged.
  - The pin check (`test_the_pinned_tag_is_the_one_the_release_step_expects`) accepts the tag with the
    `-x<8 hex>` suffix, so a run with these options can be pinned; the `pis/config.yaml` comment says so.
  - `ty` refused `answered_by` taking the fallback and recheck models; annotated `dict[str, str]`.
  - The store-cache test failed when its two runs fell in different seconds (run ids are to the second,
    so it found two cost files); it now reads the first run's cost file before the second run.
  - The 147-gene Sonnet run must set `recheck_model` off: Sonnet re-asking Sonnet changes nothing.
  - The candidate rule `Cell surface` (SL-0310) adds 2 genes on 26.12 (C1R, C1QB), both already triaged.

Benchmark run settings, 2026-12-16 (`pts/config.yaml`; not run). Sonnet 5.5 extraction on the 147
SurfaceBench genes (`target_ids`, from the evaluation's `bench.parquet`), to compare with the Haiku full run
and see where the pipeline can improve before the next full run. Checked locally on the 26.12 inputs: the
scope is 147 genes, 123 candidates and 24 for triage; a non-candidate is read only if Sonnet triage passes
it, as in a full run. Triage on Sonnet, the Opus 5.5 judge, the Opus 4.8 fallback and the knowledge answers
stay on; recheck is off (the extraction is Sonnet). Limits: `max_compute` 200, `max_triage` 50,
`max_judge` 100. Estimated cost from the Haiku evaluation's tokens (189 genes: 1.39M input, 1.23M cached,
0.44M output) at Sonnet batch prices: about $3-6 for the extraction, under $2 for the rest. The run needs a
new pts dev image from this branch first (`orchestration` still names `9ab6f8f`, which has neither the
keyword v7 nor the run options). The config header says what to restore for a full run.
Image (2026-12-16): pts dev image `26.12.0.dev1.surfaceome-staging.864e5ef`, replaced by `cf128b0` below (tag pushed alone, as before; the
branch stays unpushed), named in the `surfaceome_staging` DAG yaml.
The `864e5ef` image did not publish: CI failed on yamlfmt (the `target_ids` indentation) and on the
pinned-tag test, which fails since keyword v7 because the pinned Haiku snapshot predates it. The config is
reformatted, and the test is an expected failure only while the pin is `claude-haiku-5-5-pa3ca4ded`; a new
pin brings the check back.
The DAG now names `26.12.0.dev1.surfaceome-staging.cf128b0`.

Benchmark run, 2026-12-16: the `surfaceome_staging` DAG (`airflow dags test`, scratch Airflow home), pts
image `cf128b0`, Sonnet 5.5 extraction and triage, Opus 5.5 judge, on the 147 SurfaceBench genes. Snapshot
`gs://surfaceome_staging/26.12/surfaceome_literature/claude-sonnet-5-5-pef72b465-x8c320516-n130-f86d6d46/`.
pis 2 minutes, pts 23 minutes; both VMs deleted. Cost $2.07 (extraction $1.72, judge $0.32, triage $0.03),
from `costs/26.12-20261216T164714Z.json`.

- Scope: 123 candidates and 24 triaged; Sonnet triage passed 7 (all 5 SurfaceBench surface genes, plus A2M
  and one other `no`, both then answered right or left out); Haiku's passed 8 and missed KLK2.
- All 130 answered by Sonnet: no refusal (the Opus 4.8 fallback was never used), no post-check rule fired,
  14 genes went to the judge. Confidence high 68, moderate 58, low 4 (Haiku on the same genes 36/82/12).
- Against SurfaceBench, counting a gene left out by triage as `no`: Sonnet 139 of 147 verdicts right
  (surface or not right 143), Haiku's pinned full run 135 (140). Sonnet fixed all of Haiku's inner-face
  over-calls (ITPR1, ITPR3, PRAME, LYN, and ATG9A at triage) and DLL3, TGFB1, GPNMB, TYK2.
- Sonnet's 8 misses are all SurfaceBench `contextual`: 4 called `yes` (EREG, LY6K, ALPG, KLK2) and 4 called
  `no` (FN1 and C3 `secreted_only`, TMED10 `endomembrane_resident`, SRC `inner_leaflet_anchored`). Haiku got
  6 of these right. Sonnet is surer, and the contextual middle is where it errs.
- The Haiku comparison uses the pinned snapshot, made before keyword v7, so part of the difference can be
  the sentences, not the model.
- `pts/config.yaml` still holds the benchmark settings; restore the full-run settings (its header) before a
  full run.

Claims cite a sentence number, 2026-12-17 (cost review before the full Sonnet run): every sentence line of
the request starts with its number, `S<n>`, its 1-based position in the gene's sentence list (the UniProt
lines first, as stored). A claim gives that number (`sentence`) in place of `doc` and a copied `quote`; the
sentence check (`grounding.check_claims`) takes the claim's document, ids, section, year and quote (the whole
sentence) from the sentence it cites, and drops a number the gene was not shown (`sentence_not_shown`). The
old loose matching of cited document ids (`same_doc`) is gone, as no id is copied.

- Why: in the 2026-12-16 benchmark run, the copied quotes were about 30% of Sonnet's output tokens (about
  270 of 930 per gene, 8 claims per gene), and output is half the extraction cost. Projected saving on the
  full run about $7 of about $85. Quotes can no longer fail the check by a copying slip.
- Carry-forward renumbers a reused answer's claims to the new selection, matching sentences by document and
  text hash; an answer whose cited sentence left the selection is no longer carried (before: whose cited
  document left it).
- The extraction schema, request text and prompt change, so the tag changes (`LOGIC_VERSION` 3): every gene
  is sent again. The evaluation judge's prompt now speaks of cited sentences. Evaluation replicates stored
  before this no longer load.
- `max_judge` goes from 100 to 1,000: a full run judges about 400-800 genes, and at 100 it would have stopped
  after paying for the extraction.
- The release model's claim description (`datamodels`, "checked to be quoted verbatim") is left as it is;
  change it with the release step.

Benchmark re-check of sentence numbers, 2026-12-17: the same 147 SurfaceBench genes and settings as
2026-12-16, pts image `e98ec6e` (`max_judge` 1,000). Snapshot
`gs://surfaceome_staging/26.12/surfaceome_literature/claude-sonnet-5-5-p636c517b-x8c320516-n130-f86d6d46/`.
pts 21 minutes; both VMs deleted. Cost $1.81 (extraction $1.52, judge $0.29, triage $0: its answers came
from the store cache), against $2.07.

- Sonnet output tokens 118,671 to 72,485 (-39%; median per gene 934 to 548); input unchanged. Extraction
  cost -12%. Projected full Sonnet run about $75, from about $85.
- Valid claims 1,016 to 1,402 (more claims per gene, now cheap); dropped claims 8 to 0. No post-check fired.
- Against SurfaceBench, a gene left out by triage counted `no`: 140 of 147 right (143 surface or not), against
  139 (143). Three verdicts changed: EREG and LY6K `yes` to `contextual` (now right), BDKRB1 `yes` to
  `contextual` (`cell_state_induced`, now wrong). Confidence high 74, moderate 50, low 6.

Full run settings, 2026-12-17 (Polina's go-ahead, about $75 projected): `pts/config.yaml` drops `target_ids`
and sets `max_compute` 9,000 and `max_triage` 14,500; Sonnet 5.5 extraction and triage, Opus 5.5 judge
(`max_judge` 1,000), Opus 4.8 fallback, knowledge on, recheck off, `shard_size` 5,000. Image `e98ec6e`.

Full Sonnet run, 2026-12-17: the settings above, pts image `e98ec6e`. Snapshot
`gs://surfaceome_staging/26.12/surfaceome_literature/claude-sonnet-5-5-p636c517b-x8c320516/` (7,425 genes).
DAG 79 minutes (pts 75); both VMs deleted. Cost $54.70 at batch list prices, against about $75 projected:
extraction $39.38, triage $10.21, judge $4.80, knowledge $0.31.

- Scope: 6,555 candidates plus 870 added by triage (13,886 triaged: 166 yes, 704 contextual, 13,016 no; none
  failed) = 7,425 genes. 6,453 had sentences (972 none); 6,323 sent, 130 reused from the 2026-12-16
  benchmark records; none failed or fell back.
- Verdicts: 2,315 yes, 514 contextual, 3,000 no, 1,596 insufficient evidence. Claims 43,842 kept, 0 dropped;
  64 verdicts demoted by post-checks (23 dual localization unsupported, 36 judge not shown, 4 no supporting
  claim, 1 no valid claim).
- Judge: 364 genes, 278 shown, 44 unclear, 36 not shown; 6 refused (SV2A, SV2B, SV2C, FURIN, BACE2,
  KIAA0319L), which keep their unjudged `contextual` verdict. The judge has no fallback model.
- SurfaceBench: the benchmark genes reused their 2026-12-16 answers, so 140 of 147 as in the re-check.
- Against the pinned Haiku snapshot (8,368 genes): Sonnet triage is stricter (1,214 Haiku genes are out of
  scope, 870 of them Haiku `insufficient_evidence`; 271 genes are new). Of the 7,154 genes in both, 6,018
  have the same verdict; the main moves are 526 insufficient evidence to no, 185 contextual to no, 97
  insufficient evidence to yes, 81 contextual to yes; only 6 go from yes to no.

Two release datasets, 2026-12-18 (Polina's list of 2026-12-17, items 1, 2 and 4): section 2.4 describes
them. Decisions: our source is named `evidence_extraction`; Deliverome is a source of its own, with its
verdicts and deep dive tier (not its quote ledgers, SURFY fields or DeepTMHMM topology, which its licence
review excludes); its triage reasoning is its evidence; one row per target and source. D7 (no verbatim
quotes in outputs, 2026-11-27) is replaced: the evidence dataset quotes each claimed sentence.

- Deliverome: a gene's verdict is its NCBI pass, unless that is `no` and a PubMed pass says `yes` or
  `contextual`; this gives the catalogue's verdict for 19,312 of 19,313 genes. 9 genes have two PubMed passes
  (the rescuing one is kept); 34 have no Ensembl gene and 19 are not in the 26.12 targets (dropped); 2 triage
  answers are empty and 1 reason does not fit its verdict (dropped). Its `medium` confidence is `moderate`.
- HPA: every HPA location counts as data, `HPA_extracellular_location` included; only HPA main and
  additional locations in the surface terms count as surface, as for candidates. An HPA location with no
  UniProt term is not surface.
- Checked on the 26.12 targets and the full Sonnet snapshot (not in a pipeline run): both datasets valid;
  76,618 calls and 392,237 evidence rows, every `evidenceCount` equal to its evidence rows.

| Source | surface | contextual | not_surface | unclear |
| --- | --- | --- | --- | --- |
| uniprot | 3,971 | | 11,867 | 1,422 |
| hpa | 2,284 | | 11,204 | |
| go | 5,438 | | 14,708 | |
| deliverome | 2,538 | 2,065 | 14,668 | |
| evidence_extraction | 2,315 | 514 | 3,000 | 624 |

- GO term names from the 26.12 `go` dataset: all but 50 annotations to GO:7770114, a term that dataset does not
  have, which keep the term id as their location. Both the Sonnet and the pinned Haiku snapshot directories
  hold `claims.parquet`. The pinned Haiku snapshot must be repinned to the Sonnet one before a release
  (pending Polina's go-ahead).

UniProt and HPA references, 2026-12-18 (Polina's choice: parse in this step, add HPA reliability). The target
dataset keeps neither, so the step reads the two files the target step reads (`references.py`):

- UniProt: each location's evidence from the flat file's braces, one evidence row per ECO code and source
  (`evidenceCode` ECO:0000269, `reference` PubMed:32381043). Locations are matched to the target's by text
  with whitespace collapsed, and to the target by any of its UniProt accessions, since the target step labels
  every accession of some current entries `uniprot_obsolete`. On 26.12: 29,649 of 34,116 locations have
  evidence; about 4,365 of the rest have none in UniProt and about 100 do not match. Codes: 27,347
  experimental (ECO:0000269), 8,085 by similarity, 3,454 curator inference, 867 sequence analysis, 757
  author statement.
- HPA: `reliability` (Enhanced, Supported, Approved, Uncertain) for every main and additional location (all
  matched). Plasma membrane as an additional location is less reliable than as a main one: 186 of 626
  Uncertain, against 162 of 1,679 (HPA file of 2026-12-18).
- HPA's call is surface only when a main location is at the surface; a surface location given only as
  additional makes it unclear (Polina's choice, "unclear is safer"). HPA counts a protein in main and additional
  locations as multilocalizing and does not define the two further; additional plasma membrane calls are the
  less reliable ones (above). On 26.12, 622 targets move from surface to unclear (e.g. RAD52: main nuclear
  speckles, additional plasma membrane, Approved): HPA now gives 1,662 surface, 622 unclear, 11,204 not surface.
  The evidence rows still mark the additional location `atSurface`. Every other call is unchanged.

Deliverome as four sources, 2026-12-18 (Polina's proposal and choices). Deliverome is not independent of our
extraction: the same method and model family, and its triage reads the NCBI summary plus the model's own
knowledge (its code leaves UniProt's location out on purpose). On 26.12 the triage agrees with the extraction on
88% of 5,745 genes both call (kappa 0.76, above either's agreement with UniProt, HPA or GO), and its deep dive
agrees with the extraction on 90%. So the single `deliverome` source is split, and Deliverome's copies of UniProt,
GO and HPA are not taken:

- `surfy` and `cspa`: the SURFY and CSPA lists, from the `db_surfy` and `db_cspa` columns of Deliverome's triage
  file (Polina's choice over the original files). A listed protein is `surface`; an unlisted one has no row,
  since CSPA saw only proteins its cell lines express (scored as no, it gets 52% on SurfaceBench). 2,719 and
  988 targets; 79 and 109 are surface in no other source.
- `deliverome_triage`: the former `deliverome` row, without the tier.
- `deliverome_deep_dive`: the tier, by Deliverome's own definitions (`catalog_presets.deep_dive_tier`):
  canonical and likely are `surface`, or `contextual` when the reason is a contextual one; low and uncertain
  are `unclear`; no is `not_surface`. Reason (when it fits), confidence, tier and evidence grade; no evidence
  rows. 5,307 targets: 1,520 surface, 1,497 contextual, 1,064 unclear, 1,226 not surface; 14 deep dive genes
  have no Ensembl gene in the triage and are dropped.

Every other source is unchanged. The viewer counts agreement by kind of evidence, each kind once: curated
databases (UniProt, GO), experiments (HPA, CSPA), prediction (SURFY), literature read by a model (the
extraction when it answers, else the deep dive, else the triage).

isInMembrane from the surface calls, 2026-12-23 (Polina's choice, rule A). `target_prioritisation` computed
`isInMembrane` from `target.subcellularLocations`: 1 for any UniProt or HPA location under Cell membrane. That
flags proteins on the inner side of the membrane (SRC, GNAQ) and misses ones UniProt files elsewhere. It now reads
`target_surface_accessibility` through `surfaceome.flags.surface_flags`, the viewer's rule: the extraction's call
when it has one (surface or contextual is 1, not_surface 0); otherwise each kind of evidence votes once (its
sources' majority; literature is the deep dive, else the triage) and the majority of the kinds that vote decides;
a tie or no definite call is null. `isSecreted` is unchanged.

- 26.12 (Sonnet snapshot): 3,775 targets 1, 17,416 0, 57,542 null (was 4,219, 14,817, 59,697). 2,543 stay 1;
  1,600 go from 1 to 0 (SRC, GNAQ), 1,186 from 0 to 1 (CALR, HSPA5: contextual in the extraction, both
  Deliverome sources and UniProt). `isSecreted` is identical on all 78,733 targets.
- SurfaceBench: 97.2% right of 145 called (no false positives), against 60.0% before. Our prompts were tuned on
  SurfaceBench, so this flatters the new rule.
- The DAG now runs `pis_target_surface_accessibility` and `pts_target_surface_accessibility`, and
  `pts_target_prioritisation` depends on the latter. The release still copies the Haiku snapshot pinned in
  `pis/config.yaml`; the numbers above use the Sonnet one. The DAG's `pts_version` needs an image that has
  this step before a release run.

Release pin, 2026-12-23 (Polina's go-ahead): `surfaceome_tag` is now the full Sonnet 5.5 run of 2026-12-17,
`claude-sonnet-5-5-p636c517b-x8c320516`, and the step's model setting is claude-sonnet-5-5, so the release
copies the snapshot every 26.12 number above was measured on. The test that expected the Haiku pin to fail is
gone.
The unified_pipeline DAG's `pts_version` is the dev image `26.12.0.dev1.surfaceome-staging.68495d2` (built from
the pin commit), so a release run from this branch has the step. `pos_version` still predates the two datasets'
datamodels: they reach GCS and FTP but probably not BigQuery until pos is rebuilt.
