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
| Background knowledge | The triage agent reaches a verdict "from trained knowledge"; synthesis uses the gathered ledger | The verdict must rest on the sentences given (prompt wording is checkpoint 8, planned) |
| Agents | Planner → Haiku trim → Sonnet select (A1 surface, A2 biological context) → block builders → synthesizer | One structured-output call per gene, then a judge call |

The A2 biological-context ledger (tissue panels, expression levels) is not reproduced.

### 1.2 Which genes are asked about (done)

Only candidate genes: a target that UniProt, HPA or GO already places at the cell surface
(`candidates.py`, terms in `data/surface_terms.json`):

- UniProt and HPA: a location at or below "Cell membrane" in the UniProt location vocabulary (the rule
  `target_prioritisation` uses). HPA counts only from `HPA_main` and `HPA_additional`.
- GO: a direct cellular component annotation to GO:0005886, GO:0009986 or GO:0009897, any evidence code.
- The calls (source, isoform, location) are passed to the model as context.
- Ids come from the input release's target dataset, so they can lag the release being built by one.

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
  model writes the quote, and the step checks that it is a substring of one given sentence. The step
  then fills `section`, `pmid` and `year` from the match data (planned, checkpoint 9).

### 1.6 Judge (done: schema; planned: prompt and runs)

- A second call (Opus) checks each extraction against the same sentences. It answers yes/no/unclear on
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
- Dropped from theirs: the per-category Europe PMC and PubTator queries, `section_weights`,
  `accepts_paper_level_evidence`, and the "target mentioned" score boost.

### 2.2 Sentence score and cap (done, `sentences.py`)

Ours replaces their score (section weight + hallmark count, capped at 2, + target boost):

- Score: the highest category weight in the sentence. Weight 3 for the direct surface assays (IF, flow
  cytometry, surface biotinylation, IHC, surfaceome MS, paired western blot). Weight 2 for surface
  expression, overexpression, structure with ECD and intracellular. Weight 1 for shedding and other.
- Ties: section (title, abstract, results, figure, discussion, conclusion, introduction, methods, then the
  rest), then the newer year, then a fixed hash.
- Cap: 60 sentences per gene and 3 per publication. Each publication's best sentence is taken before any
  publication's second one (round-robin).
- A repeated sentence text is kept once per gene.

### 2.3 Running the model (done: decisions; planned: code, checkpoint 9)

- One request per gene through the Message Batches API, reusing `run_batch_cached` from the clinical MoA
  step (Vertex AI, the `clinical-staging-llm` service account and workspace).
- Structured output against `SurfaceExtraction` replaces their fenced JSON and validator retries.
- Model plan: Haiku 5.5 first, to test the pipeline. Then ask Polina before trying Sonnet 5.5. Final run
  on Opus 5.5. Judge: Opus 5.5.
- Incremental cache: a gene is sent again only when its sentence set changes (`content_key` = target id +
  hash of the sorted sentence hashes) or when the model, prompt, schema or keywords change (the output
  tag).

### 2.4 Where it runs (done: decisions; planned: code)

- Its own staging DAG, `surfaceome_staging`, and its own bucket, `gs://surfaceome_staging`. Not in the
  release pipeline.
- Inputs are copied by pis from the latest published release (`surfaceome_literature` step):
  literature match, target, and `uniprot_locations.tsv.gz` from that release's pipeline run.
- A release-time PTS transformer turns the staging snapshot into an Open Targets dataset (checkpoint 10).

## 3. Not yet decided

- How their prompts are adapted for sentence input, and where the prompts live (checkpoint 8).
- Output dataset name, schema and Croissant entry (checkpoint 10).
- The evaluation harness against SurfaceBench (checkpoint 11).
