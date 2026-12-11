# Surfaceome: what the platform dataset should contain

Written 2026-12-10, for a decision before the PR. Nothing here is built yet, except option A.

## The question

`target_surface_accessibility` today holds the literature answer only. UniProt, HPA and GO decide which
genes are asked about, but their calls are not published. Should the dataset also carry the source calls,
a combined call, or every target?

## What we have

- **Literature answer** (the full Haiku run on 26.12): 6,539 candidates, one row each.
- **Source calls**: computed in the step for every candidate and not published. Each call has a source
  (`uniprot`, `hpa`, `go`), an isoform if the call is limited to one, and the location text.
- **Already on the platform**: the target page shows UniProt, HPA and GO locations
  (`target.subcellularLocations`, `target.go`). The antibody tractability buckets also use UniProt, GO
  and HPA, but they come from the external tractability file.
- **Their catalogue** (`whole_proteome_catalog.tsv`, 19,324 genes): one flag per source (UniProt, GO,
  HPA, SURFY, CSPA), a count of sources, and the model verdict. SURFY (a predicted surfaceome) and CSPA
  (a mass spectrometry surface atlas) are not in Open Targets.

## Why the sources alone are not enough

On 26.12, our verdict by the sources that made a gene a candidate:

| Sources | yes | contextual | no | insufficient |
|---|---|---|---|---|
| GO + HPA + UniProt | 543 | 120 | 223 | 81 |
| GO + UniProt | 1,176 | 409 | 445 | 731 |
| GO only | 252 | 288 | 579 | 210 |
| HPA only | 13 | 82 | 614 | 224 |
| UniProt only | 20 | 11 | 27 | 110 |

Three sources agreeing still gives `no` for 223 genes. HPA alone is mostly wrong: 614 `no` against 13
`yes`. So a count of sources is a weak signal, and the literature answer adds the most.

## Options

### A. Literature only (built now)

One row per candidate. The platform joins the sources from the target dataset when it displays them.

```json
{"targetId": "ENSG00000177455", "verdict": "yes", "reason": "classical_surface_receptor",
 "topology": "single_pass_T1",
 "restrictions": [{"kind": "cell_type", "context": "B-lineage cells; plasma cells lack surface CD19", "trigger": null}],
 "risks": ["co_receptor"], "confidence": "high",
 "claims": [{"pmid": "38850533", "pmcid": "PMC11256977", "section": "results", "year": 2024,
             "claimType": "surface_expression", "direction": "supports", "evidenceType": "functional_assay"}]}
```

- For: nothing to add; no copy of data the target dataset already has.
- Against: a user cannot see why a gene was asked about, or compare the literature with the sources,
  without a second dataset.

### B. Literature plus the source calls (recommended)

Option A plus the calls that made the gene a candidate: one flag per source, and the calls themselves.

```json
{"targetId": "ENSG00000138109", "verdict": "no", "reason": "endomembrane_resident", "confidence": "moderate",
 "uniprotSurface": false, "hpaSurface": true, "goSurface": false,
 "surfaceCalls": [{"source": "hpa", "isoform": null, "location": "Plasma membrane"}],
 "...": "topology, restrictions, risks, claims as in A"}
```

This is CYP2C9: HPA alone calls it plasma membrane, and the literature says it sits in the ER.

- For: shows where the sources and the literature disagree, which is the useful part. It needs no model
  run and no staging rerun: the release step can compute the calls from the release's own target
  dataset, with the same candidate code, so they are current rather than one release behind.
- Against: copies part of `target.subcellularLocations` and `target.go`.

### C. B plus one combined call

Option B plus a single call per target from the sources and the literature, like their Canonical and
Likely tiers. For example `surfaceTier`: `established` (literature `yes` with high or moderate
confidence), `likely`, `conditional` (literature `contextual`), `unlikely` (literature `no`), `unknown`.

- For: one field to filter and rank on, which tractability and the Modality Engine would want.
- Against: the rule is new. It must be written down, tested against SurfaceBench, and explained in the
  docs. Their rule changed between v1.3.0 and v1.4.0 (38 genes moved).

### D. Every protein-coding target

Option B for every protein-coding target (20,107 in 26.12), not only the 6,539 candidates. Non-candidates
get all flags false and no literature answer.

- For: matches their catalogue; a target missing from the dataset is no longer ambiguous.
- Against: 13,568 rows that say nothing new; the literature was never read for them.

## Open questions for the decision

1. Who reads this dataset first: the platform target page, PPP, or the tractability work? That decides
   whether a combined call (C) is needed now.
2. If B: flags only, the calls only, or both?
3. If C: who owns the rule, and does it go to SurfaceBench before the first release?

## What each option costs

| Option | Model run | Staging rerun | Release step change | New rule to validate |
|---|---|---|---|---|
| A | no | no | no | no |
| B | no | no | yes | no |
| C | no | no | yes | yes |
| D | no | no | yes | no |

B, C and D change only the release step (`target_surface_accessibility`) and its datamodel; the staged
snapshot stays as it is.

## Answer, 2026-12-11

The dataset is published on its own and shown on the target page first. Tractability ingests it later,
once its design exists. So the combined call (C) waits for the tractability design, and B is the shape
for the first release.

## Decision, 2026-12-11: the schema

The UniProt, HPA and GO calls all come from the Open Targets target dataset (`subcellularLocations` and
`go`), so the output repeats none of them: no source flags, no source calls, no symbol. Options B, C and D
are dropped. The dataset is the surfaceome extraction schema, one row per candidate, plus one count.

| Field | Type | Content |
|---|---|---|
| `targetId` | string, key to `target.id` | Ensembl gene id |
| `verdict` | enum | `yes`, `contextual`, `no`, `insufficient_evidence` |
| `reason` | enum, 19 values | the mechanism behind the verdict |
| `topology` | enum | how the protein sits in the membrane; `unknown` if the literature does not say |
| `restrictions` | list of {kind, context, trigger} | cell types, tissues or cell states the surface form is limited to |
| `risks` | list of enum | e.g. `shed_form`, `secreted_form`, `co_receptor` |
| `confidence` | enum | `high`, `moderate`, `low` |
| `claims` | list of {pmid, pmcid, section, year, claimType, direction, evidenceType} | the checked sentences behind the verdict; no quote text |
| `sentences` (new) | integer | sentences the model read for the gene; 0 when no literature was found and the gene was not sent |

- `sentences` tells the target page "no literature found" (0; 792 genes on 26.12) from "literature
  inconclusive" (`insufficient_evidence` with sentences > 0 and no claims; 96 genes).
- Run details (model verdict before demotion, carried forward or not, dropped claims) stay in the staging
  snapshot.
- A target absent from the dataset is not a surface candidate, or was refused by the model (14 on 26.12).
- Booleans by source, for result analysis, are derived from the target dataset outside the release.

Change needed when built: add `sentences` to the datamodel and to the release step's column list; it is
already in the staged snapshot, so no staging rerun or model run.
