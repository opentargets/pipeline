# AIDA single-cell eQTLs

This document was updated on 2026-12-04.

Single-cell eQTLs of peripheral blood immune cells from the Asian Immune Diversity Atlas (AIDA, [PMID 39627432](https://pubmed.ncbi.nlm.nih.gov/39627432/)). The data is read by the Partner Preview Platform (PPP) only.

The eQTL Catalogue team (OTAR2077) reprocessed AIDA with their [qtlmap](https://github.com/eQTL-Catalogue/qtlmap) pipeline (SuSiE with the full output written). AIDA is not in eQTL Catalogue r8. It is two eQTL Catalogue studies of the same donors:

| Study | `study_label` | Datasets | Cell types |
|---|---|---|---:|
| `QTS000069` | `AIDA` | `QTD001403` to `QTD001424` | 22 |
| `QTS000070` | `AIDA_reannotated` | `QTD001425` to `QTD001438` | 14 |

`QTS000070` uses another cell-type annotation of the same cells. Both are ingested; study identifiers carry the study and dataset, so they do not collide.

## Inputs

The DAG reads the qtlmap output in place, in the eQTL Catalogue bucket; nothing is copied:

```sh
gs://eqtl_catalogue_processed_otar_internal_data/otar2077/<QTS>/susie/QTD*/QTD*.credible_sets.parquet
gs://eqtl_catalogue_processed_otar_internal_data/otar2077/<QTS>/susie/QTD*/QTD*.lbf_variable.parquet
gs://eqtl_catalogue_processed_otar_internal_data/otar2077/<QTS>/susie_batches/QTD*/full/QTD*.<n>_100.full_susie.parquet   # 100 batches per dataset
gs://eqtl_catalogue_processed_otar_internal_data/otar2077/<QTS>/sumstats/QTD*/   # not read
```

Unlike r8, there is no `QTS*/` level under `susie/` and `susie_batches/`. The globs name the two studies, `{QTS000069,QTS000070}`, since `otar2077/` holds other studies too.

| Study | `susie` | `susie_batches` | `sumstats` |
|---|---:|---:|---:|
| `QTS000069` | 3.6 GB | 22.3 GB | 62.4 GB |
| `QTS000070` | 2.9 GB | 18.1 GB | 42.9 GB |

The dataset metadata is [`dataset_metadata_upcoming.tsv`](https://raw.githubusercontent.com/eQTL-Catalogue/eQTL-Catalogue-resources/db4ae125d83878fb2e7e714423a21dc1543107d4/data_tables/dataset_metadata_upcoming.tsv) of eQTL-Catalogue-resources commit `db4ae125`, read from GitHub as is.

- Every AIDA dataset has a row, and every row has a file. Every dataset is `quant_method` `ge` and `study_type` `single-cell`, so the studies are `sceqtl`.
- The file has a 12th column, `ingest_type`, which the step does not read.
- It also lists other upcoming studies. They have no files under the input globs, and the step drops datasets without files.
- The `pmid` of the 36 AIDA rows is ` 39627432`, with a leading space. The step copies it into `pubmedId` unchanged; the pts `study` step strips it.

## v4 ingestion

The DAG `aida_ingestion` runs the gentropy `eqtl_catalogue` step on the qtlmap output of both studies, as for the eQTL Catalogue r8 release, into `CredibleSet` and `CredibleSetVariant`:

```sh
gs://eqtl_catalogue_data/aida/prod/20261204T112250/
├── bin/      gentropy CLI and cluster init script of the run
├── config/   aida_ingestion.yaml (the DAG config of the run)
├── docs/     README.md + DAG svg
└── output/{study_index, credible_set, credible_set_variant}
```

![aida_ingestion](aida_ingestion.svg)

- gentropy [`v4.0.0-dev.15`](https://github.com/opentargets/gentropy/releases/tag/v4.0.0-dev.15), as for r8. One cluster of 16 `n2d-highmem-16` workers.
- Inputs: `{QTS000069,QTS000070}/susie/QTD*/QTD*.credible_sets.parquet`, `.../susie/QTD*/QTD*.lbf_variable.parquet` and `.../susie_batches/QTD*/full/QTD*.full_susie.parquet` of `otar2077/`, and the pinned metadata (see [Inputs](#inputs)).
- `lead_pvalue_threshold` 1e-3 and no quantification method blacklisted, as for r8. `summary_statistics_location` is null: the summary statistics are not on the eQTL Catalogue FTP, so the studies have no `summarystatsLocation` and `hasSumstats` is false.

## Checks

Not run yet. To fill in after the run:

- datasets, studies and credible sets per study, and every dataset of the files in the output;
- the posterior probabilities of each credible set sum to 0.95–1, none above 1. The step recomputes alpha from the log Bayes factors when a study reports the PIP; on `QTD001404` the reported `pip` already equals the exact alpha;
- `effectAlleleFrequency` within [0, 1] (`ac / (2 × sample_size)` on chr1–22);
- `conditionalBeta` and `conditionalStandardError` filled from the full SuSiE output;
- `pubmedId` (` 39627432` with the leading space, see [Inputs](#inputs));
- schema validation of `study_index`, `credible_set` and `credible_set_variant`.

## Changelog

### 2026-12-09

* Not yet read by PPP: the DAG has not run, so `pis` and the PPP `pts` override no longer read the AIDA output.

### 2026-12-04

* New DAG `aida_ingestion`: the gentropy `eqtl_catalogue` step on `QTS000069` and `QTS000070`, into `gs://eqtl_catalogue_data/aida/prod/20261204T112250/`.
