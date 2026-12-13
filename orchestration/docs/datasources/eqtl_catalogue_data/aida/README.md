# AIDA single-cell eQTLs

This document was updated on 2026-12-10.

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

The dataset metadata is `gs://eqtl_catalogue_data/aida/source/dataset_metadata.tsv`: the 36 AIDA rows of [`dataset_metadata_upcoming.tsv`](https://raw.githubusercontent.com/eQTL-Catalogue/eQTL-Catalogue-resources/db4ae125d83878fb2e7e714423a21dc1543107d4/data_tables/dataset_metadata_upcoming.tsv) of eQTL-Catalogue-resources commit `db4ae125`, with two changes:

- The 12th column, `ingest_type`, is dropped. gentropy reads the file with an 11-column schema and fails on 12 (`LENGTH_SHOULD_BE_THE_SAME`).
- The leading space of `pmid` (` 39627432`) is removed.

Every AIDA dataset has a row, and every row has a file. Every dataset is `quant_method` `ge` and `study_type` `single-cell`, so the studies are `sceqtl`. The file was made with:

```sh
awk -F'\t' 'BEGIN{OFS="\t"} NR==1 || $1=="QTS000069" || $1=="QTS000070" {sub(/^ +/,"",$10); NF=11; print}' \
  dataset_metadata_upcoming.tsv > dataset_metadata.tsv
```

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

Run on 2026-12-10: 2 min of Spark on 16 `n2d-highmem-16` workers, 7.5 min in all with the cluster start and deletion.

| | `QTS000069` | `QTS000070` | total |
|---|---:|---:|---:|
| datasets | 22 | 14 | 36 |
| studies | 14,392 | 11,624 | 26,016 |
| credible sets | 15,703 | 12,712 | 28,415 |

- Every dataset of the metadata is in the output, with its `sample_size` as `nSamples`. Studies are `sceqtl`, `pubmedId` `39627432`, `condition` `naive`, `projectId` `AIDA` or `AIDA_reannotated`.
- The 28,415 credible sets are the 29,087 qtlmap credible sets less those whose top-PIP variant has a p-value of 1e-3 or more, in every dataset. Every study has a credible set.
- 1,239,940 credible set variants, against 1,364,145 qtlmap members of the same credible sets: the step recomputes the posterior probabilities from the log Bayes factors.
- Ids are unique, every credible set has variants and a study, the lead is a member of its credible set, and the posterior probabilities of each credible set sum to 0.95–1, none above 1.
- `effectAlleleFrequency` is filled for every variant, from 0.010 to 0.988. `conditionalBeta`, `conditionalStandardError`, `reportedBeta`, `reportedStandardError` and the p-value are filled for every variant. `sampleSize` is empty, as in the microglia v4 run.
- No null `locusStart`; 734 credible sets have `locusStart` 1. Chromosomes 1–22 only. No quality control flags.
- The schemas of the three datasets are those of the microglia v4 run. `credible_set` and `credible_set_variant` have the columns of the gentropy `v4.0.0-dev.15` schemas; `study_index` lacks only nullable columns.
- 8 cell types have the same Cell Ontology id in `QTS000069` and `QTS000070` (`CL_0000787`, `CL_0000788`, `CL_0000815`, `CL_0000860`, `CL_0000904`, `CL_0000905`, `CL_0000939`, `CL_0000940`).

## Changelog

### 2026-12-10

* First run of the DAG, into `gs://eqtl_catalogue_data/aida/prod/20261204T112250/`. The metadata is an 11-column AIDA-only copy in `gs://eqtl_catalogue_data/aida/source/`: the 12-column `dataset_metadata_upcoming.tsv` failed the first attempt in gentropy.

### 2026-12-04

* New DAG `aida_ingestion`: the gentropy `eqtl_catalogue` step on `QTS000069` and `QTS000070`, into `gs://eqtl_catalogue_data/aida/prod/20261204T112250/`. `pis` copies it to `input/molqtl/otar2077/aida/` in the `molqtl_ppp` step.
