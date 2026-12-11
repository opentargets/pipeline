# GWAS Catalog genetic correlation

This document was updated on 2026-12-11.

```sh
gs://gwas_catalog_genetic_correlation/prod/20261211T135529/bin/                                         # pts task runner and cluster init script of the run
gs://gwas_catalog_genetic_correlation/prod/20261211T135529/config/gwas_catalog_genetic_correlation.yaml # DAG config of the run
gs://gwas_catalog_genetic_correlation/prod/20261211T135529/docs/
gs://gwas_catalog_genetic_correlation/prod/20261211T135529/input/                                       # release datasets, heritability estimates and LD scores the run read
gs://gwas_catalog_genetic_correlation/prod/20261211T135529/output/representatives/
gs://gwas_catalog_genetic_correlation/prod/20261211T135529/output/representative_changes/
gs://gwas_catalog_genetic_correlation/prod/20261211T135529/output/missing_heritability/
gs://gwas_catalog_genetic_correlation/prod/20261211T135529/output/munged/
gs://gwas_catalog_genetic_correlation/prod/20261211T135529/output/munged_studies/
gs://gwas_catalog_genetic_correlation/prod/20261211T135529/output/panels/
gs://gwas_catalog_genetic_correlation/prod/20261211T135529/output/heritability/
gs://gwas_catalog_genetic_correlation/prod/20261211T135529/output/genetic_correlation/
gs://gwas_catalog_genetic_correlation/prod/20261211T135529/output/parameters/
```

The genetic correlations are the LD score regression (LDSC, [Bulik-Sullivan et al. 2015](https://doi.org/10.1038/ng.3406)) genetic correlation of every pair of representative GWAS Catalog studies: one study per disease, chosen among the studies of an Open Targets Platform release that have harmonised summary statistics. This run is on release 26.12.

Data is produced by the **gwas_catalog_genetic_correlation DAG**. The DAG configuration and topology are in `config/gwas_catalog_genetic_correlation.yaml` of the run folder (`gs://gwas_catalog_genetic_correlation/prod/20261211T135529/config/`). Its steps are pts tasks, run at commit [`06d1c5a8`](https://github.com/opentargets/pipeline/tree/06d1c5a8bdb8c10b1ae2e2045fd91aea1239b349) of this repository; the links below refer to that commit. This run was submitted with `gcloud` from the rendered config, step by step as the DAG runs them, not by Airflow.

Inputs of the run:

```sh
gs://open-targets-data-releases/26.12/output/study/
gs://open-targets-data-releases/26.12/output/credible_set/
gs://open-targets-data-releases/26.12/output/credible_set_variant/
gs://open-targets-data-releases/26.12/excluded/study/
gs://gwas_catalog_sumstats_susie/heritability_estimates/
gs://genetics-portal-dev-analysis/xg1/LDSC_pyspark/inputs/custom_panel/
gs://gwas_catalog_inputs/harmonised_summary_statistics/
```

The release datasets are the study index, the credible sets and their variants, and the studies the release excluded. The heritability estimates are the output of the `gwas_catalog_heritability_estimate` DAG, see [Heritability estimates](../README.md#heritability-estimates). The LD scores are the gnomAD r2.1.1 panels that DAG also reads, one per LD ancestry (`gnomad_r2.1.1_<ancestry>_hg38.csv.gz`). The harmonised summary statistics are the output of the `gwas_catalog_harmonisation` DAG, one folder per study (`harmonised_summary_statistics/<studyId>/`); see the [GWAS Catalog inputs](../README.md#gwas-catalog-inputs).

The DAG has 4 steps. The first runs on a VM, the others on one Dataproc cluster:

![gwas_catalog_genetic_correlation](gwas_catalog_genetic_correlation.svg)

## stage

The step copies the release datasets, the heritability estimates and the LD scores into `input/` of the run folder, so that a run keeps what it read. The summary statistics are not copied: the munge step reads each study's from `gs://gwas_catalog_inputs`.

## representatives

The step ([`representatives.py`](https://github.com/opentargets/pipeline/blob/06d1c5a8bdb8c10b1ae2e2045fd91aea1239b349/pts/src/pts/transformers/genetic_correlation/representatives.py)) chooses one study per disease and LD ancestry. Most pairs of GWAS studies are two cohorts of one disease, so the correlations are computed between diseases, each stood for by its best study.

A study is eligible if:

- it is a GWAS (`studyType` is `gwas`) with summary statistics (`hasSumstats`), and none of its `qualityControls` is one of the study step's invalid reasons;
- its `analysisFlags`, if any, are all among `exwas`, `wgsgwas` and `metabolite`, whatever their case;
- its effective sample size is at least 10,000: `4 * nCases * nControls / (nCases + nControls)` for a case-control study, `nSamples` otherwise;
- its summary statistics have at least one genome-wide significant variant (`n_variants_sig` of `sumstatQCValues`);
- its LD ancestry, the largest population of `ldPopulationStructure`, is `nfe`, with at least 90% of the samples;
- it has a successful LDSC heritability estimate with 0 < h² < 1, h² / SE of at least 7 and λGC between 0.8 and 2.5 (or no λGC).

A study counts for each of its `diseaseIds`. For each disease and ancestry, the study chosen is the one with the most credible sets whose lead variant has a p-value of at most 5e-8, then the highest h² / SE, then the lowest `studyId`. The p-value of a lead is read from `credible_set_variant`. The settings are `RepresentativesSettings` ([`settings.py`](https://github.com/opentargets/pipeline/blob/06d1c5a8bdb8c10b1ae2e2045fd91aea1239b349/pts/src/pts/transformers/genetic_correlation/settings.py)); this run sets only `ancestries: [nfe]`. `include_excluded_studies` also considers the studies the release excluded only for failing the PZ or mean beta check, for a disease with no eligible released study; it is off in this run.

In this run, 1,243 studies stand for 1,277 diseases: 1,211 of them for one disease, 30 for two and 2 for three. 10 have no genome-wide significant credible set. 5 studies are eligible but for a heritability estimate: GCST004292 has none, and the estimates of GCST90013411, GCST90104085, GCST90104086 and GCST90104087 have the status `skipped`.

The outputs are `output/representatives/`, one row per disease and ancestry; `output/representative_changes/`, how each representative changed since the previous run; and `output/missing_heritability/`, the studies that meet every criterion but the heritability estimate, because they have no successful one.

## munge

The step ([`genetic_correlation_munge.py`](https://github.com/opentargets/pipeline/blob/06d1c5a8bdb8c10b1ae2e2045fd91aea1239b349/pts/src/pts/pyspark/genetic_correlation_munge.py), [`munge.py`](https://github.com/opentargets/pipeline/blob/06d1c5a8bdb8c10b1ae2e2045fd91aea1239b349/pts/src/pts/transformers/genetic_correlation/munge.py)) aligns the summary statistics of each representative study to the LD score panel of its ancestry, one Spark task per study. A variant is matched to a panel SNP by chromosome, position and alleles, read from `variantId`; a variant with the alleles of the panel swapped is kept with its z-score negated. The z-score is `beta / standardError`. A variant without a sample size takes the effective sample size of the study. A panel SNP a study lists several times keeps one entry. Each study gives one file, `output/munged/<ancestry>/<studyId>.parquet`, with one row per panel SNP the study has.

A study with fewer than 200,000 panel SNPs is not correlated (`isUsable` is false in `output/munged_studies/`). A study that cannot be munged in three attempts is recorded with its `error` and left out; the step fails if more than 1% of the studies do. `output/panels/` holds, for each panel, its number of SNPs, its M (the SNPs with a minor allele frequency of at least 5%, the `M_5_50` of LDSC) and a checksum of its files.

In this run, the 1,243 studies took 16 s each, 5.5 task hours, and their files are 21.8 GB. A study has 1,159,980 of the 1,178,483 SNPs of the panel at the median. 3 studies have fewer than 200,000 and are not correlated: GCST90060179 (150,630), GCST90101829 (143,944) and GCST90498339 (50,030).

## pairs

The step ([`genetic_correlation_pairs.py`](https://github.com/opentargets/pipeline/blob/06d1c5a8bdb8c10b1ae2e2045fd91aea1239b349/pts/src/pts/pyspark/genetic_correlation_pairs.py), [`pairs.py`](https://github.com/opentargets/pipeline/blob/06d1c5a8bdb8c10b1ae2e2045fd91aea1239b349/pts/src/pts/transformers/genetic_correlation/pairs.py)) fits the heritability of each usable study, then the genetic correlation of every pair of them within an ancestry. The regressions ([`ldsc/`](https://github.com/opentargets/pipeline/tree/06d1c5a8bdb8c10b1ae2e2045fd91aea1239b349/pts/src/pts/transformers/genetic_correlation/ldsc)) are those of [LDSC](https://github.com/bulik/ldsc): the two-step estimator with a chi-square cut-off of 30, iteratively reweighted least squares, and a block jackknife of 200 blocks. The tests of the module hold values computed by the original LDSC code on the same data, which the regressions reproduce to 2e-15.

The heritability of a study is fitted once, on all its panel SNPs, and written to `output/heritability/`. A pair then fits only its genetic covariance, on the SNPs the two studies share, and its genetic correlation is the genetic covariance over the geometric mean of the two heritabilities. `ldsc --rg` instead refits both heritabilities on the shared SNPs of each pair: that is the setting `heritability: pair`, which takes about 2.3 times as long per pair. The standard error of the genetic correlation is the block jackknife of the ratio in both cases. So that the three estimates of a pair are left out block by block together, the jackknife blocks are fixed on the genome: 200 equal runs of the panel's SNPs, the same for every study and pair.

On the 1,770 pairs of 60 studies of this run, the two settings agree: the correlation of `rg` is 0.9999, half of the pairs differ by less than 0.00015 and 90% by less than 0.0015, and 90% of the standard errors are within 6% of each other.

The heritability fitted here is not the estimate the representatives are chosen on: that one is fitted by the gentropy step of the heritability DAG, and has no jackknife values to carry into the ratio.

The pairs of an ancestry are cut into tiles, two blocks of up to 20 studies each, and a Spark task computes one tile. A pair with fewer than 200 shared SNPs is `skipped`. A pair whose regression fails is an `error`, with the reason in `skipReason`. A successful pair with a heritability that is not positive has no `rg`. The outputs are `output/heritability/`, `output/genetic_correlation/`, one row per pair, and `output/parameters/`, the settings and the version of the regression.

In this run, the heritabilities of the 1,240 usable studies were fitted in 23 s, and none failed. They correlate 0.99 with the estimates the studies were chosen on, and are 7% lower at the median. The 768,180 pairs took 1.41 s each, 300 task hours: 76 minutes on the 16 workers of the cluster. Every pair succeeded and has an `rg`. The standard error of `rg` is 0.042 at the median. 128,486 pairs differ from zero at the Bonferroni threshold of the run (`rg` over its standard error beyond 5.40): 81,344 positive and 47,142 negative. 337 pairs have an `rg` beyond 1 or -1, which the estimator does not bound.

## Running the DAG for a release

Run the DAG once per Platform release, after the release is published and after the `gwas_catalog_heritability_estimate` DAG has run on the summary statistics harmonised since the last run. In `config.yaml` of the DAG ([`gwas_catalog_genetic_correlation/config.yaml`](https://github.com/opentargets/pipeline/blob/main/orchestration/src/orchestration/dags/gwas_catalog_genetic_correlation/config.yaml)), set:

- `input.platform`: the release, `gs://open-targets-data-releases/<release>`;
- `output`: a new run folder, `gs://gwas_catalog_genetic_correlation/prod/<YYYYMMDDTHHMMSS>`;
- `scratchpad.previous_run`: the `output/` folder of the previous run, `gs://gwas_catalog_genetic_correlation/prod/20261211T135529/output` after this one;
- `scratchpad.pipeline_ref`: the pts tag of the release, `pts@v<version>`.

Then trigger the DAG. Test-running a staging DAG is described in the `staging-dag-run` skill of this repository.

A run given a previous run does only the new work:

- a study that is still a representative is not munged again: its munged file is copied, if the LD score panel of its ancestry and the munge version (`MUNGE_VERSION`) are those of the previous run;
- the heritability of such a study, and its pairs with the other such studies, are copied, if the settings of the pairs step and the version of the regression (`LDSC_VERSION`) are those of the previous run (`output/parameters/`);
- the pairs of a new representative with every other study are computed;
- the pairs of a study that is no longer a representative, or no longer usable, are kept with `isDeprecated` true and the reason in `deprecationReason`. Later runs carry them forward.

A test run on 100 studies followed by a run with 10 of them replaced munged 10 studies and copied 90, fitted 10 heritabilities and copied 90, and computed 945 pairs, copied 4,005 and deprecated 945.

After a run, check:

- the log of `representatives`: the number of representatives and of changes, and its warning with the number of studies in `output/missing_heritability/`. Those with no `heritabilityRunStatus` have no estimate yet: run the heritability DAG, then this one again;
- `output/munged_studies/`: the studies with an `error`, and those not usable;
- the log of `pairs`: the number of pairs computed, copied and deprecated, and of each `runStatus`.

Then update this document and upload it with `make upload-gwas-catalog-genetic-correlation-readme BUCKET=<run folder>`.

## Known issues

- Only the `nfe` LD ancestry is run. The panels of the other ancestries are not restricted to HapMap3 SNPs as the `nfe` one is, and have not been validated for LDSC.
- A study whose summary statistics were harmonised again under the same `studyId` is not munged again by a run given a previous run. Leave `previous_run` empty to recompute everything.
- The heritability estimates the representatives are chosen on are an input. A new study is not chosen before the `gwas_catalog_heritability_estimate` DAG has run on it; `output/missing_heritability/` lists such studies.
- The LD score panels are read from a folder of an analysis bucket, as the heritability DAG reads them.
- The outputs are not part of the Platform release: no pis or pts step reads them yet.

## Outputs

Schemas as read from the parquet files of the run.

| Output | Rows | Files |
|---|---|---|
| `representatives` | 1,277 | 1 |
| `representative_changes` | 1,277 | 1 |
| `missing_heritability` | 5 | 1 |
| `munged` | one file per study | 1,243 |
| `munged_studies` | 1,243 | 1 |
| `panels` | 1 | 1 |
| `heritability` | 1,240 | 1 |
| `genetic_correlation` | 768,180 | 1 |
| `parameters` | 1 | 1 |

### representatives

One row per disease and LD ancestry.

| Column | Type | Description |
|---|---|---|
| `diseaseId` | `string` | Disease the study stands for, one of its `diseaseIds`. |
| `ldAncestry` | `string` | LD ancestry of the study: `nfe`. |
| `studyId` | `string` | The representative study. |
| `effectiveSampleSize` | `double` | `4 * nCases * nControls / (nCases + nControls)` for a case-control study, `nSamples` otherwise. |
| `nSamples` | `integer` | Number of samples. |
| `nCases` | `integer` | Number of cases. |
| `nControls` | `integer` | Number of controls. |
| `ancestryShare` | `double` | Share of the samples from the LD ancestry. |
| `nSignificantVariants` | `bigint` | Genome-wide significant variants of the summary statistics (`n_variants_sig`). |
| `nSignificantCredibleSets` | `bigint` | Credible sets of the study whose lead variant has a p-value of at most 5e-8. |
| `h2` | `double` | Heritability estimate the study was chosen on, from the heritability estimates. |
| `h2StandardError` | `double` | Its standard error. |
| `h2ZScore` | `double` | `h2 / h2StandardError`. |
| `lambdaGc` | `double` | Genomic inflation factor, from the heritability estimates. |
| `excludedFromRelease` | `boolean` | Whether the study is one the release excluded. False in this run. |

### representative_changes

One row per disease and LD ancestry of this run or the previous one.

| Column | Type | Description |
|---|---|---|
| `diseaseId` | `string` | Disease. |
| `ldAncestry` | `string` | LD ancestry. |
| `studyId` | `string` | Representative in this run; null for `dropped`. |
| `previousStudyId` | `string` | Representative in the previous run; null for `added`. |
| `change` | `string` | `added`, `unchanged`, `replaced` or `dropped`. Every row is `added` in a run without a previous run. |

### missing_heritability

One row per study that is eligible but for a heritability estimate.

| Column | Type | Description |
|---|---|---|
| `studyId` | `string` | The study. |
| `ldAncestry` | `string` | Its LD ancestry. |
| `diseaseIds` | `array<string>` | Its diseases. |
| `effectiveSampleSize` | `double` | As in `representatives`. |
| `nSignificantVariants` | `bigint` | As in `representatives`. |
| `excludedFromRelease` | `boolean` | As in `representatives`. |
| `heritabilityRunStatus` | `string` | Status of its unsuccessful heritability estimate; null when it has no estimate. |

### munged

One file per study, `munged/<ldAncestry>/<studyId>.parquet`, with one row per SNP of the panel the study has, in genomic order.

| Column | Type | Description |
|---|---|---|
| `snp` | `bigint` | Row of the SNP in the panel, sorted by chromosome and position. Two studies of one ancestry join on it. |
| `z` | `double` | Z-score of the study, `beta / standardError`, for the alternative allele of the panel. |
| `sampleSize` | `double` | Sample size of the variant, or the effective sample size of the study. |
| `ldScore` | `double` | LD score of the SNP. |

### munged_studies

One row per representative study.

| Column | Type | Description |
|---|---|---|
| `studyId` | `string` | The study. |
| `ldAncestry` | `string` | Its LD ancestry. |
| `nSnps` | `bigint` | SNPs of the panel in its munged file; null if it could not be munged. |
| `error` | `string` | Why the study could not be munged; null otherwise. Empty in this run. |
| `isUsable` | `boolean` | Whether the study is correlated: munged, with at least 200,000 SNPs. |
| `isReused` | `boolean` | Whether the munged file was copied from the previous run. False in this run. |

### panels

One row per LD score panel.

| Column | Type | Description |
|---|---|---|
| `ldAncestry` | `string` | LD ancestry of the panel. |
| `nSnps` | `bigint` | SNPs of the panel: 1,178,483. |
| `mSnps` | `bigint` | M of the regressions, the SNPs of the panel with a minor allele frequency of at least 5%: 1,074,496. |
| `panelChecksum` | `string` | Checksum of the files of the panel. |
| `mungeVersion` | `bigint` | `MUNGE_VERSION` of the run. |

### heritability

One row per usable study.

| Column | Type | Description |
|---|---|---|
| `studyId` | `string` | The study. |
| `ldAncestry` | `string` | Its LD ancestry. |
| `nSnps` | `bigint` | SNPs of the regression. |
| `h2` | `double` | LDSC heritability, on the observed scale. |
| `h2StandardError` | `double` | Its block jackknife standard error. |
| `intercept` | `double` | LDSC intercept. |
| `interceptStandardError` | `double` | Its standard error. |
| `meanChiSquare` | `double` | Mean chi-square of the SNPs. |
| `lambdaGc` | `double` | Median chi-square over 0.4549. |
| `h2DeleteValues` | `array<double>` | `h2` with each of the 200 jackknife blocks left out. |
| `error` | `string` | Why the regression failed; null otherwise. Empty in this run. |
| `isReused` | `boolean` | Whether the row was copied from the previous run. False in this run. |

### genetic_correlation

One row per pair of usable studies of one LD ancestry; `leftStudyId` sorts before `rightStudyId`.

| Column | Type | Description |
|---|---|---|
| `leftStudyId` | `string` | First study of the pair. |
| `rightStudyId` | `string` | Second study of the pair. |
| `ldAncestry` | `string` | LD ancestry of both studies. |
| `runStatus` | `string` | `success`, `skipped` or `error`. `success` for every pair of this run. |
| `skipReason` | `string` | Why the pair was skipped or failed. Empty in this run. |
| `nSnps` | `bigint` | SNPs of the panel the two studies share. |
| `rg` | `double` | Genetic correlation; null if a heritability is not positive. |
| `rgStandardError` | `double` | Its block jackknife standard error. |
| `geneticCovariance` | `double` | LDSC genetic covariance. |
| `geneticCovarianceStandardError` | `double` | Its standard error. |
| `intercept` | `double` | Intercept of the genetic covariance; away from zero when the studies share samples. |
| `interceptStandardError` | `double` | Its standard error. |
| `leftH2` | `double` | Heritability of the first study, as in `heritability`. |
| `leftH2StandardError` | `double` | Its standard error. |
| `rightH2` | `double` | Heritability of the second study. |
| `rightH2StandardError` | `double` | Its standard error. |
| `mSnps` | `bigint` | M of the regression. |
| `isDeprecated` | `boolean` | Whether the pair is kept from a previous run, one of its studies being no longer correlated. False in this run. |
| `deprecationReason` | `string` | Why the pair is deprecated. Empty in this run. |

### parameters

One row.

| Column | Type | Description |
|---|---|---|
| `settings` | `string` | Settings of the pairs step that change an estimate, as JSON: `{"heritability": "study", "intercept": null, "min_overlap_snps": 50, "n_blocks": 200, "twostep": 30.0}`. |
| `ldscVersion` | `bigint` | `LDSC_VERSION` of the run. |
