# VIDRA in the unified pipeline

VIDRA (variant-informed dose-response analysis) regresses disease risk on protein function across
the variants of a gene-disease pair, and reports the posterior of that slope. It was a standalone
three-step pipeline on Dataproc Serverless and a VEP annotation VM
([TrynkaLab/VIDRA](https://github.com/TrynkaLab/VIDRA), branch `vidra_2`); the unified pipeline
runs it as pts steps on the platform's own datasets.

## Steps

| Step | Runs on | Reads | Writes |
| --- | --- | --- | --- |
| `pis_vidra` | pis VM | the AstraZeneca PheWAS Portal binary ExWAS export (`gs://ot-team/dconsidine/vidra/`, to move next to the portal's burden files) | `input/vidra/` |
| `pts_vidra_az_exwas` | pts VM (`vidra.az_exwas`) | the export; the variant index's own GPN-Star and AlphaMissense inputs (`input/variant/`) | `intermediate/vidra/az_exwas`: allelic-model associations at p < 5e-8, with platform variant ids and their own annotations (see below) |
| `pts_vidra_input` | `pts_vidra` Dataproc cluster (`pyspark vidra_input`) | `output/{colocalisation,credible_set,credible_set_variant,study,variant,target,disease,biosample,evidence_eva}`, the ExWAS rows, the raw AZ collapsing analyses (`input/evidence/gene_burden/astrazeneca/`), the OnToma label lookup | `intermediate/vidra/analysis_ready`, one row per variant, gene, disease and source, partitioned by gene |
| `pts_vidra_bayes` | `pts_vidra` cluster (`pyspark vidra_bayes`) | `intermediate/vidra/analysis_ready` | `output/vidra`: one row per gene, disease and parameter (model: `ot_datamodels.outputs.vidra`) |

The analysis-ready table keeps VIDRA's original column names (`variant`, `as_gene`, `as_disease`,
`GsourceLab`, `GqtlLab`, `yc`, `ycse`, `xc`, `xcse`, `bO`, `bOse`, `as_clinicalSignificance`) and adds the
protein-function annotations and provenance columns; the published dataset uses platform names.

### Sources of a row (`GsourceLab`)

- **0, common variants**: a GWAS credible set colocalising (COLOC H4 > 0.7) with a cis eQTL, single-cell
  eQTL or pQTL credible set of a protein-coding gene in blood, blood plasma or a haematopoietic cell type
  (`biosample` ancestors). Cis means the QTL lead is within 1 Mb of the gene's TSS (`qtl_cis_window`), as in
  the original pipeline's colocalisations: trans QTLs act through another gene, and in the 26.12 PPP release
  they are 97% of the pQTL rows. The GWAS lead is the variant; `yc` is its rescaled effect in the GWAS and `xc`
  the rescaled effect of the same allele on the QTL trait. Rescaled magnitudes
  (`credible_set_variant.rescaledAbsBeta`) take the sign of the reported, marginal beta, with
  `rescaledDirection` as the fallback for sources without one. When the GWAS lead is a member of the QTL
  credible set, `xc` is its own effect there. Otherwise the QTL lead's magnitude is used, signed so that
  the slope has the sign of the colocalisation's `betaRatioSignAverage` (the leads can sit on opposite
  haplotypes, which flips the sign of a naive ratio), and the colocalisation is dropped when that average
  is missing or below 0.8 in absolute value. `xcVariantId` records which variant's effect was used.
- **1, rare variants**: AstraZeneca ExWAS associations, `yc = log(OR)`, phenotypes mapped to EFO with the
  OnToma label lookup (86% of the portal's phenotype strings map; the standalone pipeline used a private
  curation file).
- **2, ClinVar**: EVA evidence with its clinical significance scored on `[0, 1]` (the new
  "conflicting classifications of pathogenicity" wording scores as uncertain). `directionOnTarget` and
  `directionOnTrait` are carried through for a future gain-of-function flag.
- **3, coding GWAS**: genome-wide significant GWAS leads with a coding consequence on the gene's
  canonical transcript, not in any colocalising set.

Every row gets the gene-disease burden test of the AstraZeneca collapsing analyses (`ptv`, `ptv5pcnt`,
`ptvraredmg` models; `bO`, `bOse`), read from the raw portal files rather than the p-value-filtered
gene burden evidence. The portal files themselves stop at p = 0.1, so a gene and disease whose
burden test is clearly null has no test here.

### Annotations

The VEP annotation VM is gone: protein-function scores come from the variant index per variant and gene.
About 30% of the AstraZeneca rare variants are in neither ClinVar nor a credible set, so the platform's
variant index does not have them; VIDRA does not add them to it. Instead `vidra.az_exwas` annotates its
own variants from the same inputs the variant index uses: the consequence the portal reports on its
transcript (mapped to Sequence Ontology ids; no LOFTEE), the GPN-Star calibrated score, and the
AlphaMissense pathogenicity on the portal's transcript. `vidra_input` uses these only where the index has
nothing for the variant and gene. On a sample of ~4,000 portal variants, GPN-Star is identical to the
index's; AlphaMissense agrees exactly for 75% and differs by 0.01 on average otherwise, where the portal's
transcript is not the one the index scores.
`as_gpnstar = 1 - sigmoid(a + b * llr)` maps the GPN-Star calibrated score to a benign probability; `a`
and `b` are fitted on ClinVar missense variants by `pts/tools/vidra_gpn_star_calibration.py` and live in
the `vidra_input` settings with the run they were fitted on. `as_alphamissense = 1 - pathogenicity`.
The consequence on the canonical transcript classifies each row for imputation in the Bayesian step:
loss of function (including LOFTEE high confidence) is damaging, missense without a score takes the
gene's missense mean, synonymous and non-coding changes are benign.

## CmdStan on the cluster

The Stan models (`pts/src/pts/stan/vidra/`) are not compiled on the cluster. `pts/tools/build_vidra_stan.sh`
builds CmdStan and the two executables at `/opt/vidra` in a Debian 13 container and writes a tarball
whose name carries the CmdStan version and the hash of the `.stan` files. Upload it and point
`vidra_stan_uri` in `unified_pipeline.yaml` at it; the `pts_vidra` cluster's second init action
(`install_vidra_stan.sh`) extracts it on every node, and the pts init action installs cmdstanpy through
the cluster's `PTS_EXTRAS: vidra` metadata. A change to a `.stan` file needs a new tarball.

## Validation and cost

A full run on the 26.12 PPP release (`gs://open-targets-ppp-data-releases/26.12`; all genes, run outside Airflow
with this DAG's configs and cluster spec) took 9 minutes for `vidra_input` and 69 minutes for `vidra_bayes` on up
to 27 workers, and produced 443,466 gene-phenotype pairs with no errors. Against the standalone pipeline's
published results, with drug mechanisms from the same release as labels, the mechanism-of-action AUROC was 0.64
(664 labelled pairs) against 0.54 (396).
`vidra_bayes` takes a `genes` setting (a text file of gene ids) to restrict a test run. `fit_partitions` sets how
many tasks the fits are spread over; the step writes through a shuffle so that fitting is not limited to the
number of output files.
