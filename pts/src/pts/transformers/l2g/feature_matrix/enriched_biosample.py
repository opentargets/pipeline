"""Enriched-biosample colocalisation: eQTL H4 only from biosamples enriched for the study's diseases.

A biosample is enriched for a disease when the disease's prioritised genes are more specifically
expressed there than expected from gene length, gene density and mean specificity. The test
leaves out one chromosome at a time, and a credible set uses the test that left its own
chromosome out.
"""

import numpy as np
import polars as pl

from pts.schemas.dataset.conform import without_enums
from pts.transformers.enrichment.regression import Outcomes, enrichment, region_labels
from pts.transformers.l2g.feature_matrix.inputs import KEYS
from pts.transformers.l2g.feature_matrix.score_test import benjamini_hochberg, gene_covariates
from pts.transformers.utils.dataset import scan_dataset

#: (datasourceId, resolution) of the baseline expression panels tested.
PANELS = (('gtex', 'tissue'), ('tabula_sapiens', 'tissue'), ('tabula_sapiens', 'celltype'))
EQTL_TYPES = ('eqtl', 'sceqtl')
P_VALUE_ADJUSTED_THRESHOLD = 0.01
MIN_DISEASE_GENES = 25
REGION_WINDOW = 1_000_000
DENSITY_WINDOW = 1_000_000
DESCENDANT_LEVELS = 2


def specificity(baseline_expression_path: str, datasource: str, resolution: str) -> pl.DataFrame:
    """Highest specificity score of every gene in every biosample of one panel.

    A cell type is keyed by its own id and its tissue, so the same cell type in two tissues is
    two biosamples.

    Returns:
        `tissueBiosampleId` (null for a tissue panel), `biosampleId`, `geneId` and `specificityScore`.
    """
    tissue = pl.col('tissueBiosampleId').is_not_null()
    celltype = pl.col('celltypeBiosampleId').is_not_null()
    rows = (tissue & ~celltype) if resolution == 'tissue' else (celltype & ~tissue)
    return (
        without_enums(scan_dataset(baseline_expression_path))
        .filter((pl.col('datasourceId') == datasource) & rows & pl.col('specificity_score').is_not_null())
        .select(
            pl.when(celltype).then(pl.col('tissueBiosampleId')).alias('tissueBiosampleId'),
            pl.coalesce('celltypeBiosampleId', 'tissueBiosampleId').alias('biosampleId'),
            pl.col('targetId').alias('geneId'),
            pl.col('specificity_score').cast(pl.Float64).alias('specificityScore'),
        )
        .group_by('tissueBiosampleId', 'biosampleId', 'geneId')
        .agg(pl.col('specificityScore').max())
        .collect()
    )


def enriched_biosamples(
    gene_lists: pl.DataFrame,
    panels: list[pl.DataFrame],
    covariates: pl.DataFrame,
    held_out_chromosomes: list[str],
) -> pl.DataFrame:
    """Biosamples whose specifically expressed genes are enriched for each disease's genes.

    Per held-out chromosome, every panel regresses each disease's gene indicator on each
    biosample's specificity, with cluster-robust errors over 1 Mb regions. Diseases need
    `MIN_DISEASE_GENES` genes off the held-out chromosome in the panel. P-values are adjusted
    across all panels' biosamples per disease.

    Args:
        gene_lists: `diseaseId` and `geneId`.
        panels: one `specificity` frame per panel.
        covariates: as returned by `gene_covariates`.
        held_out_chromosomes: chromosomes to leave out, one test each.

    Returns:
        `diseaseId`, `chromosome` (the one held out) and `biosampleId`, unique.
    """
    empty = pl.DataFrame(schema={'diseaseId': pl.String, 'chromosome': pl.String, 'biosampleId': pl.String})
    lists = gene_lists.select('diseaseId', 'geneId').unique()
    disease_ids = np.sort(lists['diseaseId'].unique().to_numpy())
    if not len(disease_ids):
        return empty

    designs = []
    for scores in panels:
        universe = covariates.join(scores.select('geneId').unique(), on='geneId').sort('geneId')
        if universe.is_empty():
            continue
        gene_index = universe.select('geneId', pl.int_range(pl.len(), dtype=pl.Int64).alias('row'))
        biosamples = (
            scores
            .select('tissueBiosampleId', 'biosampleId')
            .unique()
            .sort('biosampleId', 'tissueBiosampleId', nulls_last=False)
            .with_row_index('column')
        )
        cells = scores.join(gene_index, on='geneId').join(
            biosamples, on=['tissueBiosampleId', 'biosampleId'], nulls_equal=True
        )
        predictors = np.zeros((universe.height, biosamples.height))
        predictors[cells['row'].to_numpy(), cells['column'].to_numpy()] = cells['specificityScore'].to_numpy()
        listed = lists.join(gene_index, on='geneId')
        designs.append({
            'biosamples': biosamples['biosampleId'].to_numpy(),
            'chromosomes': universe['chromosome'].to_numpy(),
            'covariates': np.column_stack([
                universe['logLength'].to_numpy(),
                universe['logDensity'].to_numpy(),
                predictors.mean(axis=1),
            ]),
            'predictors': predictors,
            'regions': region_labels(universe['chromosome'].to_numpy(), universe['tss'].to_numpy(), REGION_WINDOW),
            'genes': listed['row'].to_numpy(),
            'units': np.searchsorted(disease_ids, listed['diseaseId'].to_numpy()),
        })
    if not designs:
        return empty
    biosample_ids = np.concatenate([design['biosamples'] for design in designs])

    results = []
    for chromosome in held_out_chromosomes:
        p_values = []
        for design in designs:
            kept = design['chromosomes'] != chromosome
            p_value = np.full((len(disease_ids), len(design['biosamples'])), np.nan)
            # outcome rows re-indexed onto the kept genes
            new_row = np.cumsum(kept) - 1
            hit = kept[design['genes']]
            genes, units = new_row[design['genes'][hit]], design['units'][hit]
            counts = np.bincount(units, minlength=len(disease_ids))
            tested = np.flatnonzero(counts >= MIN_DISEASE_GENES)
            if len(tested):
                position = np.full(len(disease_ids), -1)
                position[tested] = np.arange(len(tested))
                keep = position[units] >= 0
                outcomes = Outcomes(genes[keep], position[units[keep]], np.ones(keep.sum()), len(tested))
                for batch in enrichment(
                    design['covariates'][kept],
                    design['predictors'][kept],
                    outcomes,
                    'region',
                    design['regions'][kept],
                ):
                    p_value[tested[batch.start : batch.start + len(batch.p_value)]] = batch.p_value
            p_values.append(p_value)
        adjusted = benjamini_hochberg(np.hstack(p_values))
        diseases, columns = np.nonzero(adjusted < P_VALUE_ADJUSTED_THRESHOLD)
        if len(diseases):
            results.append(
                pl.DataFrame({
                    'diseaseId': disease_ids[diseases],
                    'chromosome': [chromosome] * len(diseases),
                    'biosampleId': biosample_ids[columns],
                }).cast(pl.String)
            )
    return pl.concat(results).unique() if results else empty


def with_descendants(enriched: pl.DataFrame, biosample_path: str) -> pl.DataFrame:
    """Add the children of every enriched biosample, down to `DESCENDANT_LEVELS` levels.

    Returns:
        `enriched` with `biosampleId` replaced by the biosample or one of its descendants.
    """
    children = (
        scan_dataset(biosample_path)
        .select('biosampleId', pl.col('children').alias('childId'))
        .explode('childId')
        .drop_nulls()
        .collect()
    )
    level = enriched
    relatives = [enriched]
    for _ in range(DESCENDANT_LEVELS):
        level = level.join(children, on='biosampleId').select(
            *enriched.drop('biosampleId').columns, pl.col('childId').alias('biosampleId')
        )
        relatives.append(level)
    return pl.concat(relatives).unique()


def enriched_biosample_features(
    matrix: pl.DataFrame,
    coloc: pl.DataFrame,
    loci: pl.DataFrame,
    genes: pl.DataFrame,
    gene_lists: pl.DataFrame,
    loci_diseases: pl.DataFrame,
    baseline_expression_path: str,
    biosample_path: str,
) -> pl.DataFrame:
    """`eQtlColocH4MaximumEnrichedBiosample` per credible set and gene with such a colocalisation.

    Args:
        matrix: the candidates; only their credible sets are used.
        coloc: as returned by `colocalisation.colocalisations`.
        loci: the GWAS credible sets: `credibleSetId` and `chromosome`.
        genes: as returned by `inputs.genes`.
        gene_lists: `diseaseId` and `geneId`, the prioritised genes of each disease.
        loci_diseases: `credibleSetId` and `diseaseIds`.
        baseline_expression_path: the baseline expression dataset.
        biosample_path: the biosample index, for the descendants of enriched biosamples.

    Returns:
        `credibleSetId`, `geneId` and `eQtlColocH4MaximumEnrichedBiosample`.
    """
    chromosomes = sorted(
        loci.join(matrix.select('credibleSetId').unique(), on='credibleSetId')['chromosome'].unique().to_list()
    )
    enriched = enriched_biosamples(
        gene_lists,
        [specificity(baseline_expression_path, *panel) for panel in PANELS],
        gene_covariates(genes, DENSITY_WINDOW),
        chromosomes,
    )
    allowed = (
        loci
        .select('credibleSetId', 'chromosome')
        .join(loci_diseases.select('credibleSetId', 'diseaseIds'), on='credibleSetId')
        .explode('diseaseIds')
        .rename({'diseaseIds': 'diseaseId'})
        .join(with_descendants(enriched, biosample_path), on=['diseaseId', 'chromosome'])
        .select('credibleSetId', pl.col('biosampleId').alias('rightBiosampleId'))
        .unique()
    )
    return (
        coloc
        .filter(~pl.col('isTransQtl') & pl.col('rightStudyType').is_in(EQTL_TYPES))
        .join(allowed, on=['credibleSetId', 'rightBiosampleId'], how='semi')
        .group_by(KEYS)
        .agg(pl.col('h4').max().alias('eQtlColocH4MaximumEnrichedBiosample'))
    )
