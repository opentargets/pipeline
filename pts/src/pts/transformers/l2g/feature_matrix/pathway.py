"""Pathway features: how much of a gene's pathway membership is enriched for the study's diseases.

Ported from gentropy `dataset/l2g_features/pathway.py` and `PathwayLibrary.gene_sets`:

1. Pathways are GO biological processes and Reactome pathways of the release, propagated up their
   hierarchies (a gene annotated to a term belongs to every ancestor). GO uses `isA` and `partOf`
   and leaves out electronic (IEA) annotations. Only protein-coding members count, pathways
   outside `MIN_PATHWAY_SIZE`-`MAX_PATHWAY_SIZE` members are dropped, and pathways with the same
   members are kept once, under the lowest id.
2. At every GWAS credible set, the nearest protein-coding gene (by lead-to-TSS distance) and the
   genes with `vepMaximum >= VEP_SCORE_THRESHOLD` are prioritised and pooled per disease.
3. Each pathway is tested for enrichment among each disease's genes, one chromosome held out at a
   time (`score_test.enriched_pathways`).
4. A gene's score for a study is the share of its pathways enriched for any of the study's
   diseases, with the chromosome of the gene held out.
"""

import polars as pl

from pts.schemas.dataset.conform import without_enums
from pts.transformers.l2g.feature_matrix.inputs import KEYS
from pts.transformers.l2g.feature_matrix.score_test import enriched_pathways, gene_covariates
from pts.transformers.utils.dataset import scan_dataset

MIN_PATHWAY_SIZE = 5
MAX_PATHWAY_SIZE = 4000
EXCLUDED_GO_EVIDENCE = ('IEA',)
VEP_SCORE_THRESHOLD = 0.66
MIN_DISEASE_GENES = 25
P_VALUE_ADJUSTED_THRESHOLD = 0.05
DENSITY_WINDOW = 1_000_000


def go_term_ancestors(go_path: str) -> pl.DataFrame:
    """Map every biological process term, and its alternative ids, to itself and its ancestors.

    Ancestors follow `isA` and `partOf`.

    Returns:
        `termId` and `pathwayId`.
    """
    terms = (
        without_enums(scan_dataset(go_path).select('id', 'namespace', 'isObsolete', 'altIds', 'isA', 'partOf'))
        .filter((pl.col('namespace') == 'biological_process') & ~pl.col('isObsolete').fill_null(False))
        .collect()
    )
    parents = {row['id']: {*(row['isA'] or []), *(row['partOf'] or [])} for row in terms.iter_rows(named=True)}
    ancestors: dict[str, set[str]] = {}

    def resolve(term_id: str) -> set[str]:
        if term_id not in ancestors:
            ancestors[term_id] = {term_id}.union(*(resolve(parent) for parent in parents[term_id] if parent in parents))
        return ancestors[term_id]

    rows = [
        (alias, ancestor)
        for row in terms.iter_rows(named=True)
        for alias in (row['id'], *(row['altIds'] or []))
        for ancestor in resolve(row['id'])
    ]
    return pl.DataFrame(rows, schema={'termId': pl.String, 'pathwayId': pl.String}, orient='row').unique()


def gene_sets(target_path: str, go_path: str, reactome_path: str) -> pl.DataFrame:
    """Protein-coding members of every GO biological process and Reactome pathway kept for testing.

    Returns:
        `pathwayId` and `geneId`.
    """
    target = without_enums(scan_dataset(target_path).select('id', 'biotype', 'go', 'pathways')).filter(
        pl.col('biotype') == 'protein_coding'
    )
    go = (
        target
        .select(pl.col('id').alias('geneId'), pl.col('go').alias('annotation'))
        .explode('annotation')
        .filter(
            (pl.col('annotation').struct.field('aspect') == 'P')
            & ~pl.col('annotation').struct.field('evidence').is_in(EXCLUDED_GO_EVIDENCE).fill_null(False)
        )
        .select('geneId', pl.col('annotation').struct.field('id').alias('termId'))
        .join(go_term_ancestors(go_path).lazy(), on='termId')
        .select('pathwayId', 'geneId')
    )
    reactome_ancestors = (
        scan_dataset(reactome_path)
        .select(
            pl.col('id').alias('termId'),
            pl.concat_list(pl.col('id'), pl.col('ancestors').fill_null([])).alias('pathwayId'),
        )
        .explode('pathwayId')
    )
    reactome = (
        target
        .select(pl.col('id').alias('geneId'), pl.col('pathways').list.eval(pl.element().struct.field('pathwayId')))
        .explode('pathways')
        .rename({'pathways': 'termId'})
        .join(reactome_ancestors, on='termId')
        .select('pathwayId', 'geneId')
    )
    members = pl.concat([go, reactome]).unique().collect()
    kept = (
        members
        .group_by('pathwayId')
        .agg(pl.col('geneId').sort().alias('members'))
        .filter(pl.col('members').list.len().is_between(MIN_PATHWAY_SIZE, MAX_PATHWAY_SIZE))
        .group_by(pl.col('members').list.join(','))
        .agg(pl.col('pathwayId').min())
    )
    return members.join(kept.select('pathwayId'), on='pathwayId', how='semi')


def gwas_diseases(study_path: str) -> pl.DataFrame:
    """`studyId` and sorted `diseaseIds` of every GWAS study with at least one disease."""
    return (
        scan_dataset(study_path)
        .filter(pl.col('studyType').cast(pl.String) == 'gwas')
        .select('studyId', pl.col('diseaseIds').list.sort().alias('diseaseIds'))
        .filter(pl.col('diseaseIds').list.len() > 0)
        .collect()
    )


def prioritised_genes(matrix: pl.DataFrame, loci_diseases: pl.DataFrame) -> pl.DataFrame:
    """Genes prioritised by a simple rule at each disease's GWAS credible sets.

    At a credible set, the protein-coding genes with the closest TSS to the lead variant and any
    gene with `vepMaximum` of at least `VEP_SCORE_THRESHOLD` are prioritised, for every disease of
    the study.

    Args:
        matrix: candidates with `isProteinCoding`, `distanceSentinelTss` and `vepMaximum` filled.
        loci_diseases: `credibleSetId` and `diseaseIds`.

    Returns:
        `diseaseId` and `geneId`, unique.
    """
    coding = pl.col('isProteinCoding')
    nearest_score = pl.col('distanceSentinelTss').filter(coding).max().over('credibleSetId')
    return (
        matrix
        .filter(
            (coding & (pl.col('distanceSentinelTss') == nearest_score) & (nearest_score > 0))
            | (pl.col('vepMaximum') >= VEP_SCORE_THRESHOLD)
        )
        .select(KEYS)
        .join(loci_diseases.select('credibleSetId', 'diseaseIds'), on='credibleSetId')
        .explode('diseaseIds')
        .select(pl.col('diseaseIds').alias('diseaseId'), 'geneId')
        .unique()
    )


def pathway_features(
    matrix: pl.DataFrame,
    loci: pl.DataFrame,
    genes: pl.DataFrame,
    study_path: str,
    target_path: str,
    go_path: str,
    reactome_path: str,
) -> pl.DataFrame:
    """`pathwayEnrichment` and `pathwayCount` for every candidate.

    Args:
        matrix: one row per candidate, with `isProteinCoding`, `distanceSentinelTss` and
            `vepMaximum` filled.
        loci: the annotated credible sets: `credibleSetId`, `studyId` and `chromosome`.
        genes: as returned by `inputs.genes`.
        study_path: the study index, for each study's diseases.
        target_path: the target index, for the GO and Reactome annotations.
        go_path: the GO ontology.
        reactome_path: the Reactome hierarchy.

    Returns:
        `credibleSetId`, `geneId`, `pathwayEnrichment` and `pathwayCount`, one row per
        candidate.
    """
    sets = gene_sets(target_path, go_path, reactome_path)
    pathways_per_gene = sets.group_by('geneId').agg(pl.len().alias('pathwayCount'))

    disease_sets = gwas_diseases(study_path).with_columns(pl.col('diseaseIds').list.join(',').alias('diseaseSet'))
    loci_sets = loci.select('credibleSetId', 'studyId', 'chromosome').join(disease_sets, on='studyId')
    gene_lists = prioritised_genes(matrix, loci_sets)

    set_chromosomes = loci_sets.select('diseaseSet', 'diseaseIds', 'chromosome').unique(['diseaseSet', 'chromosome'])
    enriched = enriched_pathways(
        gene_lists,
        sets,
        gene_covariates(genes, DENSITY_WINDOW),
        sorted(set_chromosomes['chromosome'].unique().to_list()),
        p_value_adjusted_threshold=P_VALUE_ADJUSTED_THRESHOLD,
        min_genes=MIN_DISEASE_GENES,
    )
    # a gene is scored only with the enrichment that left its own chromosome out
    scores = (
        set_chromosomes
        .explode('diseaseIds')
        .rename({'diseaseIds': 'diseaseId'})
        .join(enriched, on=['diseaseId', 'chromosome'])
        .select('diseaseSet', 'chromosome', 'pathwayId')
        .unique()
        .join(sets, on='pathwayId')
        .join(genes.select('geneId', 'chromosome'), on=['geneId', 'chromosome'])
        .group_by('diseaseSet', 'chromosome', 'geneId')
        .agg(pl.len().alias('enriched'))
        .join(pathways_per_gene, on='geneId')
        .select('diseaseSet', 'chromosome', 'geneId', (pl.col('enriched') / pl.col('pathwayCount')).alias('score'))
    )
    return (
        matrix
        .select(KEYS)
        .join(loci_sets.select('credibleSetId', 'chromosome', 'diseaseSet'), on='credibleSetId', how='left')
        .join(scores, on=['diseaseSet', 'chromosome', 'geneId'], how='left')
        .join(pathways_per_gene, on='geneId', how='left')
        .select(
            *KEYS,
            pl.col('score').fill_null(0.0).alias('pathwayEnrichment'),
            pl.col('pathwayCount').fill_null(0).cast(pl.Float64),
        )
    )
