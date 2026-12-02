"""Colocalisation features: the strongest colocalisation of the credible set with a QTL of a gene."""

import polars as pl

from pts.schemas.dataset.conform import without_enums
from pts.transformers.l2g.feature_matrix.inputs import KEYS
from pts.transformers.utils.dataset import scan_dataset

#: The right-side study types behind each cis feature family.
QTL_TYPES: dict[str, tuple[str, ...]] = {
    'eQtl': ('eqtl', 'sceqtl'),
    'pQtl': ('pqtl',),
    'sQtl': ('sqtl', 'tuqtl', 'scsqtl', 'sctuqtl'),
}

#: Smallest interaction score kept per source; sources not listed keep every interaction.
INTERACTION_THRESHOLDS = {'string': 0.75, 'intact': 0.42}


def colocalisations(coloc_path: str, credible_sets: pl.DataFrame, study_path: str) -> pl.DataFrame:
    """Each colocalisation with the gene, biosample and trans flag of its right-side QTL credible set.

    Returns:
        `credibleSetId` (the left, GWAS, side), `geneId`, `rightStudyType`, `rightBiosampleId`,
        `isTransQtl`, `h4` and `clpp`, for right sides with a gene.
    """
    right = (
        credible_sets
        .lazy()
        .select(pl.col('credibleSetId').alias('rightLocusId'), 'studyId', 'isTransQtl')
        .join(
            scan_dataset(study_path).select('studyId', 'geneId', pl.col('biosampleId').alias('rightBiosampleId')),
            on='studyId',
        )
    )
    return (
        without_enums(scan_dataset(coloc_path).select('leftLocusId', 'rightLocusId', 'rightStudyType', 'h4', 'clpp'))
        .join(right, on='rightLocusId')
        .drop_nulls('geneId')
        .select(
            pl.col('leftLocusId').alias('credibleSetId'),
            'geneId',
            'rightStudyType',
            'rightBiosampleId',
            'isTransQtl',
            pl.col('h4').cast(pl.Float64),
            pl.col('clpp').cast(pl.Float64),
        )
        .collect()
    )


def cis_features(coloc: pl.DataFrame) -> pl.DataFrame:
    """`{e,p,s}QtlColoc{Clpp,H4}Maximum`: the highest CLPP and H4 per QTL family over cis QTLs.

    Returns:
        `credibleSetId`, `geneId` and the six features, null where the family has no
        colocalisation.
    """
    cis = coloc.filter(~pl.col('isTransQtl'))
    return cis.group_by(KEYS).agg(
        metric
        for family, types in QTL_TYPES.items()
        for metric in (
            pl.col('clpp').filter(pl.col('rightStudyType').is_in(types)).max().alias(f'{family}ColocClppMaximum'),
            pl.col('h4').filter(pl.col('rightStudyType').is_in(types)).max().alias(f'{family}ColocH4Maximum'),
        )
    )


def trans_pqtl_features(coloc: pl.DataFrame, interaction_path: str) -> pl.DataFrame:
    """`transPQtlColocH4Maximum`: the highest H4 with a trans-pQTL of an interaction partner.

    A trans-pQTL of protein A colocalising with the credible set scores every partner B of A.

    Returns:
        `credibleSetId`, `geneId` (the partner) and `transPQtlColocH4Maximum`.
    """
    source, score = pl.col('sourceDatabase'), pl.col('scoring')
    kept = pl.lit(True)
    for database, threshold in INTERACTION_THRESHOLDS.items():
        kept = kept & ((source != database) | (score >= threshold))
    pairs = (
        without_enums(scan_dataset(interaction_path).select('sourceDatabase', 'targetA', 'targetB', 'scoring'))
        .filter(kept)
        .select('targetA', 'targetB')
        .drop_nulls()
    )
    partners = (
        pl
        .concat([pairs, pairs.select(pl.col('targetB').alias('targetA'), pl.col('targetA').alias('targetB'))])
        .filter(pl.col('targetA') != pl.col('targetB'))
        .unique()
    )
    trans = coloc.lazy().filter(pl.col('isTransQtl') & (pl.col('rightStudyType') == 'pqtl'))
    return (
        trans
        .join(partners, left_on='geneId', right_on='targetA')
        .group_by('credibleSetId', pl.col('targetB').alias('geneId'))
        .agg(pl.col('h4').max().alias('transPQtlColocH4Maximum'))
        .collect()
    )
