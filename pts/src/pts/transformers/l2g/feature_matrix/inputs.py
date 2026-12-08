"""The credible sets, their variants and the genes the feature matrix is built on."""

import polars as pl

from pts.schemas.dataset.conform import without_enums
from pts.transformers.credible_set.flags import CredibleSetFlag
from pts.transformers.utils.dataset import scan_dataset

KEYS = ['credibleSetId', 'geneId']


def variant_chromosome(variant_id: pl.Expr) -> pl.Expr:
    """The chromosome in a `chr_pos_ref_alt` or hashed `OTVAR_chr_pos_md5` variant id; null otherwise."""
    return variant_id.str.extract(r'^(?:OTVAR_)?([^_]+)_\d+_', 1)


def variant_position(variant_id: pl.Expr) -> pl.Expr:
    """The position in a `chr_pos_ref_alt` or hashed `OTVAR_chr_pos_md5` variant id; null otherwise."""
    return variant_id.str.extract(r'^(?:OTVAR_)?[^_]+_(\d+)_', 1).cast(pl.Int64)


def credible_sets(path: str) -> pl.DataFrame:
    """Every credible set, with its lead position and trans-QTL flag.

    Returns:
        `credibleSetId`, `studyId`, `studyType`, `chromosome`, `leadPosition`, `confidence` and
        `isTransQtl`.
    """
    return (
        without_enums(
            scan_dataset(path).select(
                'id', 'studyId', 'studyType', 'chromosome', 'leadVariantId', 'confidence', 'qualityControls'
            )
        )
        .select(
            pl.col('id').alias('credibleSetId'),
            'studyId',
            'studyType',
            'chromosome',
            variant_position(pl.col('leadVariantId')).alias('leadPosition'),
            'confidence',
            pl
            .col('qualityControls')
            .list.contains(CredibleSetFlag.TRANS_QTL.value)
            .fill_null(False)
            .alias('isTransQtl'),
        )
        .collect()
    )


def locus_variants(path: str, loci: pl.DataFrame) -> pl.DataFrame:
    """The variants of `loci`; variants whose id carries no position are left out.

    The chromosome is the variant's own, not the credible set's: a few credible sets mix chromosomes.

    Returns:
        `credibleSetId`, `variantId`, `posteriorProbability`, `chromosome` and `position`.
    """
    variant_id = pl.col('variantId')
    return (
        scan_dataset(path)
        .select('credibleSetId', 'variantId', pl.col('posteriorProbability').cast(pl.Float64))
        .join(loci.lazy().select('credibleSetId'), on='credibleSetId', how='semi')
        .with_columns(
            variant_chromosome(variant_id).alias('chromosome'), variant_position(variant_id).alias('position')
        )
        .drop_nulls(['chromosome', 'position'])
        .collect(engine='streaming')
    )


def genes(path: str) -> pl.DataFrame:
    """Every target with a location.

    Returns:
        `geneId`, `chromosome`, `start`, `end`, `tss` and `isProteinCoding`.
    """
    location = pl.col('genomicLocation')
    return (
        without_enums(scan_dataset(path).select('id', 'biotype', 'genomicLocation', 'tss'))
        .select(
            pl.col('id').alias('geneId'),
            location.struct.field('chromosome').alias('chromosome'),
            location.struct.field('start').cast(pl.Int64).alias('start'),
            location.struct.field('end').cast(pl.Int64).alias('end'),
            pl.col('tss').cast(pl.Int64),
            (pl.col('biotype') == 'protein_coding').fill_null(False).alias('isProteinCoding'),
        )
        .drop_nulls(['chromosome', 'start', 'end'])
        .collect()
    )
