"""AstraZeneca PheWAS Portal ExWAS: the single-variant associations VIDRA uses as its rare-variant source.

The portal's binary ExWAS export (`azphewas-com-470k-exwas-binary.csv.bz2`, ~3.4 GB compressed) holds
one row per variant, phenotype and genetic model. VIDRA keeps the allelic model at genome-wide
significance (`GsourceLab = 1`); the kept rows are written once here, in VIDRA's column names and
with Open Targets variant identifiers, so that the `vidra_input` step reads a small parquet instead
of the export.

About 30% of these variants are in neither ClinVar nor a credible set, so the platform's variant
index does not annotate them. Rather than add them to the platform's index, each kept row carries
its own annotations, read from the same inputs the variant index uses: the consequence terms the
portal reports on its transcript (as Sequence Ontology ids), the GPN-Star calibrated score of the
variant, and the AlphaMissense pathogenicity on the portal's transcript. `vidra_input` uses them
only where the variant index has nothing for the variant and gene.
"""

from __future__ import annotations

import bz2
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import polars as pl
from loguru import logger
from otter.config.model import Config
from otter.storage.synchronous.handle import StorageHandle
from pydantic import BaseModel, ConfigDict, Field

from pts.transformers.utils.dataset import write_dataset
from pts.transformers.variant.annotators.gpn_star import gpn_star_files

COPY_BYTES = 64 << 20

COLUMNS = {
    'Variant': 'variantFromSource',
    'Variant type': 'variantType',
    'Phenotype': 'phenotype',
    'Category': 'category',
    'Model': 'model',
    'Consequence type': 'consequence',
    'Gene': 'geneSymbol',
    'Transcript': 'transcriptId',
    'No. cases': 'nCases',
    'No. controls': 'nControls',
    'Case AAF': 'caseAlleleFrequency',
    'Control AAF': 'controlAlleleFrequency',
    'p-value': 'pValue',
    'Odds ratio': 'oddsRatio',
    'Odds ratio LCI': 'oddsRatioLower',
    'Odds ratio UCI': 'oddsRatioUpper',
}
"""Export columns kept, and their names in the output."""

CONSEQUENCE_TERMS = {
    'transcript_ablation': 'SO_0001893',
    'splice_acceptor_variant': 'SO_0001574',
    'splice_donor_variant': 'SO_0001575',
    'stop_gained': 'SO_0001587',
    'frameshift_variant': 'SO_0001589',
    'stop_lost': 'SO_0001578',
    'start_lost': 'SO_0002012',
    'inframe_insertion': 'SO_0001821',
    'conservative_inframe_insertion': 'SO_0001821',
    'disruptive_inframe_insertion': 'SO_0001821',
    'inframe_deletion': 'SO_0001822',
    'conservative_inframe_deletion': 'SO_0001822',
    'disruptive_inframe_deletion': 'SO_0001822',
    'missense_variant': 'SO_0001583',
    'protein_altering_variant': 'SO_0001818',
    'splice_region_variant': 'SO_0001630',
    'splice_donor_region_variant': 'SO_0002170',
    'splice_donor_5th_base_variant': 'SO_0001787',
    'splice_polypyrimidine_tract_variant': 'SO_0002169',
    'incomplete_terminal_codon_variant': 'SO_0001626',
    'start_retained_variant': 'SO_0002019',
    'stop_retained_variant': 'SO_0001567',
    'synonymous_variant': 'SO_0001819',
    'coding_sequence_variant': 'SO_0001580',
    '5_prime_UTR_premature_start_codon_gain_variant': 'SO_0001988',
    '5_prime_UTR_variant': 'SO_0001623',
    '3_prime_UTR_variant': 'SO_0001624',
    'non_coding_transcript_exon_variant': 'SO_0001792',
    'intron_variant': 'SO_0001627',
    'non_coding_transcript_variant': 'SO_0001619',
    'upstream_gene_variant': 'SO_0001631',
    'downstream_gene_variant': 'SO_0001632',
}
"""Sequence Ontology ids of the portal's consequence terms (joined with `&`). The portal's SnpEff-style
`conservative_`/`disruptive_` in-frame terms are the plain in-frame insertion or deletion."""

AM_COLUMNS = ['chromosome', 'position', 'referenceAllele', 'alternateAllele', 'genome', 'uniprot_id',
              'transcript_id', 'protein_variant', 'am_pathogenicity', 'am_class']  # fmt: skip
"""The columns of `AlphaMissense_hg38.tsv.gz`; the isoforms file has the same without `uniprot_id`."""

NUMERIC = ('nCases', 'nControls', 'caseAlleleFrequency', 'controlAlleleFrequency', 'pValue', 'oddsRatio',
           'oddsRatioLower', 'oddsRatioUpper')  # fmt: skip


class AzExwasSettings(BaseModel):
    """Which associations to keep."""

    model_config = ConfigDict(extra='forbid')

    models: list[str] = Field(default_factory=lambda: ['allelic'])
    """Genetic models kept (`Model` column); VIDRA uses the allelic test."""
    p_value_threshold: float = Field(default=5e-8, gt=0, le=1)
    """Associations with a p-value below this are kept."""


def variant_id(variant: pl.Expr) -> pl.Expr:
    """The Open Targets identifier of a portal variant: `1-100007039-G-A` becomes `1_100007039_G_A`.

    Examples:
        >>> frame = pl.DataFrame({'v': ['1-100007039-G-A', 'X-1-AT-A', '10 5 C T']})
        >>> frame.select(variant_id(pl.col('v')))['v'].to_list()
        ['1_100007039_G_A', 'X_1_AT_A', '10_5_C_T']
    """
    return variant.str.replace_all(r'[- ]', '_')


def select_associations(export: pl.LazyFrame, settings: AzExwasSettings) -> pl.LazyFrame:
    """The kept associations of the export, renamed, typed and with Open Targets variant identifiers.

    The portal quotes gene symbols and exon ranks with single quotes, which are stripped. Every
    export column is read as text; the numeric ones are cast afterwards, null when unparsable.

    Examples:
        >>> export = pl.LazyFrame({
        ...     'Variant': ['1-10-A-G', '1-10-A-G', '1-20-C-T'], 'Variant type': ['snv'] * 3,
        ...     'Phenotype': ['p'] * 3, 'Category': ['c'] * 3, 'Model': ['allelic', 'dominant', 'allelic'],
        ...     'Consequence type': ['missense_variant'] * 3, 'Gene': ["'G'"] * 3, 'Transcript': ['t'] * 3,
        ...     'No. cases': ['10'] * 3, 'No. controls': ['100'] * 3, 'Case AAF': ['0.1'] * 3,
        ...     'Control AAF': ['0.01'] * 3,
        ...     'p-value': ['1e-9', '1e-9', '0.5'], 'Odds ratio': ['3.2'] * 3, 'Odds ratio LCI': ['2'] * 3,
        ...     'Odds ratio UCI': ['5'] * 3,
        ... })
        >>> kept = select_associations(export, AzExwasSettings()).collect()
        >>> kept.select('variantId', 'geneSymbol', 'model', 'pValue', 'nCases').rows()
        [('1_10_A_G', 'G', 'allelic', 1e-09, 10)]
    """
    frame = export.rename(COLUMNS).select(list(COLUMNS.values()))
    return (
        frame
        .with_columns(
            pl.col('geneSymbol').str.strip_chars("'"),
            *[pl.col(column).cast(pl.Float64, strict=False) for column in NUMERIC],
        )
        .with_columns(pl.col('nCases', 'nControls').cast(pl.Int64, strict=False))
        .filter(pl.col('model').is_in(settings.models) & (pl.col('pValue') < settings.p_value_threshold))
        .select(variant_id(pl.col('variantFromSource')).alias('variantId'), pl.all())
    )


def consequence_ids(consequence: pl.Expr) -> pl.Expr:
    """The Sequence Ontology ids of the portal's `&`-joined consequence terms; unknown terms are dropped.

    Examples:
        >>> frame = pl.DataFrame({'c': ['missense_variant&splice_region_variant', 'disruptive_inframe_deletion',
        ...                             'made_up_variant', None]})
        >>> frame.select(consequence_ids(pl.col('c')))['c'].to_list()
        [['SO_0001583', 'SO_0001630'], ['SO_0001822'], [], None]
    """
    return (
        consequence
        .str.split('&')
        .list.eval(pl.element().replace_strict(CONSEQUENCE_TERMS, default=None))
        .list.drop_nulls()
        .list.unique(maintain_order=True)
    )


def _alleles(variant: pl.Expr) -> list[pl.Expr]:
    """`chromosome`, `position`, `referenceAllele`, `alternateAllele` of an Open Targets variant id."""
    parts = variant.str.split('_')
    return [
        parts.list.get(0).alias('chromosome'),
        parts.list.get(1).cast(pl.Int64, strict=False).alias('position'),
        parts.list.get(2).alias('referenceAllele'),
        parts.list.get(3).alias('alternateAllele'),
    ]


def gpn_star_scores(directory: str, variants: pl.DataFrame) -> pl.DataFrame:
    """`variantId`, `gpnStarScore`: the GPN-Star calibrated score of each variant that has one.

    Each chromosome's `llr_chr<chromosome>.parquet` is sorted by position, so a filter on the
    positions reads only the row groups holding them.
    """
    files = gpn_star_files(directory)
    keys = variants.select('variantId', *_alleles(pl.col('variantId'))).unique()
    found = []
    for chromosome, frame in keys.partition_by('chromosome', as_dict=True).items():
        file = files.get(str(chromosome[0]))
        if file is None:
            continue
        scores = (
            pl
            .scan_parquet(file)
            .filter(pl.col('pos').is_in(frame['position'].implode()))
            .select(
                pl.col('pos').cast(pl.Int64).alias('position'),
                pl.col('ref').alias('referenceAllele'),
                pl.col('alt').alias('alternateAllele'),
                pl.col('llr_calibrated').cast(pl.Float64).alias('gpnStarScore'),
            )
            .filter(pl.col('gpnStarScore').is_not_null() & pl.col('gpnStarScore').is_not_nan())
            .collect()
        )
        found.append(frame.join(scores, on=['position', 'referenceAllele', 'alternateAllele']))
    if not found:
        return pl.DataFrame(schema={'variantId': pl.String, 'gpnStarScore': pl.Float64})
    return pl.concat(found).group_by('variantId').agg(pl.col('gpnStarScore').first())


def alphamissense_scores(canonical: str, isoforms: str, variants: pl.DataFrame) -> pl.DataFrame:
    """`variantId`, `transcriptId`, `alphaMissensePathogenicity` of each variant on its portal transcript.

    Both AlphaMissense files are read once, keeping the positions of `variants`; as in the variant
    index, the prediction is matched on the alleles and the transcript id without its version, and
    the canonical file's row wins where both have one.
    """
    keys = variants.select(
        'variantId', pl.col('transcriptId').str.replace(r'\.\d+$', ''), *_alleles(pl.col('variantId'))
    ).unique()
    contigs = keys.select(pl.concat_str(pl.lit('chr'), pl.col('chromosome')).alias('chromosome'), 'position').unique()

    def scan(path: str, columns: list[str]) -> pl.LazyFrame:
        schema = {name: pl.Int64 if name == 'position' else pl.Float64 if name == 'am_pathogenicity' else pl.String
                  for name in columns}  # fmt: skip
        return (
            pl
            .scan_csv(path, separator='\t', comment_prefix='#', has_header=False, schema=schema)
            .select('chromosome', 'position', 'referenceAllele', 'alternateAllele', 'transcript_id', 'am_pathogenicity')
        )

    predictions = (
        pl
        .concat([
            scan(canonical, AM_COLUMNS).with_columns(pl.lit(0).alias('_file')),
            scan(isoforms, [c for c in AM_COLUMNS if c != 'uniprot_id']).with_columns(pl.lit(1).alias('_file')),
        ])
        .join(contigs.lazy(), on=['chromosome', 'position'], how='semi')
        .collect(engine='streaming')
        .sort('_file', maintain_order=True)
        .with_columns(
            pl.col('chromosome').str.strip_prefix('chr'),
            pl.col('transcript_id').str.replace(r'\.\d+$', '').alias('transcriptId'),
        )
        .unique(['position', 'referenceAllele', 'alternateAllele', 'transcriptId'], keep='first', maintain_order=True)
    )
    return keys.join(
        predictions, on=['chromosome', 'position', 'referenceAllele', 'alternateAllele', 'transcriptId']
    ).select('variantId', 'transcriptId', pl.col('am_pathogenicity').alias('alphaMissensePathogenicity'))


def annotate_associations(
    kept: pl.DataFrame, gpn_star: str | None, alphamissense: str | None, alphamissense_isoforms: str | None
) -> pl.DataFrame:
    """The kept associations with `consequenceIds`, `gpnStarScore` and `alphaMissensePathogenicity`.

    A score is null where the source has none for the variant (or transcript), or was not given.
    """
    out = kept.with_columns(consequence_ids(pl.col('consequence')).alias('consequenceIds'))
    if gpn_star is not None:
        out = out.join(gpn_star_scores(gpn_star, kept), on='variantId', how='left')
    else:
        out = out.with_columns(pl.lit(None, pl.Float64).alias('gpnStarScore'))
    if alphamissense is not None and alphamissense_isoforms is not None:
        scores = alphamissense_scores(alphamissense, alphamissense_isoforms, kept)
        out = (
            out
            .with_columns(pl.col('transcriptId').str.replace(r'\.\d+$', '').alias('_transcript'))
            .join(
                scores.rename({'transcriptId': '_transcript'}), on=['variantId', '_transcript'], how='left'
            )
            .drop('_transcript')
        )
    else:
        out = out.with_columns(pl.lit(None, pl.Float64).alias('alphaMissensePathogenicity'))
    return out


def _decompress(source: str, directory: Path) -> Path:
    """The export decompressed into `directory`, read from wherever `source` is."""
    target = directory / 'az_exwas.csv'
    with StorageHandle(source).open('rb') as remote, bz2.open(remote, 'rb') as stream, target.open('wb') as out:
        shutil.copyfileobj(stream, out, COPY_BYTES)
    return target


def az_exwas(source: dict[str, str], destination: str, settings: dict[str, Any], config: Config) -> None:
    """Write the kept ExWAS associations of the portal export, with their annotations.

    Args:
        source: `export` (the `azphewas-com-470k-exwas-binary.csv.bz2` export) and, optionally,
            `gpn_star` (the directory of GPN-Star `llr_chr*.parquet` files), `alphamissense` and
            `alphamissense_isoforms` (`AlphaMissense_hg38.tsv.gz` and `AlphaMissense_isoforms_hg38.tsv.gz`).
        destination: parquet directory of the kept associations.
        settings: `AzExwasSettings`.
        config: for `work_path`, where the export is decompressed.
    """
    options = AzExwasSettings.model_validate(settings)
    with TemporaryDirectory(dir=config.work_path) as directory:
        logger.info('Decompressing {}', source['export'])
        csv = _decompress(source['export'], Path(directory))
        logger.info('Decompressed to {} ({} bytes)', csv, csv.stat().st_size)
        export = pl.scan_csv(csv, schema_overrides=dict.fromkeys(COLUMNS, pl.String), infer_schema=False)
        kept = select_associations(export, options).collect(engine='streaming')
    logger.info(
        '{} associations kept ({} variants) with models {} and p < {}',
        kept.height,
        kept['variantId'].n_unique(),
        options.models,
        options.p_value_threshold,
    )
    if kept.is_empty():
        raise ValueError('no ExWAS associations kept; check the export and the settings')
    unmapped = (
        kept
        .select(pl.col('consequence').str.split('&').explode().unique())
        .filter(~pl.col('consequence').is_in(list(CONSEQUENCE_TERMS)))['consequence']
        .to_list()
    )
    if unmapped:
        logger.warning('consequence terms without a Sequence Ontology id, ignored: {}', unmapped)
    annotated = annotate_associations(
        kept, source.get('gpn_star'), source.get('alphamissense'), source.get('alphamissense_isoforms')
    )
    variants = annotated.group_by('variantId').agg(
        pl.col('gpnStarScore').is_not_null().any().alias('gpn'),
        pl.col('alphaMissensePathogenicity').is_not_null().any().alias('am'),
    )
    logger.info(
        '{} variants: {} with a GPN-Star score, {} with an AlphaMissense prediction',
        variants.height,
        variants['gpn'].sum(),
        variants['am'].sum(),
    )
    write_dataset(annotated, destination)
