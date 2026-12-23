"""Per-source raw lookup tables: polars ports of OnToma's `as_label_lut` and `as_id_lut` builders."""

from __future__ import annotations

from pathlib import Path

import polars as pl
from loguru import logger

from pts.schemas.ontoma_lut import ENTITY_LUT, ENTITY_LUT_KEY, RAW_ENTITY_LUT
from pts.transformers.utils.disease_mapping.normalise import normalise_batch
from pts.transformers.utils.disease_mapping.query import (
    JAVA_DOT,
    JAVA_END,
    alternative_translations,
    clean_disease_label,
    determine_track,
    drop_plural_s,
    format_identifier,
)
from pts.transformers.utils.spark_strings import regexp_extract, spark_trim, spark_upper

#: (column, entityScore, entitySource) of each disease label `OpenTargetsDisease.as_label_lut` reads.
DISEASE_LABELS = (
    ('name', 1.0, 'name'),
    ('exactSynonyms', 0.999, 'exact_synonym'),
    ('narrowSynonyms', 0.998, 'narrow_synonym'),
    ('broadSynonyms', 0.997, 'broad_synonym'),
    ('relatedSynonyms', 0.996, 'related_synonym'),
)
#: (column, entityScore, entitySource) of each disease id `OpenTargetsDisease.as_id_lut` reads.
DISEASE_IDS = (
    ('id', 1.0, 'id'),
    ('obsoleteTerms', 0.999, 'obsolete_id'),
    ('dbXRefs', 0.998, 'crossref'),
    ('obsoleteXRefs', 0.997, 'obsolete_crossref'),
)
#: `filter_disease_crossrefs`: an uppercased id containing any of these is dropped.
IRRELEVANT_CROSSREF_PREFIXES = (
    'PMID',
    'DOI:',
    'ORCID',
    'PERSON',
    'ISBN',
    'WIKIPEDIA',
    'HTTP',
    'QUANT',
    'UM-BBD_PATHWAYID',
)
#: (column, struct field, entityScore, entitySource, nlpPipelineTrack) of each `OpenTargetsTarget.as_label_lut` label.
TARGET_LABELS = (
    ('approvedName', None, 1.0, 'approved_name', 'term'),
    ('approvedSymbol', None, 1.0, 'approved_symbol', 'symbol'),
    ('nameSynonyms', 'label', 0.999, 'name_synonym', 'term'),
    ('symbolSynonyms', 'label', 0.999, 'symbol_synonym', 'symbol'),
    ('proteinIds', 'id', 0.999, 'protein_id', 'symbol'),
    ('obsoleteNames', 'label', 0.998, 'obsolete_name', 'term'),
    ('obsoleteSymbols', 'label', 0.998, 'obsolete_symbol', 'symbol'),
)
#: (column, entityScore, entitySource) of each drug label `OpenTargetsDrug.as_label_lut` reads, all on the symbol track.
DRUG_LABELS = (
    ('name', 1.0, 'name'),
    ('tradeNames', 0.999, 'trade_name'),
    ('synonymsCurated', 0.999, 'synonym'),
    ('synonymsInferred', 0.998, 'synonym_aact'),
    ('combinationProducts', 0.999, 'trade_name_component'),
)
#: Drug cross-reference sources whose ids are labels.
DRUG_LABEL_CROSSREF_SOURCES = ('DailyMed', 'USAN', 'EMA')

#: Longest acronym, in letters and digits.
ACRONYM_MAX_LENGTH = 3
ACRONYM_ALLOWLIST = Path(__file__).with_name('acronym_allowlist.tsv')

#: The columns each builder reads.
DISEASE_COLUMNS = tuple(dict.fromkeys(['id', *(c for c, *_ in DISEASE_LABELS), *(c for c, *_ in DISEASE_IDS)]))
TARGET_COLUMNS = ('id', *(c for c, *_ in TARGET_LABELS))
DRUG_COLUMNS = ('id', 'name', 'tradeNames', 'synonyms', 'crossReferences')

_CURATION_ID = rf'^http{JAVA_DOT}+/([0-9A-Za-z_]+_[0-9A-Za-z_]+){JAVA_END}'
_NUMBERED_ITEM = rf'^[12]\){JAVA_END}'
_JAVA_SPACE = r' \t\n\x0B\f\r'
_COMPONENT_OF = '(?i) component of '
_COMBINATION_PRODUCT = rf'(?i)^{JAVA_DOT}+ component of ({JAVA_DOT}+){JAVA_END}'
_EMA_LABEL = rf'{JAVA_DOT}+/EPAR/({JAVA_DOT}+)'


def _entities(frame: pl.DataFrame, columns: tuple[tuple[str, float, str], ...]) -> pl.DataFrame:
    """`annotate_entity` and explode: one row per non-null label of each column, with its score and source."""
    frames = []
    for column, score, source in columns:
        entities = frame.select(
            pl.col('id').alias('entityId'),
            pl.col(column).alias('entityLabel'),
            pl.lit(score, dtype=pl.Float64).alias('entityScore'),
            pl.lit(source).alias('entitySource'),
        )
        if isinstance(frame.schema[column], pl.List):
            entities = entities.explode('entityLabel')
        frames.append(entities)
    return pl.concat(frames).filter(pl.col('entityLabel').is_not_null())


def _raw_lut(df: pl.DataFrame) -> pl.DataFrame:
    """Rows with a non-empty label, distinct and sorted, as `RAW_ENTITY_LUT`."""
    return (
        df
        .filter(pl.col('entityLabel').str.len_chars() > 0)
        .select(pl.col(name).cast(dtype) for name, dtype in RAW_ENTITY_LUT.items())
        .unique()
        .sort(RAW_ENTITY_LUT.names())
    )


def _label_lut(entities: pl.DataFrame, entity_type: str) -> pl.DataFrame:
    """Trimmed labels in both translations, as a `RAW_ENTITY_LUT` of `entity_type` labels."""
    return _raw_lut(
        entities.with_columns(
            entityLabel=alternative_translations(spark_trim(pl.col('entityLabel'))),
            entityType=pl.lit(entity_type),
            entityKind=pl.lit('label'),
        ).explode('entityLabel')
    )


def disease_label_lut(disease: pl.DataFrame) -> pl.DataFrame:
    """`OpenTargetsDisease.as_label_lut`: disease names and synonyms, each in both translations."""
    entities = _entities(disease, DISEASE_LABELS)
    track = determine_track(spark_trim(pl.col('entityLabel')))
    return _label_lut(entities.with_columns(nlpPipelineTrack=track), 'DS')


def disease_id_lut(disease: pl.DataFrame) -> pl.DataFrame:
    """`OpenTargetsDisease.as_id_lut`: disease ids, obsolete ids and cross-references, formatted."""
    label = spark_upper(spark_trim(pl.col('entityLabel')))
    return _raw_lut(
        _entities(disease, DISEASE_IDS)
        .with_columns(entityLabel=label)
        .filter(~pl.col('entityLabel').str.contains_any(list(IRRELEVANT_CROSSREF_PREFIXES)))
        .with_columns(
            entityLabel=format_identifier(pl.col('entityLabel')),
            nlpPipelineTrack=pl.lit('symbol'),
            entityType=pl.lit('DS'),
            entityKind=pl.lit('id'),
        )
    )


def _remapped_ids(disease: pl.DataFrame) -> pl.DataFrame:
    """Each disease-index id, obsolete id or cross-reference whose top-scored rows name exactly one disease."""
    return (
        disease_id_lut(disease)
        .filter(pl.col('entityScore') == pl.col('entityScore').max().over('entityLabel'))
        .group_by('entityLabel')
        .agg(pl.col('entityId').drop_nulls().unique())
        .filter(pl.col('entityId').list.len() == 1)
        .select(
            pl.col('entityId').list.first(),
            pl.col('entityLabel').str.to_lowercase().str.replace_all(':', '_', literal=True).alias('entityIdToJoin'),
        )
    )


def curation_label_lut(curation: pl.DataFrame, source: str, disease: pl.DataFrame) -> pl.DataFrame:
    """`DiseaseCuration.as_label_lut`, remapping obsolete mappings: curated labels of ids resolving to one disease."""
    label = clean_disease_label(spark_trim(pl.col('PROPERTY_VALUE')))
    curated = curation.select(
        regexp_extract(pl.col('SEMANTIC_TAG'), _CURATION_ID, 1).str.to_lowercase().alias('entityIdToJoin'),
        alternative_translations(label).alias('entityLabel'),
        pl.lit(1.0, dtype=pl.Float64).alias('entityScore'),
        determine_track(label).alias('nlpPipelineTrack'),
        pl.lit(source).alias('entitySource'),
        pl.lit('DS').alias('entityType'),
        pl.lit('label').alias('entityKind'),
    ).explode('entityLabel')
    return _raw_lut(
        curated
        .join(_remapped_ids(disease), on='entityIdToJoin', how='inner')
        .filter(~pl.col('entityLabel').str.contains(_NUMBERED_ITEM))
        .filter(pl.col('entityId').str.len_chars() > 0)
    )


def target_label_lut(target: pl.DataFrame) -> pl.DataFrame:
    """`OpenTargetsTarget.as_label_lut`: target names, symbols, synonyms and protein ids, each in both translations."""
    labels = target.with_columns(
        pl.col(column).list.eval(pl.element().struct.field(field)) for column, field, *_ in TARGET_LABELS if field
    )
    entities = pl.concat(
        _entities(labels, ((column, score, source),)).with_columns(nlpPipelineTrack=pl.lit(track))
        for column, _, score, source, track in TARGET_LABELS
    )
    return _label_lut(entities, 'GP')


def _synonyms(*sources: str) -> pl.Expr:
    """The labels of the drug synonyms from any of `sources`."""
    synonym = pl.element().struct
    return pl.col('synonyms').list.eval(synonym.field('label').filter(synonym.field('source').is_in(sources)))


def _combination_product(label: pl.Expr) -> pl.Expr:
    """`extract_combination_product`: `Y` of an `X component of Y` label, cleaned, else empty."""
    product = regexp_extract(label, _COMBINATION_PRODUCT, 1)
    product = product.str.replace(rf'^[{_JAVA_SPACE}/,;:-]+', '').str.replace(rf'[{_JAVA_SPACE}/,;:-]+\z', '')
    return spark_trim(product.str.replace_all(rf'[{_JAVA_SPACE}]+', ' '))


def _drug_crossref_labels(drug: pl.DataFrame) -> pl.DataFrame:
    """DailyMed and USAN ids with `%20` as a space, and EMA ids after `/EPAR/`; none for a drug with a null id list."""
    ids = pl.col('ids')
    return (
        drug
        .select('id', 'crossReferences')
        .with_row_index('drug')
        .explode('crossReferences')
        .unnest('crossReferences')
        .filter(pl.col('source').is_in(DRUG_LABEL_CROSSREF_SOURCES))
        .filter(ids.is_not_null().all().over('drug'))
        .explode('ids')
        .select(
            pl.col('id').alias('entityId'),
            pl
            .when(pl.col('source') == 'EMA')
            .then(regexp_extract(ids, _EMA_LABEL, 1))
            .otherwise(ids.str.replace_all('%20', ' ', literal=True))
            .alias('entityLabel'),
            pl.lit(0.997, dtype=pl.Float64).alias('entityScore'),
            pl.lit('crossref').alias('entitySource'),
        )
    )


def drug_label_lut(drug: pl.DataFrame) -> pl.DataFrame:
    """`OpenTargetsDrug.as_label_lut`: drug names, trade names, synonyms, combination products and label crossrefs."""
    lists = ('tradeNames', 'synonymsCurated', 'synonymsInferred')
    labelled = drug.select(
        'id',
        'name',
        'crossReferences',
        pl.col('tradeNames').list.eval(pl.element().struct.field('label')),
        _synonyms('ChEMBL', 'UNII').alias('synonymsCurated'),
        _synonyms('AACT').alias('synonymsInferred'),
    ).filter(
        ~pl.col('name').str.to_lowercase().str.starts_with('chembl')
        | (pl.col('tradeNames').list.len() > 0)
        | (pl.col('synonymsCurated').list.len() > 0)
        | (pl.col('synonymsInferred').list.len() > 0)
    )
    empty = pl.lit([], dtype=pl.List(pl.String))
    labelled = labelled.with_columns(
        combinationProducts=pl.concat_list(pl.col(column).fill_null(empty) for column in lists).list.eval(
            _combination_product(pl.element())
        ),
        **{
            column: pl.col(column).list.eval(pl.element().filter(~pl.element().str.contains(_COMPONENT_OF)))
            for column in lists
        },
    )
    entities = pl.concat([_entities(labelled, DRUG_LABELS), _drug_crossref_labels(labelled)])
    return _label_lut(entities.with_columns(nlpPipelineTrack=pl.lit('symbol')), 'CD')


def acronym_key(label: pl.Expr) -> pl.Expr:
    """The label lowercased, without anything that is not a letter or a digit."""
    return label.str.to_lowercase().str.replace_all(r'[^\p{L}\p{N}]', '')


def is_acronym_label(label: pl.Expr, max_length: int = ACRONYM_MAX_LENGTH) -> pl.Expr:
    """Whether the trimmed label has no whitespace and `1` to `max_length` letters or digits."""
    trimmed = label.str.strip_chars()
    return ~trimmed.str.contains(r'\s') & acronym_key(trimmed).str.len_chars().is_between(1, max_length)


def read_acronym_allowlist() -> pl.DataFrame:
    """The (`acronym`, `diseaseId`) pairs that are not flagged, `acronym` as `acronym_key` gives it."""
    return pl.read_csv(ACRONYM_ALLOWLIST, separator='\t', schema={'acronym': pl.String, 'diseaseId': pl.String})


def resolve_acronym_allowlist(allowlist: pl.DataFrame, disease: pl.DataFrame) -> pl.DataFrame:
    """The allowlist with each `diseaseId` resolved to the one disease-index id it names, obsolete ids included.

    Entries whose id resolves to no disease, or to several, are logged and left out.
    """
    resolved = allowlist.with_columns(
        entityIdToJoin=pl.col('diseaseId').str.to_lowercase().str.replace_all(':', '_', literal=True)
    ).join(_remapped_ids(disease), on='entityIdToJoin', how='left', maintain_order='left')
    for acronym, disease_id in resolved.filter(pl.col('entityId').is_null()).select('acronym', 'diseaseId').rows():
        logger.warning(f'acronym allowlist entry {acronym} {disease_id} names no single disease; ignored')
    return resolved.filter(pl.col('entityId').is_not_null()).select('acronym', pl.col('entityId').alias('diseaseId'))


def packaged_acronym_allowlist(disease: pl.DataFrame) -> pl.DataFrame:
    """The packaged allowlist, resolved against `disease`."""
    return resolve_acronym_allowlist(read_acronym_allowlist(), disease)


def build_lut(raw: list[pl.DataFrame], *, acronym_allowlist: pl.DataFrame | None = None) -> pl.DataFrame:
    """Each normalised label or id with the ids of its top-scored rows, flagging acronym-only disease mappings.

    `acronym_allowlist` holds (`acronym`, `diseaseId`) pairs that are not flagged as `isAcronym` but as
    `isAllowlistedAcronym`; none when not given.
    """
    key = list(ENTITY_LUT_KEY)
    if acronym_allowlist is None:
        acronym_allowlist = pl.DataFrame(schema={'acronym': pl.String, 'diseaseId': pl.String})
    listed = acronym_allowlist.select(
        pl.col('acronym').alias('acronymKey'), pl.col('diseaseId').alias('entityId'), pl.lit(True).alias('listed')
    ).unique()
    disease_symbol = (
        (pl.col('entityType') == 'DS') & (pl.col('entityKind') == 'label') & (pl.col('nlpPipelineTrack') == 'symbol')
    )
    singular = drop_plural_s(pl.col('entityLabel'))
    lut = pl.concat(frame.select(RAW_ENTITY_LUT.names()) for frame in raw).with_columns(
        # a label that lost its plural s only fills a key no unchanged label holds
        pluralRank=(disease_symbol & (singular != pl.col('entityLabel'))).cast(pl.Int8),
        entityLabel=pl.when(disease_symbol).then(singular).otherwise(pl.col('entityLabel')),
    )
    normalised = (
        lut
        .select('entityLabel', 'nlpPipelineTrack')
        .unique()
        .with_columns(
            entityLabelNormalised=pl.map_batches(
                ['entityLabel', 'nlpPipelineTrack'], lambda series: normalise_batch(*series), return_dtype=pl.String
            )
        )
    )
    score = pl.col('entityScore')
    label_sources = [source for *_, source in DISEASE_LABELS]
    row_acronym_shaped = (
        (pl.col('entityType') == 'DS')
        & (pl.col('entityKind') == 'label')
        & pl.col('entitySource').is_in(label_sources)
        & is_acronym_label(pl.col('entityLabel'))
    )
    row_listed = pl.col('listed').is_not_null()
    return (
        lut
        .join(normalised, on=['entityLabel', 'nlpPipelineTrack'], how='inner')
        .filter(pl.col('entityLabelNormalised').str.len_chars() > 0)
        .filter(pl.col('pluralRank') == pl.col('pluralRank').min().over(key))
        # rank 1 of dense_rank by score desc; nulls rank last
        .filter(score.eq_missing(score.max().over(key)))
        .with_columns(acronymKey=acronym_key(pl.col('entityLabel')))
        .join(listed, on=['acronymKey', 'entityId'], how='left')
        .with_columns(
            isAcronym=(row_acronym_shaped & ~row_listed).all().over([*key, 'entityId']),
            isAllowlistedAcronym=(row_acronym_shaped & row_listed).all().over([*key, 'entityId']),
        )
        .group_by(key)
        .agg(
            pl
            .struct('entityId', 'entitySource', 'isAcronym', 'isAllowlistedAcronym')
            .unique()
            .sort()
            .alias('entityIds')
        )
        .select(pl.col(name).cast(dtype) for name, dtype in ENTITY_LUT.items())
        .sort(key)
    )
