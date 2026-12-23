"""Resolve labels and ids against an OnToma lookup table.

Started as a port of `OnToma.map_entities`. The lookup tables are built by `pts.transformers.ontoma_lut`;
the query side must normalise exactly as they were -- see `pts.transformers.utils.disease_mapping.normalise`.
With `include_entity_source` the ids come out as `{entityId, entitySource, isAcronym, isAllowlistedAcronym}`
structs, the flags read from the lookup table; `non_acronym_ids` drops the flagged ones.

* **Identical input rows collapse into one.**
* **Each label is tried in two spellings**, translated with and without accented letters, and
  the identifiers found for either are merged.
* **A disease label that finds nothing is retried** in American spelling and without bracketed single
  tokens, unless `spelling_variants` is off. Not an OnToma behaviour.
* **No identifier means null, not an empty list.**
* The identifier lists are sorted, and rows keep their input order.
* **A label's NLP pipeline track is decided on the trimmed label**, here and in the lookup tables, so
  a label padded with spaces, such as ' ALS ', takes the track of its trimmed form.
* Input columns are never touched. Working columns carry a random prefix that no input column has,
  and are dropped before returning; only an output column already in the input is refused.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Literal

import polars as pl
import polars.selectors as cs
from loguru import logger

from pts.schemas.ontoma_lut import ENTITY_LUT
from pts.transformers.utils.dataset import scan_dataset
from pts.transformers.utils.disease_mapping.normalise import normalise_batch
from pts.transformers.utils.disease_mapping.query import (
    alternative_translations,
    clean_disease_label,
    determine_track,
    format_identifier,
    spelling_variant,
)
from pts.transformers.utils.spark_strings import spark_trim

EntityKind = Literal['label', 'id']

#: Column of the normalised label, in the lookup table and in the output when it is asked for.
NORMALISED_COLUMN = 'entityLabelNormalised'


def temporary_prefix(columns: list[str]) -> str:
    """A random column name prefix no column in `columns` starts with, for working columns."""
    while any(column.startswith(prefix := f'__{uuid.uuid4().hex[:8]}_') for column in columns):
        pass
    return prefix


@dataclass(frozen=True)
class _Working:
    """Names of the working columns of one `map_entities` call, all under one random prefix."""

    prefix: str
    entity: str
    type: str
    label: str
    track: str
    normalised: str
    ids: str
    priority: str

    @classmethod
    def under(cls, prefix: str) -> _Working:
        names = ('entity', 'type', 'label', 'track', 'normalised', 'ids', 'priority')
        return cls(prefix, *(f'{prefix}{name}' for name in names))


def read_entity_lut(path: str) -> pl.LazyFrame:
    """Read a lookup table OnToma wrote (`ReadyEntityLUT`), as written by its `cache_dir`."""
    lut = scan_dataset(path).select('entityKind', 'entityType', NORMALISED_COLUMN, 'entityIds')
    dtype = lut.collect_schema()['entityIds']
    if dtype != ENTITY_LUT['entityIds']:
        raise ValueError(f'lookup table {path} has entityIds {dtype}, expected {ENTITY_LUT["entityIds"]}')
    return lut


def non_acronym_ids(structs: pl.Expr) -> pl.Expr:
    """Sorted unique `entityId`s of a list of mapping structs whose `isAcronym` is not true; null when none."""
    ids = (
        structs.list
        .eval(
            pl.element().filter(pl.element().struct.field('isAcronym').fill_null(False).not_()).struct.field('entityId')
        )
        .list.unique()
        .list.sort()
    )
    return pl.when(ids.list.len() > 0).then(ids)


def _query_labels(query: pl.LazyFrame, w: _Working) -> pl.LazyFrame:
    """`OnToma._extract_query_entity_labels`."""
    entity = pl.col(w.entity)
    entity_type = pl.col(w.type)
    return (
        query
        .with_columns(
            alternative_translations(spark_trim(entity)).alias(w.label),
            # decided on the trimmed label, before translating or cleaning
            pl
            .when(entity_type == 'CD')
            .then(pl.lit('symbol'))
            .otherwise(determine_track(spark_trim(entity)))
            .alias(w.track),
        )
        .explode(w.label)
        .with_columns(
            pl
            .when(entity_type == 'DS')
            .then(clean_disease_label(pl.col(w.label)))
            .otherwise(pl.col(w.label))
            .alias(w.label),
        )
    )


def _query_ids(query: pl.LazyFrame, w: _Working) -> pl.LazyFrame:
    """`OnToma._extract_query_entity_ids`."""
    return query.with_columns(
        format_identifier(spark_trim(pl.col(w.entity)).str.to_uppercase()).alias(w.label),
        pl.lit('symbol').alias(w.track),
    )


def _normalise_query(query: pl.LazyFrame, w: _Working) -> pl.LazyFrame:
    """`OnToma._normalise_entities`: normalise each distinct label once and join the result back.

    The join is an equi-join as in OnToma, so a null label stays unnormalised.
    """
    distinct = (
        query
        .select(w.label, w.track)
        .unique()
        .with_columns(
            pl.map_batches([w.label, w.track], lambda series: normalise_batch(*series), return_dtype=pl.String).alias(
                w.normalised
            ),
        )
    )
    return query.join(distinct, on=[w.label, w.track], how='left')


def map_entities(
    lf: pl.LazyFrame,
    lut: pl.LazyFrame,
    result_col_name: str,
    entity_col_name: str,
    entity_kind: EntityKind,
    type_col_name: str | None = None,
    type_col: pl.Expr | None = None,
    *,
    include_normalised_entities: bool = False,
    include_entity_source: bool = False,
    spelling_variants: bool = True,
) -> pl.LazyFrame:
    """Map the labels or ids in a column to entity identifiers, as `OnToma.map_entities` does.

    Args:
        lf: Frame holding the entities to map.
        lut: Lookup table, as `read_entity_lut` returns it.
        result_col_name: Name of the column added for the identifiers found.
        entity_col_name: Column holding the label or id to map.
        entity_kind: `label` or `id`; only lookup table rows of that kind are matched.
        type_col_name: Column holding each entity's type (`DS`, `CD`, `GP`, ...).
        type_col: Expression giving the type instead, e.g. `pl.lit('DS')`; it is not kept.
        include_normalised_entities: Also output the normalised label, one row per distinct
            normalised label of an input row.
        include_entity_source: Output the lookup table's `entityIds` structs rather than bare ids.
        spelling_variants: For a disease label that finds nothing, also try it in American spelling
            and without bracketed single tokens (`spelling_variant`). Not an OnToma behaviour.

    Returns:
        The input, untouched, with the identifiers found added as a list column, null when there
        are none. Identical input rows come out once.

    Raises:
        ValueError: When not exactly one of `type_col_name` and `type_col` is given, the kind is
            unknown, or an output column is already in the input.
    """
    if type_col_name is not None and type_col is None:
        entity_type = pl.col(type_col_name)
    elif type_col is not None and type_col_name is None:
        entity_type = type_col
    else:
        raise ValueError("Exactly one of 'type_col_name' or 'type_col' must be provided.")
    if entity_kind not in {'label', 'id'}:
        raise ValueError(f"entity_kind must be 'label' or 'id', not {entity_kind!r}")

    columns = lf.collect_schema().names()
    output_columns = [result_col_name, *([NORMALISED_COLUMN] if include_normalised_entities else [])]
    if clashing := set(output_columns) & set(columns):
        raise ValueError(f'output columns already present in the input: {sorted(clashing)}')

    w = _Working.under(temporary_prefix(columns))
    keyed = lf.with_columns(pl.col(entity_col_name).alias(w.entity), entity_type.alias(w.type))
    keys = [w.entity, w.type]
    query = keyed.select(keys).unique()
    query = _query_labels(query, w) if entity_kind == 'label' else _query_ids(query, w)
    query = query.with_columns(pl.lit(0).alias(w.priority))
    if spelling_variants and entity_kind == 'label':
        variant = spelling_variant(pl.col(w.label))
        query = pl.concat([
            query,
            query.filter((pl.col(w.type) == 'DS') & (variant != pl.col(w.label))).with_columns(
                variant.alias(w.label), pl.lit(1).alias(w.priority)
            ),
        ])

    lut = lut.filter(pl.col('entityKind') == entity_kind).select(
        pl.col(NORMALISED_COLUMN).alias(w.normalised),
        pl.col('entityType').alias(w.type),
        pl.col('entityIds').alias(w.ids),
    )
    mapped = _normalise_query(query, w).join(lut, on=[w.normalised, w.type], how='left')
    # a variant is only used when no label of a higher priority found anything
    best = pl.when(pl.col(w.ids).is_not_null()).then(pl.col(w.priority)).min().over(keys)
    mapped = mapped.filter((pl.col(w.priority) == best) | (best.is_null() & (pl.col(w.priority) == 0)))

    ids = pl.col(w.ids)
    if not include_entity_source:
        ids = ids.list.eval(pl.element().struct.field('entityId'))
    found = (
        mapped
        .group_by(*keys, *([w.normalised] if include_normalised_entities else []))
        .agg(ids.list.explode(keep_nulls=False, empty_as_null=False).unique().sort().alias(result_col_name))
        .with_columns(
            pl.when(pl.col(result_col_name).list.len() > 0).then(pl.col(result_col_name)).alias(result_col_name)
        )
        .rename({w.normalised: NORMALISED_COLUMN}, strict=False)
    )
    return (
        keyed
        .join(found, on=keys, how='left', nulls_equal=True, maintain_order='left')
        # leaves the input columns, then the normalised label when asked for, then the result
        .drop(cs.starts_with(w.prefix))
        .unique(maintain_order=True)
    )


#: How many of the pairs resolved by label `resolve_disease_id` logs.
LOGGED_LABEL_MATCHES = 10


def resolve_disease_id(
    lf: pl.LazyFrame,
    id_lut: pl.LazyFrame,
    label_lut: pl.LazyFrame,
    result_col_name: str,
    id_col_name: str,
    label_col_name: str,
) -> pl.LazyFrame:
    """Resolve a source's disease id, with its label, to the one disease it names.

    The id is mapped with the id lookup table, which also knows obsolete ids and cross-references and
    takes either `:` or `_` as separator. Only an id that finds nothing falls back to the label, mapped
    with the label lookup table, acronym-only matches dropped. The result is kept when it names exactly
    one disease, and is null otherwise. Unlike `map_entities`, rows are never collapsed. The distinct ids
    and labels are mapped at once, not lazily, and those resolved by label are logged.

    Args:
        lf: Frame holding the disease ids and labels.
        id_lut: Disease id lookup table, as `read_entity_lut` returns it.
        label_lut: Disease label lookup table, as `read_entity_lut` returns it.
        result_col_name: Column for the resolved id; replaced in place when already present, e.g. the id column.
        id_col_name: Column holding the source's disease id.
        label_col_name: Column holding the source's disease label.

    Returns:
        `lf` with the resolved id.
    """
    w = temporary_prefix(lf.collect_schema().names())
    names = ('id', 'label', 'by_id', 'by_label', 'result', 'from_label')
    entity_id, entity_label, by_id, by_label, result, from_label = (f'{w}{name}' for name in names)
    keyed = lf.with_columns(pl.col(id_col_name).alias(entity_id), pl.col(label_col_name).alias(entity_label))
    pairs = keyed.select(entity_id, entity_label).unique()
    pairs = map_entities(pairs, id_lut, by_id, entity_id, 'id', type_col=pl.lit('DS'))
    pairs = map_entities(
        pairs, label_lut, by_label, entity_label, 'label', type_col=pl.lit('DS'), include_entity_source=True
    )
    ids = pl.coalesce(pl.col(by_id), non_acronym_ids(pl.col(by_label)))
    resolved = pairs.select(
        entity_id,
        entity_label,
        pl.when(ids.list.len() == 1).then(ids.list.first()).alias(result),
        pl.col(by_id).is_null().alias(from_label),
    ).collect()
    by_label_only = resolved.filter(pl.col(from_label) & pl.col(result).is_not_null()).sort(entity_id, entity_label)
    examples = '; '.join(
        f'{source_id} {label!r} -> {disease_id}'
        for source_id, label, disease_id, _ in by_label_only.head(LOGGED_LABEL_MATCHES).iter_rows()
    )
    summary = f'{result_col_name}: {by_label_only.height} of {resolved.height} id and label pairs resolved by label'
    logger.info(f'{summary}, e.g. {examples}' if examples else summary)
    return (
        keyed
        .join(
            resolved.lazy().drop(from_label),
            on=[entity_id, entity_label],
            how='left',
            nulls_equal=True,
            maintain_order='left',
        )
        .with_columns(pl.col(result).alias(result_col_name))
        .drop(cs.starts_with(w))
    )
