"""Shared `chemblIds` resolution for ChEMBL drug datasets.

Used by both ``drug_warning`` and ``drug_mechanism_of_action``, which each key a
molecule/parent ChEMBL id pair off a different id column but otherwise apply
identical join and dedup logic. Kept here once so the two cannot drift apart:
``chemblIds`` is published by both datasets and has to mean the same thing in each.

Also the resolution of retired molecule ids: ``chembl_molecule`` merges duplicate ChEMBL
records of one substance and lists the retired ids in the survivor's ``obsoleteIds``.
Steps that read ChEMBL ids from their own inputs pass them through
:func:`resolve_obsolete_ids`, so records on a retired id reach the survivor.
"""

import polars as pl

Frame = pl.DataFrame | pl.LazyFrame

OBSOLETE_ID_COLUMNS = ['id', 'obsoleteIds', 'crossReferences']
"""The molecule columns :func:`obsolete_id_map` reads."""

UNII_XREF_SOURCE = 'UNII'
"""The `crossReferences` source of a molecule's FDA UNII."""


def obsolete_id_map(molecules: Frame) -> pl.DataFrame:
    """Each retired molecule id (`obsoleteId`) and the `id` of the molecule that now stands for it.

    A retired id is one listed in a molecule's `obsoleteIds`. When `molecules` has
    `crossReferences`, the UNII of a ChEMBL molecule counts too: an INN substance that
    had a record of its own, with its UNII as id, resolves to the ChEMBL molecule once
    ChEMBL has it.

    Args:
        molecules: The ChEMBL molecule intermediate or the drug molecule index, with `id`
            and `obsoleteIds` columns, and optionally `crossReferences`.

    Returns:
        DataFrame with `obsoleteId` and `id` columns, one row per `obsoleteId`.
    """
    lazy = molecules.lazy()
    retired = lazy.select('id', obsoleteId='obsoleteIds').explode('obsoleteId')
    parts = [retired]
    if 'crossReferences' in lazy.collect_schema().names():
        parts.append(
            lazy
            .select('id', x='crossReferences')
            .explode('x')
            .filter(pl.col('x').struct.field('source') == UNII_XREF_SOURCE)
            .select('id', obsoleteId=pl.col('x').struct.field('ids'))
            .explode('obsoleteId')
            .filter(pl.col('obsoleteId') != pl.col('id'))
        )
    return (
        pl
        .concat(parts)
        .drop_nulls('obsoleteId')
        .unique('obsoleteId', keep='first', maintain_order=True)
        .select('obsoleteId', 'id')
        .collect()
    )


def resolve_obsolete_ids(frame: pl.DataFrame, columns: list[str], obsolete: pl.DataFrame) -> pl.DataFrame:
    """Replace retired molecule ids with the id they were merged into.

    A list column keeps its first occurrence of each id, so a list holding both a
    retired id and its survivor holds the survivor once.

    Args:
        frame: Data with molecule ids.
        columns: The id columns to resolve, each a string or a list of strings.
        obsolete: As returned by :func:`obsolete_id_map`.

    Returns:
        `frame` with the ids in `columns` resolved.
    """
    if obsolete.is_empty():
        return frame
    old, new = obsolete['obsoleteId'], obsolete['id']
    schema = frame.schema
    return frame.with_columns(
        pl.col(column).list.eval(pl.element().replace(old, new)).list.unique(maintain_order=True)
        if isinstance(schema[column], pl.List)
        else pl.col(column).replace(old, new)
        for column in columns
    )


def add_parent_chembl_ids(
    rows: pl.DataFrame,
    molecules: pl.DataFrame,
    hierarchy: pl.DataFrame,
    key: str,
    obsolete: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Resolve the deduplicated {molecule, parent molecule} ChEMBL id pair per record.

    A record states one molregno; the published `chemblIds` carries that molecule and
    its parent, deduplicated, so a record attached to a salt is also found under the
    parent drug. A molecule that is its own parent yields a single id.

    Also returns `parentChemblId`, the stable identity of the drug behind a record,
    which `chemblIds` is not: a record on the parent and the same record rolled up from
    a salt carry different `chemblIds`. Callers deduplicating records need it to tell
    "the same drug twice" from "two drugs that look alike". Internal, never published.

    Args:
        rows: Raw ChEMBL table with `key` and `molregno` columns.
        molecules: Raw ChEMBL molecule_dictionary table.
        hierarchy: Raw ChEMBL molecule_hierarchy table.
        key: Name of the id column in `rows` to key the result by
            (e.g. `warning_id` or `mec_id`).
        obsolete: (optional) Retired molecule ids, as returned by
            :func:`obsolete_id_map`; both ids are resolved through it.

    Returns:
        DataFrame with `key`, `chemblIds` and `parentChemblId` columns.
    """
    # `maintain_order='left'` throughout: a polars join makes no promise about row
    # order by default, and the caller's row order is what ends up deciding the
    # element order of published arrays such as `references`.
    parent = hierarchy.join(
        molecules.rename({'chembl_id': 'parent_chembl_id'}),
        left_on='parent_molregno',
        right_on='molregno',
        how='left',
        maintain_order='left',
    ).select('molregno', 'parent_chembl_id')
    ids = (
        rows
        .select(key, 'molregno')
        .join(molecules, on='molregno', how='left', maintain_order='left')
        .join(parent, on='molregno', how='left', maintain_order='left')
        .select(
            key,
            pl
            .concat_list('chembl_id', 'parent_chembl_id')
            .list.drop_nulls()
            .list.unique(maintain_order=True)
            .alias('chemblIds'),
            # coalesce, not `parent_chembl_id`: a molecule missing from the hierarchy
            # would anchor on null, and every such record would then group together.
            pl.coalesce('parent_chembl_id', 'chembl_id').alias('parentChemblId'),
        )
    )
    return ids if obsolete is None else resolve_obsolete_ids(ids, ['chemblIds', 'parentChemblId'], obsolete)
