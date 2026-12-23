"""Drug warnings as produced by ChEMBL.

Drug warnings are manually curated by ChEMBL according to the methodology outlined
in https://pubs.acs.org/doi/pdf/10.1021/acs.chemrestox.0c00296
"""

from pathlib import Path
from typing import Any

import polars as pl
from loguru import logger
from ot_datamodels.outputs.drug_warning import DrugWarning
from otter.config.model import Config

from pts.postgres import read_dump_tables
from pts.schemas.dataset.conform import conform
from pts.task_outputs import writes
from pts.transformers.utils import OBSOLETE_ID_COLUMNS, add_parent_chembl_ids, obsolete_id_map
from pts.transformers.utils.dataset import scan_dataset, write_dataset
from pts.transformers.utils.disease_mapping import read_entity_lut, resolve_disease_id

SCHEMA_NAME = 'public'

TABLES = {
    'drug_warning': [
        'warning_id',
        'molregno',
        'warning_type',
        'warning_class',
        'warning_country',
        'warning_description',
        'warning_year',
        'efo_term',
        'efo_id',
        'efo_id_for_warning_class',
    ],
    'warning_refs': ['warnref_id', 'warning_id', 'ref_type', 'ref_id', 'ref_url'],
    'molecule_dictionary': ['molregno', 'chembl_id'],
    'molecule_hierarchy': ['molregno', 'parent_molregno'],
}

ORDER_BY = {
    'drug_warning': ['warning_id'],
    'warning_refs': ['warnref_id'],
}
"""Reads collected into published arrays, which must not come back in plan order."""


@writes(DrugWarning)
def drug_warning(
    source: dict[str, Path],
    destination: Path,
    _settings: dict[str, Any],
    config: Config,
) -> None:
    """Transform ChEMBL drug warnings into the Open Targets format.

    Args:
        source: Dictionary with paths to:
            - chembl: Path to the ChEMBL ``pg_dump`` archive.
            - chembl_molecule: (optional) Path to the ChEMBL molecule intermediate, whose
              retired ids are resolved to the molecules they were merged into.
            - ontoma_disease_id_lut, ontoma_disease_label_lut: OnToma disease lookup tables, to
              resolve the warnings' disease ids, see :func:`resolve_warning_diseases`.
        destination: Path to write the output parquet file.
        _settings: Custom settings (not used).
        config: Config object, for ``work_path``.
    """
    logger.info(f'Restoring {list(TABLES)} from {source["chembl"]}')
    # scratch_root is not optional in production: the restore stages the archive,
    # the extracted dump and the whole pgdata directory into it, several gigabytes
    # of it. On the pipeline VM `work_path` is the dedicated work disk; the
    # container root filesystem and /tmp, where tempfile would otherwise put this,
    # are on a much smaller boot disk that it would fill.
    tables = read_dump_tables(
        str(source['chembl']), TABLES, schema_name=SCHEMA_NAME, order_by=ORDER_BY, scratch_root=config.work_path
    )

    obsolete = None
    if source.get('chembl_molecule') is not None:
        obsolete = obsolete_id_map(scan_dataset(str(source['chembl_molecule'])).select(OBSOLETE_ID_COLUMNS))

    logger.info('Preparing drug warnings')
    output_df = process_drug_warnings(
        tables['drug_warning'],
        tables['warning_refs'],
        tables['molecule_dictionary'],
        tables['molecule_hierarchy'],
        obsolete,
    )

    logger.info('resolve warning disease ids with the ontoma lookup tables')
    output_df = resolve_warning_diseases(
        output_df,
        read_entity_lut(str(source['ontoma_disease_id_lut'])),
        read_entity_lut(str(source['ontoma_disease_label_lut'])),
    )

    logger.info('deduplicate warnings that resolve to the same drug')
    output_df = _deduplicate_warnings(output_df)

    logger.info(f'Writing drug warnings to {destination}')
    write_dataset(conform(output_df, DrugWarning), str(destination))


def process_drug_warnings(
    warnings: pl.DataFrame,
    refs: pl.DataFrame,
    molecules: pl.DataFrame,
    hierarchy: pl.DataFrame,
    obsolete: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Build drug warnings by joining raw ChEMBL tables.

    Args:
        warnings: Raw ChEMBL drug_warning table.
        refs: Raw ChEMBL warning_refs table.
        molecules: Raw ChEMBL molecule_dictionary table.
        hierarchy: Raw ChEMBL molecule_hierarchy table.
        obsolete: (optional) Retired molecule ids and the ids they were merged into, from
            :func:`pts.transformers.utils.obsolete_id_map`.

    Returns:
        One row per warning_id, in the Open Targets output format.
    """
    ids = add_parent_chembl_ids(warnings, molecules, hierarchy, key='warning_id', obsolete=obsolete)
    references = _aggregate_references(refs)

    return (
        warnings
        .join(ids, on='warning_id', how='left', maintain_order='left')
        .join(references, on='warning_id', how='left', maintain_order='left')
        .with_columns(pl.col('references').fill_null([]))
        .select(
            'chemblIds',
            pl.col('warning_class').alias('toxicityClass'),
            pl.col('warning_country').alias('country'),
            pl.col('warning_description').alias('description'),
            pl.col('warning_id').alias('id'),
            'references',
            pl.col('warning_type').alias('warningType'),
            pl.col('warning_year').alias('year'),
            pl.col('efo_term').alias('efoTerm'),
            pl.col('efo_id').alias('efoIdFromSource'),
            pl.col('efo_id_for_warning_class').alias('efoIdForWarningClassFromSource'),
        )
    )


def resolve_warning_diseases(warnings: pl.DataFrame, id_lut: pl.LazyFrame, label_lut: pl.LazyFrame) -> pl.DataFrame:
    """The warnings with their disease ids resolved to diseases of the disease index.

    ChEMBL writes them with `:` and has obsolete and non-EFO terms among them. `efoId`, added after
    `efoIdFromSource`, is that id resolved with `efoTerm`; `efoIdForWarningClass`, added after
    `efoIdForWarningClassFromSource`, is that id resolved with `toxicityClass`. Both by
    :func:`resolve_disease_id`: an id that does not resolve to exactly one disease is null, and the
    warning is kept.
    """
    resolved = resolve_disease_id(warnings.lazy(), id_lut, label_lut, 'efoId', 'efoIdFromSource', 'efoTerm')
    resolved = resolve_disease_id(
        resolved, id_lut, label_lut, 'efoIdForWarningClass', 'efoIdForWarningClassFromSource', 'toxicityClass'
    )
    added = {'efoIdFromSource': 'efoId', 'efoIdForWarningClassFromSource': 'efoIdForWarningClass'}
    columns = [name for column in warnings.columns for name in (column, added.get(column)) if name]
    result = resolved.select(columns).collect()
    # source ids with no resolved id; rows keep their order, and a null source id can resolve by its label
    unresolved = {
        column: (warnings[source].is_not_null() & result[column].is_null()).sum() for source, column in added.items()
    }
    for column, count in unresolved.items():
        logger.info(f'{column}: {count} source ids did not resolve to one disease')
    return result


def _aggregate_references(refs: pl.DataFrame) -> pl.DataFrame:
    """Aggregate warning references into a struct array per warning.

    Args:
        refs: Raw ChEMBL warning_refs table.

    Returns:
        DataFrame with warning_id and references columns.
    """
    return refs.group_by('warning_id', maintain_order=True).agg(
        pl.struct(
            pl.col('ref_id').alias('id'),
            pl.col('ref_type').alias('source'),
            pl.col('ref_url').alias('url'),
        ).alias('references')
    )


def _deduplicate_warnings(df: pl.DataFrame) -> pl.DataFrame:
    """Merge warnings that carry identical information for the same drug.

    ChEMBL propagates the warning for their child/salt molecules in
    ``_metadata.all_molecule_chembl_ids`` to include the parent. When the parent
    has the same warning, these rows carry identical display information and differ only
    by ``chemblIds`` (and the per-molecule ``id``, already dropped). This step avoids the
    duplication on the warning for the parent once the data is exploded
    by ``chemblId`` downstream.

    Group on every display field, union the ``chemblIds`` (so the merged warning
    still reaches every molecule it applied to) and keep the lowest ``id``. ``references``
    stays in the grouping key: two warnings with genuinely different references are not
    duplicates and must not be merged.
    """
    group_cols = [c for c in df.columns if c not in ('id', 'chemblIds')]
    return (
        df
        .group_by(group_cols, maintain_order=True)
        .agg(
            pl.col('id').min().alias('id'),
            pl
            .col('chemblIds')
            .list.explode(keep_nulls=False, empty_as_null=False)
            .unique(maintain_order=True)
            .alias('chemblIds'),
        )
        .select(df.columns)
    )
