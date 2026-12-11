"""DICE harmonise transformer: ingest DICE TPM CSVs into unaggregated Parquet."""

from __future__ import annotations

from typing import Any

import polars as pl
from loguru import logger
from otter.config.model import Config
from otter.storage.synchronous.handle import StorageHandle

from pts.schemas.baseline_expression import UNAGGREGATED_DICE_SCHEMA
from pts.transformers.utils.dataset import write_dataset
from pts.transformers.utils.spark_strings import spark_trim

_REQUIRED_MAPPING_COLS = {'celltype', 'full_name', 'ontology_id'}
_DROP_COLS = ('Transcript_Length(bp)', 'Additional_annotations')


def _prepare_single_csv(path: str) -> tuple[str, pl.DataFrame]:
    filename = path.rsplit('/', 1)[-1]
    celltype = filename.replace('_TPM.csv', '').replace('.csv', '')
    logger.info(f'Reading DICE file {filename}')
    with StorageHandle(path).open('rb') as f:
        df = pl.read_csv(f, null_values=['', 'NA', 'NaN', '<NA>'])

    drop_cols = [c for c in _DROP_COLS if c in df.columns]
    if drop_cols:
        df = df.drop(drop_cols)
    if 'Feature_name' not in df.columns:
        raise ValueError(f"{filename} missing required column 'Feature_name'")

    rename_map = {c: f'{celltype}-{c}' for c in df.columns if c != 'Feature_name' and c.isdigit()}
    if rename_map:
        df = df.rename(rename_map)

    value_cols = [c for c in df.columns if c != 'Feature_name']
    df = df.with_columns(
        spark_trim(pl.col('Feature_name')).str.replace(r'\.\d+$', '').alias('Feature_name'),
        *[pl.col(c).cast(pl.Float64) for c in value_cols],
    )
    # Sum duplicate genes within a file while preserving all-null as null.
    agg_exprs = [
        pl.when(pl.col(c).is_not_null().any()).then(pl.col(c).sum()).otherwise(None).alias(c) for c in value_cols
    ]
    return celltype, df.group_by('Feature_name').agg(agg_exprs)


def harmonise_dice(
    source: dict[str, str],
    destination: dict[str, str],
    _settings: dict[str, Any] | None = None,
    _config: Config | None = None,
) -> None:
    """Ingest DICE TPM CSVs and write unaggregated Parquet to ``<baseline_expression>/parquet``."""
    dice_dir = source['dice_directory'].rstrip('/')
    files = sorted(StorageHandle(dice_dir).glob('*TPM.csv'))
    if not files:
        raise ValueError(f'No *TPM.csv files found in {dice_dir}')

    with StorageHandle(source['mapping_path']).open('rb') as f:
        mapping_df = pl.read_csv(f, separator='\t', infer_schema_length=0)
    missing = _REQUIRED_MAPPING_COLS - set(mapping_df.columns)
    if missing:
        raise ValueError(
            f'Mapping file must contain columns {sorted(_REQUIRED_MAPPING_COLS)}. Missing: {sorted(missing)}'
        )

    mapping = {
        row['celltype']: (row['full_name'], row['ontology_id'])
        for row in mapping_df.select('celltype', 'full_name', 'ontology_id').to_dicts()
    }

    prepared = [_prepare_single_csv(path) for path in files]
    all_genes = sorted({gene for _, df in prepared for gene in df.get_column('Feature_name').to_list()})
    gene_index = pl.DataFrame({'Feature_name': all_genes})

    long_frames: list[pl.LazyFrame] = []
    for celltype, wide_df in prepared:
        value_cols = [c for c in wide_df.columns if c != 'Feature_name']
        if not value_cols:
            continue
        aligned = gene_index.join(wide_df, on='Feature_name', how='left')
        full_name, ontology_id = mapping.get(celltype, (None, None))
        long_df = (
            aligned
            .unpivot(index='Feature_name', variable_name='donorId', value_name='expression')
            .rename({'Feature_name': 'targetId'})
            .with_columns(
                pl.lit(full_name, dtype=pl.String).alias('celltypeBiosampleFromSource'),
                pl.lit(ontology_id, dtype=pl.String).alias('celltypeBiosampleId'),
                pl.lit('TPM', dtype=pl.String).alias('unit'),
                pl.lit('DICE', dtype=pl.String).alias('datasourceId'),
                pl.lit('bulk rna-seq', dtype=pl.String).alias('datatypeId'),
            )
            .select(UNAGGREGATED_DICE_SCHEMA.names())
        )
        long_frames.append(long_df.lazy())

    if not long_frames:
        raise RuntimeError('No sample columns found across DICE CSV files.')

    out_dir = f'{destination["baseline_expression"].rstrip("/")}/parquet'
    logger.info(f'Writing DICE unaggregated parquet to {out_dir}')
    write_dataset(pl.concat(long_frames), out_dir)
