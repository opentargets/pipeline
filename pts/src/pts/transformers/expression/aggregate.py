"""Aggregate unaggregated baseline expression into quartiles, distribution, and specificity."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import polars as pl
from loguru import logger
from otter.config.model import Config
from otter.storage.synchronous.handle import StorageHandle

from pts.schemas.baseline_expression import PARQUET_COMPRESSION
from pts.transformers.expression.parquet_utils import ordered_gene_disjoint_parts
from pts.transformers.utils.dataset import check_destinations_absent, list_parts, write_dataset


def _load_cellex_esmu(cellex_path: str, biosample_type: str) -> tuple[pl.DataFrame, list[str], str | None]:
    with StorageHandle(cellex_path).open('rb') as f:
        wide = pl.read_csv(f, infer_schema_length=None)
    gene_col = wide.columns[0]
    biosample_cols = wide.columns[1:]

    if biosample_type == 'tissue':
        target_col = 'tissueBiosampleId'
        temp_col: str | None = None
        join_cols = ['targetId', target_col]
    elif biosample_type == 'celltype':
        target_col = 'celltypeBiosampleId'
        temp_col = None
        join_cols = ['targetId', target_col]
    elif biosample_type == 'both':
        target_col = 'celltypeBiosampleId__tissueBiosampleId'
        temp_col = target_col
        join_cols = ['targetId', target_col]
    else:
        raise ValueError("biosample_type must be 'tissue', 'celltype' or 'both'")

    long_df = (
        wide
        .unpivot(on=biosample_cols, index=gene_col, variable_name=target_col, value_name='specificity_score')
        .rename({gene_col: 'targetId'})
        .with_columns(pl.col('specificity_score').cast(pl.Float64))
        .filter(pl.col('specificity_score').is_not_null())
    )
    return long_df, join_cols, temp_col


def _groupby_cols(schema: Mapping[str, Any]) -> list[str]:
    cols = ['targetId', 'datasourceId', 'datatypeId', 'unit']
    if 'targetFromSourceId' in schema:
        cols.append('targetFromSourceId')
    if 'tissueBiosampleId' in schema:
        cols.extend(['tissueBiosampleId', 'tissueBiosampleFromSource'])
    if 'celltypeBiosampleId' in schema:
        cols.extend(['celltypeBiosampleId', 'celltypeBiosampleFromSource'])
    return cols


def _aggregate_frame(
    frame: pl.LazyFrame,
    groupby_cols: list[str],
    cellex_df: pl.DataFrame | None,
    join_cols: list[str] | None,
    temp_col: str | None,
) -> pl.LazyFrame:
    agg = (
        frame
        .with_columns(pl.col('expression').cast(pl.Float64))
        .group_by(groupby_cols)
        .agg(
            pl.col('expression').min().alias('min'),
            pl.col('expression').quantile(0.25).alias('q1'),
            pl.col('expression').median().alias('median'),
            pl.col('expression').quantile(0.75).alias('q3'),
            pl.col('expression').max().alias('max'),
        )
        .with_columns(
            ((pl.col('median') > 0.5).fill_null(False).sum() / pl.len())
            .over(['targetId', 'datasourceId', 'datatypeId', 'unit'])
            .alias('distribution_score')
        )
    )
    if cellex_df is not None and join_cols is not None:
        if temp_col is not None:
            agg = agg.with_columns(
                pl.concat_str(['celltypeBiosampleId', 'tissueBiosampleId'], separator='__').alias(temp_col)
            )
        agg = agg.join(cellex_df.lazy(), on=join_cols, how='left')
        if temp_col is not None:
            agg = agg.drop(temp_col)
    return agg


def aggregate(
    source: dict[str, str],
    destination: str,
    _settings: dict[str, Any] | None = None,
    _config: Config | None = None,
) -> None:
    """Aggregate donor-level baseline expression into quartiles, distribution, and specificity scores."""
    expression_dir = source['expression_data']
    parts = list_parts(expression_dir, '*.parquet')
    schema = pl.read_parquet_schema(parts[0])
    groupby_cols = _groupby_cols(schema)

    cellex_df: pl.DataFrame | None = None
    join_cols: list[str] | None = None
    temp_col: str | None = None
    if source.get('tissue_cellex'):
        cellex_df, join_cols, temp_col = _load_cellex_esmu(source['tissue_cellex'], 'tissue')
    elif source.get('celltype_cellex'):
        cellex_df, join_cols, temp_col = _load_cellex_esmu(source['celltype_cellex'], 'celltype')
    elif source.get('tissue_celltype_cellex'):
        cellex_df, join_cols, temp_col = _load_cellex_esmu(source['tissue_celltype_cellex'], 'both')

    out_dir = f'{destination.rstrip("/")}/parquet'
    disjoint_parts = ordered_gene_disjoint_parts(parts, key_col='targetId')

    if disjoint_parts is not None and len(disjoint_parts) > 1:
        check_destinations_absent([out_dir])
        logger.info(f'Aggregating {len(disjoint_parts)} gene-disjoint parts into {out_dir}')
        for idx, part_path in enumerate(disjoint_parts):
            part_agg = _aggregate_frame(
                pl.scan_parquet(part_path),
                groupby_cols,
                cellex_df,
                join_cols,
                temp_col,
            ).collect()
            part_out = f'{out_dir}/part-{idx:05d}.parquet'
            with StorageHandle(part_out).open('wb') as out_f:
                part_agg.write_parquet(out_f, compression=PARQUET_COMPRESSION)
        return

    logger.info(f'Aggregating {expression_dir} into {out_dir}')
    agg_lf = _aggregate_frame(pl.scan_parquet(parts), groupby_cols, cellex_df, join_cols, temp_col)
    write_dataset(agg_lf, out_dir)
