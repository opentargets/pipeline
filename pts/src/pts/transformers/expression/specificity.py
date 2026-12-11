"""Expression specificity transformer using internal fast CELLEX (writes ``esmu.csv.gz``)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import polars as pl
from loguru import logger
from otter.config.model import Config

from pts.transformers.expression.cellex import (
    GroupedExpression,
    _prepare_block,
    anova_pvalues,
    filter_and_score_esmu,
    score_esmu,
    write_esmu_csv_gz,
)
from pts.transformers.expression.parquet_utils import ordered_gene_disjoint_parts
from pts.transformers.utils.dataset import list_parts


def _sample_and_group_exprs(
    biosample: str,
    sample_id_col: str | None,
    schema: Mapping[str, Any],
) -> tuple[pl.Expr, pl.Expr]:
    if biosample in ('celltype', 'tissue'):
        group_col = f'{biosample}BiosampleId'
        group_expr = pl.col(group_col)
        if sample_id_col and sample_id_col in schema:
            sample_expr = pl.col(sample_id_col)
        else:
            sample_expr = pl.concat_str(['donorId', group_col], separator='__')
        return sample_expr, group_expr

    if biosample in ('tissuecelltype', 'both'):
        group_expr = pl.concat_str(['celltypeBiosampleId', 'tissueBiosampleId'], separator='__')
        if sample_id_col and sample_id_col in schema:
            sample_expr = pl.col(sample_id_col)
        else:
            sample_expr = pl.concat_str(['donorId', 'celltypeBiosampleId', 'tissueBiosampleId'], separator='__')
        return sample_expr, group_expr

    raise ValueError(f'Invalid biosample: {biosample!r}. Must be "celltype", "tissue", or "tissuecelltype".')


def _process_gene_batch(
    batch_df: pl.DataFrame,
    sorted_samples: np.ndarray,
    codes: np.ndarray,
    permuted_codes: np.ndarray,
    n_groups: int,
    *,
    log_transform: bool,
    do_anova: bool,
    sample_batch_size: int = 2048,
) -> tuple[list[str], GroupedExpression, GroupedExpression]:
    genes = sorted(batch_df.get_column('_targetId').unique().to_list())
    gene_arr = np.asarray(genes, dtype=object)
    n_genes = len(genes)
    n_samples = len(sorted_samples)

    g_idx = np.searchsorted(gene_arr, batch_df.get_column('_targetId').to_numpy())
    s_idx = np.searchsorted(sorted_samples, batch_df.get_column('_sample').to_numpy())
    expr_vals = batch_df.get_column('_expression').to_numpy()

    mat = np.zeros((n_samples, n_genes), dtype=np.float64)
    mat[s_idx, g_idx] = expr_vals

    obs = GroupedExpression(n_groups, n_genes)
    null = GroupedExpression(n_groups, n_genes)
    for start in range(0, n_samples, sample_batch_size):
        end = min(start + sample_batch_size, n_samples)
        block, stored_rows = _prepare_block(mat[start:end], log_transform=log_transform)
        obs.update(block, codes[start:end], stored_rows)
        null.update(block, permuted_codes[start:end], stored_rows)

    keep = obs.detected.any(axis=0)
    if do_anova:
        keep &= anova_pvalues(obs) < 1e-5

    obs.select_genes(keep)
    null.select_genes(keep)
    kept_genes = [g for g, flag in zip(genes, keep, strict=True) if flag]
    return kept_genes, obs, null


def specificity(
    source: str,
    destination: str,
    settings: dict[str, Any] | None = None,
    _config: Config | None = None,
) -> None:
    """Compute CELLEX expression specificity and write ``<destination>/cellex/esmu.csv.gz``."""
    settings = settings or {}
    specificity_method = settings.get('specificity_method', 'cellex')
    if specificity_method != 'cellex':
        raise ValueError(f"Specificity method '{specificity_method}' not supported.")

    biosample = settings['biosample']
    mode = settings.get('mode', 'parquet')
    if mode != 'parquet':
        raise ValueError(f'Unsupported specificity mode {mode!r}; expected "parquet".')

    sample_id_col = settings.get('sample_id')
    log_transform = bool(settings.get('log_transform', True))
    do_anova = bool(settings.get('do_anova', True))
    nsi_workers = settings.get('nsi_workers')
    gene_batch_size = int(settings.get('gene_batch_size', 2000))

    parquet_dir = f'{source.rstrip("/")}/parquet'
    parts = list_parts(parquet_dir, '*.parquet')
    schema = pl.read_parquet_schema(parts[0])
    sample_expr, group_expr = _sample_and_group_exprs(biosample, sample_id_col, schema)

    # Discover sample-to-group mapping in deterministic sorted sampleId order.
    sample_meta = (
        pl
        .scan_parquet(parts)
        .select(sample_expr.alias('_sample'), group_expr.alias('_group'))
        .drop_nulls(['_sample', '_group'])
        .unique(subset=['_sample'], keep='first')
        .sort('_sample')
        .collect()
    )
    sorted_samples = sample_meta.get_column('_sample').to_numpy()
    sample_groups = sample_meta.get_column('_group').to_list()
    unique_groups = sorted(set(sample_groups))
    group_to_code = {g: i for i, g in enumerate(unique_groups)}
    codes = np.array([group_to_code[g] for g in sample_groups], dtype=np.int64)
    permuted_codes = np.random.RandomState(1).permutation(codes)
    n_groups = len(unique_groups)

    if do_anova and (n_groups < 2 or n_groups == len(codes)):
        raise ValueError('ESMU needs at least two groups and within-group replication for DET.')

    select_exprs = [
        pl.col('targetId').alias('_targetId'),
        sample_expr.alias('_sample'),
        pl.col('expression').cast(pl.Float64).fill_null(0.0).alias('_expression'),
    ]

    disjoint_parts = ordered_gene_disjoint_parts(parts, key_col='targetId')
    kept_genes_all: list[str] = []
    obs_parts: list[GroupedExpression] = []
    null_parts: list[GroupedExpression] = []

    if disjoint_parts is not None:
        logger.info(f'Streaming {len(disjoint_parts)} gene-disjoint parts for CELLEX ({biosample})')
        for idx, part_path in enumerate(disjoint_parts, 1):
            batch_df = pl.scan_parquet(part_path).select(select_exprs).drop_nulls(['_targetId', '_sample']).collect()
            if batch_df.is_empty():
                continue
            kept_g, obs_b, null_b = _process_gene_batch(
                batch_df,
                sorted_samples,
                codes,
                permuted_codes,
                n_groups,
                log_transform=log_transform,
                do_anova=do_anova,
            )
            if kept_g:
                kept_genes_all.extend(kept_g)
                obs_parts.append(obs_b)
                null_parts.append(null_b)
            logger.debug(f'Processed CELLEX part {idx}/{len(disjoint_parts)} ({len(kept_g)} genes kept)')

        if not kept_genes_all:
            raise ValueError('No genes remain after filtering. Check expression and the ANOVA setting.')
        obs = GroupedExpression.concat_genes(obs_parts)
        null = GroupedExpression.concat_genes(null_parts)
        esmu = score_esmu(obs, null, nsi_workers=nsi_workers).T
    else:
        logger.info(f'Streaming {len(parts)} parts in batches of {gene_batch_size} genes for CELLEX ({biosample})')
        all_genes = sorted(
            pl.scan_parquet(parts).select('targetId').drop_nulls().unique().collect().get_column('targetId').to_list()
        )
        for start in range(0, len(all_genes), gene_batch_size):
            batch_genes = all_genes[start : start + gene_batch_size]
            batch_df = (
                pl
                .scan_parquet(parts)
                .filter(pl.col('targetId').is_in(batch_genes))
                .select(select_exprs)
                .drop_nulls(['_sample'])
                .collect()
            )
            if batch_df.is_empty():
                continue
            kept_g, obs_b, null_b = _process_gene_batch(
                batch_df,
                sorted_samples,
                codes,
                permuted_codes,
                n_groups,
                log_transform=log_transform,
                do_anova=do_anova,
            )
            if kept_g:
                kept_genes_all.extend(kept_g)
                obs_parts.append(obs_b)
                null_parts.append(null_b)

        if not kept_genes_all:
            raise ValueError('No genes remain after filtering. Check expression and the ANOVA setting.')
        obs = GroupedExpression.concat_genes(obs_parts)
        null = GroupedExpression.concat_genes(null_parts)
        # Re-run score_esmu on concatenated stats across all batches.
        kept_genes_all, unique_groups, esmu = filter_and_score_esmu(
            obs,
            null,
            kept_genes_all,
            unique_groups,
            remove_non_expressed=False,
            do_anova=False,
            nsi_workers=nsi_workers,
        )

    out_path = f'{destination.rstrip("/")}/cellex/esmu.csv.gz'
    logger.info(f'Writing CELLEX ESMU ({len(kept_genes_all)} genes x {len(unique_groups)} groups) to {out_path}')
    write_esmu_csv_gz(kept_genes_all, unique_groups, esmu, out_path)
