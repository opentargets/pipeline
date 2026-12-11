"""Internal fast CELLEX expression specificity (ESmu) implementation.

Mirrors the batched sufficient-statistics design of Tobi1kenobi/CELLEX
(commit 44c4d53646) without Pandas DataFrame overhead, supporting both
in-memory matrices and gene-batched streaming.
"""

from __future__ import annotations

import gzip
import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import polars as pl
from loguru import logger
from otter.storage.synchronous.handle import StorageHandle
from scipy import sparse
from scipy.special import fdtrc
from scipy.stats import rankdata

from pts.transformers.utils.dataset import check_destinations_absent

ES_METRICS = ('det', 'ep', 'ges', 'nsi')


class GroupedExpression:
    """Per-group means, sums of squared deviations, and detection counts."""

    def __init__(self, n_groups: int, n_genes: int) -> None:
        self.count = np.zeros((n_groups, 1), dtype=np.int64)
        self.mean = np.zeros((n_groups, n_genes), dtype=np.float64)
        self.m2 = np.zeros_like(self.mean)
        self.detected = np.zeros(self.mean.shape, dtype=np.int64)

    def update(
        self,
        block: np.ndarray | sparse.csr_matrix,
        codes: np.ndarray,
        stored_rows: np.ndarray | None = None,
    ) -> None:
        """Accumulate one batch of samples (rows) across all genes (columns)."""
        active, local_codes, counts = np.unique(codes, return_inverse=True, return_counts=True)
        counts_col = counts[:, None]
        shape = (active.size, block.shape[1])
        if stored_rows is None:
            if not isinstance(block, np.ndarray):
                raise TypeError('Dense moments require a NumPy ndarray block')
            means, m2, detected = _dense_moments(block, local_codes, counts_col, shape)
        else:
            if not isinstance(block, sparse.csr_matrix):
                raise TypeError('Sparse moments require a scipy.sparse.csr_matrix block')
            means, m2, detected = _sparse_moments(block, stored_rows, local_codes, counts_col, shape)

        rows = slice(None) if active.size == self.count.size else active
        previous = self.count[rows]
        total = previous + counts_col
        delta = means - self.mean[rows]
        self.m2[rows] += m2 + delta**2 * ((previous / total) * counts_col)
        self.mean[rows] += delta * (counts_col / total)
        self.detected[rows] += detected
        self.count[rows] = total

    def select_genes(self, keep: np.ndarray) -> None:
        """Restrict columns in-place to genes where `keep` is True."""
        if not keep.all():
            self.mean = self.mean[:, keep].copy(order='C')
            self.m2 = self.m2[:, keep].copy(order='C')
            self.detected = self.detected[:, keep].copy(order='C')

    @classmethod
    def concat_genes(cls, parts: Sequence[GroupedExpression]) -> GroupedExpression:
        """Horizontally concatenate gene-disjoint GroupedExpression batches."""
        if not parts:
            raise ValueError('Cannot concatenate an empty sequence of GroupedExpression parts')
        first = parts[0]
        for part in parts[1:]:
            if not np.array_equal(part.count, first.count):
                raise ValueError('GroupedExpression parts must have identical sample counts per group')
        total_genes = sum(p.mean.shape[1] for p in parts)
        combined = cls(first.count.shape[0], total_genes)
        combined.count = first.count.copy()
        combined.mean = np.concatenate([p.mean for p in parts], axis=1)
        combined.m2 = np.concatenate([p.m2 for p in parts], axis=1)
        combined.detected = np.concatenate([p.detected for p in parts], axis=1)
        return combined


def _dense_moments(
    block: np.ndarray,
    codes: np.ndarray,
    counts: np.ndarray,
    shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    means = np.empty(shape, dtype=np.float64)
    m2 = np.empty(shape, dtype=np.float64)
    detected = np.empty(shape, dtype=np.int64)
    order = np.argsort(codes, kind='stable')
    start = 0
    for group, size in enumerate(counts[:, 0]):
        values = block[order[start : start + size]]
        detected[group] = np.count_nonzero(values, axis=0)
        origin = values[0].copy()
        values -= origin
        shift = values.mean(axis=0)
        means[group] = origin + shift
        values -= shift
        np.square(values, out=values)
        m2[group] = values.sum(axis=0)
        start += size
    return means, m2, detected


def _sparse_moments(
    block: sparse.csr_matrix,
    stored_rows: np.ndarray,
    codes: np.ndarray,
    counts: np.ndarray,
    shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_bins = shape[0] * shape[1]
    group_gene = codes[stored_rows] * shape[1] + block.indices
    detected = np.bincount(group_gene, minlength=n_bins).reshape(shape)
    means = np.bincount(group_gene, weights=block.data, minlength=n_bins).reshape(shape) / counts

    complete = detected == counts
    residual = block.data - means.ravel()[group_gene]
    if complete.any():
        complete_entries = complete.ravel()[group_gene]
        bins = group_gene[complete_entries]
        values = block.data[complete_entries]
        origin = np.zeros(n_bins, dtype=np.float64)
        origin[bins] = values
        shifted = values - origin[bins]
        offsets = np.bincount(bins, weights=shifted, minlength=n_bins).reshape(shape) / counts
        means[complete] = (origin.reshape(shape) + offsets)[complete]
        residual[complete_entries] = shifted - offsets.ravel()[bins]

    np.square(residual, out=residual)
    m2 = np.bincount(group_gene, weights=residual, minlength=n_bins).reshape(shape)
    m2 += (counts - detected) * means**2
    return means, m2, detected


def _check_values(values: np.ndarray) -> None:
    if values.dtype.kind not in 'buif' or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Expression must contain finite, non-negative real numbers.')


def _prepare_block(
    block: np.ndarray | sparse.spmatrix,
    *,
    log_transform: bool = False,
    normalize_cp10k: bool = False,
) -> tuple[np.ndarray | sparse.csr_matrix, np.ndarray | None]:
    if isinstance(block, sparse.spmatrix):
        mat = sparse.csr_matrix(block, dtype=np.float64, copy=True)
        data = np.asarray(mat.data)
        _check_values(data)
        mat.sum_duplicates()
        mat.eliminate_zeros()
        stored_rows = np.repeat(np.arange(mat.shape[0]), np.diff(mat.indptr))
        data = np.asarray(mat.data)
        if normalize_cp10k:
            totals = np.bincount(stored_rows, weights=data, minlength=mat.shape[0])
            totals = np.where(totals == 0, 1.0, totals)
            data /= totals[stored_rows]
            data *= 10_000.0
            np.log1p(data, out=data)
            mat.data = data
        elif log_transform:
            np.log1p(data, out=data)
            mat.data = data.astype(np.float32).astype(np.float64)
        if (np.asarray(mat.data) == 0).any():
            mat.eliminate_zeros()
            stored_rows = np.repeat(np.arange(mat.shape[0]), np.diff(mat.indptr))
        return mat, stored_rows

    arr = np.asarray(block)
    _check_values(arr)
    if normalize_cp10k:
        arr = arr.astype(np.float64, order='C', copy=True)
        totals = arr.sum(axis=1, keepdims=True)
        totals[totals == 0] = 1.0
        arr /= totals
        arr *= 10_000.0
        np.log1p(arr, out=arr)
    elif log_transform:
        arr = np.log1p(arr.astype(np.float64, copy=False)).astype(np.float32).astype(np.float64)
    else:
        arr = arr.astype(np.float64, order='C', copy=False)
    return arr, None


def _sum_outside(values: np.ndarray) -> np.ndarray:
    outside = np.zeros_like(values)
    outside[1:] = np.cumsum(values[:-1], axis=0)
    outside[:-1] += np.cumsum(values[:0:-1], axis=0)[::-1]
    return outside


def anova_pvalues(stats: GroupedExpression) -> np.ndarray:
    """One-way ANOVA p-values across groups for each gene."""
    groups = stats.count.size
    samples = int(stats.count.sum())
    shifted = stats.mean - stats.mean[0]
    grand_mean = (shifted * stats.count).sum(axis=0) / samples
    between = ((shifted - grand_mean) ** 2 * stats.count).sum(axis=0)
    within = stats.m2.sum(axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        f_stat = (between / (groups - 1)) / (within / (samples - groups))
    return fdtrc(groups - 1, samples - groups, f_stat)


def _det(stats: GroupedExpression) -> np.ndarray:
    counts = stats.count
    samples = int(counts.sum())
    pooled = np.sqrt(stats.m2.sum(axis=0) / (samples - counts.size))
    contrast = stats.mean - _sum_outside(stats.mean * counts) / samples
    contrast[:, (pooled == 0) & (np.ptp(stats.mean, axis=0) == 0)] = 0.0
    se = pooled * np.sqrt(1.0 / counts + 1.0 / (samples - counts))
    with np.errstate(divide='ignore', invalid='ignore'):
        scores = contrast / se
    scores[np.isnan(scores)] = 0.0
    return scores


def _ep(stats: GroupedExpression) -> np.ndarray:
    totals = stats.mean.sum(axis=1, keepdims=True)
    proportions = np.divide(stats.mean, totals, out=np.zeros_like(stats.mean), where=totals > 0)
    return proportions / (proportions.sum(axis=0) + 1e-12)


def _ges(stats: GroupedExpression) -> np.ndarray:
    others = stats.count.sum() - stats.count
    other_mean = _sum_outside(stats.mean * stats.count) / others
    other_detection = _sum_outside(stats.detected) / others
    detection = stats.detected / stats.count
    enrichment = ((detection + 0.01) / (other_detection + 0.01)) * ((stats.mean + 1e-100) / (other_mean + 1e-100))
    enrichment[enrichment <= np.sqrt(np.finfo(float).eps)] = 0.0
    enrichment[:, ~stats.detected.any(axis=0)] = 0.0
    return enrichment


def _nsi(stats: GroupedExpression, workers: int = 1) -> np.ndarray:
    groups, genes = stats.mean.shape
    result = np.zeros_like(stats.mean)
    if genes == 1:
        return result
    means = stats.mean + 1e-12
    tolerance = float(np.sqrt(np.finfo(float).eps))
    denominator = (genes - 1) * (groups - 1)
    positions = np.arange(genes, dtype=np.int64)

    def score_group(i: int) -> None:
        target = means[i]
        rank_total = np.zeros(genes, dtype=np.int64)
        for j, comparison in enumerate(means):
            if i == j:
                continue
            fold_change = target / comparison
            masked = (fold_change <= tolerance) | (np.abs(fold_change - 1.0) <= tolerance)
            index = np.flatnonzero(~masked)
            if index.size == 0:
                continue
            values = fold_change[index]
            order = np.argsort(values)
            sorted_values = values[order]
            if np.isnan(sorted_values[-1]):
                fold_change[masked] = 0.0
                rank_total += rankdata(fold_change, method='min').astype(np.int64) - 1
                continue
            tied = sorted_values[1:] == sorted_values[:-1]
            ranks = genes - index.size + positions[: index.size]
            np.copyto(ranks[1:], 0, where=tied)
            np.maximum.accumulate(ranks, out=ranks)
            rank_total[index[order]] += ranks
        result[i] = rank_total / denominator

    workers = min(workers, groups)
    if workers <= 1:
        for i in range(groups):
            score_group(i)
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            list(executor.map(score_group, range(groups)))
    return result


def _empirical_pvalues(scores: np.ndarray, null_scores: np.ndarray) -> np.ndarray:
    genes = len(scores)
    greater = genes - np.searchsorted(np.sort(null_scores), scores, side='right')
    return (greater + 1) / (genes + 1)


def _rank_column(score: np.ndarray, pvalues: np.ndarray, result: np.ndarray) -> None:
    keep = (pvalues <= 0.05) & (score > 0)
    if keep.any():
        ranks = rankdata(score[keep], method='average')
        result[keep] = ranks / ranks.max()


def _rank_specific(scores: np.ndarray, null_scores: np.ndarray) -> np.ndarray:
    ranked = np.zeros_like(scores)
    for i, (score, null) in enumerate(zip(scores, null_scores, strict=True)):
        p = _empirical_pvalues(score, null)
        _rank_column(score, p, ranked[i])
    return ranked


def default_nsi_workers() -> int:
    """Default worker thread count for NSI scoring."""
    return min(os.cpu_count() or 1, 16)


def score_esmu(
    observed: GroupedExpression,
    null: GroupedExpression,
    *,
    nsi_workers: int | None = None,
) -> np.ndarray:
    """Compute ESMU (shape ``(n_groups, n_genes)``) from observed and null GroupedExpression."""
    workers = default_nsi_workers() if nsi_workers is None else nsi_workers
    if workers < 1:
        raise ValueError('nsi_workers must be a positive integer.')
    if observed.count.size < 2 or observed.count.size == int(observed.count.sum()):
        raise ValueError('ESMU needs at least two groups and within-group replication for DET.')

    kernels = (
        ('det', _det),
        ('ep', _ep),
        ('ges', _ges),
        ('nsi', lambda stats: _nsi(stats, workers=workers)),
    )
    esmu = np.zeros_like(observed.mean)
    for count, (name, kernel) in enumerate(kernels, 1):
        logger.info(f'Scoring observed and shuffled {name.upper()}')
        score = kernel(observed)
        null_score = kernel(null)
        ranked = _rank_specific(score, null_score)
        esmu += (ranked - esmu) / count
    return esmu


def filter_and_score_esmu(
    observed: GroupedExpression,
    null: GroupedExpression,
    gene_names: Sequence[str],
    group_names: Sequence[str],
    *,
    remove_non_expressed: bool = True,
    do_anova: bool = True,
    nsi_workers: int | None = None,
) -> tuple[list[str], list[str], np.ndarray]:
    """Filter non-expressed/low-variance genes and compute ESMU ``(n_kept_genes, n_groups)``."""
    if do_anova and (observed.count.size < 2 or observed.count.size == int(observed.count.sum())):
        raise ValueError('ESMU needs at least two groups and within-group replication for DET.')

    keep = np.ones(len(gene_names), dtype=bool)
    if remove_non_expressed:
        keep &= observed.detected.any(axis=0)
    if do_anova:
        keep &= anova_pvalues(observed) < 1e-5
    if not keep.any():
        raise ValueError('No genes remain after filtering. Check expression and the ANOVA setting.')

    observed.select_genes(keep)
    null.select_genes(keep)
    kept_genes = [g for g, flag in zip(gene_names, keep, strict=True) if flag]
    logger.info(f'Kept {len(kept_genes)} / {len(gene_names)} genes after CELLEX filtering')
    esmu = score_esmu(observed, null, nsi_workers=nsi_workers)
    return kept_genes, list(group_names), esmu.T


def compute_esmu_from_matrix(
    expression: np.ndarray | sparse.spmatrix,
    groups: Sequence[str] | np.ndarray,
    gene_names: Sequence[str],
    *,
    log_transform: bool = True,
    remove_non_expressed: bool = True,
    do_anova: bool = True,
    batch_size: int = 2048,
    seed: int = 1,
    nsi_workers: int | None = None,
) -> tuple[list[str], list[str], np.ndarray]:
    """Compute ESMU from an in-memory ``(n_samples, n_genes)`` expression matrix."""
    n_samples, n_genes = expression.shape
    labels = np.asarray(groups, dtype=object)
    if labels.shape != (n_samples,):
        raise ValueError('Provide one group label per sample.')

    unique_groups = sorted(set(labels.tolist()))
    group_to_code = {g: i for i, g in enumerate(unique_groups)}
    codes = np.array([group_to_code[g] for g in labels], dtype=np.int64)
    permuted = np.random.RandomState(seed).permutation(codes)

    if isinstance(expression, sparse.spmatrix):
        csr_expr = expression if isinstance(expression, sparse.csr_matrix) else sparse.csr_matrix(expression)
        obs = GroupedExpression(len(unique_groups), n_genes)
        null = GroupedExpression(len(unique_groups), n_genes)
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            block, stored_rows = _prepare_block(csr_expr[start:end], log_transform=log_transform)
            obs.update(block, codes[start:end], stored_rows)
            null.update(block, permuted[start:end], stored_rows)
    else:
        obs = GroupedExpression(len(unique_groups), n_genes)
        null = GroupedExpression(len(unique_groups), n_genes)
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            block, stored_rows = _prepare_block(expression[start:end], log_transform=log_transform)
            obs.update(block, codes[start:end], stored_rows)
            null.update(block, permuted[start:end], stored_rows)

    return filter_and_score_esmu(
        obs,
        null,
        gene_names,
        unique_groups,
        remove_non_expressed=remove_non_expressed,
        do_anova=do_anova,
        nsi_workers=nsi_workers,
    )


def write_esmu_csv_gz(
    gene_names: Sequence[str],
    group_names: Sequence[str],
    esmu: np.ndarray,
    destination_path: str,
    *,
    chunk_rows: int = 10_000,
) -> None:
    """Write ``esmu.csv.gz`` with header ``gene,<group1>,...`` via ``StorageHandle``."""
    check_destinations_absent([destination_path])
    columns = ['gene', *group_names]
    with StorageHandle(destination_path).open('wb') as raw_f, gzip.GzipFile(fileobj=raw_f, mode='wb') as gz_f:
        for start in range(0, len(gene_names), chunk_rows):
            end = min(start + chunk_rows, len(gene_names))
            data: dict[str, object] = {'gene': list(gene_names[start:end])}
            for j, group in enumerate(group_names):
                data[group] = esmu[start:end, j]
            chunk_df = pl.DataFrame(data).select(columns)
            gz_f.write(chunk_df.write_csv(include_header=(start == 0)).encode('utf-8'))
