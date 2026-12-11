from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from pts.transformers.expression.cellex import (
    GroupedExpression,
    _det,
    _empirical_pvalues,
    _ep,
    _ges,
    _nsi,
    _rank_specific,
    anova_pvalues,
    compute_esmu_from_matrix,
    score_esmu,
    write_esmu_csv_gz,
)


def test_grouped_expression_dense_vs_sparse_and_batch_merge() -> None:
    rng = np.random.default_rng(42)
    x = rng.poisson(2.0, size=(12, 8)).astype(np.float64)
    # Add a constant large-baseline column to verify origin-shifted variance stability.
    x[:, 0] = 1000.0 + rng.normal(0.0, 1e-4, size=12)
    codes = np.array([0, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0], dtype=np.int64)

    full = GroupedExpression(3, 8)
    full.update(x, codes)

    batched = GroupedExpression(3, 8)
    batched.update(x[:5], codes[:5])
    batched.update(x[5:], codes[5:])

    np.testing.assert_allclose(batched.count, full.count)
    np.testing.assert_allclose(batched.mean, full.mean, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(batched.m2, full.m2, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(batched.detected, full.detected)

    sp = sparse.csr_matrix(x)
    stored_rows = np.repeat(np.arange(sp.shape[0]), np.diff(sp.indptr))
    sp_grouped = GroupedExpression(3, 8)
    sp_grouped.update(sp, codes, stored_rows)
    np.testing.assert_allclose(sp_grouped.mean, full.mean, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sp_grouped.m2, full.m2, rtol=1e-11, atol=1e-11)
    np.testing.assert_array_equal(sp_grouped.detected, full.detected)


def test_grouped_expression_concat_genes_matches_full() -> None:
    rng = np.random.default_rng(7)
    x = rng.exponential(1.0, size=(20, 16))
    x[:5, :4] += 50.0
    x[5:10, 4:8] += 50.0
    x[10:15, 8:12] += 50.0
    groups = np.array(['A'] * 5 + ['B'] * 5 + ['C'] * 5 + ['D'] * 5)
    genes = [f'ENSG{i:04d}' for i in range(16)]

    kept_full, gnames_full, esmu_full = compute_esmu_from_matrix(
        x, groups, genes, log_transform=True, do_anova=True, batch_size=7, nsi_workers=1
    )

    codes = np.array([0] * 5 + [1] * 5 + [2] * 5 + [3] * 5, dtype=np.int64)
    perm = np.random.RandomState(1).permutation(codes)
    log_x = np.log1p(x).astype(np.float32).astype(np.float64)

    obs_parts = []
    null_parts = []
    for sl in (slice(0, 8), slice(8, 16)):
        o = GroupedExpression(4, 8)
        n = GroupedExpression(4, 8)
        o.update(log_x[:, sl], codes)
        n.update(log_x[:, sl], perm)
        obs_parts.append(o)
        null_parts.append(n)

    obs_cat = GroupedExpression.concat_genes(obs_parts)
    null_cat = GroupedExpression.concat_genes(null_parts)
    keep = obs_cat.detected.any(axis=0) & (anova_pvalues(obs_cat) < 1e-5)
    obs_cat.select_genes(keep)
    null_cat.select_genes(keep)
    kept_cat = [g for g, flag in zip(genes, keep, strict=True) if flag]
    esmu_cat = score_esmu(obs_cat, null_cat, nsi_workers=1).T

    assert kept_cat == kept_full
    assert gnames_full == ['A', 'B', 'C', 'D']
    np.testing.assert_array_equal(esmu_cat, esmu_full)


def test_nsi_sparse_parallel_matches_single_worker() -> None:
    rng = np.random.default_rng(123)
    x = rng.poisson(0.2, size=(30, 50)).astype(np.float64)
    # Inject strong group-specific marker genes so ANOVA retains many genes.
    x[:10, :10] += 50.0
    x[10:20, 10:20] += 50.0
    x[20:30, 20:30] += 50.0
    groups = np.array(['G1'] * 10 + ['G2'] * 10 + ['G3'] * 10)
    genes = [f'G{i}' for i in range(50)]

    k1, cols1, m1 = compute_esmu_from_matrix(x, groups, genes, nsi_workers=1)
    k4, cols4, m4 = compute_esmu_from_matrix(x, groups, genes, nsi_workers=4)

    assert k1 == k4
    assert cols1 == cols4
    np.testing.assert_array_equal(m1, m4)
    assert m1.shape[0] >= 30
    assert (m1 >= 0.0).all() and (m1 <= 1.0).all()


def test_metric_kernels_and_empirical_pvalues() -> None:
    stats = GroupedExpression(2, 4)
    stats.count = np.array([[3], [3]])
    stats.mean = np.array([[10.0, 0.0, 2.0, 0.0], [1.0, 10.0, 2.0, 0.0]])
    stats.m2 = np.array([[0.5, 0.5, 0.5, 0.0], [0.5, 0.5, 0.5, 0.0]])
    stats.detected = np.array([[3, 0, 3, 0], [3, 3, 3, 0]])

    det = _det(stats)
    ep = _ep(stats)
    ges = _ges(stats)
    nsi = _nsi(stats, workers=1)

    assert det[0, 0] > 0 and det[1, 1] > 0
    assert det[0, 3] == 0.0
    assert ep[0, 0] > ep[1, 0]
    assert ges[0, 0] > ges[1, 0] and ges[0, 3] == 0.0
    assert nsi[0, 0] > nsi[1, 0]

    pvals = _empirical_pvalues(np.array([5.0, 1.0]), np.array([1.0, 2.0]))
    np.testing.assert_allclose(pvals, [1 / 3, 2 / 3])
    ranked = _rank_specific(np.array([[5.0, 1.0]]), np.array([[1.0, 2.0]]))
    assert ranked[0, 0] == 0.0  # p = 1/3 > 0.05


def test_write_esmu_csv_gz_only_writes_esmu(tmp_path: Path) -> None:
    out_file = tmp_path / 'cellex' / 'esmu.csv.gz'
    esmu = np.array([[0.5, 0.0], [0.0, 0.9]], dtype=np.float64)
    write_esmu_csv_gz(['ENSG1', 'ENSG2'], ['CL_1', 'CL_2'], esmu, str(out_file), chunk_rows=1)

    assert list((tmp_path / 'cellex').iterdir()) == [out_file]
    with gzip.open(out_file, 'rt') as f:
        lines = [line.strip() for line in f]
    assert lines == ['gene,CL_1,CL_2', 'ENSG1,0.5,0.0', 'ENSG2,0.0,0.9']


def test_requires_replication_for_anova() -> None:
    with pytest.raises(ValueError, match='within-group replication'):
        compute_esmu_from_matrix(np.ones((2, 3)), ['A', 'B'], ['g1', 'g2', 'g3'])
