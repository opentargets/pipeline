from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import polars as pl
import pytest
from scipy import sparse

from pts.transformers.expression.harmonise_cellxgene import harmonise_cellxgene


def _write_categorical(group: h5py.Group, name: str, values: list[str | None]) -> None:
    cats = sorted({v for v in values if v is not None})
    cat_to_code = {c: i for i, c in enumerate(cats)}
    codes = np.array([cat_to_code[v] if v is not None else -1 for v in values], dtype=np.int8)
    col_grp = group.create_group(name)
    col_grp.attrs['encoding-type'] = 'categorical'
    col_grp.create_dataset('categories', data=np.array(cats, dtype=object), dtype=h5py.string_dtype('utf-8'))
    col_grp.create_dataset('codes', data=codes)


def _create_synthetic_h5ad(
    path: Path,
    matrix: np.ndarray,
    *,
    encoding: str = 'csr_matrix',
    obs_cols: dict[str, list[str | None]],
    var_names: list[str],
) -> None:
    with h5py.File(path, 'w') as f:
        x_grp_or_ds: h5py.Group | h5py.Dataset
        if encoding == 'array':
            x_grp_or_ds = f.create_dataset('X', data=matrix)
            x_grp_or_ds.attrs['encoding-type'] = 'array'
        elif encoding == 'csr_matrix':
            sp = sparse.csr_matrix(matrix)
            grp = f.create_group('X')
            grp.attrs['encoding-type'] = 'csr_matrix'
            grp.attrs['shape'] = np.array(matrix.shape, dtype=np.int64)
            grp.create_dataset('data', data=sp.data)
            grp.create_dataset('indices', data=sp.indices)
            grp.create_dataset('indptr', data=sp.indptr)
        elif encoding == 'csc_matrix':
            sp = sparse.csc_matrix(matrix)
            grp = f.create_group('X')
            grp.attrs['encoding-type'] = 'csc_matrix'
            grp.attrs['shape'] = np.array(matrix.shape, dtype=np.int64)
            grp.create_dataset('data', data=sp.data)
            grp.create_dataset('indices', data=sp.indices)
            grp.create_dataset('indptr', data=sp.indptr)
        else:
            raise ValueError(encoding)

        obs = f.create_group('obs')
        obs.attrs['_index'] = '_index'
        obs.create_dataset(
            '_index',
            data=np.array([f'cell_{i}' for i in range(matrix.shape[0])], dtype=object),
            dtype=h5py.string_dtype('utf-8'),
        )
        for col, vals in obs_cols.items():
            if col in ('method', 'tissue_ontology_term_id', 'cell_type_ontology_term_id'):
                _write_categorical(obs, col, vals)
            elif col == 'ethnicity':
                # Nullable string array encoding.
                ng = obs.create_group(col)
                ng.attrs['encoding-type'] = 'nullable-string-array'
                ng.create_dataset(
                    'values',
                    data=np.array([v or '' for v in vals], dtype=object),
                    dtype=h5py.string_dtype('utf-8'),
                )
                ng.create_dataset('mask', data=np.array([v is None for v in vals], dtype=bool))
            else:
                obs.create_dataset(
                    col,
                    data=np.array([v or '' for v in vals], dtype=object),
                    dtype=h5py.string_dtype('utf-8'),
                )

        var = f.create_group('var')
        var.attrs['_index'] = '_index'
        var.create_dataset('_index', data=np.array(var_names, dtype=object), dtype=h5py.string_dtype('utf-8'))


@pytest.mark.parametrize('encoding', ['csr_matrix', 'csc_matrix', 'array'])
def test_harmonise_cellxgene_sum_filters_and_rollup(tmp_path: Path, encoding: str) -> None:
    # 10 cells x 4 genes:
    # - cell 0: only 1 gene expressed -> filtered out by min_genes=2
    # - cells 1..3: D1, UBERON:1, CL:A, 10X (3 cells >= agg_min_cells=3)
    # - cells 4..5: D1, UBERON:1, CL:B, 10X (2 cells < 3 -> fails celltype & tissue_celltype, rolls up into tissue!)
    # - cells 6..8: D1, UBERON:1, CL:A, Smart-seq2 -> filtered out by technology='10X'
    # - cell 9: D2, UBERON:2, CL:A, 10X (1 cell < 3)
    # - gene 0..2 expressed in >= 3 cells after min_genes=2; gene 3 expressed in 1 surviving cell -> dropped
    mat = np.array(
        [
            [5.0, 0.0, 0.0, 0.0],
            [2.0, 3.0, 0.0, 0.0],
            [0.0, 4.0, 6.0, 0.0],
            [1.0, 0.0, 5.0, 0.0],
            [3.0, 2.0, 0.0, 0.0],
            [0.0, 5.0, 5.0, 1.0],
            [10.0, 10.0, 10.0, 0.0],
            [10.0, 10.0, 10.0, 0.0],
            [10.0, 10.0, 10.0, 0.0],
            [8.0, 8.0, 8.0, 0.0],
        ],
        dtype=np.float64,
    )
    obs_cols = {
        'method': ['10X'] * 6 + ['Smart-seq2'] * 3 + ['10X'],
        'donor_id': ['D1'] * 9 + ['D2'],
        'tissue_ontology_term_id': ['UBERON:1'] * 9 + ['UBERON:2'],
        'tissue': ['liver'] * 9 + ['lung'],
        'cell_type_ontology_term_id': ['CL:A', 'CL:A', 'CL:A', 'CL:A', 'CL:B', 'CL:B', 'CL:A', 'CL:A', 'CL:A', 'CL:A'],
        'cell_type': ['T cell'] * 4 + ['B cell'] * 2 + ['T cell'] * 4,
        'sex': ['F'] * 10,
        'age': ['30'] * 10,
        'ethnicity': ['EUR', None, 'EUR', 'EUR', 'EUR', 'EUR', 'EUR', 'EUR', 'EUR', 'AFR'],
    }
    h5_path = tmp_path / 'test.h5ad'
    _create_synthetic_h5ad(h5_path, mat, encoding=encoding, obs_cols=obs_cols, var_names=['G1', 'G2', 'G1', 'G4'])

    out_root = tmp_path / 'out'
    harmonise_cellxgene(
        source={'h5ad_path': str(h5_path)},
        destination={'baseline_expression': str(out_root)},
        settings={
            'min_cells': 2,
            'min_genes': 2,
            'technology': '10X',
            'aggregation_min_cells': 3,
            'aggregation_method': 'sum',
            'chunk_size': 4,
        },
    )

    tissue_df = pl.read_parquet(out_root / 'tissue' / 'parquet' / '*.parquet').sort('targetId')
    celltype_df = pl.read_parquet(out_root / 'celltype' / 'parquet' / '*.parquet').sort('targetId')
    both_df = pl.read_parquet(out_root / 'tissue_celltype' / 'parquet' / '*.parquet').sort('targetId')

    # Var names deduplicated: ['G1', 'G2', 'G1-1', 'G4'], with G4 dropped by min_cells=2.
    assert tissue_df.get_column('targetId').to_list() == ['G1', 'G1-1', 'G2']
    assert tissue_df.get_column('cellCount').to_list() == [5, 5, 5]
    assert tissue_df.get_column('tissueBiosampleId').to_list() == ['UBERON_1'] * 3
    assert tissue_df.get_column('unit').to_list() == ['CPM(pseudobulk sum[counts])'] * 3
    # D1 UBERON:1 cells 1..5 sum = [G1=6, G1-1=16, G2=14], total = 36 -> CPM.
    expected_cpm = np.array([6.0, 16.0, 14.0]) / 36.0 * 1_000_000.0
    np.testing.assert_allclose(tissue_df.get_column('expression').to_numpy(), expected_cpm)

    # Celltype CL:A has only cells 1..3 (cellCount=3); CL:B has only 2 (< 3).
    assert celltype_df.get_column('cellCount').to_list() == [3, 3, 3]
    assert celltype_df.get_column('celltypeBiosampleId').to_list() == ['CL_A'] * 3
    assert both_df.get_column('cellCount').to_list() == [3, 3, 3]
    assert both_df.get_column('tissueBiosampleId').to_list() == ['UBERON_1'] * 3
    assert both_df.get_column('celltypeBiosampleId').to_list() == ['CL_A'] * 3


def test_harmonise_cellxgene_mean_logcp10k_and_non_integer_guard(tmp_path: Path) -> None:
    mat = np.array([[10.0, 10.0], [20.0, 0.0], [0.0, 30.0]], dtype=np.float64)
    obs_cols = {
        'method': ['10X', '10X', '10X'],
        'donor_id': ['D1', 'D1', 'D1'],
        'tissue_ontology_term_id': ['UBERON:1', 'UBERON:1', 'UBERON:1'],
        'tissue': ['liver', 'liver', 'liver'],
    }
    h5_path = tmp_path / 'mean.h5ad'
    _create_synthetic_h5ad(h5_path, mat, obs_cols=obs_cols, var_names=['G1', 'G2'])

    out_root = tmp_path / 'out_mean'
    harmonise_cellxgene(
        source={'h5ad_path': str(h5_path)},
        destination={'baseline_expression': str(out_root)},
        settings={
            'min_cells': 1,
            'min_genes': 1,
            'technology': '10X',
            'normalise': True,
            'aggregation_min_cells': 2,
            'aggregation_method': 'mean',
            'celltype_agg_colname': None,
        },
    )
    df = pl.read_parquet(out_root / 'tissue' / 'parquet' / '*.parquet').sort('targetId')
    assert df.get_column('unit').to_list() == ['pseudobulk mean(logCP10K[counts])'] * 2
    expected_g1 = np.mean([np.log1p(5000.0), np.log1p(10000.0), 0.0])
    expected_g2 = np.mean([np.log1p(5000.0), 0.0, np.log1p(10000.0)])
    np.testing.assert_allclose(df.get_column('expression').to_numpy(), [expected_g1, expected_g2])

    bad_h5 = tmp_path / 'non_counts.h5ad'
    _create_synthetic_h5ad(bad_h5, mat + 0.5, obs_cols=obs_cols, var_names=['G1', 'G2'])
    with pytest.raises(ValueError, match='not truly counts'):
        harmonise_cellxgene(
            source={'h5ad_path': str(bad_h5)},
            destination={'baseline_expression': str(tmp_path / 'out_bad')},
            settings={
                'min_cells': 1,
                'min_genes': 1,
                'normalise': True,
                'aggregation_min_cells': 2,
                'aggregation_method': 'mean',
                'celltype_agg_colname': None,
            },
        )
