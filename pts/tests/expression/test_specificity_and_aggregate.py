from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from pts.transformers.baseline_expression import build
from pts.transformers.expression.aggregate import aggregate
from pts.transformers.expression.harmonise_gtex import harmonise_gtex
from pts.transformers.expression.parquet_utils import ordered_gene_disjoint_parts
from pts.transformers.expression.specificity import specificity


def test_gtex_harmonise_specificity_aggregate_end_to_end(tmp_path: Path) -> None:
    # 6 genes x 6 samples across 2 tissues (3 replicates each) so ANOVA passes for tissue-specific genes.
    # Order genes non-alphabetically so min/max targetId bounds overlap across parts (like chromosome-ordered GTEx).
    gct_path = tmp_path / 'gene_tpm.gct.gz'
    samples = [f'GTEX-111{i:02d}-0001-SM-A' for i in range(6)]
    header = '#1.2\n6\t6\nName\tDescription\t' + '\t'.join(samples) + '\n'
    rows = [
        'ENSG00000000006.1\tG6\t0.0\t0.0\t0.0\t0.0\t0.0\t0.0',  # unexpressed -> dropped
        'ENSG00000000001.1\tG1\t100.0\t105.0\t98.0\t0.0\t0.0\t0.0',
        'ENSG00000000004.1\tG4\t0.0\t0.1\t0.0\t80.0\t85.0\t82.0',
        'ENSG00000000002.1\tG2\t0.0\t0.0\t0.0\t120.0\t115.0\t125.0',
        'ENSG00000000005.1\tG5\t1.0\t1.0\t1.0\t1.0\t1.0\t1.0',  # zero variance -> dropped by ANOVA
        'ENSG00000000003.1\tG3\t50.0\t48.0\t52.0\t0.0\t0.1\t0.0',
    ]
    with gzip.open(gct_path, 'wt') as f:
        f.write(header + '\n'.join(rows) + '\n')

    sample_meta = tmp_path / 'sample_attributes.txt'
    sample_lines = ['SAMPID\tSMTSD\tSMUBRID']
    for i, s in enumerate(samples):
        if i < 3:
            sample_lines.append(f'{s}\tLiver\tUBERON:0002107')
        else:
            sample_lines.append(f'{s}\tHeart\tUBERON:0000948')
    sample_meta.write_text('\n'.join(sample_lines) + '\n')

    subj_meta = tmp_path / 'subject_phenotypes.txt'
    subj_lines = ['SUBJID\tSEX\tAGE'] + [f'GTEX-111{i:02d}\t1\t50-59' for i in range(6)]
    subj_meta.write_text('\n'.join(subj_lines) + '\n')

    unagg_dir = tmp_path / 'unaggregated' / 'GTEx' / 'tissue'
    spec_dir = tmp_path / 'specificity' / 'GTEx' / 'tissue'
    agg_dir = tmp_path / 'aggregated' / 'GTEx' / 'tissue'

    harmonise_gtex(
        source={
            'gtex_source_data_path': str(gct_path),
            'sample_metadata_path': str(sample_meta),
            'subject_metadata_path': str(subj_meta),
        },
        destination={'baseline_expression': str(unagg_dir)},
        settings={'gene_batch_size': 3},
    )

    unagg_parts = sorted(str(p) for p in (unagg_dir / 'parquet').glob('*.parquet'))
    assert ordered_gene_disjoint_parts(unagg_parts) == unagg_parts

    specificity(
        source=str(unagg_dir),
        destination=str(spec_dir),
        settings={'specificity_method': 'cellex', 'biosample': 'tissue', 'sample_id': 'sampleId', 'nsi_workers': 1},
    )
    esmu_path = spec_dir / 'cellex' / 'esmu.csv.gz'
    assert esmu_path.exists()
    assert list((spec_dir / 'cellex').iterdir()) == [esmu_path]

    aggregate(
        source={'expression_data': str(unagg_dir / 'parquet'), 'tissue_cellex': str(esmu_path)},
        destination=str(agg_dir),
    )

    agg_df = pl.read_parquet(agg_dir / 'parquet' / '*.parquet').sort('targetId', 'tissueBiosampleId')
    assert agg_df.height == 12  # 6 genes x 2 tissues
    assert set(agg_df.columns) >= {
        'targetId',
        'datasourceId',
        'datatypeId',
        'unit',
        'tissueBiosampleId',
        'tissueBiosampleFromSource',
        'min',
        'q1',
        'median',
        'q3',
        'max',
        'distribution_score',
        'specificity_score',
    }
    # G1 is expressed > 0.5 in Liver only (1 of 2 tissues -> distribution_score = 0.5).
    g1 = agg_df.filter(pl.col('targetId') == 'ENSG00000000001').sort('tissueBiosampleId')
    assert g1.get_column('distribution_score').to_list() == [0.5, 0.5]
    # Verify aggregated output plugs cleanly into final baseline_expression transformer.
    target = pl.LazyFrame(
        {
            'id': [f'ENSG0000000000{i}' for i in range(1, 7)],
            'proteinIds': [[]] * 6,
            'approvedSymbol': [f'G{i}' for i in range(1, 7)],
        },
        schema={
            'id': pl.String,
            'proteinIds': pl.List(pl.Struct({'id': pl.String, 'source': pl.String})),
            'approvedSymbol': pl.String,
        },
    )
    biosample = pl.DataFrame({'biosampleId': ['UBERON_0002107', 'UBERON_0000948'], 'ancestors': [[], []]})
    parents = pl.DataFrame({'BiosampleId': ['UBERON_0002107', 'UBERON_0000948'], 'Label': ['Liver', 'Heart']})
    final_df = build(agg_df.lazy(), target, biosample, parents, parents).collect()
    assert final_df.height == 12
    assert all(qc == [] for qc in final_df.get_column('qualityControls').to_list())


def test_aggregate_tissue_celltype_join_and_pride_null_quartiles(tmp_path: Path) -> None:
    # 1. PRIDE-style null expression rows stay in denominator of distribution_score.
    pride_dir = tmp_path / 'pride_unagg' / 'parquet'
    pride_dir.mkdir(parents=True)
    pl.DataFrame({
        'targetId': ['P1', 'P1', 'P1', 'P1'],
        'targetFromSourceId': ['P1', 'P1', 'P1', 'P1'],
        'donorId': ['d1', 'd2', 'd3', 'd4'],
        'datasourceId': ['PRIDE'] * 4,
        'datatypeId': ['mass-spectrometry proteomics'] * 4,
        'unit': ['PPB (iBAQ)'] * 4,
        'tissueBiosampleId': ['UBERON_1', 'UBERON_1', 'UBERON_2', 'UBERON_2'],
        'tissueBiosampleFromSource': ['T1', 'T1', 'T2', 'T2'],
        'expression': [10.0, 20.0, None, None],
    }).write_parquet(pride_dir / 'part-00000.parquet')

    pride_agg = tmp_path / 'pride_agg'
    aggregate(source={'expression_data': str(pride_dir)}, destination=str(pride_agg))
    res = pl.read_parquet(pride_agg / 'parquet' / '*.parquet').sort('tissueBiosampleId')
    assert res.get_column('median').to_list() == [15.0, None]
    np.testing.assert_allclose(res.get_column('distribution_score').to_numpy(), [0.5, 0.5])

    # 2. Combined tissue_celltype specificity join.
    sc_dir = tmp_path / 'sc_unagg'
    (sc_dir / 'parquet').mkdir(parents=True)
    rows = []
    for d_idx in range(6):
        t_id, c_id = ('UBERON_1', 'CL_1') if d_idx < 3 else ('UBERON_2', 'CL_2')
        for g_idx, val in enumerate([100.0 if d_idx < 3 else 0.0, 0.0 if d_idx < 3 else 100.0]):
            rows.append({
                'targetId': f'G{g_idx}',
                'datasourceId': 'tabula_sapiens',
                'datatypeId': 'scrna-seq',
                'unit': 'CPM(pseudobulk sum[counts])',
                'tissueBiosampleId': t_id,
                'tissueBiosampleFromSource': t_id,
                'celltypeBiosampleId': c_id,
                'celltypeBiosampleFromSource': c_id,
                'donorId': f'D{d_idx}',
                'expression': val,
            })
    pl.DataFrame(rows).write_parquet(sc_dir / 'parquet' / 'part-00000.parquet')

    sc_spec = tmp_path / 'sc_spec'
    specificity(
        source=str(sc_dir),
        destination=str(sc_spec),
        settings={'specificity_method': 'cellex', 'biosample': 'tissuecelltype', 'nsi_workers': 1},
    )
    sc_agg = tmp_path / 'sc_agg'
    aggregate(
        source={
            'expression_data': str(sc_dir / 'parquet'),
            'tissue_celltype_cellex': str(sc_spec / 'cellex' / 'esmu.csv.gz'),
        },
        destination=str(sc_agg),
    )
    sc_res = pl.read_parquet(sc_agg / 'parquet' / '*.parquet').sort('targetId', 'tissueBiosampleId')
    assert sc_res.height == 4
    assert 'specificity_score' in sc_res.columns
    assert 'celltypeBiosampleId__tissueBiosampleId' not in sc_res.columns


def test_specificity_unsupported_mode_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='not supported'):
        specificity(
            source=str(tmp_path),
            destination=str(tmp_path / 'out'),
            settings={'specificity_method': 'unknown', 'biosample': 'tissue'},
        )
