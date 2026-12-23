"""Tests for Expression Atlas evidence."""

from __future__ import annotations

from math import nan
from pathlib import Path

import polars as pl
import pytest

from pts.transformers.evidence.expression_atlas import EXPRESSION_ATLAS, add_biosample, expression_atlas
from tests.evidence.fixtures import SETTINGS, write_disease, write_literature, write_target


def test_score_rescales_the_p_value_by_fold_change_and_rank() -> None:
    df = pl.DataFrame({
        'resourceScore': [0.001, None, nan, 0.0],
        'log2FoldChangeValue': [-4.0, 2.0, 2.0, 1.0],
        'log2FoldChangePercentileRank': [80.0, 50.0, 50.0, 1.0],
    })
    got = df.select(EXPRESSION_ATLAS.score.alias('s'))['s'].to_list()
    assert got == pytest.approx([0.096, 1.0, 1.0, 0.001])


def test_score_is_one_for_null_or_nan_resource_score() -> None:
    df = pl.DataFrame({
        'resourceScore': [None, nan],
        'log2FoldChangeValue': [2.0, 2.0],
        'log2FoldChangePercentileRank': [50.0, 50.0],
    })
    got = df.select(EXPRESSION_ATLAS.score.alias('s'))['s'].to_list()
    assert got == pytest.approx([1.0, 1.0])


def test_excluded_biotype_is_flagged_invalid(tmp_path: Path) -> None:
    src = tmp_path / 'src'
    src.mkdir()
    pl.DataFrame({
        'datasourceId': ['expression_atlas'] * 2,
        'datatypeId': ['rna_expression'] * 2,
        'targetFromSourceId': ['A1', 'A2'],
        'diseaseFromSourceMappedId': ['EFO_1'] * 2,
        'contrast': ['c'] * 2,
        'studyId': ['s'] * 2,
        'resourceScore': [0.001] * 2,
        'log2FoldChangeValue': [4.0] * 2,
        'log2FoldChangePercentileRank': [80.0] * 2,
        'biosamplesFromSource': [['UBERON_0000178'], None],
    }).write_parquet(src / 'atlas.parquet')
    pl.DataFrame({'biosampleId': ['UBERON_0000178']}).write_parquet(src / 'biosample.parquet')
    target = write_target(src / 'target', ['ENSG1', 'ENSG2'], {'ENSG1': 'A1', 'ENSG2': 'A2'})
    pl.read_parquet(Path(target) / 'target.parquet').with_columns(
        pl.when(pl.col('id') == 'ENSG2').then(pl.lit('rRNA')).otherwise(pl.col('biotype')).alias('biotype')
    ).write_parquet(Path(target) / 'target.parquet')
    dst = tmp_path / 'out'

    expression_atlas(
        {
            'evidence': str(src / 'atlas.parquet'),
            'biosample': str(src / 'biosample.parquet'),
            'disease': write_disease(src / 'disease', ['EFO_1']),
            'target': target,
            'literature': write_literature(src / 'literature', {}),
        },
        {'evidence': str(dst / 'valid'), 'failed_evidence': str(dst / 'failed')},
        SETTINGS,
        None,
    )

    valid = pl.read_parquet(dst / 'valid')
    failed = pl.read_parquet(dst / 'failed')
    assert valid['targetId'].to_list() == ['ENSG1']
    assert failed['targetId'].to_list() == ['ENSG2']
    assert valid.select('biosampleFromSource', 'biosampleId').rows() == [('UBERON_0000178', 'UBERON_0000178')]
    assert 'biosamplesFromSource' not in valid.columns + failed.columns
    assert 'Invalid biotype' in str(failed['qualityControls'].to_list())


BIOSAMPLE = pl.LazyFrame({'biosampleId': ['UBERON_0000178', 'CL_0000019']})


def _biosamples(values: list[list[str] | None]) -> pl.LazyFrame:
    return pl.LazyFrame(
        {'n': range(len(values)), 'biosamplesFromSource': values},
        schema={'n': pl.Int64, 'biosamplesFromSource': pl.List(pl.String)},
    )


def test_biosample_id_is_null_when_the_index_lacks_it() -> None:
    result = add_biosample(_biosamples([['UBERON_0000178'], ['EFO_0002660'], None, []]), BIOSAMPLE).collect()
    assert result.columns == ['n', 'biosampleFromSource', 'biosampleId']
    assert result.rows() == [
        (0, 'UBERON_0000178', 'UBERON_0000178'),
        (1, 'EFO_0002660', None),
        (2, None, None),
        (3, None, None),
    ]


def test_several_biosamples_in_one_evidence_fail_the_step() -> None:
    evidence = _biosamples([['UBERON_0000178'], ['UBERON_0000178', 'CL_0000019']])
    with pytest.raises(ValueError, match='1 evidence have more than one value in biosamplesFromSource'):
        add_biosample(evidence, BIOSAMPLE)
