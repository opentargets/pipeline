"""Tests for the L2G training set, ported from gentropy's `test_training_set_step.py`."""

from pathlib import Path
from typing import Any

import polars as pl
import pytest

from pts.transformers.credible_set.flags import CredibleSetFlag
from pts.transformers.l2g.training_set import (
    GSP,
    _flag,
    cap_positives_per_locus,
    deduplicate,
    drop_interacting_negatives,
    drop_plausible_negatives,
    high_confidence_interactions,
    label,
    training_set,
)
from tests.credible_set_fixtures import published_credible_set


def _sets(labelled: pl.LazyFrame) -> set[str]:
    return set(labelled.collect()['credibleSetId'])


def test_label_flags_effector_genes_of_the_study_diseases() -> None:
    feature_matrix = pl.LazyFrame({
        'credibleSetId': ['sl1', 'sl1', 'sl2', 'sl3'],
        'geneId': ['ENSG_A', 'ENSG_B', 'ENSG_C', 'ENSG_D'],
        # sl3 has no effector gene: dropped
        'diseaseIds': [['EFO_1'], ['EFO_1'], ['EFO_2', 'EFO_3'], ['EFO_3']],
    })
    egl = pl.LazyFrame({'diseaseId': ['EFO_1', 'EFO_2', 'EFO_9'], 'targetId': ['ENSG_A', 'ENSG_C', 'ENSG_X']})
    out = label(feature_matrix, egl).select('credibleSetId', 'geneId', GSP).collect()
    assert set(out.rows()) == {('sl1', 'ENSG_A', 1), ('sl1', 'ENSG_B', 0), ('sl2', 'ENSG_C', 1)}


def test_label_needs_the_disease_to_match() -> None:
    feature_matrix = pl.LazyFrame({'credibleSetId': ['sl1'], 'geneId': ['ENSG_A'], 'diseaseIds': [['EFO_2']]})
    egl = pl.LazyFrame({'diseaseId': ['EFO_1'], 'targetId': ['ENSG_A']})
    assert label(feature_matrix, egl).collect().height == 0


def test_cap_drops_loci_with_too_many_or_no_positives() -> None:
    labelled = pl.LazyFrame({
        'credibleSetId': ['sl1', 'sl1', 'sl1', 'sl2', 'sl2', 'sl2', 'sl3'],
        'geneId': ['g1', 'g2', 'g3', 'g4', 'g5', 'g6', 'g7'],
        GSP: [1, 1, 0, 1, 1, 1, 0],
    })
    assert _sets(cap_positives_per_locus(labelled, 2)) == {'sl1'}


def test_only_negatives_plausible_for_a_study_disease_are_dropped() -> None:
    labelled = pl.LazyFrame(
        [
            ('sl1', 'ENSG_A', ['EFO_1'], 1),
            # plausible for EFO_1: dropped
            ('sl1', 'ENSG_P', ['EFO_1'], 0),
            ('sl1', 'ENSG_N', ['EFO_1'], 0),
            ('sl2', 'ENSG_B', ['EFO_2', 'EFO_9'], 1),
            # plausible for EFO_1 only: kept
            ('sl2', 'ENSG_P', ['EFO_2', 'EFO_9'], 0),
            # a positive: never dropped
            ('sl3', 'ENSG_P', ['EFO_3', 'EFO_1'], 1),
            # plausible for EFO_3: dropped
            ('sl3', 'ENSG_Q', ['EFO_3', 'EFO_1'], 0),
        ],
        schema={'credibleSetId': pl.String, 'geneId': pl.String, 'diseaseIds': pl.List(pl.String), GSP: pl.Int32},
        orient='row',
    )
    plausible = pl.LazyFrame({'diseaseId': ['EFO_1', 'EFO_3'], 'targetId': ['ENSG_P', 'ENSG_Q']})
    out = drop_plausible_negatives(labelled, plausible).select('credibleSetId', 'geneId', GSP).collect()
    assert set(out.rows()) == {
        ('sl1', 'ENSG_A', 1),
        ('sl1', 'ENSG_N', 0),
        ('sl2', 'ENSG_B', 1),
        ('sl2', 'ENSG_P', 0),
        ('sl3', 'ENSG_P', 1),
    }


@pytest.mark.parametrize('positive_is', ['targetA', 'targetB'])
def test_only_a_negative_stored_as_targetb_of_a_positive_is_dropped(positive_is: str) -> None:
    labelled = pl.LazyFrame({
        'credibleSetId': ['sl1'] * 4,
        'geneId': ['ENSG_POS', 'ENSG_POS2', 'ENSG_PARTNER', 'ENSG_OTHER'],
        GSP: [1, 1, 0, 0],
    })
    pairs = [('ENSG_POS', 'ENSG_PARTNER'), ('ENSG_POS', 'ENSG_POS2')]
    if positive_is == 'targetB':
        pairs = [(b, a) for a, b in pairs]
    interaction = pl.LazyFrame(
        {
            'sourceDatabase': ['string', 'string', 'intact', 'string'],
            'targetA': [pairs[0][0], pairs[1][0], 'ENSG_POS', 'ENSG_POS'],
            'targetB': [pairs[0][1], pairs[1][1], 'ENSG_OTHER', 'ENSG_OTHER'],
            # the intact pair and the low-scoring string pair are not high confidence
            'scoring': [0.9, 0.9, 0.9, 0.5],
        },
    )
    interactions = high_confidence_interactions(interaction, 'string', 0.75)
    kept = set(drop_interacting_negatives(labelled, interactions).collect()['geneId'])
    expected = {'ENSG_POS', 'ENSG_POS2', 'ENSG_OTHER'}
    if positive_is == 'targetB':
        expected.add('ENSG_PARTNER')
    assert kept == expected


DEDUP_COLUMNS = (
    'credibleSetId',
    'geneId',
    'diseaseIds',
    'variantId',
    GSP,
    'vepMaximum',
    'vepMean',
    'eQtlColocClppMaximum',
    'pQtlColocClppMaximum',
    'sQtlColocClppMaximum',
    'eQtlColocH4Maximum',
    'pQtlColocH4Maximum',
    'sQtlColocH4Maximum',
)


def _deduplicated(rows: list[tuple[Any, ...]]) -> set[str]:
    return _sets(deduplicate(pl.LazyFrame(rows, schema=DEDUP_COLUMNS, orient='row')))


def test_dedup_keeps_the_smallest_credible_set_per_profile() -> None:
    """Colocalisation is compared at 2 decimals, VEP exactly, diseases in any order."""
    rows = [
        ('sl1', 'gA', ['EFO_1', 'EFO_2'], 'v1', 1, 0.5, 0.5, 0.111, 0.0, 0.0, 0.0, 0.0, 0.0),
        ('sl2', 'gA', ['EFO_2', 'EFO_1'], 'v1', 1, 0.5, 0.5, 0.112, 0.0, 0.0, 0.0, 0.0, 0.0),
        ('sl3', 'gB', ['EFO_2'], 'v2', 1, 0.9, 0.9, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0),
        # sl1 with a vepMean differing past 2 decimals: not a duplicate
        ('sl4', 'gA', ['EFO_1', 'EFO_2'], 'v1', 1, 0.5, 0.501, 0.111, 0.0, 0.0, 0.0, 0.0, 0.0),
    ]
    assert _deduplicated(rows) == {'sl1', 'sl3', 'sl4'}


def test_dedup_compares_the_positives_of_a_locus_together() -> None:
    rows = [
        (locus, gene, ['EFO_1'], 'v1', 1, 0.5, 0.5, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0)
        for locus in ['sl2', 'sl1']
        for gene in (['gA', 'gB'] if locus == 'sl1' else ['gB', 'gA'])
    ]
    # sl3 shares one of the two positives only
    rows.append(('sl3', 'gA', ['EFO_1'], 'v1', 1, 0.5, 0.5, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0))
    assert _deduplicated(rows) == {'sl1', 'sl3'}


def test_dedup_treats_null_features_as_equal() -> None:
    rows = [
        (locus, 'gA', ['EFO_1'], 'v1', 1, None, None, None, None, None, None, None, None) for locus in ['sl1', 'sl2']
    ]
    assert _deduplicated(rows) == {'sl1'}


def _write(frame: pl.DataFrame, path: Path) -> str:
    path.mkdir()
    frame.write_parquet(path / 'part.parquet')
    return str(path)


def test_training_set_end_to_end(tmp_path: Path) -> None:
    """Only replicated loci are labelled; positives at distance zero and non-coding genes are dropped."""
    replicated = [CredibleSetFlag.REPLICATED.value]
    credible_set = published_credible_set(
        {'id': 'sl1', 'studyId': 's1', 'leadVariantId': 'v1', 'qualityControls': replicated},
        {'id': 'sl2', 'studyId': 's1', 'leadVariantId': 'v2'},
        {'id': 'sl3', 'studyId': 's1', 'leadVariantId': 'v3', 'qualityControls': replicated},
    )
    feature_matrix = pl.DataFrame(
        {
            'credibleSetId': ['sl1', 'sl1', 'sl1', 'sl2', 'sl3', 'sl3'],
            'geneId': ['gA', 'gB', 'gC', 'gA', 'gA', 'gB'],
            # sl3's positive is the closest gene: dropped, which leaves sl3 without a positive
            'distanceSentinelFootprint': [1000.0, 0.0, 10.0, 1000.0, 0.0, 10.0],
            # gC is not protein coding
            'isProteinCoding': [1, 1, 0, 1, 1, 1],
        },
        schema_overrides={'distanceSentinelFootprint': pl.Float32, 'isProteinCoding': pl.Int32},
    )
    source = {
        'feature_matrix': _write(feature_matrix, tmp_path / 'fm'),
        'credible_set': _write(credible_set, tmp_path / 'cs'),
        'study': _write(pl.DataFrame({'studyId': ['s1'], 'diseaseIds': [['EFO_1']]}), tmp_path / 'study'),
        'effector_gene_list': _write(
            pl.DataFrame({'diseaseId': ['EFO_1'], 'targetId': ['gA'], 'isPlausible': [False]}), tmp_path / 'egl'
        ),
    }
    out_path = tmp_path / 'out'
    training_set(source, str(out_path), {'apply_deduplication': False}, None)
    out = pl.read_parquet(out_path)
    assert out.rows() == [('sl1', 'v1', 's1', 'gA', 'positive'), ('sl1', 'v1', 's1', 'gB', 'negative')]
    assert out.columns == ['credibleSetId', 'variantId', 'studyId', 'geneId', 'goldStandardSet']

    # a plausible pair is neither a positive nor a negative
    source['effector_gene_list'] = _write(
        pl.DataFrame({'diseaseId': ['EFO_1', 'EFO_1'], 'targetId': ['gA', 'gB'], 'isPlausible': [False, True]}),
        tmp_path / 'egl_plausible',
    )
    training_set(source, str(tmp_path / 'out_plausible'), {'apply_deduplication': False}, None)
    assert pl.read_parquet(tmp_path / 'out_plausible').rows() == [('sl1', 'v1', 's1', 'gA', 'positive')]


@pytest.mark.parametrize(
    'name', ['apply_replication_filter', 'apply_distance_filter', 'protein_coding_only', 'apply_deduplication']
)
def test_a_flag_that_is_not_a_boolean_raises(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        _flag({name: 'false'}, name)


def test_an_unset_flag_is_true() -> None:
    assert _flag({}, 'apply_deduplication') is True
