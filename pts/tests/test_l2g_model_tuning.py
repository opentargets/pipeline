"""Tests for the on-demand L2G hyperparameter tuning step."""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from pts.transformers.l2g.features import FEATURES
from pts.transformers.l2g.gold_standard import LABEL_COLUMN
from pts.transformers.l2g.split import UNIT_COLUMN
from pts.transformers.l2g.tuning import expand_grid, hierarchical_split, locus_stats
from pts.transformers.l2g_model_tuning import l2g_model_tuning

CONFIG_PATH = Path(__file__).parents[1] / 'config.yaml'

SMALL_MODEL = {'n_estimators': 5, 'max_depth': 2, 'random_state': 777, 'eval_metric': 'aucpr'}


def _split(n_loci: int, offset: int, seed: int) -> pl.DataFrame:
    """Credible sets of four genes each, one positive; every third pair of loci shares a unit."""
    rng = np.random.default_rng(seed)
    rows = [
        {
            'credibleSetId': f'cs{i:03d}',
            'geneId': f'ENSG{gene:011d}',
            LABEL_COLUMN: int(gene == i % 13),
            UNIT_COLUMN: f'unit{i // 2 if i % 3 == 0 else i}',
        }
        for i in range(offset, offset + n_loci)
        for gene in (i % 13, i % 13 + 13, i % 13 + 26, i % 13 + 39)
    ]
    frame = pl.DataFrame(rows).with_columns(pl.col(LABEL_COLUMN).cast(pl.Int32))
    features = {name: rng.random(frame.height) + frame[LABEL_COLUMN].to_numpy() * 0.5 for name in FEATURES}
    return frame.with_columns(**{name: pl.Series(values) for name, values in features.items()})


def test_expand_grid_lists_every_combination_in_order() -> None:
    assert expand_grid(None) == [{}]
    assert expand_grid({}) == [{}]
    assert expand_grid({'a': [1, 2], 'b': ['x']}) == [{'a': 1, 'b': 'x'}, {'a': 2, 'b': 'x'}]


@pytest.mark.parametrize('values', ['binary:logistic', 0.05])
def test_expand_grid_refuses_values_that_are_not_a_list(values) -> None:
    with pytest.raises(TypeError, match='must be a list'):
        expand_grid({'p': values})


def test_hierarchical_split_keeps_credible_sets_whole_and_apart() -> None:
    frame = _split(80, 0, 0)
    train, validation = hierarchical_split(frame, seed=1)
    train_loci = set(train['credibleSetId'])
    validation_loci = set(validation['credibleSetId'])
    assert train_loci and validation_loci
    assert not train_loci & validation_loci
    # every row of a chosen credible set comes along
    assert (
        train.height + validation.height
        == frame.filter(pl.col('credibleSetId').is_in(list(train_loci | validation_loci))).height
    )
    # validation positives are genes no training positive has
    train_genes = set(train.filter(pl.col(LABEL_COLUMN) == 1)['geneId'])
    validation_genes = set(validation.filter(pl.col(LABEL_COLUMN) == 1)['geneId'])
    assert not train_genes & validation_genes


def test_hierarchical_split_sends_a_shared_locus_to_train() -> None:
    frame = pl.DataFrame({
        'credibleSetId': ['shared', 'shared'] + [f'cs{i}' for i in range(20)],
        'geneId': ['g0', 'g1'] + [f'g{i % 10}' for i in range(20)],
        LABEL_COLUMN: [1, 1] + [1] * 20,
    })
    for seed in range(10):
        train, validation = hierarchical_split(frame, seed=seed)
        assert 'shared' in set(train['credibleSetId'])
        assert 'shared' not in set(validation['credibleSetId'])


def test_hierarchical_split_is_reproducible() -> None:
    frame = _split(80, 0, 0)
    first = hierarchical_split(frame, seed=3)
    second = hierarchical_split(frame.reverse(), seed=3)
    assert set(first[1]['credibleSetId']) == set(second[1]['credibleSetId'])


def test_locus_stats_counts_genes_at_or_above_half() -> None:
    stats = locus_stats(['a', 'a', 'b', 'b', 'c'], np.array([0.5, 0.1, 0.9, 0.8, 0.2]))
    assert stats == {'nLoci': 3, 'nLociOneGeneAbove': 1, 'nLociNoGeneAbove': 1}


@pytest.fixture
def splits(tmp_path: Path) -> dict[str, str]:
    for name, offset, seed in (('train', 0, 0), ('test', 100, 1)):
        (tmp_path / name).mkdir()
        _split(100 if name == 'train' else 30, offset, seed).write_parquet(tmp_path / name / 'part-0.parquet')
    return {'train_split': str(tmp_path / 'train'), 'test_split': str(tmp_path / 'test')}


def _run(splits: dict[str, str], tmp_path: Path, **settings) -> tuple[dict, pl.DataFrame]:
    destination = {
        'results': str(tmp_path / 'out' / 'cv_results.json'),
        'folds': str(tmp_path / 'out' / 'cv_folds.csv'),
    }
    l2g_model_tuning(
        splits,
        destination,
        {'features_list': FEATURES, 'hyperparameters': SMALL_MODEL, **settings},
        None,
    )
    return json.loads(Path(destination['results']).read_text()), pl.read_csv(destination['folds'])


def test_tuning_writes_every_config_fold_and_holdout(splits: dict[str, str], tmp_path: Path) -> None:
    results, folds = _run(splits, tmp_path, hyperparameter_grid={'max_depth': [2, 3], 'eta': [0.1]}, n_splits=3)
    assert results['nSplits'] == 3
    assert [config['hyperparameters'] for config in results['configs']] == [
        {'max_depth': 2, 'eta': 0.1},
        {'max_depth': 3, 'eta': 0.1},
    ]
    config = results['configs'][0]
    assert [fold['fold'] for fold in config['folds']] == [1, 2, 3]
    for block in ('heldOut', 'heldOutUnitWeighted'):
        assert {'averagePrecision', 'logLoss', 'topOneAccuracy'} <= set(config['holdout'][block])
        assert set(config['mean'][block]) == set(config['folds'][0][block])
    assert config['holdout']['heldOut']['nLoci'] == 30
    # 2 configs x (3 folds + holdout) x 2 weightings
    assert folds.height == 16
    assert set(folds['fold'].cast(pl.String)) == {'1', '2', '3', 'holdout'}
    assert set(folds['weighting']) == {'heldOut', 'heldOutUnitWeighted'}


def test_tuning_is_reproducible(splits: dict[str, str], tmp_path: Path) -> None:
    first, _ = _run(splits, tmp_path / 'a', n_splits=2)
    second, _ = _run(splits, tmp_path / 'b', n_splits=2)
    assert first == second


def test_holdout_only_skips_the_folds(splits: dict[str, str], tmp_path: Path) -> None:
    results, folds = _run(splits, tmp_path, holdout_only=True)
    assert results['nSplits'] == 0
    (config,) = results['configs']
    assert config['folds'] == []
    assert config['mean'] == {}
    assert set(folds['fold'].cast(pl.String)) == {'holdout'}


def test_config_tunes_what_l2g_train_fits() -> None:
    steps = yaml.safe_load(CONFIG_PATH.read_text())['steps']
    (train,) = [task for task in steps['l2g'] if task['name'] == 'transform l2g_train']
    (tune,) = steps['l2g_model_tuning']
    for key in ('features_list', 'hyperparameters', 'weight_by_association_unit', 'association_unit_weight_k'):
        assert tune['settings'][key] == train['settings'][key]
    assert tune['source'] == {
        'train_split': train['destination']['train_split'],
        'test_split': train['destination']['test_split'],
    }


def test_tuning_accepts_null_unit_weight_k(splits: dict[str, str], tmp_path: Path) -> None:
    results, _ = _run(splits, tmp_path, n_splits=2, association_unit_weight_k=None)
    assert results['associationUnitWeightK'] is None


@pytest.fixture
def unit_splits(tmp_path: Path) -> dict[str, str]:
    """As `splits`, but the first 40 credible sets of each split share one unit, so k=5 down-weights them."""
    for name, offset, seed, n_loci in (('train', 0, 0, 100), ('test', 100, 1, 60)):
        frame = _split(n_loci, offset, seed).with_columns(
            pl
            .when(pl.col('credibleSetId') < f'cs{offset + 40:03d}')
            .then(pl.lit('big'))
            .otherwise(pl.col(UNIT_COLUMN))
            .alias(UNIT_COLUMN)
        )
        (tmp_path / name).mkdir()
        frame.write_parquet(tmp_path / name / 'part-0.parquet')
    return {'train_split': str(tmp_path / 'train'), 'test_split': str(tmp_path / 'test')}


def test_unit_weights_reach_the_fit_and_the_weighted_metrics(unit_splits: dict[str, str], tmp_path: Path) -> None:
    weighted, _ = _run(unit_splits, tmp_path / 'w', holdout_only=True)
    unweighted, _ = _run(unit_splits, tmp_path / 'u', holdout_only=True, weight_by_association_unit=False)
    holdout = weighted['configs'][0]['holdout']
    assert holdout['heldOut']['logLoss'] != holdout['heldOutUnitWeighted']['logLoss']
    assert holdout['heldOut']['logLoss'] != unweighted['configs'][0]['holdout']['heldOut']['logLoss']
