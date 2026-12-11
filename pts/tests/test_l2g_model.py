"""Tests for L2G model fitting, evaluation and persistence."""

import numpy as np
import polars as pl
import pytest

from pts.transformers.l2g.model import (
    DEFAULT_HYPERPARAMETERS,
    DEFAULT_UNIT_WEIGHT_K,
    association_unit_weights,
    evaluate,
    fit,
    load_model,
    missingness,
    save_model,
    to_labels,
    to_matrix,
    top_one_accuracy,
    unit_weight_k,
)


@pytest.fixture
def separable() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(0.0, 0.1, (60, 2)), rng.normal(3.0, 0.1, (60, 2))]).astype(np.float32)
    y = np.concatenate([np.zeros(60), np.ones(60)]).astype(np.int32)
    return x, y


@pytest.fixture
def overlapping() -> tuple[np.ndarray, np.ndarray]:
    """Features carry no real signal, so the model does not perfectly separate the classes --
    unlike `separable`, where every metric collapses to 1.0 regardless of formula.
    """
    rng = np.random.default_rng(1)
    x = rng.normal(0.0, 1.0, (200, 2)).astype(np.float32)
    y = (rng.random(200) < 0.5).astype(np.int32)
    return x, y


def test_default_hyperparameters_match_the_pinned_model() -> None:
    assert DEFAULT_HYPERPARAMETERS['n_estimators'] == 300
    assert DEFAULT_HYPERPARAMETERS['max_depth'] == 5
    assert DEFAULT_HYPERPARAMETERS['eta'] == 0.05
    assert DEFAULT_HYPERPARAMETERS['random_state'] == 777
    assert DEFAULT_HYPERPARAMETERS['max_delta_step'] == 1
    assert DEFAULT_HYPERPARAMETERS['gamma'] == 0


def test_to_matrix_uses_the_requested_feature_order() -> None:
    frame = pl.DataFrame({'a': [1.0], 'b': [2.0], 'credibleSetId': ['sl1']})
    assert to_matrix(frame, ['b', 'a']).tolist() == [[2.0, 1.0]]


def test_to_matrix_returns_float32() -> None:
    frame = pl.DataFrame({'a': [1.0]})
    assert to_matrix(frame, ['a']).dtype == np.float32


def test_to_labels_returns_integers() -> None:
    frame = pl.DataFrame({'goldStandardSet': [0, 1]})
    assert to_labels(frame).tolist() == [0, 1]


def test_fit_produces_a_model_with_the_configured_number_of_trees(separable) -> None:
    x, y = separable
    model = fit(x, y, {**DEFAULT_HYPERPARAMETERS, 'n_estimators': 7})
    assert model.get_booster().num_boosted_rounds() == 7


def test_fit_is_deterministic_for_a_fixed_seed(separable) -> None:
    x, y = separable
    first = fit(x, y, {**DEFAULT_HYPERPARAMETERS, 'n_estimators': 7})
    second = fit(x, y, {**DEFAULT_HYPERPARAMETERS, 'n_estimators': 7})
    assert first.get_params()['random_state'] == 777
    np.testing.assert_array_equal(first.predict_proba(x), second.predict_proba(x))


METRICS = {
    'areaUnderROC',
    'accuracy',
    'weightedPrecision',
    'averagePrecision',
    'averagePrecisionFromLabels',
    'weightedRecall',
    'f1',
    'precision',
    'recall',
    'truePositives',
    'falsePositives',
    'falseNegatives',
    'trueNegatives',
}


def test_evaluate_reports_the_metrics(separable) -> None:
    x, y = separable
    model = fit(x, y, {**DEFAULT_HYPERPARAMETERS, 'n_estimators': 20})
    metrics = evaluate(model, x, y)
    assert set(metrics) == METRICS
    assert metrics['accuracy'] == pytest.approx(1.0)


def test_evaluate_reports_the_confusion_counts_of_the_hard_predictions() -> None:
    rng = np.random.default_rng(2)
    y = (rng.random(200) < 0.5).astype(np.int32)
    # weak signal: some calls of each kind
    x = (y[:, None] + rng.normal(0.0, 1.0, (200, 2))).astype(np.float32)
    model = fit(x, y, {**DEFAULT_HYPERPARAMETERS, 'n_estimators': 50})
    called = model.predict(x) == 1
    metrics = evaluate(model, x, y)
    tp, fp = int((called & (y == 1)).sum()), int((called & (y == 0)).sum())
    assert metrics['truePositives'] == tp
    assert tp and fp, 'fixture no longer gives true and false positives'
    assert metrics['falsePositives'] == fp
    assert metrics['falseNegatives'] == int((~called & (y == 1)).sum())
    assert metrics['trueNegatives'] == int((~called & (y == 0)).sum())
    assert metrics['precision'] == pytest.approx(tp / (tp + fp))
    assert metrics['recall'] == pytest.approx(tp / int((y == 1).sum()))


def test_evaluate_confusion_counts_sum_the_weights(overlapping) -> None:
    x, y = overlapping
    model = fit(x, y, {**DEFAULT_HYPERPARAMETERS, 'n_estimators': 7})
    weights = np.where(np.arange(len(y)) % 2 == 0, 5.0, 1.0)
    metrics = evaluate(model, x, y, weights)
    counts = ('truePositives', 'falsePositives', 'falseNegatives', 'trueNegatives')
    assert sum(metrics[c] for c in counts) == pytest.approx(weights.sum())


def test_average_precision_is_computed_from_scores_as_gentropy_does(overlapping) -> None:
    """gentropy#1283 moved `averagePrecision` to the scores; the hard-label value is kept apart."""
    from sklearn.metrics import average_precision_score

    x, y = overlapping
    model = fit(x, y, {**DEFAULT_HYPERPARAMETERS, 'n_estimators': 7})
    metrics = evaluate(model, x, y)
    assert metrics['averagePrecision'] == pytest.approx(average_precision_score(y, model.predict_proba(x)[:, 1]))
    assert metrics['averagePrecisionFromLabels'] == pytest.approx(average_precision_score(y, model.predict(x)))
    assert metrics['averagePrecision'] != metrics['averagePrecisionFromLabels']


def test_association_unit_weights_keep_small_units_and_damp_large_ones() -> None:
    """min(1, sqrt(5 / n)): a unit of 2 keeps full weight, a unit of 20 gets sqrt(5 / 20) = 0.5."""
    frame = pl.DataFrame({
        'credibleSetId': ['a', 'b'] + [f'r{i}' for i in range(20)],
        'associationUnitId': ['small', 'small'] + ['large'] * 20,
    })
    weights = association_unit_weights(frame)
    assert weights.mean() == pytest.approx(1.0)
    assert weights[0] / weights[2] == pytest.approx(2.0)


def test_association_unit_weights_with_k_none_count_each_unit_once() -> None:
    frame = pl.DataFrame({
        'credibleSetId': ['a', 'a', 'b', 'b', 'b', 'c', 'd', 'd'],
        'associationUnitId': ['u1', 'u1', 'u1', 'u1', 'u1', 'u1', 'u2', 'u2'],
    })
    weights = association_unit_weights(frame, None)
    assert weights.mean() == pytest.approx(1.0)
    per_locus = dict(zip(frame['credibleSetId'], weights, strict=True))
    assert per_locus['a'] + per_locus['b'] + per_locus['c'] == pytest.approx(per_locus['d'])


def test_association_unit_weights_with_k_none_match_gentropy_example() -> None:
    """The doctest of gentropy `LocusToGeneTrainer.association_unit_weights` (gentropy#1314), which uses 1/n."""
    frame = pl.DataFrame({
        'credibleSetId': ['cs1', 'cs1', 'cs2', 'cs2', 'cs3', 'cs3'],
        'associationUnitId': ['u1', 'u1', 'u1', 'u1', 'u2', 'u2'],
    })
    assert association_unit_weights(frame, None).round(2).tolist() == [0.75, 0.75, 0.75, 0.75, 1.5, 1.5]


def test_a_credible_set_without_a_unit_is_its_own_unit() -> None:
    frame = pl.DataFrame(
        {'credibleSetId': ['a', 'b'], 'associationUnitId': [None, None]},
        schema={'credibleSetId': pl.String, 'associationUnitId': pl.String},
    )
    assert association_unit_weights(frame).tolist() == [1.0, 1.0]


def test_top_one_accuracy_counts_positives_ranked_first() -> None:
    ids = ['a', 'a', 'b', 'b']
    y = np.array([1, 0, 1, 0])
    scores = np.array([0.9, 0.1, 0.2, 0.8])
    assert top_one_accuracy(ids, y, scores) == pytest.approx(0.5)
    assert top_one_accuracy(ids, y, scores, np.array([3.0, 3.0, 1.0, 1.0])) == pytest.approx(0.75)


def test_evaluate_applies_the_sample_weights(overlapping) -> None:
    x, y = overlapping
    model = fit(x, y, {**DEFAULT_HYPERPARAMETERS, 'n_estimators': 7})
    weights = np.where(np.arange(len(y)) % 2 == 0, 5.0, 1.0)
    assert evaluate(model, x, y)['averagePrecision'] != evaluate(model, x, y, weights)['averagePrecision']


def test_fit_uses_the_sample_weights(overlapping) -> None:
    x, y = overlapping
    hyperparameters = {**DEFAULT_HYPERPARAMETERS, 'n_estimators': 7}
    weights = np.where(y == 1, 5.0, 1.0)
    unweighted = fit(x, y, hyperparameters).predict_proba(x)[:, 1]
    weighted = fit(x, y, hyperparameters, weights).predict_proba(x)[:, 1]
    assert not np.allclose(unweighted, weighted)


def test_save_and_load_round_trip(separable, tmp_path) -> None:
    x, y = separable
    model = fit(x, y, {**DEFAULT_HYPERPARAMETERS, 'n_estimators': 7})
    path = tmp_path / 'model' / 'classifier.skops'
    save_model(model, str(path))
    assert path.exists()
    np.testing.assert_array_equal(load_model(str(path)).predict_proba(x), model.predict_proba(x))


def test_save_model_rejects_a_path_that_is_not_skops(tmp_path) -> None:
    with pytest.raises(ValueError, match=r'\.skops'):
        save_model(object(), str(tmp_path / 'classifier.json'))


def test_missingness_counts_null_and_zero_as_missing() -> None:
    frame = pl.DataFrame({'a': [0.0, 1.0, 2.0, 3.0], 'b': [1.0, 1.0, 1.0, 1.0]})
    assert missingness(frame, ['a', 'b']) == {'a': 0.25, 'b': 0.0}


@pytest.fixture
def recording_storage(monkeypatch):
    """Replace `StorageHandle` in `model` with a recorder, and hand back what it recorded.

    Lets the `gs://` path be exercised without a bucket: the point of the tests below is which
    abstraction the bytes travel through, not that GCS accepts them.
    """
    store: dict[str, bytes] = {}

    class _Handle:
        def __init__(self, location: str) -> None:
            self.location = location

        def write(self, data: bytes) -> None:
            store[self.location] = data

        def read(self) -> tuple[bytes, None]:
            return store[self.location], None

    monkeypatch.setattr('pts.transformers.l2g.model.StorageHandle', _Handle)
    return store


def test_save_model_writes_a_cloud_uri_through_storage_handle(
    separable, tmp_path, monkeypatch, recording_storage
) -> None:
    """`pathlib` collapses `gs://` to `gs:/` and writes to local disk without complaining.

    In production every destination arrives resolved against `release_uri`, so it is a `gs://…`
    URI. A `sio.dump(model, path)` there leaves the model beside the container's working
    directory, the release ships without a classifier, and the step still goes green because the
    prediction task reads the same collapsed local path back. This fails if that returns.
    """
    x, y = separable
    model = fit(x, y, {**DEFAULT_HYPERPARAMETERS, 'n_estimators': 7})
    uri = 'gs://a-release-bucket/etc/model/locus_to_gene_model/classifier.skops'
    monkeypatch.chdir(tmp_path)

    save_model(model, uri)

    assert list(recording_storage) == [uri]
    assert not (tmp_path / 'gs:').exists(), 'the model was written to a local gs:/ tree'


def test_load_model_reads_a_cloud_uri_through_storage_handle(
    separable, tmp_path, monkeypatch, recording_storage
) -> None:
    """The symmetric read, so `l2g_predict` can load a model that only exists in the bucket."""
    x, y = separable
    model = fit(x, y, {**DEFAULT_HYPERPARAMETERS, 'n_estimators': 7})
    uri = 'gs://a-release-bucket/etc/model/locus_to_gene_model/classifier.skops'
    monkeypatch.chdir(tmp_path)
    save_model(model, uri)

    np.testing.assert_array_equal(load_model(uri).predict_proba(x), model.predict_proba(x))
    assert not (tmp_path / 'gs:').exists()


def test_unit_weight_k_reads_null_as_one_over_n() -> None:
    assert unit_weight_k({}) == DEFAULT_UNIT_WEIGHT_K
    assert unit_weight_k({'association_unit_weight_k': 3}) == 3.0
    assert unit_weight_k({'association_unit_weight_k': None}) is None
