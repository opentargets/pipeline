"""Cross-validation and grid search for the L2G classifier.

Ports gentropy `LocusToGeneModelTuningStep` and the `cross_validate` path of
`LocusToGeneTrainer`. Each fold is a fresh `hierarchical_split` of the training split with seed
`seed + fold`, as in gentropy, so folds can overlap. Fits use the same association-unit weights as
`l2g_train`; gentropy fits unweighted.
"""

from collections.abc import Sequence
from itertools import product
from typing import Any

import numpy as np
import polars as pl
from loguru import logger
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split

from pts.transformers.l2g import model as l2g_model
from pts.transformers.l2g.gold_standard import LABEL_COLUMN

VALIDATION_SIZE = 0.15
"""Share of positive genes put in a fold's validation set, as in gentropy."""

SCORE_THRESHOLD = 0.5
"""Score at which a gene counts as called in the locus statistics."""


def hierarchical_split(
    frame: pl.DataFrame,
    validation_size: float = VALIDATION_SIZE,
    seed: int = 777,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split rows into fold train and validation sets on positive genes, then on credible sets.

    Ports gentropy `LocusToGeneTrainer.hierarchical_split`. Positive genes, ordered by their number
    of positive rows, are split with `train_test_split`. A credible set goes to train when it has a
    positive train gene, else to validation when it has a positive validation gene; it takes all its
    rows. Credible sets with no positive are dropped. Ties in the gene count are ordered by `geneId`
    here; gentropy leaves them in pandas sort order, so folds can differ when counts tie.

    This is looser than `split.derive_splits`, which builds the holdout: a fold-train credible set
    can hold a validation gene, as a negative row or as a second positive, where `derive_splits`
    drops any training credible set with a test gene. Fold metrics are therefore not on the same
    footing as the holdout row.

    Args:
        frame: rows with `credibleSetId`, `geneId` and integer labels.
        validation_size: share of positive genes for validation.
        seed: `random_state` of `train_test_split`.

    Returns:
        `(train, validation)`, each in the row order of `frame`.
    """
    positives = frame.filter(pl.col(LABEL_COLUMN) == 1)
    genes = (
        positives.group_by('geneId')
        .len()
        .sort(['len', 'geneId'], descending=[True, False])['geneId']
        .to_list()
    )
    train_genes, validation_genes = train_test_split(
        genes, test_size=validation_size, shuffle=True, random_state=seed
    )
    train_loci = positives.filter(pl.col('geneId').is_in(train_genes))['credibleSetId'].unique()
    validation_loci = positives.filter(
        pl.col('geneId').is_in(validation_genes) & ~pl.col('credibleSetId').is_in(train_loci.implode())
    )['credibleSetId'].unique()
    train = frame.filter(pl.col('credibleSetId').is_in(train_loci.implode()))
    validation = frame.filter(pl.col('credibleSetId').is_in(validation_loci.implode()))
    return train, validation


def expand_grid(grid: dict[str, Sequence[Any]] | None) -> list[dict[str, Any]]:
    """List every combination of a hyperparameter grid.

    Args:
        grid: parameter name to the values to try, or None.

    Returns:
        One dict per combination, in grid order; `[{}]` for no grid.

    Raises:
        TypeError: a parameter's values are not a list.
    """
    if not grid:
        return [{}]
    for name, values in grid.items():
        if isinstance(values, str) or not isinstance(values, Sequence):
            raise TypeError(f'hyperparameter_grid.{name} must be a list of values, got {values!r}')
    names = list(grid)
    return [dict(zip(names, values, strict=True)) for values in product(*(grid[name] for name in names))]


def locus_stats(credible_set_ids: Sequence[str], scores: np.ndarray) -> dict[str, int]:
    """Count credible sets by how many genes score at or above `SCORE_THRESHOLD`.

    Args:
        credible_set_ids: credible set of each row.
        scores: predicted probabilities of the positive class.

    Returns:
        `nLoci`, `nLociOneGeneAbove` and `nLociNoGeneAbove`.
    """
    above = (
        pl.DataFrame({'cs': list(credible_set_ids), 'above': scores >= SCORE_THRESHOLD})
        .group_by('cs')
        .agg(pl.col('above').sum())['above']
    )
    return {
        'nLoci': above.len(),
        'nLociOneGeneAbove': int((above == 1).sum()),
        'nLociNoGeneAbove': int((above == 0).sum()),
    }


def evaluate(
    model: Any,
    frame: pl.DataFrame,
    features: Sequence[str],
    unit_k: float | None,
) -> dict[str, dict[str, float]]:
    """Score one validation or held-out set, unweighted and with the training weights.

    Args:
        model: a fitted classifier.
        frame: rows with features, labels, `credibleSetId` and `associationUnitId`.
        features: feature names, in fitted order.
        unit_k: `k` of `l2g_model.association_unit_weights`; None for 1/n.

    Returns:
        `heldOut` and `heldOutUnitWeighted`: `l2g_model.evaluate` metrics plus `logLoss` and, in
        `heldOut`, the locus statistics.
    """
    x, y = l2g_model.to_matrix(frame, features), l2g_model.to_labels(frame)
    ids = frame['credibleSetId'].to_list()
    scores = model.predict_proba(x)[:, 1]
    blocks = {}
    for name, weights in (
        ('heldOut', None),
        ('heldOutUnitWeighted', l2g_model.association_unit_weights(frame, unit_k)),
    ):
        metrics = l2g_model.evaluate(model, x, y, weights, credible_set_ids=ids)
        metrics['logLoss'] = float(log_loss(y, scores, sample_weight=weights, labels=[0, 1]))
        blocks[name] = metrics
    blocks['heldOut'] |= locus_stats(ids, scores)
    return blocks


def fit_and_evaluate(
    train: pl.DataFrame,
    validation: pl.DataFrame,
    features: Sequence[str],
    hyperparameters: dict[str, Any],
    weight_by_unit: bool,
    unit_k: float | None,
) -> dict[str, dict[str, float]]:
    """Fit on `train` as `l2g_train` does and evaluate on `validation`.

    Args:
        train: fit rows.
        validation: evaluation rows.
        features: feature names, in fitted order.
        hyperparameters: passed to `XGBClassifier`.
        weight_by_unit: fit with association-unit weights.
        unit_k: `k` of `l2g_model.association_unit_weights`; None for 1/n.

    Returns:
        The blocks of `evaluate`.
    """
    fitted = l2g_model.fit(
        l2g_model.to_matrix(train, features),
        l2g_model.to_labels(train),
        hyperparameters,
        l2g_model.association_unit_weights(train, unit_k) if weight_by_unit else None,
    )
    return evaluate(fitted, validation, features, unit_k)


def summarise(folds: list[dict[str, dict[str, float]]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Mean and standard deviation of each metric over folds.

    Args:
        folds: `evaluate` blocks, one per fold.

    Returns:
        `(mean, std)`, each block name to metric name to value.
    """
    mean: dict[str, Any] = {}
    std: dict[str, Any] = {}
    for block in folds[0]:
        mean[block] = {key: float(np.mean([fold[block][key] for fold in folds])) for key in folds[0][block]}
        std[block] = {key: float(np.std([fold[block][key] for fold in folds])) for key in folds[0][block]}
    return mean, std


def tune(
    train: pl.DataFrame,
    test: pl.DataFrame,
    features: Sequence[str],
    hyperparameters: dict[str, Any],
    grid: dict[str, Sequence[Any]] | None,
    n_splits: int,
    seed: int,
    holdout_only: bool,
    weight_by_unit: bool,
    unit_k: float | None,
) -> list[dict[str, Any]]:
    """Cross-validate every grid config on `train`, then fit it on `train` and score `test`.

    Args:
        train: the training split.
        test: the held-out split.
        features: feature names, in fitted order.
        hyperparameters: base `XGBClassifier` parameters; each config overrides some of them.
        grid: parameter name to values, or None for the base parameters only.
        n_splits: CV folds per config.
        seed: fold `i` (from 0) splits with seed `seed + i`.
        holdout_only: skip the CV folds.
        weight_by_unit: fit with association-unit weights.
        unit_k: `k` of `l2g_model.association_unit_weights`; None for 1/n.

    Returns:
        One summary per config: `configId`, `hyperparameters` (the grid values), `folds`, `mean`,
        `std` and `holdout`.
    """
    splits = (
        []
        if holdout_only
        else [hierarchical_split(train, seed=seed + fold) for fold in range(n_splits)]
    )
    for fold, (fold_train, fold_validation) in enumerate(splits, start=1):
        logger.info(
            f'fold {fold}: {fold_train["credibleSetId"].n_unique()} train and '
            f'{fold_validation["credibleSetId"].n_unique()} validation credible sets'
        )

    summaries = []
    configs = expand_grid(grid)
    for config_id, config in enumerate(configs):
        parameters = hyperparameters | config
        logger.info(f'config {config_id + 1}/{len(configs)}: {config}')
        folds = [
            fit_and_evaluate(fold_train, fold_validation, features, parameters, weight_by_unit, unit_k)
            for fold_train, fold_validation in splits
        ]
        mean, std = summarise(folds) if folds else ({}, {})
        summaries.append({
            'configId': config_id,
            'hyperparameters': config,
            'folds': [{'fold': fold, **blocks} for fold, blocks in enumerate(folds, start=1)],
            'mean': mean,
            'std': std,
            'holdout': fit_and_evaluate(train, test, features, parameters, weight_by_unit, unit_k),
        })
    return summaries


def fold_rows(summaries: list[dict[str, Any]]) -> pl.DataFrame:
    """Flatten the summaries to one row per config, fold and weighting.

    Args:
        summaries: output of `tune`.

    Returns:
        Columns `configId`, the grid parameters, `fold` (`1`.. or `holdout`), `weighting`
        (`heldOut` or `heldOutUnitWeighted`) and one column per metric.
    """
    rows = []
    for summary in summaries:
        evaluations = [(str(fold['fold']), fold) for fold in summary['folds']]
        evaluations.append(('holdout', summary['holdout']))
        rows.extend(
            {
                'configId': summary['configId'],
                **summary['hyperparameters'],
                'fold': fold,
                'weighting': weighting,
                **blocks[weighting],
            }
            for fold, blocks in evaluations
            for weighting in ('heldOut', 'heldOutUnitWeighted')
        )
    return pl.DataFrame(rows, infer_schema_length=None)
