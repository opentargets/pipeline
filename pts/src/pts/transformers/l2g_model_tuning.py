"""Cross-validate L2G hyperparameters on the splits written by `l2g_train`.

Replaces gentropy `LocusToGeneModelTuningStep`. Not in the unified pipeline: run it on demand
after `l2g_train`. Writes `cv_results.json` and `cv_folds.csv`; gentropy's ROC, PR and
confusion-matrix plots are not ported.
"""

import json
from typing import Any

from loguru import logger
from otter.config.model import Config
from otter.storage.synchronous.handle import StorageHandle

from pts.transformers.l2g import model as l2g_model
from pts.transformers.l2g import tuning
from pts.transformers.l2g.features import FEATURES
from pts.transformers.l2g_train import SORT_KEY
from pts.transformers.utils.dataset import scan_dataset


def l2g_model_tuning(
    source: dict[str, str],
    destination: dict[str, str],
    settings: dict[str, Any],
    config: Config,
) -> None:
    """Run the grid and write its results.

    Args:
        source: keys `train_split` and `test_split`, as written by `l2g_train`.
        destination: keys `results` (JSON) and `folds` (CSV).
        settings: keys `features_list`, `hyperparameters`, and optionally `hyperparameter_grid`
            (parameter name to values), `n_splits` (default 5), `seed` (default 42),
            `holdout_only` (default false), `weight_by_association_unit` (default true) and
            `association_unit_weight_k` (default 5).
        config: otter config; unused, accepted for interface compatibility.
    """
    features = list(settings.get('features_list') or FEATURES)
    hyperparameters = dict(settings['hyperparameters'])
    grid = settings.get('hyperparameter_grid') or None
    n_splits = int(settings.get('n_splits', 5))
    seed = int(settings.get('seed', 42))
    holdout_only = bool(settings.get('holdout_only', False))
    weight_by_unit = bool(settings.get('weight_by_association_unit', True))
    unit_k = float(settings.get('association_unit_weight_k', l2g_model.DEFAULT_UNIT_WEIGHT_K))

    train = scan_dataset(source['train_split']).collect().sort(SORT_KEY)
    test = scan_dataset(source['test_split']).collect().sort(SORT_KEY)
    logger.info(f'{train.height} train rows, {test.height} test rows')

    summaries = tuning.tune(
        train, test, features, hyperparameters, grid, n_splits, seed, holdout_only, weight_by_unit, unit_k
    )
    results = {
        'nSplits': 0 if holdout_only else n_splits,
        'seed': seed,
        'validationSize': tuning.VALIDATION_SIZE,
        'weightByAssociationUnit': weight_by_unit,
        'associationUnitWeightK': unit_k,
        'baseHyperparameters': hyperparameters,
        'features': features,
        'configs': summaries,
    }
    StorageHandle(destination['results']).write_text(json.dumps(results, indent=2))
    StorageHandle(destination['folds']).write_text(tuning.fold_rows(summaries).write_csv())
    logger.info(f'{len(summaries)} configs written to {destination["results"]}')
