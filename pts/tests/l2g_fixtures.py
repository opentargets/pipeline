"""An L2G training workspace on disk: tiny inputs for l2g_train, and where it writes."""

from pathlib import Path

import numpy as np
import polars as pl

from pts.transformers.l2g.features import FEATURES
from tests.credible_set_fixtures import published_credible_set


def write_workspace(tmp_path: Path) -> Path:
    """Write a feature matrix, credible set, gold standard and pinned test set under `tmp_path`."""
    rng = np.random.default_rng(0)
    loci = [f'sl{i}' for i in range(40)]
    genes = [f'ENSG{i % 8:011d}' for i in range(40)]

    matrix = pl.DataFrame(
        {
            'credibleSetId': loci,
            'geneId': genes,
            'isProteinCoding': [1] * 40,
            **{name: rng.random(40) for name in FEATURES},
        }
    )
    (tmp_path / 'fm').mkdir()
    matrix.write_parquet(tmp_path / 'fm' / 'part-0.parquet')

    credible = published_credible_set(
        *(
            {'id': locus, 'leadVariantId': f'1_{i}_A_G', 'studyId': f'GCST{i}', 'studyType': 'gwas'}
            for i, locus in enumerate(loci)
        )
    )
    (tmp_path / 'cs').mkdir()
    credible.write_parquet(tmp_path / 'cs' / 'part-0.parquet')

    gold = pl.DataFrame({
        'credibleSetId': loci,
        'geneId': genes,
        'diseaseIds': [['EFO_1']] * 40,
        'variantId': [f'1_{i}_A_G' for i in range(40)],
        'studyId': [f'GCST{i}' for i in range(40)],
        'goldStandardSet': ['positive' if i % 4 == 0 else 'negative' for i in range(40)],
    })
    (tmp_path / 'gs').mkdir()
    gold.write_parquet(tmp_path / 'gs' / 'part-0.parquet')

    pinned = pl.DataFrame({
        'credibleSetId': loci[:8],
        'geneId': genes[:8],
        'goldStandardSet': ['positive' if i % 4 == 0 else 'negative' for i in range(8)],
    })
    (tmp_path / 'pt').mkdir()
    pinned.write_parquet(tmp_path / 'pt' / 'part-0.parquet')

    return tmp_path


def source(workspace: Path) -> dict[str, str]:
    return {
        'feature_matrix': str(workspace / 'fm'),
        'credible_set': str(workspace / 'cs'),
        'gold_standard': str(workspace / 'gs'),
        'predefined_test': str(workspace / 'pt'),
    }


def destination(workspace: Path) -> dict[str, str]:
    out = workspace / 'out'
    return {
        'model': str(out / 'model' / 'classifier.skops'),
        'background': str(out / 'model' / 'shap_background.parquet'),
        'metrics': str(out / 'model' / 'metrics.json'),
        'train_split': str(out / 'train'),
        'test_split': str(out / 'test'),
        'split_stats': str(out / 'split_stats.json'),
    }


SETTINGS = {
    'features_list': list(FEATURES),
    'hyperparameters': {'n_estimators': 5, 'max_depth': 2, 'random_state': 777},
    'train_on_full_dataset': True,
    'shap_background_size': 10,
    'shap_background_seed': 42,
}
