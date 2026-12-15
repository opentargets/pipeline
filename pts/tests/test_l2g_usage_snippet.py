"""The L2G model card's usage snippet (a pos asset) runs against a model pts trains and reproduces pts's scores.

The snippet is what users copy from the Hugging Face card. Running it here, with pts's own libraries,
fails the pull request that breaks it: a library upgrade, a change to config.json's keys or to the
snippet itself.
"""

import json
import runpy
import shutil
from pathlib import Path

import huggingface_hub
import numpy as np
import polars as pl
import pytest
import yaml

from pts.transformers.l2g.model import load_model, to_matrix
from pts.transformers.l2g_train import l2g_train
from tests.l2g_fixtures import SETTINGS, destination, source, write_workspace

ASSET = Path(__file__).parents[2] / 'pos' / 'config' / 'huggingface' / 'locus_to_gene'


@pytest.fixture
def repo(tmp_path) -> Path:
    """A folder laid out like the Hub repo, holding a model pts trained on the fixture data."""
    workspace = write_workspace(tmp_path)
    out = destination(workspace)
    l2g_train(source(workspace), out, dict(SETTINGS), None)
    folder = tmp_path / 'repo'
    folder.mkdir()
    shutil.copy(out['model'], folder / 'classifier.skops')
    shutil.copy(out['background'], folder / 'shap_background.parquet')
    shutil.copy(next(Path(out['test_split']).glob('*.parquet')), folder / 'test.parquet')
    facts = yaml.safe_load((ASSET / 'model.yaml').read_text(encoding='utf-8'))
    metrics = json.loads(Path(out['metrics']).read_text(encoding='utf-8'))
    config = {'features': metrics['features'], **facts['config']}
    (folder / 'config.json').write_text(json.dumps(config))
    return folder


def test_the_usage_snippet_reproduces_pts_scores(repo, monkeypatch):
    downloads: list[tuple[str, str]] = []

    def snapshot_download(repo_id: str, revision: str) -> str:
        downloads.append((repo_id, revision))
        return str(repo)

    monkeypatch.setattr(huggingface_hub, 'snapshot_download', snapshot_download)
    out = runpy.run_path(str(ASSET / 'usage.py'))

    assert downloads == [('opentargets/locus_to_gene', 'main')]
    test = pl.read_parquet(repo / 'test.parquet')
    features = json.loads((repo / 'config.json').read_text())['features']
    scores = out['scores']
    assert scores.shape == (test.height,)
    assert ((scores >= 0) & (scores <= 1)).all()
    expected = load_model(str(repo / 'classifier.skops')).predict_proba(to_matrix(test, features))[:, 1]
    np.testing.assert_array_equal(scores, expected)
    assert np.asarray(out['shap_values']).shape == (min(10, test.height), len(features))
