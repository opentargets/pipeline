"""Every discovered dataset model, output or view, accepts its own example."""

import json

import pytest

from ot_datamodels import DatasetModel
from ot_datamodels.discovery import discover_models

MODELS = sorted(discover_models().values(), key=lambda model: model.dataset_name)


@pytest.mark.parametrize('model', MODELS, ids=lambda model: model.dataset_name)
def test_example_is_valid(model: type[DatasetModel]) -> None:
    # JSON mode: strict Python mode takes only the member itself for an enum
    model.model_validate_json(json.dumps(model.example, default=str))
