"""View labels: the columns a view adds after its output's, each a field of another output looked up by id."""

import dataclasses

import pytest

from ot_datamodels import DatasetModel
from ot_datamodels.discovery import VIEWS_PACKAGE, discover_datasets, discover_models
from ot_datamodels.spec import dataset_spec, walk
from ot_datamodels.views.evidence_views import EVIDENCE_VIEWS, label_paths

VIEWS = discover_datasets(VIEWS_PACKAGE)
LABELLED = {name: model for name, model in VIEWS.items() if model.labels}


def _fields(model: type[DatasetModel]):
    return {f.name: f for f in dataset_spec(model).fields}


def test_the_labelled_views_are_the_evidence_views_and_the_clinical_splits() -> None:
    assert set(LABELLED) == {m.dataset_name for m in EVIDENCE_VIEWS} | {
        'clinical_indication_by_drug_view',
        'clinical_indication_by_disease_view',
        'clinical_target_by_target_view',
        'pharmacogenomics_view',
        'variant_view',
        'enhancer_to_gene_view',
        'study_view',
        'drug_mechanism_of_action_by_drug_view',
    }


def test_only_views_have_labels() -> None:
    assert not [name for name, model in discover_models().items() if model.labels and name not in VIEWS]


@pytest.mark.parametrize('name', sorted(LABELLED))
def test_the_labels_are_the_last_columns_in_order(name: str) -> None:
    model = LABELLED[name]
    columns = list(_fields(model))
    assert columns[-len(model.labels) :] == list(model.labels)


@pytest.mark.parametrize('name', sorted(LABELLED))
def test_a_label_is_its_outputs_field_made_nullable_and_keyed_on_a_view_value(name: str) -> None:
    """A top-level key gives the nullable field; a key inside lists, a non-null list per list of nullable fields."""
    model = LABELLED[name]
    fields = _fields(model)
    paths = dict(walk(dataset_spec(model)))
    for column, (output, field, key) in model.labels.items():
        assert output.is_concrete(), column
        assert len(dataset_spec(output).primary_key) == 1, column
        assert key in paths and key.split('/')[0].removesuffix('[]') not in model.labels, column
        node = fields[column].node
        for _ in range(key.count('[]')):
            assert node.kind == 'list' and not node.nullable, column
            assert node.element is not None
            node = node.element
        assert node.nullable, column
        assert dataclasses.replace(node, nullable=False) == dataclasses.replace(
            _fields(output)[field].node, nullable=False
        ), column


@pytest.mark.parametrize('name', sorted(LABELLED))
def test_a_label_is_served_low_cardinality(name: str) -> None:
    serving = LABELLED[name].clickhouse
    assert serving is not None
    assert label_paths(LABELLED[name].labels) <= serving.low_cardinality
