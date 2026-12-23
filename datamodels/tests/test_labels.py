"""View labels: the values a view adds to its output's, each a field of another output looked up by id.

A label is a column after the output's, or a field after the output's in a struct on its key's path.
"""

import dataclasses

import polars as pl
import pytest

from ot_datamodels import DatasetModel
from ot_datamodels.derive import label_depth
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
        'transcript_consequence_by_variant_view',
        'enhancer_to_gene_view',
        'study_view',
        'drug_mechanism_of_action_by_drug_view',
        'colocalisation_by_credible_set_view',
    }


def test_only_views_have_labels() -> None:
    assert not [name for name, model in discover_models().items() if model.labels and name not in VIEWS]


@pytest.mark.parametrize('name', sorted(LABELLED))
def test_the_labels_are_the_last_values_in_order(name: str) -> None:
    """The top-level labels are the last columns; the others, the last fields of their parent struct."""
    model = LABELLED[name]
    columns = list(_fields(model))
    top = [path for path in model.labels if '/' not in path]
    assert columns[len(columns) - len(top) :] == top
    paths = [path for path, _ in walk(dataset_spec(model))]
    for parent in {path.rpartition('/')[0] for path in model.labels if '/' in path}:
        children = [p for p in paths if p.rpartition('/')[0] == parent and not p.endswith('[]')]
        labels = [p for p in model.labels if p.rpartition('/')[0] == parent]
        assert children[len(children) - len(labels) :] == labels, parent


@pytest.mark.parametrize('name', sorted(LABELLED))
def test_a_label_is_its_outputs_field_made_nullable_and_keyed_on_a_view_value(name: str) -> None:
    """A key beside the label gives the nullable field; one in lists, a non-null list per list of nullable fields."""
    model = LABELLED[name]
    paths = dict(walk(dataset_spec(model)))
    for column, label in model.labels.items():
        output, field, key = label.output, label.field, label.key
        assert output.is_concrete(), column
        assert len(dataset_spec(output).primary_key) == 1, column
        assert key in paths, column
        # a key in a label column is an earlier label's (a chained lookup)
        key_column = key.split('/')[0].removesuffix('[]')
        if key_column in model.labels:
            assert list(model.labels).index(key_column) < list(model.labels).index(column), column
        node = paths[column]
        for _ in range(label_depth(column, label)):
            assert node.kind == 'list' and not node.nullable, column
            assert node.element is not None
            node = node.element
        assert node.nullable, column
        assert dataclasses.replace(node, nullable=False) == dataclasses.replace(
            _fields(output)[field].node, nullable=False
        ), column


@pytest.mark.parametrize('name', sorted(LABELLED))
def test_a_label_is_served_low_cardinality_unless_marked(name: str) -> None:
    """A LowCardinality label is a string; one marked otherwise is served as its field."""
    model = LABELLED[name]
    serving = model.clickhouse
    assert serving is not None
    paths = dict(walk(dataset_spec(model)))
    lows = label_paths(model.labels)
    assert lows <= serving.low_cardinality
    assert all(paths[path].dtype == pl.String() for path in lows), name
    for path, label in model.labels.items():
        if not label.low_cardinality:
            assert not {p for p in serving.low_cardinality if p.startswith(path)}, path
