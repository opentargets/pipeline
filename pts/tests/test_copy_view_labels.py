"""`copy_view` writes a labelled view: its output's rows and columns, then each row's labels from other outputs."""

from pathlib import Path
from typing import Any

import polars as pl
import pytest
import yaml
from ot_datamodels.base import DatasetModel
from ot_datamodels.discovery import VIEWS_PACKAGE, discover_models
from ot_datamodels.outputs.disease import Disease
from ot_datamodels.outputs.evidence_eva import EvidenceEva
from ot_datamodels.outputs.evidence_intogen import EvidenceIntogen
from ot_datamodels.outputs.so import So
from ot_datamodels.outputs.target import Target
from ot_datamodels.outputs.variant import Variant
from ot_datamodels.polars import to_polars_schema
from ot_datamodels.views.evidence_views import EVIDENCE_VIEWS

from pts.schemas.dataset.conform import conform
from pts.tasks.transform import Transform
from pts.transformers.copy_view import copy_view, join_labels, validate
from pts.transformers.utils.dataset import scan_dataset, write_dataset

CONFIG = Path(__file__).parents[1] / 'config.yaml'


def labels(tmp_path: Path, output: str, id_: str, **field: str) -> str:
    """An output of one row holding only its id and the labelled field, all the transformer reads."""
    path = str(tmp_path / output)
    write_dataset(pl.DataFrame({'id': [id_], **{k: [v] for k, v in field.items()}}), path)
    return path


def _sources(tmp_path: Path) -> dict[str, str]:
    """Three eva rows: labelled, with an unknown disease and target, and with no variant."""
    eva = EvidenceEva.example
    rows = [
        eva,
        {**eva, 'id': 'e' * 40, 'diseaseId': 'EFO_9999999', 'targetId': 'ENSG99999999999'},
        {**eva, 'id': 'f' * 40, 'variantId': None},
    ]
    evidence = str(tmp_path / 'evidence_eva')
    frame = pl.DataFrame(rows, schema_overrides={'qualityControls': pl.List(pl.String)})
    write_dataset(conform(frame.with_columns(pl.col(pl.Int64).cast(pl.Int32)), EvidenceEva), evidence)
    return {
        'output': evidence,
        'disease': labels(tmp_path, 'disease', eva['diseaseId'], name=Disease.example['name']),
        'target': labels(tmp_path, 'target', eva['targetId'], approvedSymbol=Target.example['approvedSymbol']),
        'so': labels(tmp_path, 'so', eva['variantFunctionalConsequenceId'], label=So.example['label']),
        'variant': _variant(tmp_path, eva['variantId']),
    }


VARIANT_FIELDS = ('chromosome', 'position', 'referenceAllele', 'alternateAllele', 'hgvsId')


def _variant(tmp_path: Path, variant_id: str) -> str:
    """A variant output of one row: the example's labelled fields under `variant_id`."""
    path = str(tmp_path / 'variant')
    schema = to_polars_schema(Variant)
    row = {'variantId': variant_id, **{field: Variant.example[field] for field in VARIANT_FIELDS}}
    write_dataset(pl.DataFrame([row], schema={name: schema[name] for name in row}), path)
    return path


def test_every_row_is_copied_and_labelled(tmp_path: Path) -> None:
    source = _sources(tmp_path)
    destination = str(tmp_path / 'evidence_eva_view')

    copy_view(source, destination, None, None)
    validate(source, destination, None, None)

    view = scan_dataset(destination).collect()
    evidence = scan_dataset(source['output']).collect()
    variant = ['variantChromosome', 'variantPosition', 'variantReferenceAllele', 'variantAlternateAllele']
    added = ['diseaseName', 'targetApprovedSymbol', 'variantFunctionalConsequenceLabel', *variant, 'variantIndexHgvsId']
    assert view.columns == [*evidence.columns, *added]
    assert view.drop(added).equals(evidence)
    assert view['variantFunctionalConsequenceLabel'].to_list() == [So.example['label']] * 3
    located = tuple(Variant.example[field] for field in VARIANT_FIELDS)
    assert view.select(*variant, 'variantIndexHgvsId').rows() == [located, located, (None,) * 5]
    labels = dict(zip(view['id'], zip(view['diseaseName'], view['targetApprovedSymbol'], strict=True), strict=True))
    labelled = (Disease.example['name'], Target.example['approvedSymbol'])
    assert labels == {EvidenceEva.example['id']: labelled, 'e' * 40: (None, None), 'f' * 40: labelled}


def test_a_view_without_labels_takes_the_output_alone(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='has no labels'):
        copy_view(_sources(tmp_path), str(tmp_path / 'go_view'), None, None)


def test_a_view_with_labels_takes_the_label_outputs(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match='has labels'):
        copy_view(_sources(tmp_path)['output'], str(tmp_path / 'evidence_eva_view'), None, None)


def test_a_missing_label_source_raises(tmp_path: Path) -> None:
    source = _sources(tmp_path)
    del source['target'], source['variant']
    with pytest.raises(ValueError, match=r"no source for \['target', 'variant'\]"):
        copy_view(source, str(tmp_path / 'evidence_eva_view'), None, None)


def test_a_key_inside_a_list_gives_a_label_per_element(tmp_path: Path) -> None:
    """Intogen's mutation types: a label in each mutated sample, null for an unknown term."""
    intogen = EvidenceIntogen.example
    (sample,) = intogen['mutatedSamples']
    rows = [
        {**intogen, 'mutatedSamples': [sample, {**sample, 'functionalConsequenceId': 'SO_9999999'}]},
        {**intogen, 'id': 'e' * 40, 'mutatedSamples': []},
    ]
    output = str(tmp_path / 'evidence_intogen')
    frame = pl.DataFrame(rows, schema_overrides={'qualityControls': pl.List(pl.String)})
    write_dataset(conform(frame.with_columns(pl.col(pl.Int64).cast(pl.Int32)), EvidenceIntogen), output)
    source = {
        'output': output,
        'disease': labels(tmp_path, 'disease', intogen['diseaseId'], name=Disease.example['name']),
        'target': labels(tmp_path, 'target', intogen['targetId'], approvedSymbol=Target.example['approvedSymbol']),
        'so': labels(tmp_path, 'so', sample['functionalConsequenceId'], label=So.example['label']),
    }
    destination = str(tmp_path / 'evidence_intogen_view')

    copy_view(source, destination, None, None)
    validate(source, destination, None, None)

    view = scan_dataset(destination).collect()
    consequences = view['mutatedSamples'].list.eval(pl.element().struct.field('functionalConsequenceLabel'))
    assert consequences.to_list() == [[So.example['label'], None], []]


def test_a_rerun_replaces_the_view(tmp_path: Path) -> None:
    source = _sources(tmp_path)
    destination = str(tmp_path / 'evidence_eva_view')

    copy_view(source, destination, None, None)
    copy_view(source, destination, None, None)

    assert scan_dataset(destination).collect().height == 3


def _destinations(task: dict[str, Any]) -> list[str]:
    destination = task.get('destination')
    paths = destination.values() if isinstance(destination, dict) else [destination]
    return [p for p in paths if isinstance(p, str)]


def _tasks() -> list[dict[str, Any]]:
    steps: dict[str, list[dict[str, Any]]] = yaml.safe_load(CONFIG.read_text())['steps']
    return [{'step': step, **task} for step, tasks in steps.items() for task in tasks or []]


def _path(model: type[DatasetModel]) -> str:
    """Where pts writes `model`: a view under `view/`, an output under `output/`."""
    root = 'view' if model.dataset_name in discover_models([VIEWS_PACKAGE]) else 'output'
    return f'{root}/{model.dataset_name}'


def test_every_labelled_view_is_written_from_its_output_and_its_label_outputs() -> None:
    labelled = {name: model for name, model in discover_models([VIEWS_PACKAGE]).items() if model.labels}
    tasks = {t['destination'].removeprefix('view/'): t for t in _tasks() if t.get('transformer') == 'copy_view'}
    assert {m.dataset_name for m in EVIDENCE_VIEWS} <= set(labelled)
    # these join their labels in their own transformers
    own = {
        'variant_view',
        'transcript_consequence_by_variant_view',
        'study_view',
        'drug_mechanism_of_action_by_drug_view',
        'colocalisation_by_credible_set_view',
    }
    assert set(labelled) - set(tasks) == own
    for name in own:
        (task,) = [t for t in _tasks() if f'view/{name}' in _destinations(t)]
        for label in labelled[name].labels.values():
            assert task['source'][label.output.dataset_name] == _path(label.output), name
    for name, model in labelled.items():
        if name in own:
            continue
        task = tasks[name]
        output = task['source']['output']
        assert task['source'] == {
            'output': output,
            **{label.output.dataset_name: _path(label.output) for label in model.labels.values()},
        }, task['name']
        producers = [t['name'] for t in _tasks() if t['step'] == task['step'] and output in _destinations(t)]
        assert producers == task.get('requires', []), task['name']
    assert Transform.load_output_validation('copy_view').hook is validate


def test_a_label_keyed_on_an_earlier_label_chains_the_lookups() -> None:
    """A credible set's study, then the study's trait; null down the chain from an unknown id."""
    frame = pl.LazyFrame({'id': ['a', 'b', 'c'], 'studyLocusId': ['cs1', 'cs2', 'cs9']})
    sets = pl.LazyFrame({'studyLocusId': ['cs1', 'cs2'], 'studyId': ['s1', 's9']})
    studies = pl.LazyFrame({'studyId': ['s1'], 'traitFromSource': ['height']})
    labels = {'studyId': ('studyLocusId', sets), 'traitFromSource': ('studyId', studies)}

    view = join_labels(frame, labels).collect()

    assert view.rows() == [('a', 'cs1', 's1', 'height'), ('b', 'cs2', 's9', None), ('c', 'cs9', None, None)]


def test_a_label_keyed_inside_an_earlier_list_label_gives_one_per_element() -> None:
    """A drug's mechanism targets, then each target's symbol."""
    frame = pl.LazyFrame({'id': ['a', 'b'], 'drugId': ['d1', 'd9']})
    targets = pl.LazyFrame({'drugId': ['d1'], 'drugTargetIds': [['t1', 't9']]})
    symbols = pl.LazyFrame({'drugTargetIds[]': ['t1'], 'drugTargetSymbols': ['T1']})
    labels = {'drugTargetIds': ('drugId', targets), 'drugTargetSymbols': ('drugTargetIds[]', symbols)}

    view = join_labels(frame, labels).collect()

    assert view['drugTargetIds'].to_list() == [['t1', 't9'], None]
    assert view['drugTargetSymbols'].to_list() == [['T1', None], []]
