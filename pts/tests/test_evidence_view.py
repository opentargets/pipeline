"""`evidence_view` writes an evidence output's rows and columns, then the disease and target labels of each row."""

from pathlib import Path
from typing import Any

import polars as pl
import pytest
import yaml
from ot_datamodels.outputs.disease import Disease
from ot_datamodels.outputs.evidence_eva import EvidenceEva
from ot_datamodels.outputs.target import Target
from ot_datamodels.views.evidence_views import EVIDENCE_VIEWS

from pts.schemas.dataset.conform import conform
from pts.tasks.transform import Transform
from pts.transformers.evidence_view import evidence_view, validate
from pts.transformers.utils.dataset import scan_dataset, write_dataset

CONFIG = Path(__file__).parents[1] / 'config.yaml'


def _labels(tmp_path: Path, output: str, id_: str, **field: str) -> str:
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
        'evidence': evidence,
        'disease': _labels(tmp_path, 'disease', eva['diseaseId'], name=Disease.example['name']),
        'target': _labels(tmp_path, 'target', eva['targetId'], approvedSymbol=Target.example['approvedSymbol']),
    }


def test_every_row_is_copied_and_labelled(tmp_path: Path) -> None:
    source = _sources(tmp_path)
    destination = str(tmp_path / 'evidence_eva_view')

    evidence_view(source, destination, None, None)
    validate(source, destination, None, None)

    view = scan_dataset(destination).collect()
    evidence = scan_dataset(source['evidence']).collect()
    assert view.columns == [*evidence.columns, 'diseaseName', 'targetApprovedSymbol']
    assert view.drop('diseaseName', 'targetApprovedSymbol').equals(evidence)
    labels = dict(zip(view['id'], zip(view['diseaseName'], view['targetApprovedSymbol'], strict=True), strict=True))
    labelled = (Disease.example['name'], Target.example['approvedSymbol'])
    assert labels == {EvidenceEva.example['id']: labelled, 'e' * 40: (None, None), 'f' * 40: labelled}


def test_a_view_without_labels_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='has no labels'):
        evidence_view(_sources(tmp_path), str(tmp_path / 'go_view'), None, None)


def test_a_missing_label_source_raises(tmp_path: Path) -> None:
    source = _sources(tmp_path)
    del source['target']
    with pytest.raises(ValueError, match=r"no source for \['target'\]"):
        evidence_view(source, str(tmp_path / 'evidence_eva_view'), None, None)


def test_a_rerun_replaces_the_view(tmp_path: Path) -> None:
    source = _sources(tmp_path)
    destination = str(tmp_path / 'evidence_eva_view')

    evidence_view(source, destination, None, None)
    evidence_view(source, destination, None, None)

    assert scan_dataset(destination).collect().height == 3


def _destinations(task: dict[str, Any]) -> list[str]:
    destination = task.get('destination')
    paths = destination.values() if isinstance(destination, dict) else [destination]
    return [p for p in paths if isinstance(p, str)]


def _tasks() -> list[dict[str, Any]]:
    steps: dict[str, list[dict[str, Any]]] = yaml.safe_load(CONFIG.read_text())['steps']
    return [{'step': step, **task} for step, tasks in steps.items() for task in tasks or []]


def test_every_evidence_view_is_written_from_its_output_and_the_labels() -> None:
    tasks = [t for t in _tasks() if t.get('transformer') == 'evidence_view']
    assert sorted(t['destination'].removeprefix('view/') for t in tasks) == sorted(
        m.dataset_name for m in EVIDENCE_VIEWS
    )
    for task in tasks:
        evidence = task['destination'].removeprefix('view/').removesuffix('_view')
        assert task['source'] == {
            'evidence': f'output/{evidence}',
            'disease': 'output/disease',
            'target': 'output/target',
        }, task['name']
        producers = [
            t['name'] for t in _tasks() if t['step'] == task['step'] and f'output/{evidence}' in _destinations(t)
        ]
        assert producers == task['requires'], task['name']
    assert Transform.load_output_validation('evidence_view').hook is validate
