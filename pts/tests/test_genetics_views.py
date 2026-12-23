"""Tests for the colocalisation_view and l2g_prediction_view transformers and the bucket helper.

Each case carries over a semantic of the serving script it replaces (`colocalisation.sql`, `l2g_predictions.sql`),
or the order pts now fixes.
"""

import importlib
from pathlib import Path

import polars as pl
import pytest
from ot_datamodels import DatasetModel
from ot_datamodels.outputs.biosample import Biosample
from ot_datamodels.outputs.colocalisation import Colocalisation
from ot_datamodels.outputs.l2g_prediction import L2gPrediction
from ot_datamodels.outputs.study import Study
from ot_datamodels.outputs.target import Target
from ot_datamodels.outputs.variant import Variant
from ot_datamodels.polars import to_polars_schema
from ot_datamodels.views.colocalisation_by_credible_set_view import LABELS, ColocalisationByCredibleSetView
from ot_datamodels.views.credible_set_view import CredibleSetView
from ot_datamodels.views.l2g_prediction_by_credible_set_view import L2gPredictionByCredibleSetView
from otter.config.model import Config

from pts.schemas.dataset.validate import validate_dataset
from pts.task_outputs import OutputValidation
from pts.transformers.colocalisation_view import colocalisation_view, colocalisation_view_frame, other_credible_sets
from pts.transformers.l2g_prediction_view import l2g_prediction_view_frame
from pts.transformers.utils.buckets import for_each_bucket, read_bucket, write_buckets


def _rows(model: type[DatasetModel], *rows: dict) -> pl.DataFrame:
    """Output rows, the example overridden, in the output schema (Enums stored)."""
    return pl.DataFrame([model.example | row for row in rows], schema=to_polars_schema(model))


def _id(i: int) -> str:
    return f'{i:032x}'


def _by_key(view: pl.DataFrame) -> dict:
    key, items = view.columns[:2]
    return dict(zip(view[key], view[items].to_list(), strict=True))


# colocalisation

#: no credible set has labels
NO_LABELS = pl.DataFrame(
    schema={c: to_polars_schema(ColocalisationByCredibleSetView)[c] for c in ('otherCredibleSetId', *LABELS)}
)


def _by_set(view: pl.DataFrame) -> dict[str, list[dict]]:
    """The view's rows by credible set, each set's in `idx` order."""
    by_set: dict[str, list[dict]] = {}
    for row in view.sort('credibleSetId', 'idx').iter_rows(named=True):
        by_set.setdefault(row['credibleSetId'], []).append(row)
    return by_set


def _view(rows: pl.DataFrame, others: pl.DataFrame = NO_LABELS) -> pl.DataFrame:
    return colocalisation_view_frame(rows, others)


def test_every_row_is_served_from_both_sides():
    rows = _rows(Colocalisation, {'leftLocusId': _id(1), 'rightLocusId': _id(2), 'rightStudyType': 'eqtl'})

    view = _view(rows)

    assert view.schema == to_polars_schema(ColocalisationByCredibleSetView)
    by_set = _by_set(view)
    assert list(by_set) == [_id(1), _id(2)]
    (left,), (right,) = by_set[_id(1)], by_set[_id(2)]
    assert (left['idx'], left['otherCredibleSetId'], left['rightStudyType']) == (1, _id(2), 'eqtl')
    assert (right['idx'], right['otherCredibleSetId'], right['rightStudyType']) == (1, _id(1), 'gwas')
    shared = ['chromosome', 'colocalisationMethod', 'numberColocalisingVariants', 'h3', 'h4', 'clpp']
    expected = {k: Colocalisation.example[k] for k in shared}
    assert {k: left[k] for k in shared} == {k: right[k] for k in shared} == expected
    assert {left[c] for c in LABELS} == {None}


def test_a_gwas_pair_listed_both_ways_is_served_once_per_set():
    """`groupArrayDistinct`: the swapped side of (A, B, gwas) is (B, A, gwas), the as-is side of the reverse row."""
    rows = _rows(
        Colocalisation,
        {'leftLocusId': _id(1), 'rightLocusId': _id(2), 'rightStudyType': 'gwas', 'betaRatioSignAverage': None},
        {'leftLocusId': _id(2), 'rightLocusId': _id(1), 'rightStudyType': 'gwas', 'betaRatioSignAverage': None},
        {'leftLocusId': _id(1), 'rightLocusId': _id(2), 'rightStudyType': 'gwas', 'betaRatioSignAverage': None},
    )

    by_set = _by_set(_view(rows))

    assert [len(by_set[_id(1)]), len(by_set[_id(2)])] == [1, 1]
    assert by_set[_id(1)][0]['betaRatioSignAverage'] is None


def test_tuples_differing_in_any_field_are_kept():
    rows = _rows(
        Colocalisation,
        {'leftLocusId': _id(1), 'rightLocusId': _id(2), 'rightStudyType': 'gwas', 'h3': 0.1},
        {'leftLocusId': _id(2), 'rightLocusId': _id(1), 'rightStudyType': 'gwas', 'h3': 0.2},
    )

    by_set = _by_set(_view(rows))

    assert [t['h3'] for t in by_set[_id(1)]] == [0.1, 0.2]


def test_tuples_are_numbered_in_the_order_of_every_field():
    rows = _rows(
        Colocalisation,
        {'leftLocusId': _id(1), 'rightLocusId': _id(9), 'rightStudyType': 'eqtl'},
        {'leftLocusId': _id(1), 'rightLocusId': _id(3), 'rightStudyType': 'pqtl', 'h4': 0.9},
        {'leftLocusId': _id(1), 'rightLocusId': _id(3), 'rightStudyType': 'pqtl', 'h4': 0.5},
        {'leftLocusId': _id(1), 'rightLocusId': _id(3), 'rightStudyType': 'tuqtl'},
        {
            'leftLocusId': _id(1),
            'rightLocusId': _id(3),
            'rightStudyType': 'pqtl',
            'h4': 0.5,
            'betaRatioSignAverage': None,
        },
    )

    tuples = _by_set(_view(rows))[_id(1)]

    # rightStudyType in the vocabulary's order, as the Enum8; a null last
    assert [
        (t['idx'], t['otherCredibleSetId'][-1], t['rightStudyType'], t['h4'], t['betaRatioSignAverage'])
        for t in tuples
    ] == [
        (1, '3', 'tuqtl', Colocalisation.example['h4'], 1.0),
        (2, '3', 'pqtl', 0.5, 1.0),
        (3, '3', 'pqtl', 0.5, None),
        (4, '3', 'pqtl', 0.9, 1.0),
        (5, '9', 'eqtl', Colocalisation.example['h4'], 1.0),
    ]


def _write(frame: pl.DataFrame, folder: Path) -> str:
    folder.mkdir(parents=True)
    frame.write_parquet(folder / 'part-00000.parquet')
    return str(folder)


def _label_sources(tmp_path: Path, *credible_sets: dict) -> dict[str, str]:
    """Each label's output by dataset name: the credible set view's `credible_sets`, every other output's example."""
    sources = {
        model.dataset_name: _write(_rows(model, {}), tmp_path / 'labels' / model.dataset_name)
        for model in {label.output for label in LABELS.values()} - {CredibleSetView}
    }
    sources['credible_set_view'] = _write(_rows(CredibleSetView, *credible_sets), tmp_path / 'labels' / 'cs')
    return sources


def test_the_labels_describe_the_other_credible_set(tmp_path: Path):
    """The lookups chain: the other set gives its study and lead variant, the study its target and biosample."""
    study, variant = Study.example, Variant.example
    sources = _label_sources(
        tmp_path,
        {
            'credibleSetId': _id(2),
            'studyId': study['studyId'],
            'leadVariantId': variant['variantId'],
            'leadPosition': 7,
            'isTransQtl': 1,
        },
    )
    rows = _rows(Colocalisation, {'leftLocusId': _id(1), 'rightLocusId': _id(2)})

    by_set = _by_set(_view(rows, other_credible_sets(sources)))

    (left,), (right,) = by_set[_id(1)], by_set[_id(2)]
    assert {c: left[c] for c in LABELS} == {
        'studyId': study['studyId'],
        'isTransQtl': 1,
        'leadVariantId': variant['variantId'],
        'leadChromosome': CredibleSetView.example['chromosome'],
        'leadPosition': 7,
        'pValueMantissa': CredibleSetView.example['leadPValueMantissa'],
        'pValueExponent': CredibleSetView.example['leadPValueExponent'],
        'projectId': study['projectId'],
        'traitFromSource': study['traitFromSource'],
        'publicationFirstAuthor': study['publicationFirstAuthor'],
        'condition': study['condition'],
        'targetId': study['geneId'],
        'biosampleId': study['biosampleFromSourceId'],
        'targetApprovedSymbol': Target.example['approvedSymbol'] if Target.example['id'] == study['geneId'] else None,
        'biosampleName': (
            Biosample.example['biosampleName']
            if Biosample.example['biosampleId'] == study['biosampleFromSourceId']
            else None
        ),
        'biosampleDescription': (
            Biosample.example['description']
            if Biosample.example['biosampleId'] == study['biosampleFromSourceId']
            else None
        ),
        'leadReferenceAllele': variant['referenceAllele'],
        'leadAlternateAllele': variant['alternateAllele'],
    }
    # the left set is not in the credible set view
    assert {right[c] for c in LABELS} == {None}


def _coloc_rows(count: int) -> pl.DataFrame:
    """`count` rows over 50 sets, a third of them repeating a GWAS pair the other way round."""
    rows = []
    for i in range(count):
        left, right = i % 50, (i * 7 + 1) % 50
        if left == right:
            right = (right + 1) % 50
        if i % 3 == 0:
            left, right = right, left
        rows.append({
            'leftLocusId': _id(left),
            'rightLocusId': _id(right),
            'rightStudyType': 'gwas' if i % 2 else 'eqtl',
            'numberColocalisingVariants': 1 + i % 4,
        })
    return _rows(Colocalisation, *rows)


def _sorted(view: pl.DataFrame) -> pl.DataFrame:
    return view.sort('credibleSetId', 'idx')


def _write_parts(rows: pl.DataFrame, folder: Path, parts: int) -> None:
    folder.mkdir()
    size = -(-rows.height // parts)
    for n, start in enumerate(range(0, rows.height, size)):
        rows.slice(start, size).write_parquet(folder / f'part-{n:05d}.parquet')


def _step_sources(tmp_path: Path, rows: pl.DataFrame, parts: int) -> dict[str, str]:
    """The step's sources: `rows` in `parts` parts, and the labels of every even credible set."""
    _write_parts(rows, tmp_path / 'output', parts)
    even = [{'credibleSetId': _id(i), 'leadPosition': i} for i in range(0, 50, 2)]
    return {'colocalisation': str(tmp_path / 'output'), **_label_sources(tmp_path, *even)}


@pytest.mark.parametrize('bucket_count', [1, 7])
def test_bucketed_step_writes_the_unbucketed_view(tmp_path: Path, bucket_count: int):
    rows = _coloc_rows(3000)
    sources = _step_sources(tmp_path, rows, 4)
    destination = {'view': str(tmp_path / 'view')}
    config = Config(step='colocalisation_view', steps=['colocalisation_view'], work_path=tmp_path / 'work')

    settings = {'bucket_count': bucket_count, 'concurrency': 3}

    colocalisation_view(sources, destination, settings, config)

    module = importlib.import_module(colocalisation_view.__module__)
    assert OutputValidation.of(colocalisation_view, module).outputs == {'view': ColocalisationByCredibleSetView}
    validate_dataset(ColocalisationByCredibleSetView, destination['view'])
    written = pl.read_parquet(destination['view'])
    assert written.schema == to_polars_schema(ColocalisationByCredibleSetView)
    assert len(list((tmp_path / 'view').glob('*.parquet'))) == bucket_count
    assert _sorted(written).equals(_sorted(_view(rows, other_credible_sets(sources))))
    assert written['credibleSetId'].n_unique() == 50
    labelled = written.filter(pl.col('leadPosition').is_not_null())
    assert labelled.height and (labelled['leadPosition'] % 2 == 0).all()
    assert labelled['leadPosition'].cast(pl.Int64).to_list() == [
        int(i, 16) for i in labelled['otherCredibleSetId']
    ]
    assert not list((tmp_path / 'work').iterdir())


def test_the_step_refuses_an_existing_destination(tmp_path: Path):
    sources = _step_sources(tmp_path, _coloc_rows(10), 1)
    (tmp_path / 'view').mkdir()

    with pytest.raises(ValueError, match='already exists'):
        colocalisation_view(sources, {'view': str(tmp_path / 'view')}, {}, None)


def test_many_chunks_build_the_coloc_view():
    rows = pl.concat([_coloc_rows(600) for _ in range(5)], rechunk=False)
    assert rows.n_chunks() > 1

    view = _view(rows)

    assert view['credibleSetId'].n_unique() == 50
    assert view.height == _view(_coloc_rows(600)).height


def test_string_typed_input_is_served_in_vocabulary_order(tmp_path: Path):
    """Spark writes `rightStudyType` and `chromosome` as strings: the step serves these hand-written tuples, the
    study types and chromosomes in vocabulary order (tuqtl before eqtl before gwas, 9 before 10), not lexically."""
    a, b, c, d = _id(1), _id(2), _id(3), _id(4)
    base = {'colocalisationMethod': 'COLOC_PIP_ECAVIAR', 'numberColocalisingVariants': 3}
    stats = {'h3': 0.1, 'h4': 0.8, 'clpp': 0.5, 'betaRatioSignAverage': None}
    rows = pl.DataFrame(
        [
            {'leftLocusId': a, 'rightLocusId': b, 'rightStudyType': 'gwas', 'chromosome': '2', **base, **stats},
            {'leftLocusId': a, 'rightLocusId': b, 'rightStudyType': 'eqtl', 'chromosome': '2', **base, **stats},
            {'leftLocusId': a, 'rightLocusId': b, 'rightStudyType': 'tuqtl', 'chromosome': '2', **base, **stats},
            {'leftLocusId': b, 'rightLocusId': a, 'rightStudyType': 'gwas', 'chromosome': '2', **base, **stats},
            {'leftLocusId': c, 'rightLocusId': d, 'rightStudyType': 'pqtl', 'chromosome': '10', **base, **stats},
            {'leftLocusId': c, 'rightLocusId': d, 'rightStudyType': 'pqtl', 'chromosome': '9', **base, **stats},
        ],
        schema_overrides={'betaRatioSignAverage': pl.Float64},
    )
    assert {rows.schema[c] for c in ('rightStudyType', 'chromosome', 'colocalisationMethod')} == {pl.String}
    _write_parts(rows, tmp_path / 'output', 2)
    sources = {'colocalisation': str(tmp_path / 'output'), **_label_sources(tmp_path)}
    destination = {'view': str(tmp_path / 'view')}
    config = Config(step='colocalisation_view', steps=['colocalisation_view'], work_path=tmp_path / 'work')

    colocalisation_view(sources, destination, {'bucket_count': 3, 'concurrency': 2}, config)

    served = _by_set(pl.read_parquet(destination['view']))
    view = {k: [(t['otherCredibleSetId'], t['rightStudyType'], t['chromosome']) for t in v] for k, v in served.items()}
    assert view == {
        a: [(b, 'tuqtl', '2'), (b, 'eqtl', '2'), (b, 'gwas', '2')],
        b: [(a, 'gwas', '2')],
        c: [(d, 'pqtl', '9'), (d, 'pqtl', '10')],
        d: [(c, 'gwas', '9'), (c, 'gwas', '10')],
    }


# buckets


def test_buckets_keep_every_row_once(tmp_path: Path):
    frame = pl.DataFrame({'key': [f'k{i % 37}' for i in range(1000)], 'n': range(1000)})
    parts = []
    for n in range(3):
        parts.append(str(tmp_path / f'{n}.parquet'))
        frame.filter(pl.col('n') % 3 == n).write_parquet(parts[-1])
    (tmp_path / 'b').mkdir()

    written = write_buckets(parts, lambda f: f, 'key', 5, tmp_path / 'b', 2)
    buckets = for_each_bucket(lambda b: read_bucket(tmp_path / 'b', b), 5, 2)

    assert written == 1000
    present = [b for b in buckets if b is not None]
    assert sorted(pl.concat(present)['n'].to_list()) == list(range(1000))
    keys = [set(b['key']) for b in present]
    assert sum(len(k) for k in keys) == len(set().union(*keys)) == 37


def test_a_bucket_no_part_reached_is_none(tmp_path: Path):
    assert read_bucket(tmp_path, 3) is None


# l2g_predictions


def test_predictions_by_score_descending_ties_by_gene():
    """`reverse(arraySort(score))` left ties in insertion order; pts orders them by geneId."""
    predictions = _rows(
        L2gPrediction,
        {'credibleSetId': _id(2), 'geneId': 'ENSG00000000001', 'score': 0.1},
        {'credibleSetId': _id(1), 'geneId': 'ENSG00000000003', 'score': 0.5},
        {'credibleSetId': _id(1), 'geneId': 'ENSG00000000002', 'score': 0.9},
        {'credibleSetId': _id(1), 'geneId': 'ENSG00000000004', 'score': 0.5},
        {'credibleSetId': _id(1), 'geneId': 'ENSG00000000001', 'score': 0.5},
    )

    view = l2g_prediction_view_frame(predictions)

    assert view.columns == ['credibleSetId', 'l2g_predictions']
    by_set = _by_key(view)
    assert list(by_set) == [_id(1), _id(2)]
    assert [(p['geneId'][-1], p['score']) for p in by_set[_id(1)]] == [
        ('2', 0.9),
        ('1', 0.5),
        ('3', 0.5),
        ('4', 0.5),
    ]
    assert list(by_set[_id(1)][0]) == ['credibleSetId', 'geneId', 'score', 'features', 'shapBaseValue']
    assert by_set[_id(2)][0]['features'] == L2gPrediction.example['features']


def _predictions(count: int, start: int = 0) -> pl.DataFrame:
    return _rows(
        L2gPrediction,
        *(
            {'credibleSetId': _id(i // 3), 'geneId': f'ENSG{i:011d}', 'score': (i % 7) / 7}
            for i in range(start, start + count)
        ),
    )


def test_many_chunks_build_the_l2g_view():
    frame = pl.concat([_predictions(600, start) for start in range(0, 3000, 600)], rechunk=False)
    assert frame.n_chunks() > 1

    view = l2g_prediction_view_frame(frame)

    assert view.height == 1000
    assert view['l2g_predictions'].list.len().sum() == 3000
    scores = view['l2g_predictions'].list.eval(pl.element().struct.field('score'))
    assert scores.to_list() == scores.list.sort(descending=True).to_list()


def test_l2g_step_writes_its_model(tmp_path: Path):
    module = importlib.import_module('pts.transformers.l2g_prediction_view')
    (tmp_path / 'output').mkdir()
    _predictions(6).write_parquet(tmp_path / 'output' / 'part-0.parquet')
    destination = {'view': str(tmp_path / 'view')}

    module.l2g_prediction_view(str(tmp_path / 'output'), destination, {}, None)

    assert OutputValidation.of(module.l2g_prediction_view, module).outputs == {'view': L2gPredictionByCredibleSetView}
    validate_dataset(L2gPredictionByCredibleSetView, destination['view'])
    written = pl.read_parquet(destination['view'])
    assert written.schema == to_polars_schema(L2gPredictionByCredibleSetView)
    assert written.height == 2
