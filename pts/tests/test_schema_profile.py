"""Tests for profiling the release's datasets against their models."""

import datetime as dt
import json
from pathlib import Path
from typing import Annotated, ClassVar

import polars as pl
import pytest
from ot_datamodels import DatasetModel, PrimaryKey
from ot_datamodels.base import StructModel

from pts.schemas.dataset.profile import PROFILE_SCHEMA, _number_text, field_profile, main, profile_release
from pts.schemas.dataset.profile import _write as upload


class _Item(StructModel):
    v: float | None


class _Toy(DatasetModel):
    dataset_name: ClassVar[str] = '_toy'
    dataset_title: ClassVar[str] = 'toy'
    dataset_description: ClassVar[str] = 'toy'
    example: ClassVar[dict] = {'id': 'a', 'n': 1, 'tags': ['x'], 'items': [{'v': 1.0}]}

    id: Annotated[str, PrimaryKey()]
    n: int | None
    tags: list[str | None] | None
    items: list[_Item]


class _EvidenceA(DatasetModel):
    dataset_name: ClassVar[str] = 'evidence_a'
    dataset_title: ClassVar[str] = 'a'
    dataset_description: ClassVar[str] = 'a'
    example: ClassVar[dict] = {'id': 'a'}

    id: Annotated[str, PrimaryKey()]


class _EvidenceB(_EvidenceA):
    dataset_name: ClassVar[str] = 'evidence_b'


def _write(path: Path, frame: pl.DataFrame, parts: int = 1) -> str:
    path.mkdir(parents=True)
    for index in range(parts):
        frame[index::parts].write_parquet(path / f'{index:08d}.parquet')
    return str(path)


def _toy_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            'id': ['a', 'b', 'c', 'd'],
            'n': [1, 5, None, 3],
            'tags': [['x', 'y', 'z'], None, [], [None, 'x']],
            'items': [[{'v': 1.5}, {'v': None}, {'v': 3.5}], [], [{'v': 2.5}], [{'v': 0.5}]],
        },
        schema={
            'id': pl.String,
            'n': pl.Int64,
            'tags': pl.List(pl.String),
            'items': pl.List(pl.Struct({'v': pl.Float64})),
        },
    )


def _by_path(frame: pl.DataFrame) -> dict[str, dict]:
    return {row['path']: row for row in frame.iter_rows(named=True)}


def test_schema_columns() -> None:
    assert list(PROFILE_SCHEMA) == [
        'dataset',
        'path',
        'kind',
        'count',
        'nullCount',
        'nullFraction',
        'distinctCount',
        'distinctRatio',
        'min',
        'max',
        'p25',
        'p50',
        'p75',
        'p90',
        'p99',
        'topValue',
        'topShare',
        'topValues',
        'other',
        'meanElements',
        'p95Elements',
    ]


def test_field_profile_paths_and_kinds(tmp_path: Path) -> None:
    path = _write(tmp_path / '_toy', _toy_frame(), parts=2)

    profile = field_profile(path, _Toy)

    assert profile.schema == PROFILE_SCHEMA
    assert profile['path'].to_list() == ['id', 'n', 'tags', 'tags[]', 'items', 'items[]', 'items[]/v']
    assert profile['kind'].to_list() == ['primitive', 'primitive', 'list', 'primitive', 'list', 'struct', 'primitive']
    assert profile['dataset'].unique().to_list() == ['_toy']


def test_field_profile_scalar_counts_and_distributions(tmp_path: Path) -> None:
    path = _write(tmp_path / '_toy', _toy_frame(), parts=2)
    by_path = _by_path(field_profile(path, _Toy))

    ident = by_path['id']
    assert (ident['count'], ident['nullCount'], ident['nullFraction']) == (4, 0, 0.0)
    assert (ident['distinctCount'], ident['distinctRatio']) == (4, 1.0)
    assert ident['min'] is ident['max'] is ident['p50'] is None
    assert ident['meanElements'] is ident['p95Elements'] is None
    assert (ident['topValue'], ident['topShare'], ident['other']) == ('a', 0.25, 0)
    assert json.loads(ident['topValues']) == [{'value': value, 'count': 1} for value in 'abcd']

    n = by_path['n']
    assert (n['count'], n['nullCount'], n['nullFraction']) == (4, 1, 0.25)
    assert (n['distinctCount'], n['distinctRatio']) == (3, 1.0)
    assert (n['min'], n['max']) == ('1', '5')
    assert (n['p25'], n['p50'], n['p75'], n['p90'], n['p99']) == ('2', '3', '4', '4.6', '4.96')
    assert n['topValue'] == '1'
    assert n['topShare'] == 0.3333
    assert json.loads(n['topValues']) == [
        {'value': '1', 'count': 1},
        {'value': '3', 'count': 1},
        {'value': '5', 'count': 1},
    ]
    assert n['other'] == 0


def test_field_profile_list_counts(tmp_path: Path) -> None:
    path = _write(tmp_path / '_toy', _toy_frame(), parts=2)
    by_path = _by_path(field_profile(path, _Toy))

    tags = by_path['tags']
    assert (tags['count'], tags['nullCount'], tags['nullFraction']) == (4, 1, 0.25)
    assert tags['distinctCount'] is tags['topValue'] is tags['min'] is None
    assert tags['meanElements'] == 1.667
    assert tags['p95Elements'] == 2.9

    element = by_path['tags[]']
    assert (element['count'], element['nullCount'], element['nullFraction']) == (5, 1, 0.2)
    assert (element['distinctCount'], element['distinctRatio']) == (3, 0.75)
    assert (element['topValue'], element['topShare'], element['other']) == ('x', 0.5, 0)
    assert json.loads(element['topValues']) == [
        {'value': 'x', 'count': 2},
        {'value': 'y', 'count': 1},
        {'value': 'z', 'count': 1},
    ]

    items = by_path['items']
    assert (items['count'], items['nullCount']) == (4, 0)
    assert items['meanElements'] == 1.25
    assert items['p95Elements'] == 2.7

    struct = by_path['items[]']
    assert (struct['kind'], struct['count'], struct['nullCount']) == ('struct', 5, 0)
    assert struct['distinctCount'] is None

    v = by_path['items[]/v']
    assert (v['count'], v['nullCount'], v['nullFraction']) == (5, 1, 0.2)
    assert (v['distinctCount'], v['distinctRatio']) == (4, 1.0)
    assert (v['min'], v['max']) == ('0.5', '3.5')
    quantiles = [float(v[name]) for name in ('p25', 'p50', 'p75', 'p90', 'p99')]
    assert quantiles == pytest.approx([1.25, 2.0, 2.75, 3.2, 3.47])
    assert v['topValue'] == '0.5'
    assert v['topShare'] == 0.25


def test_number_text_formats_compactly() -> None:
    assert _number_text(None) is None
    assert _number_text(42) == '42'
    assert _number_text(2.0) == '2'
    assert _number_text(0.0030414835853795424) == '0.003041'
    assert _number_text(0.988562906674573) == '0.9886'
    assert _number_text(5.6062218595025855e-8) == '5.606e-8'
    assert _number_text(dt.date(2026, 12, 10)) == '2026-12-10'


def test_field_profile_empty_dataset(tmp_path: Path) -> None:
    path = _write(tmp_path / 'e', pl.DataFrame({'id': []}, schema={'id': pl.String}))

    (row,) = field_profile(path, _EvidenceA).iter_rows(named=True)

    assert (row['count'], row['nullCount']) == (0, 0)
    assert row['nullFraction'] is None
    assert (row['distinctCount'], row['distinctRatio']) == (0, None)
    assert row['topValue'] is row['topShare'] is None
    assert row['topValues'] == '[]'
    assert row['other'] == 0
    assert row['min'] is row['max'] is row['p25'] is None


def test_value_counts_keep_max_values_and_other(tmp_path: Path, monkeypatch) -> None:
    path = _write(tmp_path / 'e', pl.DataFrame({'id': ['a', 'a', 'b', 'b', 'b', 'c', 'd']}))
    monkeypatch.setattr('pts.schemas.dataset.profile.MAX_VALUES', 2)

    (row,) = field_profile(path, _EvidenceA).iter_rows(named=True)

    assert row['distinctCount'] == 4
    assert row['topValue'] == 'b'
    assert row['topShare'] == 0.4286
    assert json.loads(row['topValues']) == [{'value': 'b', 'count': 3}, {'value': 'a', 'count': 2}]
    assert row['other'] == 2


def test_high_cardinality_gets_no_value_counts(tmp_path: Path, monkeypatch) -> None:
    path = _write(tmp_path / 'e', pl.DataFrame({'id': [str(index) for index in range(200)]}))
    monkeypatch.setattr('pts.schemas.dataset.profile.VALUE_LIMIT', 10)

    (row,) = field_profile(path, _EvidenceA).iter_rows(named=True)

    assert row['count'] == 200
    assert 150 <= row['distinctCount'] <= 200
    assert row['distinctRatio'] == pytest.approx(row['distinctCount'] / 200, rel=1e-3)
    assert row['topValue'] is row['topShare'] is row['topValues'] is row['other'] is None


def test_field_profile_rejects_an_absent_column(tmp_path: Path) -> None:
    path = _write(tmp_path / '_toy', _toy_frame().drop('n'))

    with pytest.raises(ValueError, match=r'_toy: column n does not match the data'):
        field_profile(path, _Toy)


def test_field_profile_rejects_a_wrong_shape_column(tmp_path: Path) -> None:
    path = _write(tmp_path / '_toy', _toy_frame().with_columns(items=pl.lit(1)))

    with pytest.raises(ValueError, match=r'_toy: column items does not match the data'):
        field_profile(path, _Toy)


def test_profile_release_writes_each_dataset_and_the_combined_file(tmp_path: Path, monkeypatch) -> None:
    output = tmp_path / 'output'
    _write(output / 'evidence_a', pl.DataFrame({'id': ['a1', 'a2']}))
    _write(output / 'evidence_b', pl.DataFrame({'id': ['b1']}))
    _write(output / 'other', pl.DataFrame({'id': ['x']}))
    monkeypatch.setattr(
        'pts.schemas.dataset.profile.discover_datasets',
        lambda: {'evidence_a': _EvidenceA, 'evidence_b': _EvidenceB},
    )
    profiles = tmp_path / 'profiles'

    profiled = profile_release(str(output), str(profiles))

    assert profiled == ['evidence_a', 'evidence_b']
    assert (profiles / 'evidence_a.parquet').exists()
    assert (profiles / 'evidence_b.parquet').exists()
    profile = pl.read_parquet(profiles / 'profile.parquet')
    assert profile.schema == PROFILE_SCHEMA
    assert dict(zip(profile['dataset'], profile['count'], strict=True)) == {'evidence_a': 2, 'evidence_b': 1}
    assert pl.read_parquet(profiles / 'evidence_a.parquet')['count'].to_list() == [2]


def test_profile_release_skips_a_missing_dataset_folder(tmp_path: Path, monkeypatch) -> None:
    output = tmp_path / 'output'
    _write(output / 'evidence_a', pl.DataFrame({'id': ['a1']}))
    monkeypatch.setattr(
        'pts.schemas.dataset.profile.discover_datasets',
        lambda: {'evidence_a': _EvidenceA, 'evidence_b': _EvidenceB},
    )
    profiles = tmp_path / 'profiles'

    profiled = profile_release(str(output), str(profiles))

    assert profiled == ['evidence_a']
    assert not (profiles / 'evidence_b.parquet').exists()
    assert pl.read_parquet(profiles / 'profile.parquet')['dataset'].to_list() == ['evidence_a']


def test_profile_release_reports_a_failing_dataset_and_writes_the_rest(tmp_path: Path, monkeypatch) -> None:
    output = tmp_path / 'output'
    _write(output / 'evidence_a', pl.DataFrame({'id': ['a1']}))
    (output / 'evidence_b').mkdir()  # a folder with no parquet parts fails to profile
    monkeypatch.setattr(
        'pts.schemas.dataset.profile.discover_datasets',
        lambda: {'evidence_a': _EvidenceA, 'evidence_b': _EvidenceB},
    )
    profiles = tmp_path / 'profiles'

    with pytest.raises(RuntimeError, match='could not profile evidence_b'):
        profile_release(str(output), str(profiles))

    assert pl.read_parquet(profiles / 'evidence_a.parquet')['count'].to_list() == [1]
    assert not (profiles / 'evidence_b.parquet').exists()
    assert pl.read_parquet(profiles / 'profile.parquet')['dataset'].to_list() == ['evidence_a']


def test_profile_release_accepts_names(tmp_path: Path, monkeypatch) -> None:
    output = tmp_path / 'output'
    _write(output / 'evidence_a', pl.DataFrame({'id': ['a1']}))
    _write(output / 'evidence_b', pl.DataFrame({'id': ['b1']}))
    monkeypatch.setattr(
        'pts.schemas.dataset.profile.discover_datasets',
        lambda: {'evidence_a': _EvidenceA, 'evidence_b': _EvidenceB},
    )
    profiles = tmp_path / 'profiles'

    assert profile_release(str(output), str(profiles), names=['evidence_b']) == ['evidence_b']
    assert not (profiles / 'evidence_a.parquet').exists()
    assert pl.read_parquet(profiles / 'profile.parquet')['dataset'].to_list() == ['evidence_b']

    with pytest.raises(ValueError, match='no dataset model'):
        profile_release(str(output), str(profiles), names=['nope'])


def test_main(tmp_path: Path, monkeypatch) -> None:
    output = tmp_path / 'output'
    _write(output / 'evidence_a', pl.DataFrame({'id': ['a1']}))
    monkeypatch.setattr(
        'pts.schemas.dataset.profile.discover_datasets',
        lambda: {'evidence_a': _EvidenceA},
    )
    profiles = tmp_path / 'profiles'

    assert main([]) == 2
    assert main([str(output), str(profiles), 'nope']) == 2
    assert main([str(output), str(profiles)]) == 0
    assert pl.read_parquet(profiles / 'evidence_a.parquet')['count'].to_list() == [1]


def test_write_uploads_in_one_call_without_flushing(monkeypatch) -> None:
    """A GCS writer rejects `flush` before `close`, which polars calls when given a file handle."""
    written: dict[str, bytes] = {}

    class _Writer:
        def write(self, data: bytes) -> int:
            raise AssertionError('streamed write')

        def flush(self) -> None:
            raise AssertionError('flushed before close')

    class _Handle:
        def __init__(self, path: str) -> None:
            self.path = path

        def open(self, mode: str = 'r') -> _Writer:
            return _Writer()

        def write(self, data: bytes) -> None:
            written[self.path] = data

    monkeypatch.setattr('pts.schemas.dataset.profile.StorageHandle', _Handle)
    frame = pl.DataFrame({'a': [1, 2]})

    upload(frame, 'gs://bucket/x.parquet')

    assert pl.read_parquet(written['gs://bucket/x.parquet']).equals(frame)


def test_write_failure_names_the_path(monkeypatch) -> None:
    class _Handle:
        def __init__(self, path: str) -> None:
            pass

        def write(self, data: bytes) -> None:
            raise OSError('denied')

    monkeypatch.setattr('pts.schemas.dataset.profile.StorageHandle', _Handle)

    with pytest.raises(RuntimeError, match=r'could not write gs://bucket/x.parquet: denied'):
        upload(pl.DataFrame({'a': [1]}), 'gs://bucket/x.parquet')
