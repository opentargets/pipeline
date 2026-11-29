"""Tests for validating written datasets."""

from pathlib import Path
from typing import Annotated, ClassVar

import polars as pl
import pytest
from ot_datamodels import DatasetModel, PrimaryKey, to_polars_schema
from ot_datamodels.outputs.biosample import Biosample
from pydantic import Field

from pts.schemas.dataset import validate
from pts.schemas.dataset.validate import DUPLICATE_KEY, main, validate_dataset, validation_report
from pts.transformers.utils.dataset import write_json_dataset


class _Scores(DatasetModel):
    dataset_name: ClassVar[str] = '_scores'
    dataset_title: ClassVar[str] = 'scores'
    dataset_description: ClassVar[str] = 'scores'
    example: ClassVar[dict] = {'id': 'a', 'score': 0.5}

    id: Annotated[str, PrimaryKey()]
    score: float = Field(ge=0.0, le=1.0)


class _Pairs(DatasetModel):
    dataset_name: ClassVar[str] = '_pairs'
    dataset_title: ClassVar[str] = 'pairs'
    dataset_description: ClassVar[str] = 'pairs'
    example: ClassVar[dict] = {'left': 'a', 'right': 'b'}

    left: Annotated[str, PrimaryKey()]
    right: Annotated[str, PrimaryKey()]


def _write_parts(path: Path, *parts: pl.DataFrame) -> str:
    path.mkdir(parents=True)
    for index, part in enumerate(parts):
        part.write_parquet(path / f'{index:08d}.parquet')
    return str(path)


def _scores(ids: list[str], scores: list[float]) -> pl.DataFrame:
    return pl.DataFrame({'id': ids, 'score': scores})


def test_a_valid_dataset_has_an_empty_report(tmp_path: Path) -> None:
    path = _write_parts(tmp_path / 'ds', _scores(['a', 'b'], [0.1, 1.0]), _scores(['c'], [0.0]))

    assert validation_report(path, _Scores).is_empty()


def test_widespread_violations_keep_only_counts_and_a_few_examples(tmp_path: Path, monkeypatch) -> None:
    """Every row of every part fails: each part is logged as it is validated, and the report sums the counts
    while keeping at most EXAMPLES values, however many fail."""
    rows = 1_000
    parts = [
        _scores([f'{part}-{i}' for i in range(rows)], [1.5 + part + i / rows for i in range(rows)]) for part in range(3)
    ]
    path = _write_parts(tmp_path / 'ds', *parts)
    warnings: list[str] = []
    monkeypatch.setattr(validate.logger, 'warning', lambda message, *args: warnings.append(message.format(*args)))

    report = validation_report(path, _Scores)

    assert report.select('column', 'check', 'failures', 'parts').rows() == [('score', 'score: <= 1.0', 3 * rows, 3)]
    assert len(report['examples'].item()) == validate.EXAMPLES
    part_warnings = [w for w in warnings if ' part ' in w]
    assert len(part_warnings) == 3
    assert all(f'{rows} failure(s) in 1 part(s)' in w for w in part_warnings)


def test_violations_are_counted_across_parts(tmp_path: Path) -> None:
    path = _write_parts(
        tmp_path / 'ds',
        _scores(['a', 'b'], [1.5, 0.1]),
        _scores(['c'], [0.2]),
        _scores(['d', 'e'], [2.0, 1.5]),
    )

    report = validation_report(path, _Scores)

    assert report.select('dataset', 'column', 'check', 'failures', 'parts').rows() == [
        ('_scores', 'score', 'score: <= 1.0', 3, 2)
    ]
    assert report['examples'].to_list() == [['1.5', '2.0']]
    assert report['first_part'].item().endswith('00000000.parquet')


def test_missing_and_undeclared_columns_are_reported(tmp_path: Path) -> None:
    path = _write_parts(tmp_path / 'ds', pl.DataFrame({'id': ['a'], 'other': [1]}))

    report = validation_report(path, _Scores)

    assert sorted(report['check'].to_list()) == ['column_in_dataframe', 'column_in_schema']


def test_a_key_repeated_in_different_parts_is_a_duplicate(tmp_path: Path) -> None:
    path = _write_parts(tmp_path / 'ds', _scores(['a', 'b'], [0.1, 0.2]), _scores(['b', 'b', 'c'], [0.3, 0.4, 0.5]))

    report = validation_report(path, _Scores)

    assert report.select('column', 'check', 'failures', 'parts', 'examples').rows() == [
        ('id', DUPLICATE_KEY, 2, 2, ['b'])
    ]
    assert report['first_part'].item().endswith('00000000.parquet')


def test_a_hash_collision_is_not_a_duplicate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every key hashes alike here, so only the comparison on the key itself tells them apart."""
    monkeypatch.setattr(validate, '_key_hash', lambda key: pl.first(key).str.len_bytes().cast(pl.UInt64))
    path = _write_parts(tmp_path / 'ds', _scores(['a', 'b'], [0.1, 0.2]), _scores(['c', 'c'], [0.3, 0.4]))

    report = validation_report(path, _Scores)

    assert report.select('failures', 'examples').rows() == [(1, ['c'])]


def test_a_missing_key_column_is_reported_once(tmp_path: Path) -> None:
    path = _write_parts(tmp_path / 'ds', pl.DataFrame({'score': [0.1, 0.1]}))

    assert validation_report(path, _Scores)['check'].to_list() == ['column_in_dataframe']


def test_a_composite_key_is_unique_on_its_columns_together(tmp_path: Path) -> None:
    pairs = pl.DataFrame({'left': ['a', 'a', 'b'], 'right': ['x', 'y', 'x']})
    unique = _write_parts(tmp_path / 'unique', pairs)
    repeated = _write_parts(tmp_path / 'repeated', pairs, pairs.head(1))

    assert validation_report(unique, _Pairs).is_empty()
    assert validation_report(repeated, _Pairs).select('column', 'failures', 'examples').rows() == [
        ('left, right', 1, ['a, x'])
    ]


def test_a_single_parquet_file_is_validated(tmp_path: Path) -> None:
    path = tmp_path / 'ds.parquet'
    _scores(['a'], [3.0]).write_parquet(path)

    assert validation_report(str(path), _Scores)['failures'].to_list() == [1]


def _biosample(tmp_path: Path, rows: int) -> str:
    frame = pl.DataFrame([Biosample.example] * rows, schema=to_polars_schema(Biosample))
    return _write_parts(tmp_path / 'biosample', frame)


def test_a_model_validates_a_valid_dataset_written_at_a_path(tmp_path: Path) -> None:
    validate_dataset(_Scores, _write_parts(tmp_path / 'ds', _scores(['a', 'b'], [0.1, 1.0])))


def test_a_model_raises_for_a_dataset_breaking_it(tmp_path: Path) -> None:
    path = _write_parts(tmp_path / 'ds', _scores(['a', 'a'], [0.1, 1.5]))

    with pytest.raises(ValueError, match=r'breaks its model _Scores:\n') as raised:
        validate_dataset(_Scores, path)
    assert 'score: <= 1.0' in str(raised.value)
    assert DUPLICATE_KEY in str(raised.value)


def test_a_model_raises_for_a_dataset_that_was_not_written(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='was not written, but must satisfy the model _Scores'):
        validate_dataset(_Scores, str(tmp_path / 'ds'))


class _Labels(DatasetModel):
    dataset_name: ClassVar[str] = '_labels'
    dataset_title: ClassVar[str] = 'labels'
    dataset_description: ClassVar[str] = 'labels'
    example: ClassVar[dict] = {'id': 'a', 'note': None, 'tags': [], 'score': 0.5}

    id: Annotated[str, PrimaryKey()]
    note: str | None
    tags: list[str]
    score: float = Field(ge=0.0)


def _write_json(path: Path, frame: pl.DataFrame, rows_per_file: int = 2) -> str:
    write_json_dataset(frame, str(path), rows_per_file=rows_per_file)
    return str(path)


def test_json_lines_parts_are_read_in_the_model_s_dtypes(tmp_path: Path) -> None:
    """The writer drops nulls, and an all-empty list infers as List(Null): neither breaks a valid dataset."""
    frame = pl.DataFrame(
        {'id': ['a', 'b', 'c'], 'note': [None, None, None], 'tags': [[], [], []], 'score': [1.0, 0.0, 2.5]},
        schema=to_polars_schema(_Labels),
    )
    path = _write_json(tmp_path / 'ds', frame)

    assert sorted(p.name for p in (tmp_path / 'ds').iterdir()) == ['part-00000.json', 'part-00001.json']
    assert validation_report(path, _Labels).is_empty()


def test_json_lines_violations_and_duplicates_are_reported(tmp_path: Path) -> None:
    frame = pl.DataFrame(
        {'id': ['a', 'b', 'a'], 'note': ['x', None, None], 'tags': [['t'], [], []], 'score': [1.0, -1.0, 2.0]},
        schema=to_polars_schema(_Labels),
    )
    report = validation_report(_write_json(tmp_path / 'ds', frame), _Labels)

    assert report.select('column', 'check', 'failures').sort('column').rows() == [
        ('id', DUPLICATE_KEY, 1),
        ('score', 'score: >= 0.0', 1),
    ]


def test_json_lines_undeclared_and_mistyped_columns_are_reported(tmp_path: Path) -> None:
    path = tmp_path / 'ds'
    path.mkdir()
    (path / 'part-00000.json').write_text('{"id":"a","tags":[],"score":"high","other":1}\n')

    report = validation_report(str(path), _Labels)

    assert {'column_in_schema', "dtype('Float64')"} <= set(report['check'].to_list())


def test_a_directory_with_neither_parquet_nor_json_is_refused(tmp_path: Path) -> None:
    (tmp_path / 'ds').mkdir()
    (tmp_path / 'ds' / 'part.csv').write_text('id\n')

    with pytest.raises(ValueError, match=r'no \*\.parquet or \*\.json files'):
        validation_report(str(tmp_path / 'ds'), _Labels)


def test_the_command_line_validates_an_output_directory(tmp_path: Path) -> None:
    _biosample(tmp_path, 1)

    assert main([str(tmp_path), 'biosample']) == 0
    assert main([str(tmp_path), 'nonexistent']) == 2
    assert main([str(tmp_path / 'empty'), 'biosample']) == 2
