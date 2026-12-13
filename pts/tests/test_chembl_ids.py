"""Tests for the resolution of retired molecule ids."""

import polars as pl

from pts.transformers.utils import obsolete_id_map, resolve_obsolete_ids


def molecules() -> pl.DataFrame:
    return pl.DataFrame(
        {'id': ['CHEMBL1', 'CHEMBL5'], 'obsoleteIds': [['CHEMBL2', 'CHEMBL3'], []]},
        schema={'id': pl.String, 'obsoleteIds': pl.List(pl.String)},
    )


def test_obsolete_id_map_has_one_row_per_retired_id() -> None:
    assert sorted(obsolete_id_map(molecules()).rows()) == [('CHEMBL2', 'CHEMBL1'), ('CHEMBL3', 'CHEMBL1')]


def test_string_and_list_columns_are_resolved() -> None:
    frame = pl.DataFrame(
        {'drugId': ['CHEMBL2', 'CHEMBL5', None], 'chemblIds': [['CHEMBL3', 'CHEMBL1', 'CHEMBL7'], ['CHEMBL5'], None]},
    )
    out = resolve_obsolete_ids(frame, ['drugId', 'chemblIds'], obsolete_id_map(molecules()))
    assert out['drugId'].to_list() == ['CHEMBL1', 'CHEMBL5', None]
    # a list holding a retired id and its survivor holds the survivor once, first
    assert out['chemblIds'].to_list() == [['CHEMBL1', 'CHEMBL7'], ['CHEMBL5'], None]


def test_without_retired_ids_the_frame_is_unchanged() -> None:
    frame = pl.DataFrame({'drugId': ['CHEMBL2']})
    none = pl.DataFrame({'id': ['CHEMBL1'], 'obsoleteIds': [[]]}, schema=molecules().schema)
    out = resolve_obsolete_ids(frame, ['drugId'], obsolete_id_map(none))
    assert out.equals(frame)
