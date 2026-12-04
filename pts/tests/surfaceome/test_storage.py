"""The file and compute helpers copied from the clinical MoA code."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
from otter.config.model import Config

from pts.transformers.clinical_mira.record_store import ComputeAborted
from pts.transformers.surfaceome import storage


def _config(tmp_path: Path) -> Config:
    return Config(step='test', steps=['test'], work_path=tmp_path / 'work')


def test_write_parquet_and_exists(tmp_path: Path) -> None:
    uri = str(tmp_path / 'out.parquet')
    assert not storage.exists(uri, _config(tmp_path))

    storage.write_parquet(pl.DataFrame({'a': [1]}), uri, _config(tmp_path))

    assert storage.exists(uri, _config(tmp_path))
    assert pl.read_parquet(uri)['a'].to_list() == [1]


def test_atomic_write_leaves_no_temporary_file(tmp_path: Path) -> None:
    storage.atomic_write(pl.DataFrame({'a': [1]}), tmp_path / 'x.parquet')

    assert sorted(p.name for p in tmp_path.iterdir()) == ['x.parquet']


def test_parquet_files_are_sorted_and_required(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='no parquet files'):
        storage.parquet_files(str(tmp_path))
    for name in ('b', 'a'):
        pl.DataFrame({'a': [1]}).write_parquet(tmp_path / f'{name}.parquet')

    assert [Path(f).name for f in storage.parquet_files(str(tmp_path))] == ['a.parquet', 'b.parquet']


def test_guarded_refuses_without_a_workspace_id(monkeypatch: pytest.MonkeyPatch) -> None:
    run = storage.guarded(lambda keys: [(k, None) for k in keys], 'SURFACEOME_TEST_WORKSPACE')
    monkeypatch.delenv('SURFACEOME_TEST_WORKSPACE', raising=False)
    with pytest.raises(ComputeAborted, match='2 genes'):
        run(['a', 'b'])

    monkeypatch.setenv('SURFACEOME_TEST_WORKSPACE', 'w')
    assert run(['a']) == [('a', None)]
