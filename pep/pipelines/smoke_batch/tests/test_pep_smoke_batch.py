"""Tests of pep_smoke_batch."""

from pathlib import Path

import polars as pl

from pep_smoke_batch.__main__ import GENES, main


def test_the_dataset_is_written_as_parquet(tmp_path: Path) -> None:
    main(['--output', str(tmp_path / 'smoke.parquet')])
    assert pl.read_parquet(tmp_path / 'smoke.parquet').to_dict(as_series=False) == GENES
