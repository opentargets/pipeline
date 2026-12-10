"""Tests of pep_smoke_dataproc."""

from pathlib import Path

import pytest
from pyspark.sql import SparkSession

from pep_smoke_dataproc.__main__ import GENES, main


@pytest.fixture(scope='session')
def spark() -> SparkSession:
    return SparkSession.builder.master('local[1]').appName('test').getOrCreate()


def test_the_dataset_is_written_as_parquet(spark: SparkSession, tmp_path: Path) -> None:
    main(['--output', str(tmp_path / 'smoke')])
    written = spark.read.parquet(str(tmp_path / 'smoke'))
    assert sorted(tuple(row) for row in written.collect()) == sorted(GENES)
