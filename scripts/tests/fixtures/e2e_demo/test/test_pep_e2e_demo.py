"""Tests of pep_e2e_demo."""

from pathlib import Path

import polars as pl
import pytest
from pyspark.sql import SparkSession

from pep_e2e_demo.__main__ import GENES, main


@pytest.fixture(scope='session')
def spark() -> SparkSession:
    return SparkSession.builder.master('local[1]').appName('test').getOrCreate()


def test_spark_writes_the_dataset_as_parquet(spark: SparkSession, tmp_path: Path) -> None:
    main(['spark', '--output', str(tmp_path / 'dataset')])
    written = spark.read.parquet(str(tmp_path / 'dataset'))
    assert sorted(tuple(row) for row in written.collect()) == sorted(zip(*GENES.values(), strict=True))


def test_polars_writes_the_dataset_as_parquet(tmp_path: Path) -> None:
    main(['polars', '--output', str(tmp_path / 'dataset.parquet')])
    assert pl.read_parquet(tmp_path / 'dataset.parquet').to_dict(as_series=False) == GENES
