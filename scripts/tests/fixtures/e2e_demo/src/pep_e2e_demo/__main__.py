"""Write the example dataset of e2e_demo: `python -m pep_e2e_demo <engine> --output <path>`.

Each engine is an example step to replace with the pep's own: `spark` on dataproc, `polars` on batch and vm.
"""

import argparse
from collections.abc import Callable

import polars as pl
from pyspark.sql import SparkSession

GENES = {
    'targetId': ['ENSG00000141510', 'ENSG00000012048', 'ENSG00000139618'],
    'approvedSymbol': ['TP53', 'BRCA1', 'BRCA2'],
}
"""The columns of the dataset: Ensembl gene id and approved symbol."""


def write_spark(output: str) -> None:
    """Write the dataset as parquet to the folder `output`, with Spark: the Dataproc step."""
    spark = SparkSession.builder.appName('pep_e2e_demo').getOrCreate()
    rows = list(zip(*GENES.values(), strict=True))
    spark.createDataFrame(rows, list(GENES)).write.mode('overwrite').parquet(output)


def write_polars(output: str) -> None:
    """Write the dataset as a parquet file to `output`, a local path or a `gs://` URI, with polars: the image step."""
    pl.DataFrame(GENES).write_parquet(output)


WRITERS: dict[str, Callable[[str], None]] = {'spark': write_spark, 'polars': write_polars}
"""The writer of each engine, by name."""


def main(argv: list[str] | None = None) -> None:
    """Write the dataset to `--output` with the engine named first."""
    parser = argparse.ArgumentParser(prog='pep_e2e_demo', description=__doc__)
    parser.add_argument('engine', choices=WRITERS, help='the engine to write with')
    parser.add_argument('--output', required=True, help='where to write the parquet dataset')
    args = parser.parse_args(argv)
    WRITERS[args.engine](args.output)


if __name__ == '__main__':
    main()
