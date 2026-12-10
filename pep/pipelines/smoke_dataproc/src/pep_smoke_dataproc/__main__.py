"""Write a small dataset with Spark: `python -m pep_smoke_dataproc --output <path>`.

The Dataproc job of the example DAG runs this file, copied to the run folder, on a
cluster whose init action installed the pep.
"""

import argparse

from pyspark.sql import DataFrame, SparkSession

GENES = [('ENSG00000141510', 'TP53'), ('ENSG00000012048', 'BRCA1'), ('ENSG00000139618', 'BRCA2')]
"""The rows of the dataset: Ensembl gene id and approved symbol."""


def smoke(spark: SparkSession) -> DataFrame:
    """The dataset of `GENES`, with the columns `targetId` and `approvedSymbol`."""
    return spark.createDataFrame(GENES, ['targetId', 'approvedSymbol'])


def main(argv: list[str] | None = None) -> None:
    """Write the dataset as parquet to `--output`."""
    parser = argparse.ArgumentParser(prog='pep_smoke_dataproc', description=__doc__)
    parser.add_argument('--output', required=True, help='folder to write the parquet dataset to')
    args = parser.parse_args(argv)
    spark = SparkSession.builder.appName('pep_smoke_dataproc').getOrCreate()
    smoke(spark).write.mode('overwrite').parquet(args.output)


if __name__ == '__main__':
    main()
