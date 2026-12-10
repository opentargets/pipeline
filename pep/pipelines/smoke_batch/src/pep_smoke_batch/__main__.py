"""Write a small dataset with polars: `python -m pep_smoke_batch --output <file>`.

The Batch job of the example DAG runs this module in the pep's image, built by the DAG's
setup.
"""

import argparse

import polars as pl

GENES = {
    'targetId': ['ENSG00000141510', 'ENSG00000012048', 'ENSG00000139618'],
    'approvedSymbol': ['TP53', 'BRCA1', 'BRCA2'],
}
"""The columns of the dataset: Ensembl gene id and approved symbol."""


def main(argv: list[str] | None = None) -> None:
    """Write the dataset as a parquet file to `--output`, a local path or a `gs://` URI."""
    parser = argparse.ArgumentParser(prog='pep_smoke_batch', description=__doc__)
    parser.add_argument('--output', required=True, help='parquet file to write')
    args = parser.parse_args(argv)
    pl.DataFrame(GENES).write_parquet(args.output)


if __name__ == '__main__':
    main()
