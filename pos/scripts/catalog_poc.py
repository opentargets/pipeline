"""Write the product's DCAT-AP 3.0 documents, from the dataset models and the output folder.

Two documents, beside the release's one ODCS contract (`datasets-datacontract.odcs.yaml`):

* `product-catalog.dcat.jsonld` -- the product catalogue of the release: the GraphQL API, the website,
  the release database with its disk images, and a `dcat:catalog` link to the datasets catalogue;
* `datasets-catalog.dcat.jsonld` -- the datasets catalogue: one dataset per modelled folder, each
  conforming to the release's contract, and nothing else.

Run it from the package root:

    uv run --frozen python scripts/catalog_poc.py --datasets ../work/output --out /tmp/dcat-poc
"""

import argparse
from dataclasses import replace
from datetime import date
from pathlib import Path

from ot_datamodels.discovery import discover_datasets
from ot_datamodels.spec import dataset_spec

from pos.catalog.dcat import DATABASE_IMAGES, DatasetListing, Release, catalog, product_catalog, write
from pos.run import PRODUCTS


def parquet_bytes(folder: Path) -> int:
    """The size of the parquet files of a dataset folder, its hive partitions included."""
    return sum(path.stat().st_size for path in folder.rglob('*.parquet'))


def release_of(product: str, version: str, published: date) -> Release:
    """The release, published at the addresses its product fixes."""
    fixed = PRODUCTS[product]
    mirrors = {'gcp_address': f'{fixed["release_gcs_bucket"]}/{version}/output/'}
    if ftp := fixed.get('ftp_address'):
        mirrors['ftp_address'] = f'{ftp}/{version}/output/'
    if aws := fixed.get('aws_address'):
        mirrors['aws_address'] = f'{aws}/{version}/output/'
    return Release(product=product, version=version, date_published=published, **mirrors)


def main() -> None:
    """Render the product catalogue and the release catalogue into `--out`."""
    parser = argparse.ArgumentParser(description='Render the release catalogue as DCAT-AP 3.0.')
    parser.add_argument('--datasets', type=Path, required=True, help="the release's output folder")
    parser.add_argument('--out', type=Path, required=True, help='folder to write the catalogues to')
    parser.add_argument('--release', default='26.12', help='release version, e.g. 26.12')
    parser.add_argument('--product', default='platform', choices=sorted(PRODUCTS), help='the product released')
    parser.add_argument('--date', type=date.fromisoformat, default=None, help='publication date, ISO; today by default')
    parser.add_argument('--limit', type=int, default=None, help='render at most this many datasets')
    parser.add_argument(
        '--database-size',
        action='append',
        default=[],
        metavar='STORE=BYTES',
        help='size of a published disk image, e.g. clickhouse=81297902925; repeatable',
    )
    args = parser.parse_args()

    models = discover_datasets()
    listings: list[DatasetListing] = []
    for folder in sorted(path for path in args.datasets.iterdir() if path.is_dir()):
        if (model := models.get(folder.name)) is None:
            print(f'{folder.name}: no dataset model, left out')  # noqa: T201
            continue
        listings.append(DatasetListing(dataset_spec(model), bytes=parquet_bytes(folder)))
    if args.limit:
        listings = listings[: args.limit]

    sizes = {name: int(value) for name, value in (item.split('=', 1) for item in args.database_size)}
    images = [replace(image, bytes=sizes.get(image.name)) for image in DATABASE_IMAGES]
    release = release_of(args.product, args.release, args.date or date.today())
    product_path = args.out / 'product-catalog.dcat.jsonld'
    datasets_path = args.out / 'datasets-catalog.dcat.jsonld'
    write(product_catalog(release, images=images), product_path)
    write(catalog(release, listings), datasets_path)
    size = sum(listing.bytes or 0 for listing in listings)
    print(  # noqa: T201
        f'{len(listings)} datasets, {size} parquet bytes: {product_path} and {datasets_path}'
    )


if __name__ == '__main__':
    main()
