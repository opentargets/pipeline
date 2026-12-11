"""CLI for the release metadata, `ot_metadata`: the options of `ot_croissant`."""

import argparse
import sys
from datetime import date
from pathlib import Path

from loguru import logger

from pos.metadata.document import Release, build, write

parser = argparse.ArgumentParser(description='Generate the release metadata document.')
parser.add_argument('--output', type=str, help='Output file path', required=True)
parser.add_argument('--ftp_location', type=str, help="FTP address of the release's output folder", required=False)
parser.add_argument('--gcp_location', type=str, help="GCS address of the release's output folder", required=True)
parser.add_argument('--aws_location', type=str, help="S3 address of the release's output folder", required=False)
parser.add_argument('-d', '--dataset', action='append', type=str, help='Dataset folder to include', required=False)
parser.add_argument('--dataset_folder', type=str, help='Folder with the dataset folders', required=False)
parser.add_argument('--version', type=str, help='Data release version, e.g. 26.12', required=True)
parser.add_argument('--date_published', type=str, help='Data release date, ISO 8601 (YYYY-MM-DD)', required=True)
parser.add_argument(
    '--product',
    choices=['platform', 'ppp'],
    help='The product released, which decides its name, description and licence',
    required=True,
)


def main() -> None:
    """Write the metadata document of the datasets given."""
    logger.remove()
    logger.add(sys.stderr, level='INFO')
    args = parser.parse_args()
    if args.dataset is None and args.dataset_folder is None:
        parser.error('give the datasets: --dataset, or --dataset_folder')

    datasets = Path(args.dataset_folder) if args.dataset_folder is not None else [Path(d) for d in args.dataset]
    release = Release(
        product=args.product,
        version=args.version,
        date_published=date.fromisoformat(args.date_published[:10]),
        gcp_address=args.gcp_location,
        ftp_address=args.ftp_location,
        aws_address=args.aws_location,
    )
    write(build(release, datasets), Path(args.output))


if __name__ == '__main__':
    main()
