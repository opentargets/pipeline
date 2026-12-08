"""CLI for the OT-Croissant metadata exporter."""

import argparse
import sys
from datetime import datetime
from pathlib import Path

from loguru import logger

from pos.croissant.descriptor import Release, descriptor, write

# Remove default handler
logger.remove()

# Add a new handler with INFO as minimum level
logger.add(sys.stderr, level='INFO')


parser = argparse.ArgumentParser()
# Output file path
parser.add_argument(
    '--output',
    type=str,
    help='Output file path',
    required=True,
)
# FTP location
parser.add_argument(
    '--ftp_location',
    type=str,
    help='FTP location',
    required=False,
)
parser.add_argument(
    '--gcp_location',
    type=str,
    help='GCP location',
    required=True,
)
parser.add_argument(
    '--aws_location',
    type=str,
    help='AWS location',
    required=False,
)
# List of datasets to include
parser.add_argument(
    '-d',
    '--dataset',
    action='append',
    type=str,
    help='Dataset to include',
    required=False,
)
# Folder with the datasets:
parser.add_argument(
    '--dataset_folder',
    type=str,
    help='Folder with the datasets',
    required=False,
)
# Data release version
parser.add_argument(
    '--version',
    type=str,
    help='Data release version',
    required=True,
)

parser.add_argument(
    '--date_published',
    type=str,
    help='Data release date in ISO 8601 format (https://en.wikipedia.org/wiki/ISO_8601)',
    required=True,
)

parser.add_argument(
    '--data_integrity_hash',
    type=str,
    help='Data integrity hash using sha256; omit to publish the dataset as live',
    required=False,
)

parser.add_argument(
    '--product',
    choices=['platform', 'ppp'],
    help='The product released, whose curation names and licenses it',
    required=True,
)


def main():
    """CLI for mlcroissant."""
    args = parser.parse_args()

    if args.dataset is None and args.dataset_folder is None:
        raise ValueError('At least one dataset of a folder with datasts must be provided.')

    datasets = Path(args.dataset_folder) if args.dataset_folder is not None else args.dataset
    release = Release(
        product=args.product,
        version=args.version,
        date_published=datetime.fromisoformat(args.date_published),
        gcp_address=args.gcp_location,
        ftp_address=args.ftp_location,
        aws_address=args.aws_location,
        data_integrity_hash=args.data_integrity_hash,
    )
    write(descriptor(release, datasets), Path(args.output))


if __name__ == '__main__':
    main()
