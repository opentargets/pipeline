"""Write the release's ODCS v3.2.0 contract, one schema object per dataset, from the models.

No data is read unless `--profiles` names the release's profile table: the contract is what the
models promise; with the profile, what the release holds is inlined as `observed.*` custom
properties. Run it from the package root:

    uv run --frozen python scripts/odcs_poc.py --out /tmp/odcs-poc --release 26.12 \
        --profiles /tmp/profiles-26.12/profile.parquet --datasets ../work/output
"""

import argparse
from pathlib import Path

import polars as pl
import yaml
from yaml.nodes import ScalarNode

from ot_datamodels.discovery import discover_datasets
from ot_datamodels.spec import dataset_spec
from ot_datamodels.standards.odcs import observed_from_profile, render_odcs_release

HTTPS = 'https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/{release}/output'
FTP = 'ftp://ftp.ebi.ac.uk/pub/databases/opentargets/platform/{release}/output'
GCS = 'gs://open-targets-data-releases/{release}/output'
S3 = 's3://open-targets-public-data-releases/platform/{release}/output'
PPP_GCS = 'gs://open-targets-ppp-data-releases/{release}/output'


def servers(release: str, product: str) -> list[dict[str, str]]:
    """Where the release is published, for the contract's root `servers`: the product's mirrors."""
    if product == 'ppp':
        return [{'server': 'gcs', 'type': 'custom', 'location': PPP_GCS.format(release=release), 'format': 'parquet'}]
    locations = {'https': ('custom', HTTPS), 'ftp': ('custom', FTP), 'gcs': ('custom', GCS), 's3': ('s3', S3)}
    return [
        {'server': server, 'type': kind, 'location': template.format(release=release), 'format': 'parquet'}
        for server, (kind, template) in locations.items()
    ]


class _Dumper(yaml.SafeDumper):
    """A dumper that writes multi-line strings as literal blocks, without blank lines between lines."""


def _represent_str(dumper: yaml.SafeDumper, data: str) -> ScalarNode:
    return dumper.represent_scalar('tag:yaml.org,2002:str', data, style='|' if '\n' in data else None)


_Dumper.add_representer(str, _represent_str)


def dataset_sizes(output_dir: Path) -> dict[str, int]:
    """The parquet bytes of each dataset folder under `output_dir`, by dataset name."""
    return {
        folder.name: sum(path.stat().st_size for path in folder.rglob('*.parquet'))
        for folder in output_dir.iterdir()
        if folder.is_dir()
    }


def main() -> None:
    """Render the release's one contract into `--out`."""
    parser = argparse.ArgumentParser(description='Render the release ODCS contract from the dataset models.')
    parser.add_argument('--out', type=Path, required=True, help='folder to write the contract to')
    parser.add_argument('--release', default='26.12', help='release version, e.g. 26.12')
    parser.add_argument('--tenant', default='platform', choices=['platform', 'ppp'], help='the product released')
    parser.add_argument('--limit', type=int, default=None, help='render at most this many datasets')
    parser.add_argument(
        '--profiles',
        type=Path,
        default=None,
        help='the release profile table (profile.parquet, or the folder holding it) to inline as observed.*',
    )
    parser.add_argument(
        '--datasets',
        type=Path,
        default=None,
        help="the release's output folder, to record each dataset's bytes in observed.bytes",
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    # A contract covers the product's datasets: models whose `products` include it.
    datasets = {
        name: model
        for name, model in discover_datasets().items()
        if args.tenant in getattr(model, 'products', ('platform', 'ppp'))
    }
    names = sorted(datasets)[: args.limit] if args.limit else sorted(datasets)
    observed = None
    if args.profiles:
        profile_path = args.profiles / 'profile.parquet' if args.profiles.is_dir() else args.profiles
        observed = observed_from_profile(
            pl.read_parquet(profile_path),
            sizes=dataset_sizes(args.datasets) if args.datasets else None,
        )
    document = render_odcs_release(
        [dataset_spec(datasets[name]) for name in names],
        id=f'urn:opentargets:release:{args.tenant}:{args.release}',
        version=f'{args.release}.0',
        tenant=args.tenant,
        servers=servers(args.release, args.tenant),
        observed=observed,
    )
    path = args.out / 'datasets-datacontract.odcs.yaml'
    dumped = yaml.dump(document, Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=120)
    path.write_text(dumped, encoding='utf-8')
    lines = len(path.read_text(encoding='utf-8').splitlines())
    observing = f', observed for {len(observed)} datasets' if observed else ''
    print(f'{len(names)} schema objects{observing}, {lines} lines, {path.stat().st_size} bytes, in {path}')  # noqa: T201


if __name__ == '__main__':
    main()
