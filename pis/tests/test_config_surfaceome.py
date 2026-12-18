"""The inputs the `surfaceome_literature` step copies, and the snapshot the release copies."""

from pathlib import Path

import yaml

CONFIG_PATH = Path(__file__).parents[1] / 'config.yaml'
"""The config file that ships in the image, not a fixture."""

RELEASES = 'gs://open-targets-data-releases/${surfaceome_input_release}'
INPUT = 'input/surfaceome/${surfaceome_input_release}'


def test_surfaceome_literature_copies_the_match_target_and_locations_of_the_input_release() -> None:
    """The release's match and target, billed to the dev project, and the run's UniProt locations land under it."""
    tasks = yaml.safe_load(CONFIG_PATH.read_text())['steps']['surfaceome_literature']

    assert tasks == [
        {
            'name': 'copy_many surfaceome literature match',
            'sources': f'{RELEASES}/intermediate/literature/match/*.parquet',
            'settings': {'billing_project': 'open-targets-eu-dev'},
            'destination': f'{INPUT}/match',
        },
        {
            'name': 'copy_many surfaceome target',
            'sources': f'{RELEASES}/output/target/*.parquet',
            'settings': {'billing_project': 'open-targets-eu-dev'},
            'destination': f'{INPUT}/target',
        },
        {
            'name': 'copy surfaceome uniprot locations',
            'source': (
                'gs://open-targets-pipeline-runs/${surfaceome_input_run}/input/target_prioritisation/'
                'uniprot_locations.tsv.gz'
            ),
            'destination': f'{INPUT}/uniprot_locations.tsv.gz',
        },
    ]


def test_surfaceome_scratchpad_names_the_input_release_and_run() -> None:
    scratchpad = yaml.safe_load(CONFIG_PATH.read_text())['scratchpad']

    assert {
        'surfaceome_input_release',
        'surfaceome_input_run',
        'surfaceome_release',
        'surfaceome_tag',
        'deliverome_record',
    } <= scratchpad.keys()


def test_the_release_copies_the_pinned_snapshot() -> None:
    tasks = yaml.safe_load(CONFIG_PATH.read_text())['steps']['target_surface_accessibility']
    snapshot = 'gs://surfaceome_staging/${surfaceome_release}/surfaceome_literature/${surfaceome_tag}'

    zenodo = 'https://zenodo.org/api/records/${deliverome_record}/files'
    deliverome = 'input/target_surface_accessibility/deliverome'

    assert tasks == [
        {
            'name': 'copy_many surfaceome snapshot',
            'sources': [f'{snapshot}/data.parquet', f'{snapshot}/metadata.json'],
            'destination': 'input/target_surface_accessibility/surfaceome',
        },
        {
            'name': 'copy surfaceome claims',
            'source': f'{snapshot}/claims.parquet',
            'destination': 'input/target_surface_accessibility/surfaceome_claims/claims.parquet',
        },
        {
            'name': 'copy deliverome triage',
            'source': f'{zenodo}/triage-runs-genome-with-reasoning.tsv/content',
            'destination': f'{deliverome}/triage-runs-genome-with-reasoning.tsv',
        },
        {
            'name': 'copy deliverome deep dive tiers',
            'source': f'{zenodo}/deep-dive-preset-membership.tsv/content',
            'destination': f'{deliverome}/deep-dive-preset-membership.tsv',
        },
    ]
