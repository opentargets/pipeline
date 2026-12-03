"""The published release inputs the `surfaceome_literature` step copies."""

from pathlib import Path

import yaml

CONFIG_PATH = Path(__file__).parents[1] / 'config.yaml'
"""The config file that ships in the image, not a fixture."""

RELEASES = 'gs://open-targets-data-releases/${surfaceome_input_release}'
INPUT = 'input/surfaceome/${surfaceome_input_release}'


def test_surfaceome_literature_copies_the_match_target_and_locations_of_the_input_release() -> None:
    """Both release datasets, billed to the dev project, and the run's UniProt locations land under the input release."""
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

    assert {'surfaceome_input_release', 'surfaceome_input_run'} <= scratchpad.keys()
