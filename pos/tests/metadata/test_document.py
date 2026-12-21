"""The release metadata document, built from dataset folders holding each model's example row."""

import hashlib
import json
import sys
from datetime import date
from pathlib import Path
from typing import Annotated, Any, ClassVar

import polars as pl
import pytest
from ot_datamodels.base import DatasetModel
from ot_datamodels.discovery import discover_datasets
from ot_datamodels.metadata import Metadata
from ot_datamodels.polars import to_polars_schema
from ot_datamodels.spec import dataset_spec
from pydantic import Field

from pos.metadata import app
from pos.metadata.columns import column_entries, with_note
from pos.metadata.document import Release, build, write
from pos.run import parse_release_uri

LOCATIONS = {
    'ftp_address': 'https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/26.12/output/',
    'gcp_address': 'gs://open-targets-data-releases/26.12/output/',
    'aws_address': 's3://open-targets-public-data-releases/platform/26.12/output/',
}
DATE = date(2026, 12, 10)
RELEASE = Release(product='platform', version='26.12', date_published=DATE, **LOCATIONS)


def _write_example(output: Path, dataset: str) -> Path:
    model = discover_datasets()[dataset]
    folder = output / dataset
    folder.mkdir(parents=True)
    pl.DataFrame([dataset_spec(model).example], schema=to_polars_schema(model)).write_parquet(folder / 'part-0.parquet')
    return folder


@pytest.fixture
def output(tmp_path: Path) -> Path:
    """An output folder: intogen evidence and target, whose examples do not share a target, and a stray folder."""
    root = tmp_path / 'output'
    for dataset in ('evidence_intogen', 'target'):
        _write_example(root, dataset)
    (root / 'not_a_dataset').mkdir()
    return root


def test_build(output: Path) -> None:
    metadata = build(RELEASE, output)

    assert [d.name for d in metadata.distributions] == ['evidence_intogen', 'target']
    assert metadata.release.version == '26.12'
    assert metadata.release.license.name == 'CC0-1.0'


def test_distribution(output: Path) -> None:
    target = build(RELEASE, output).distributions[1]

    assert [(loc.id, loc.url) for loc in target.locations] == [
        ('ftp', 'https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/26.12/output/target/'),
        ('gcs', 'gs://open-targets-data-releases/26.12/output/target/'),
        ('s3', 's3://open-targets-public-data-releases/platform/26.12/output/target/'),
    ]
    data = (output / 'target' / 'part-0.parquet').read_bytes()
    assert target.rows == 1
    assert [(f.path, f.bytes, f.sha256) for f in target.files] == [
        ('part-0.parquet', len(data), hashlib.sha256(data).hexdigest())
    ]


def test_references_checked_against_the_datasets_included(output: Path) -> None:
    references = {r.column: r for r in build(RELEASE, output).distributions[0].references}

    assert references['targetId'].referencedDataset == 'target'
    assert references['targetId'].missing == 1
    assert references['diseaseId'].missing is None


def test_record_set(output: Path) -> None:
    record_set = build(RELEASE, output).recordSets[0]
    columns = {c.path: c for c in record_set.columns}

    assert record_set.example is not None
    assert json.loads(record_set.example) == json.loads(
        json.dumps(dataset_spec(discover_datasets()['evidence_intogen']).example, default=str)
    )
    assert columns['targetId'].reference is not None
    assert columns['targetId'].statistics is not None
    assert columns['targetId'].statistics.distinct == 1
    assert columns['qualityControls'].constraints is not None
    assert columns['qualityControls'].constraints.model_dump(exclude_none=True) == {'maxItems': 0}
    assert columns['qualityControls'].statistics is not None
    assert columns['qualityControls'].statistics.emptyLists == 1


def test_missing_column_has_no_statistics(tmp_path: Path) -> None:
    folder = _write_example(tmp_path, 'target')
    path = folder / 'part-0.parquet'
    pl.read_parquet(path).drop('approvedSymbol').write_parquet(path)

    columns = {c.path: c for c in build(RELEASE, tmp_path).recordSets[0].columns}

    assert columns['approvedSymbol'].statistics is None
    assert columns['id'].statistics is not None


def test_datasets_listed(output: Path) -> None:
    metadata = build(RELEASE, [output / 'target'])

    assert [d.name for d in metadata.distributions] == ['target']


def test_unknown_product(output: Path) -> None:
    with pytest.raises(ValueError, match='product'):
        build(Release(product='other', version='26.12', date_published=DATE, gcp_address='gs://x/'), output)


def test_release_of_run() -> None:
    release = Release.of_run(parse_release_uri('gs://bucket/runs/ppp-2612-2'), False, DATE)

    assert release.product == 'ppp'
    assert release.version == '26.12'


def test_ppp_licence_has_no_url(output: Path) -> None:
    metadata = build(Release(product='ppp', version='26.12', date_published=DATE, gcp_address='gs://x/'), output)

    assert metadata.release.license.url is None
    assert [loc.id for loc in metadata.distributions[0].locations] == ['gcs']


def test_write_round_trips(output: Path, tmp_path: Path) -> None:
    metadata = build(RELEASE, output)
    path = tmp_path / 'out' / 'metadata.json'

    write(metadata, path)

    document = json.loads(path.read_text())
    target_id = next(c for c in document['recordSets'][1]['columns'] if c['path'] == 'id')
    assert target_id['parent'] is None  # required, so written though null
    assert 'elementType' not in target_id  # unset, so left out
    assert Metadata.model_validate(document) == metadata


def test_cli(output: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / 'metadata.json'
    monkeypatch.setattr(
        sys,
        'argv',
        [
            'ot_metadata',
            '--output', str(path),
            '--gcp_location', LOCATIONS['gcp_address'],
            '--dataset_folder', str(output),
            '--version', '26.12',
            '--date_published', '2026-12-10T00:00:00',
            '--product', 'platform',
        ],
    )  # fmt: skip

    app.main()

    metadata = Metadata.model_validate_json(path.read_text())
    assert metadata.release.datePublished == date(2026, 12, 10)
    assert [loc.id for loc in metadata.distributions[0].locations] == ['gcs']


@pytest.mark.parametrize(
    ('description', 'note', 'expected'),
    [
        ('Method used.', None, 'Method used.'),
        ('Method used', 'both are run', 'Method used. Both are run.'),
        (None, 'always GWAS.', 'Always GWAS.'),
    ],
)
def test_with_note(description: str | None, note: str | None, expected: str) -> None:
    assert with_note(description, note) == expected


def test_list_statistics(tmp_path: Path) -> None:
    """A list column counts its empty lists and its fewest and most items; null lists are left out of all three."""
    folder = _write_example(tmp_path, 'target')
    path = folder / 'part-0.parquet'
    example = pl.read_parquet(path)
    pl.concat([example] * 4).with_columns(
        pl.Series('functionDescriptions', [['a', 'b', 'c'], [], ['d'], None], dtype=pl.List(pl.String))
    ).write_parquet(path)

    columns = {c.path: c for c in build(RELEASE, tmp_path).recordSets[0].columns}

    stats = columns['functionDescriptions'].statistics
    assert stats is not None
    assert (stats.nulls, stats.emptyLists, stats.minItems, stats.maxItems) == (1, 1, 0, 3)
    items = columns['functionDescriptions[]'].statistics
    assert items is not None
    assert (items.emptyLists, items.minItems, items.maxItems) == (None, None, None)


class _Listing(DatasetModel):
    dataset_name = 'listing'
    dataset_title = 'Listing'
    dataset_description = 'A dataset with a length-constrained list.'
    example: ClassVar[dict[str, Any]] = {'ids': ['a']}

    ids: list[Annotated[str, Field(min_length=1)]] = Field(min_length=1, max_length=5, description='Identifiers')


def test_list_length_constraints_are_item_counts() -> None:
    """A list's length constraint is written minItems/maxItems; its strings' stays minLength."""
    [field] = dataset_spec(_Listing).fields
    columns = {c['path']: c for c in column_entries(field, field.node, field.name, None)}

    assert columns['ids']['constraints'] == {'minItems': 1, 'maxItems': 5}
    assert columns['ids[]']['constraints'] == {'minLength': 1}


def test_value_counts(tmp_path: Path) -> None:
    """Every allowed value is counted in order, unobserved at 0, then values outside the set; nulls are left out."""
    folder = _write_example(tmp_path, 'target')
    path = folder / 'part-0.parquet'
    example = pl.read_parquet(path)
    location = example.schema['genomicLocation']
    assert isinstance(location, pl.Struct)
    strand = location.to_schema()['strand']
    pl.concat([example] * 4).with_columns(
        pl.col('genomicLocation').struct.with_fields(strand=pl.Series([1, 1, 7, None], dtype=strand))
    ).write_parquet(path)

    columns = {c.path: c for c in build(RELEASE, tmp_path).recordSets[0].columns}

    strand_stats = columns['genomicLocation/strand'].statistics
    assert strand_stats is not None
    assert strand_stats.valueCounts is not None
    assert [(v.value, v.count) for v in strand_stats.valueCounts] == [('-1', 0), ('0', 0), ('1', 2), ('7', 1)]
    aspect = columns['go[]/aspect'].statistics
    assert aspect is not None
    assert aspect.valueCounts is not None
    assert [v.value for v in aspect.valueCounts] == ['P', 'F', 'C']
    assert sum(v.count for v in aspect.valueCounts) == 4 * example['go'].list.len().sum()
    assert columns['id'].statistics is not None
    assert columns['id'].statistics.valueCounts is None
