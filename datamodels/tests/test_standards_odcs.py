"""The ODCS renderer: every dataset renders, and every contract validates against the standard."""

import datetime as dt
import json
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

import polars as pl
import pytest
from jsonschema import Draft201909Validator
from pydantic import Field

from ot_datamodels import Bioregistry, DatasetModel, PolarsDtype, PrimaryKey, Reference, StructModel
from ot_datamodels.discovery import discover_datasets
from ot_datamodels.spec import dataset_spec
from ot_datamodels.standards.odcs import API_VERSION, observed_from_profile, render_odcs, render_odcs_release
from ot_datamodels.vocabularies import Chromosome

SCHEMA = json.loads((Path(__file__).parent / 'schemas' / 'odcs-json-schema-v3.2.0-20261029.json').read_text())
VALIDATOR = Draft201909Validator(SCHEMA)

SERVERS = [
    {'server': 'gcs', 'type': 'custom', 'location': 'gs://bucket/26.12/output/demo', 'format': 'parquet'},
    {'server': 's3', 'type': 's3', 'location': 's3://bucket/26.12/output/demo', 'format': 'parquet'},
]


class Mutation(StructModel):
    """A mutation carried by the demo dataset."""

    type: Annotated[Literal['missense', 'stop_gained'], Field(description='Kind of mutation.')]
    score: Annotated[float, Field(ge=0, le=1)] | None = Field(description='Score of the mutation.')


class Demo(DatasetModel):
    """A dataset exercising every construct the renderer handles."""

    dataset_name: ClassVar[str] = 'demo'
    dataset_title: ClassVar[str] = 'Demo dataset'
    dataset_description: ClassVar[str] = 'A dataset used by the renderer tests.'
    dataset_tags: ClassVar[tuple[str, ...]] = ('demo', 'test')
    id: Annotated[str, PrimaryKey(), Bioregistry('ensembl'), Reference('target', 'id')] = Field(
        min_length=1, description='The identifier.'
    )
    score: Annotated[float, Field(ge=0, le=1)] = Field(description='A score.')
    label: Annotated[Literal['a', 'b'], PolarsDtype(pl.Enum)] = Field(description='A label.')
    chromosome: Annotated[Chromosome, PolarsDtype(pl.Enum)] = Field(description='A chromosome.')
    mutations: list[Mutation] = Field(min_length=1, description='Mutations.')
    released: Annotated[dt.date, Field(ge=dt.date(2020, 1, 1), le=dt.date(2030, 1, 1))] = Field(
        description='Release date.'
    )
    note: str | None = Field(description='A note.')
    flag: str = Field(default='x', description='A column that may be absent.')
    example: ClassVar[dict[str, Any]] = {
        'id': 'X',
        'score': 0.5,
        'label': 'a',
        'chromosome': '1',
        'mutations': [{'type': 'missense', 'score': 0.1}],
        'released': dt.date(2026, 12, 10),
        'note': None,
        'flag': 'x',
    }


def contract(**kwargs: Any) -> dict[str, Any]:
    """The demo contract, validated against the standard."""
    document = render_odcs(
        dataset_spec(Demo), id='urn:opentargets:dataset:demo', version='26.12.0', tenant='platform', **kwargs
    )
    VALIDATOR.validate(document)
    return document


class Target(DatasetModel):
    """A dataset the demo references, so a release contract can hold the foreign key."""

    dataset_name: ClassVar[str] = 'target'
    dataset_title: ClassVar[str] = 'Target'
    dataset_description: ClassVar[str] = 'A referenced dataset.'
    id: Annotated[str, PrimaryKey()] = Field(description='The identifier.')
    example: ClassVar[dict[str, Any]] = {'id': 'T'}


def release(**kwargs: Any) -> dict[str, Any]:
    """The demo and target datasets as one release contract, validated against the standard."""
    document = render_odcs_release(
        [dataset_spec(Demo), dataset_spec(Target)],
        id='urn:opentargets:release:platform:26.12',
        version='26.12.0',
        tenant='platform',
        **kwargs,
    )
    VALIDATOR.validate(document)
    return document


def _property(document: dict[str, Any], name: str) -> dict[str, Any]:
    return next(p for p in document['schema'][0]['properties'] if p['name'] == name)


def test_document() -> None:
    document = contract(servers=SERVERS)

    assert document['apiVersion'] == API_VERSION
    assert document['kind'] == 'DataContract'
    assert document['id'] == 'urn:opentargets:dataset:demo'
    assert document['version'] == '26.12.0'
    assert document['tenant'] == 'platform'
    assert document['servers'] == SERVERS
    assert document['description']['purpose'] == Demo.dataset_description
    (dataset,) = document['schema']
    assert dataset['name'] == 'demo'
    assert dataset['logicalType'] == 'object'
    assert dataset['physicalType'] == 'table'
    assert dataset['tags'] == ['demo', 'test']
    assert [p['name'] for p in dataset['properties']] == list(Demo.model_fields)


def test_logical_and_physical_types() -> None:
    document = contract()

    assert _property(document, 'id')['physicalType'] == 'STRING'
    assert _property(document, 'score')['logicalType'] == 'number'
    assert _property(document, 'score')['physicalType'] == 'DOUBLE'
    assert _property(document, 'mutations')['logicalType'] == 'array'
    assert _property(document, 'mutations')['physicalType'] == 'LIST<STRUCT<type:STRING,score:DOUBLE>>'


def test_required_and_may_be_absent() -> None:
    document = contract()

    assert _property(document, 'score')['required'] is True
    assert _property(document, 'note')['required'] is False
    flag = _property(document, 'flag')
    assert flag['required'] is False
    assert flag['customProperties'] == [{'property': 'mayBeAbsent', 'value': True}]


def test_primary_key() -> None:
    document = contract()
    id_column = _property(document, 'id')

    assert id_column['primaryKey'] is True
    assert id_column['primaryKeyPosition'] == 1
    assert id_column['unique'] is True
    assert 'quality' not in id_column


def test_enum_from_a_literal() -> None:
    document = contract()
    label = _property(document, 'label')

    assert label['enum'] == [{'value': 'a'}, {'value': 'b'}]
    assert 'quality' not in label


def test_enum_descriptions_come_from_the_vocabulary() -> None:
    document = contract()
    mt = next(value for value in _property(document, 'chromosome')['enum'] if value['value'] == 'MT')

    assert mt == {'value': 'MT', 'description': 'Mitochondrial genome'}
    # a Literal outside a named vocabulary has none
    assert _property(document, 'label')['enum'] == [{'value': 'a'}, {'value': 'b'}]


def test_vocabulary_from_a_named_one() -> None:
    document = contract()
    chromosome = _property(document, 'chromosome')

    assert len(chromosome['enum']) == len(Chromosome.__args__)
    assert {'property': 'vocabulary', 'value': 'Chromosome'} in chromosome['customProperties']


def test_constraints_become_logical_type_options() -> None:
    document = contract()

    assert _property(document, 'score')['logicalTypeOptions'] == {'minimum': 0, 'maximum': 1, 'format': 'f64'}
    assert _property(document, 'id')['logicalTypeOptions'] == {'minLength': 1}
    assert _property(document, 'mutations')['logicalTypeOptions'] == {'minItems': 1}


def test_list_of_structs() -> None:
    document = contract()
    items = _property(document, 'mutations')['items']

    assert items['logicalType'] == 'object'
    assert [p['name'] for p in items['properties']] == ['type', 'score']
    assert items['properties'][1]['logicalTypeOptions'] == {'minimum': 0, 'maximum': 1, 'format': 'f64'}


def test_examples_come_from_the_model() -> None:
    document = contract()

    assert _property(document, 'id')['examples'] == ['X']
    assert _property(document, 'score')['examples'] == [0.5]
    assert _property(document, 'mutations')['examples'] == [[{'type': 'missense', 'score': 0.1}]]


def test_reference_and_bioregistry() -> None:
    document = contract()
    id_column = _property(document, 'id')

    assert id_column['authoritativeDefinitions'] == [{'url': 'https://bioregistry.io/ensembl', 'type': 'id_registry'}]
    assert {'property': 'references', 'value': {'dataset': 'target', 'column': 'id'}} in id_column['customProperties']


def test_observed_facts_are_namespaced() -> None:
    document = contract(
        observed={
            'rowCount': 12,
            'bytes': 4096,
            'captureDate': '2026-12-10',
            'columns': {'score': {'count': 4, 'nullCount': 0, 'distinctCount': 7, 'min': '0.1', 'max': '0.9'}},
        }
    )

    dataset = document['schema'][0]
    assert dataset['customProperties'] == [
        {'property': 'observed.bytes', 'value': 4096},
        {'property': 'observed.captureDate', 'value': '2026-12-10'},
        {'property': 'observed.rowCount', 'value': 12},
    ]
    assert _property(document, 'score')['customProperties'] == [
        {'property': 'observed.count', 'value': 4},
        {'property': 'observed.distinctCount', 'value': 7},
        {'property': 'observed.max', 'value': '0.9'},
        {'property': 'observed.min', 'value': '0.1'},
        {'property': 'observed.nullCount', 'value': 0},
    ]
    assert 'quality' not in dataset
    assert 'quality' not in _property(document, 'score')


def _profile_frame() -> pl.DataFrame:
    """A release profile table: one row per dataset and walk path, every fact column present."""
    facts = (
        'count',
        'nullCount',
        'nullFraction',
        'distinctCount',
        'distinctRatio',
        'min',
        'max',
        'p25',
        'p50',
        'p75',
        'p90',
        'p99',
        'topValue',
        'topShare',
        'topValues',
        'other',
        'meanElements',
        'p95Elements',
    )
    rows = [
        {
            'dataset': 'demo',
            'path': 'id',
            'count': 4,
            'nullCount': 0,
            'nullFraction': 0.0,
            'distinctCount': 4,
            'distinctRatio': 1.0,
            'topValue': 'a',
            'topShare': 0.25,
            'topValues': '[{"value":"a","count":1}]',
            'other': 0,
        },
        {
            'dataset': 'demo',
            'path': 'score',
            'count': 4,
            'nullCount': 1,
            'nullFraction': 0.25,
            'distinctCount': 3,
            'distinctRatio': 1.0,
            'min': '0.1',
            'max': '0.9',
            'p25': '0.3',
            'p50': '0.5',
            'p75': '0.7',
            'p90': '0.82',
            'p99': '0.892',
            'topValue': '0.5',
            'topShare': 0.5,
            'other': 0,
        },
        {
            'dataset': 'demo',
            'path': 'mutations',
            'count': 4,
            'nullCount': 0,
            'meanElements': 1.5,
            'p95Elements': 2.0,
        },
        {
            'dataset': 'demo',
            'path': 'released',
            'count': 4,
            'nullCount': 0,
            'nullFraction': 0.0,
            'min': '2026-01-01',
            'max': '2026-12-10',
        },
        {
            'dataset': 'demo',
            'path': 'mutations[]/type',
            'count': 6,
            'nullCount': 0,
            'nullFraction': 0.0,
            'distinctCount': 1,
            'distinctRatio': 1.0,
            'topValue': 'missense',
            'topShare': 1.0,
            'topValues': '[{"value":"missense","count":6}]',
            'other': 0,
        },
        {
            'dataset': 'target',
            'path': 'id',
            'count': 2,
            'nullCount': 0,
            'nullFraction': 0.0,
            'distinctCount': 2,
            'distinctRatio': 1.0,
        },
    ]
    columns = {name: [row.get(name) for row in rows] for name in ('dataset', 'path', *facts)}
    return pl.DataFrame(columns)


def test_observed_from_profile() -> None:
    observed = observed_from_profile(_profile_frame(), sizes={'demo': 4096})

    assert observed['demo']['rowCount'] == 4
    assert observed['demo']['bytes'] == 4096
    assert observed['target']['rowCount'] == 2
    assert 'bytes' not in observed['target']

    columns = observed['demo']['columns']
    assert columns['id']['count'] == 4
    assert columns['id']['topValue'] == 'a'
    assert columns['id']['topValues'] == [{'value': 'a', 'count': 1}]
    assert 'min' not in columns['id']
    assert columns['mutations'] == {
        'count': 4,
        'nullCount': 0,
        'meanElements': 1.5,
        'p95Elements': 2.0,
    }
    assert columns['mutations[]/type']['distinctCount'] == 1
    assert columns['score']['min'] == 0.1
    assert columns['score']['max'] == 0.9
    assert columns['released']['min'] == '2026-01-01'
    assert columns['released']['max'] == '2026-12-10'


def test_observed_from_profile_feeds_the_contract() -> None:
    observed = observed_from_profile(_profile_frame(), sizes={'demo': 4096})
    document = release(observed=observed)
    demo = document['schema'][0]

    assert demo['customProperties'] == [
        {'property': 'observed.bytes', 'value': 4096},
        {'property': 'observed.rowCount', 'value': 4},
    ]
    score = {entry['property']: entry['value'] for entry in _property(document, 'score')['customProperties']}
    assert score == {
        'observed.count': 4,
        'observed.distinctCount': 3,
        'observed.distinctRatio': 1.0,
        'observed.max': 0.9,
        'observed.min': 0.1,
        'observed.nullCount': 1,
        'observed.nullFraction': 0.25,
        'observed.other': 0,
        'observed.p25': 0.3,
        'observed.p50': 0.5,
        'observed.p75': 0.7,
        'observed.p90': 0.82,
        'observed.p99': 0.892,
        'observed.topShare': 0.5,
        'observed.topValue': '0.5',
    }
    (mutations,) = [p for p in demo['properties'] if p['name'] == 'mutations']
    type_property = next(p for p in mutations['items']['properties'] if p['name'] == 'type')
    assert {entry['property']: entry['value'] for entry in type_property['customProperties']} == {
        'observed.count': 6,
        'observed.distinctCount': 1,
        'observed.distinctRatio': 1.0,
        'observed.nullCount': 0,
        'observed.nullFraction': 0.0,
        'observed.other': 0,
        'observed.topShare': 1.0,
        'observed.topValue': 'missense',
        'observed.topValues': [{'value': 'missense', 'count': 6}],
    }


@pytest.mark.parametrize('dataset', sorted(discover_datasets()))
def test_every_dataset_renders_a_valid_contract(dataset: str) -> None:
    spec = dataset_spec(discover_datasets()[dataset])

    document = render_odcs(
        spec,
        id=f'urn:opentargets:dataset:{dataset}',
        version='26.12.0',
        tenant='platform',
        servers=[{'server': 'gcs', 'type': 'custom', 'location': 'gs://bucket/26.12/output/x', 'format': 'parquet'}],
    )
    VALIDATOR.validate(document)
    json.dumps(document)


def test_release_document() -> None:
    document = release(servers=SERVERS)

    assert document['apiVersion'] == API_VERSION
    assert document['kind'] == 'DataContract'
    assert document['id'] == 'urn:opentargets:release:platform:26.12'
    assert document['name'] == 'platform-26.12.0'
    assert document['version'] == '26.12.0'
    assert document['tenant'] == 'platform'
    assert document['servers'] == SERVERS
    assert [schema['name'] for schema in document['schema']] == ['demo', 'target']
    assert {schema['physicalType'] for schema in document['schema']} == {'table'}


def test_a_release_names_each_dataset_by_its_files() -> None:
    document = release()

    assert [schema['physicalName'] for schema in document['schema']] == [
        'demo/*.parquet',
        'target/*.parquet',
    ]


def test_a_reference_inside_the_release_is_a_foreign_key() -> None:
    document = release()
    demo, _ = document['schema']

    assert demo['relationships'] == [{'type': 'foreignKey', 'from': 'demo.id', 'to': 'target.id'}]
    # the relation is stated once, as the contract's relationship
    id_column = _property(document, 'id')
    assert 'customProperties' not in id_column
    assert id_column['authoritativeDefinitions'] == [{'url': 'https://bioregistry.io/ensembl', 'type': 'id_registry'}]


def test_a_reference_outside_the_release_stays_a_custom_property() -> None:
    document = render_odcs_release(
        [dataset_spec(Demo)],
        id='urn:opentargets:release:platform:26.12',
        version='26.12.0',
        tenant='platform',
    )
    VALIDATOR.validate(document)
    (demo,) = document['schema']

    assert 'relationships' not in demo
    assert _property(document, 'id')['customProperties'] == [
        {'property': 'references', 'value': {'dataset': 'target', 'column': 'id'}}
    ]


def test_contract_instructions() -> None:
    document = contract()

    assert document['context']['instructions'].startswith('Each schema object is one dataset')
    assert 'context' not in document['schema'][0]


def test_dataset_instructions_from_observed() -> None:
    observed = {
        'rowCount': 4,
        'columns': {
            'id': {'count': 4, 'nullCount': 0, 'nullFraction': 0.0, 'distinctCount': 4, 'distinctRatio': 1.0},
            'label': {
                'count': 4,
                'nullCount': 0,
                'nullFraction': 0.0,
                'distinctCount': 2,
                'distinctRatio': 0.5,
                'topValue': 'a',
                'topShare': 0.75,
                'topValues': [{'value': 'a', 'count': 3}, {'value': 'b', 'count': 1}],
                'other': 0,
            },
            'note': {'count': 4, 'nullCount': 4, 'nullFraction': 1.0, 'distinctCount': 0},
            'score': {
                'count': 4,
                'nullCount': 1,
                'nullFraction': 0.25,
                'distinctCount': 3,
                'distinctRatio': 1.0,
                'min': '0.1',
                'max': '0.9',
                'p25': '0.3',
                'p50': '0.5',
                'p75': '0.7',
            },
            'mutations': {'count': 4, 'nullCount': 2, 'nullFraction': 0.5, 'meanElements': 1.5, 'p95Elements': 2.0},
            'mutations[]/type': {
                'count': 6,
                'nullCount': 0,
                'nullFraction': 0.0,
                'distinctCount': 1,
                'distinctRatio': 1.0,
                'topValue': 'missense',
                'topShare': 1.0,
            },
        },
    }
    document = contract(observed=observed)

    assert document['schema'][0]['context'] == {
        'instructions': '\n'.join([
            'demo: 4 rows; primary key: id',
            '- id: identifier-like (4 distinct)',
            '- score: range 0.1..0.9, median 0.5',
            "- label: 2 distinct; top: 'a' 75%, 'b' 25%",
            '- mutations: null in 50% of rows; list, mean 1.5 elements (p95 2)',
            "- mutations[]/type: constant 'missense'",
            '- note: always null',
        ])
    }


def test_observed_facts_are_kept_per_dataset() -> None:
    document = release(observed={'demo': {'rowCount': 12}, 'target': {'rowCount': 3}})

    assert [schema['customProperties'] for schema in document['schema']] == [
        [{'property': 'observed.rowCount', 'value': 12}],
        [{'property': 'observed.rowCount', 'value': 3}],
    ]


def test_the_whole_release_renders_one_valid_contract() -> None:
    datasets = discover_datasets()

    document = render_odcs_release(
        [dataset_spec(model) for model in datasets.values()],
        id='urn:opentargets:release:platform:26.12',
        version='26.12.0',
        tenant='platform',
        servers=SERVERS,
    )
    VALIDATOR.validate(document)
    json.dumps(document)

    names = [schema['name'] for schema in document['schema']]
    assert len(names) == len(datasets)
    assert sorted(names) == sorted(datasets)


def test_dates_are_rendered_iso() -> None:
    document = contract()
    released = _property(document, 'released')

    assert released['logicalType'] == 'date'
    assert released['logicalTypeOptions'] == {'minimum': '2020-01-01', 'maximum': '2030-01-01', 'format': 'yyyy-MM-dd'}
    assert released['examples'] == ['2026-12-10']
