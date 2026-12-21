"""The release metadata document model."""

import copy
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import ValidationError

from ot_datamodels.metadata import Metadata

SHA = 'a' * 64


def _document() -> dict[str, Any]:
    """A small valid document: `evidence` with a list of structs, referencing `target`."""
    return {
        'formatVersion': '0.1.0',
        'release': {
            'version': '26.12',
            'datePublished': '2026-12-10',
            'name': 'Open Targets Platform Datasets',
            'description': 'Datasets of the Open Targets Platform.',
            'url': 'https://platform.opentargets.org',
            'license': {'name': 'CC0-1.0', 'url': 'https://creativecommons.org/publicdomain/zero/1.0/'},
            'citation': {'text': 'Buniello A, et al. 2025.', 'doi': '10.1093/nar/gkae1128', 'pmid': '39657122'},
            'generatedBy': {'tool': 'pos 27.3.0', 'ot_datamodels': '26.12.0'},
        },
        'distributions': [
            {
                'name': 'evidence',
                'title': 'Evidence',
                'description': 'Target-disease evidence.',
                'tags': ['evidence'],
                'locations': [{'id': 'ftp', 'url': 'https://ftp.example.org/26.12/output/evidence/'}],
                'format': 'parquet',
                'rows': 2,
                'bytes': 300,
                'files': [
                    {'path': 'part-0.parquet', 'bytes': 100, 'sha256': SHA},
                    {'path': 'part-1.parquet', 'bytes': 200, 'sha256': SHA},
                ],
                'references': [
                    {
                        'column': 'targetId',
                        'referencedDataset': 'target',
                        'referencedColumn': 'id',
                        'strict': True,
                        'missing': 0,
                    },
                ],
            },
            {
                'name': 'target',
                'title': 'Target',
                'description': 'Targets.',
                'tags': [],
                'locations': [{'id': 'gcs', 'url': 'gs://bucket/26.12/output/target/'}],
                'format': 'parquet',
                'rows': 1,
                'bytes': 10,
                'files': [{'path': 'part-0.parquet', 'bytes': 10, 'sha256': SHA}],
                'references': [],
            },
        ],
        'recordSets': [
            {
                'name': 'evidence',
                'primaryKey': ['id'],
                'example': '{"id": "e1", "targetId": "ENSG1", "score": 0.5, "mutations": []}',
                'columns': [
                    {'path': 'id', 'parent': None, 'name': 'id', 'type': 'string', 'nullable': False},
                    {
                        'path': 'targetId',
                        'parent': None,
                        'name': 'targetId',
                        'type': 'string',
                        'nullable': False,
                        'reference': {'dataset': 'target', 'column': 'id', 'strict': True},
                        'bioregistry': 'ensembl',
                        'statistics': {'nulls': 0, 'distinct': 1},
                    },
                    {
                        'path': 'score',
                        'parent': None,
                        'name': 'score',
                        'type': 'float',
                        'dtype': 'Float32',
                        'nullable': False,
                        'constraints': {'minimum': 0, 'maximum': 1},
                        'statistics': {'nulls': 0, 'min': '0.2', 'max': '0.9'},
                    },
                    {
                        'path': 'mutations',
                        'parent': None,
                        'name': 'mutations',
                        'type': 'list',
                        'elementType': 'struct',
                        'nullable': True,
                        'constraints': {'minItems': 0, 'maxItems': 10},
                        'statistics': {'nulls': 1, 'emptyLists': 1, 'minItems': 0, 'maxItems': 3},
                    },
                    {
                        'path': 'mutations[]',
                        'parent': 'mutations',
                        'name': None,
                        'type': 'struct',
                        'nullable': False,
                    },
                    {
                        'path': 'mutations[]/type',
                        'parent': 'mutations[]',
                        'name': 'type',
                        'type': 'string',
                        'nullable': False,
                        'vocabulary': 'MutationType',
                        'values': [{'value': 'missense'}, {'value': 'nonsense', 'description': None}],
                        'statistics': {
                            'nulls': 0,
                            'valueCounts': [
                                {'value': 'missense', 'count': 3},
                                {'value': 'nonsense', 'count': 0},
                                {'value': 'stop_lost', 'count': 1},
                            ],
                        },
                    },
                ],
            },
            {
                'name': 'target',
                'primaryKey': ['id'],
                'example': None,
                'columns': [{'path': 'id', 'parent': None, 'name': 'id', 'type': 'string', 'nullable': False}],
            },
        ],
    }


def _column(document: dict[str, Any], path: str) -> dict[str, Any]:
    return next(c for c in document['recordSets'][0]['columns'] if c['path'] == path)


def test_valid_document() -> None:
    metadata = Metadata.model_validate(_document())

    assert [d.name for d in metadata.distributions] == ['evidence', 'target']
    assert Metadata.model_validate_json(metadata.model_dump_json()) == metadata


def test_json_schema() -> None:
    schema = Metadata.model_json_schema()

    assert set(schema['properties']) == {'formatVersion', 'release', 'distributions', 'recordSets'}


def _set(path: str, key: str, value: Any) -> Callable[[dict[str, Any]], None]:
    return lambda d: _column(d, path).__setitem__(key, value)


INVALID: dict[str, Callable[[dict[str, Any]], None]] = {
    'unknown key': lambda d: d['release'].__setitem__('product', 'ppp'),
    'bad version': lambda d: d['release'].__setitem__('version', '26.12.1'),
    'bad sha256': lambda d: d['distributions'][0]['files'][0].__setitem__('sha256', 'abc'),
    'bad location id': lambda d: d['distributions'][0]['locations'][0].__setitem__('id', 'http'),
    'bytes not the sum': lambda d: d['distributions'][0].__setitem__('bytes', 1),
    'duplicate file': lambda d: d['distributions'][1]['files'].append(d['distributions'][1]['files'][0]),
    'elementType off a list': _set('score', 'elementType', 'float'),
    'list without elementType': lambda d: _column(d, 'mutations').pop('elementType'),
    'named list item': _set('mutations[]', 'name', 'item'),
    'item type not elementType': _set('mutations[]', 'type', 'string'),
    'dtype not fitting type': _set('score', 'dtype', 'Int32'),
    'vocabulary without values': _set('id', 'vocabulary', 'MutationType'),
    'duplicate value': lambda d: _column(d, 'mutations[]/type')['values'].append({'value': 'missense'}),
    'unknown parent': _set('mutations[]/type', 'parent', 'variants[]'),
    'nested without parent': _set('mutations[]/type', 'parent', None),
    'scalar parent': _set('mutations[]/type', 'parent', 'id'),
    'duplicate column': lambda d: d['recordSets'][1]['columns'].append({**d['recordSets'][1]['columns'][0]}),
    'nested primary key': lambda d: d['recordSets'][0].__setitem__('primaryKey', ['mutations[]/type']),
    'record sets out of order': lambda d: d['recordSets'].reverse(),
    'reference not on its column': lambda d: _column(d, 'targetId').pop('reference'),
    'reference differing from its column': lambda d: d['distributions'][0]['references'][0].__setitem__(
        'strict', False
    ),
    'reference to unknown column': lambda d: _column(d, 'targetId')['reference'].__setitem__('column', 'name'),
    'negative count': lambda d: _column(d, 'targetId')['statistics'].__setitem__('nulls', -1),
    'minLength on a list': lambda d: _column(d, 'mutations')['constraints'].__setitem__('minLength', 1),
    'minItems on a string': _set('id', 'constraints', {'minItems': 1}),
    'list statistics on a string': lambda d: _column(d, 'targetId')['statistics'].__setitem__('emptyLists', 0),
    'value counts without values': lambda d: _column(d, 'targetId')['statistics'].__setitem__(
        'valueCounts', [{'value': 'ENSG1', 'count': 1}]
    ),
    'allowed value not counted': lambda d: _column(d, 'mutations[]/type')['statistics']['valueCounts'].pop(1),
    'allowed values out of order': lambda d: _column(d, 'mutations[]/type')['statistics']['valueCounts'].reverse(),
    'value counted twice': lambda d: _column(d, 'mutations[]/type')['statistics']['valueCounts'].append(
        {'value': 'stop_lost', 'count': 2}
    ),
    'negative item count': lambda d: _column(d, 'mutations')['statistics'].__setitem__('maxItems', -1),
}


@pytest.mark.parametrize('break_it', INVALID.values(), ids=INVALID.keys())
def test_invalid_document(break_it: Callable[[dict[str, Any]], None]) -> None:
    document = copy.deepcopy(_document())
    break_it(document)

    with pytest.raises(ValidationError):
        Metadata.model_validate(document)


def test_reference_to_dataset_outside_the_document() -> None:
    """A reference to a dataset the document does not hold is kept, unchecked."""
    document = _document()
    _column(document, 'id')['reference'] = {'dataset': 'disease', 'column': 'id', 'strict': False}

    Metadata.model_validate(document)
