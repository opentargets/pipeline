"""Render the release's dataset models as one ODCS v3.2.0 data contract.

The contract holds one `schema` object per dataset and states what each promises: its types,
nesting, nullability, primary key, allowed values, constraints and descriptions, and the foreign keys
between datasets the contract covers. Measured facts, when given, are kept apart in `customProperties`
under `observed.*`.

`render_odcs_release` renders a release as one document and `render_odcs` one dataset on its own,
which `render_odcs_release` reuses.

What the standard cannot hold:

* a `Reference` to a dataset the contract does not cover -- documented as the `references` custom
  property, since an ODCS relationship resolves inside one contract;
* a named vocabulary -- the name is the `vocabulary` custom property, its values the `enum`;
* a top-level column with a default, which may be absent from the data -- the `mayBeAbsent` custom
  property, since ODCS `required` only speaks of nulls.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Mapping, Sequence, Set
from typing import Any, get_args

import polars as pl

from ot_datamodels import vocabularies
from ot_datamodels.spec import DatasetSpec, FieldSpec, Node, walk

#: The contract-format version written.
API_VERSION = 'v3.2.0'

#: The polars integer dtypes, and the ODCS `format` of each.
_INTEGER_FORMATS = {
    'Int8': 'i8',
    'Int16': 'i16',
    'Int32': 'i32',
    'Int64': 'i64',
    'UInt8': 'u8',
    'UInt16': 'u16',
    'UInt32': 'u32',
    'UInt64': 'u64',
}

#: The polars float dtypes, and their `physicalType` and ODCS `format`.
_FLOAT_TYPES = {'Float32': ('FLOAT', 'f32'), 'Float64': ('DOUBLE', 'f64')}

#: A whole vocabulary's values, in order, to its name: an Enum with exactly these categories stores it.
_VOCABULARIES = {tuple(get_args(getattr(vocabularies, name))): name for name in vocabularies.__all__}

def render_odcs_release(
    specs: Sequence[DatasetSpec],
    *,
    id: str,
    version: str,
    tenant: str | None = None,
    servers: Sequence[Mapping[str, Any]] = (),
    status: str = 'active',
    observed: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """The ODCS contract of a whole release: one `schema` object per dataset.

    The contract's `servers` are the release's mirrors, so a dataset is located by its mirror's
    `location` plus its `physicalName`, the glob that matches its parquet files. A `Reference` from a
    top-level column to a dataset the contract covers becomes a `foreignKey` relationship on the
    referring object. A nested reference, or one to a dataset outside the release, stays a
    `references` custom property: ODCS shorthand relationships name a `table.column`.

    Args:
        specs: the release's dataset models, as `ot_datamodels.spec.dataset_spec` builds them.
        id: the contract's stable identifier, e.g. `urn:opentargets:release:platform:26.12`.
        version: the release the contract belongs to, e.g. `26.12.0`. Quote it when writing YAML.
        tenant: the product or tenant the release is published for, e.g. `platform`.
        servers: where the release is published, as `{server, type, location, format}` dicts.
        status: the contract's status; `active` for a published release.
        observed: what the release holds, by dataset name, as `observed_from_profile` builds it:
            `{rowCount, bytes?, columns: {path: {count, nullCount, ...}}}`.

    Returns:
        The contract, JSON-ready.
    """
    ordered = sorted(specs, key=lambda spec: spec.name)
    siblings = frozenset(spec.name for spec in ordered)
    document = _document(
        id=id,
        name=f'{tenant}-{version}' if tenant else version,
        version=version,
        tenant=tenant,
        status=status,
        servers=servers,
        purpose=f'Release {version}: one schema object per published dataset, with the schema each one promises.',
    )
    document['schema'] = [
        _schema_object(
            spec,
            observed=(observed or {}).get(spec.name),
            physical_name=f'{spec.name}/*.parquet',
            siblings=siblings,
        )
        for spec in ordered
    ]
    return document


def render_odcs(
    spec: DatasetSpec,
    *,
    id: str,
    version: str,
    tenant: str | None = None,
    servers: Sequence[Mapping[str, Any]] = (),
    status: str = 'active',
    observed: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The ODCS contract of one dataset, on its own.

    The release publishes `render_odcs_release`; this renders one dataset when nothing else is
    published with it, and its `physicalName` is the dataset's folder, so `servers[].location` must
    name that folder.

    Args:
        spec: the dataset's model, as `ot_datamodels.spec.dataset_spec` builds it.
        id: the contract's stable identifier, e.g. `urn:opentargets:dataset:target`; no dots or slashes.
        version: the release the contract belongs to, e.g. `26.12.0`. Quote it when writing YAML.
        tenant: the product or tenant the dataset is published for, e.g. `platform`.
        servers: where the dataset is published, as `{server, type, location, format}` dicts.
        status: the contract's status; `active` for a published release.
        observed: what a release holds, as `observed_from_profile` builds it:
            `{rowCount, bytes?, columns: {path: {count, nullCount, ...}}}`. Written as `observed.*`
            custom properties, at the dataset and at the column alike.

    Returns:
        The contract, JSON-ready.
    """
    document = _document(
        id=id,
        name=spec.name,
        version=version,
        tenant=tenant,
        status=status,
        servers=servers,
        purpose=spec.description,
    )
    document['schema'] = [
        _schema_object(spec, observed=observed, physical_name=spec.name, siblings=frozenset())
    ]
    return document


#: How to read a contract, as the root `context.instructions` for AI agents.
CONTRACT_INSTRUCTIONS = (
    'Each schema object is one dataset of this release; its relationships are the joins between '
    'datasets. observed.* are facts measured from the release data: count and nullCount/nullFraction '
    '(how often a field is populated), distinctCount/distinctRatio (cardinality), topValue/topShare/'
    'topValues/other (concentration), min/max/p25..p99 (range and quantiles), meanElements/'
    'p95Elements (list length). A missing observed.* does not apply to that field.'
)

#: The observed facts that hold a number or a date, written as compact text in the profile.
_NUMERIC_FACTS = frozenset({'min', 'max', 'p25', 'p50', 'p75', 'p90', 'p99'})

#: The profile facts written as `observed.*` custom properties, in the profile table's order;
#: `topValues` is decoded from its JSON text to its list of `{value, count}`.
OBSERVED_FACTS = (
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
    'other',
    'meanElements',
    'p95Elements',
    'topValues',
)


def observed_from_profile(
    profile: pl.DataFrame,
    *,
    sizes: Mapping[str, int] | None = None,
) -> dict[str, dict[str, Any]]:
    """The `observed` mapping `render_odcs_release` takes, from a release's profile table.

    Args:
        profile: the release's profile rows: one per dataset and `walk` path, with `OBSERVED_FACTS`.
        sizes: the parquet bytes of each dataset, by dataset name, where known.

    Returns:
        By dataset name: `rowCount` (a top-level path's `count`), `bytes` when given, and `columns`:
        the non-null facts of each path, keyed by its `walk` path, `topValues` as its value list.
    """
    observed: dict[str, dict[str, Any]] = {}
    for (name,), rows in profile.group_by('dataset', maintain_order=True):
        columns: dict[str, dict[str, Any]] = {}
        row_count: int | None = None
        for row in rows.iter_rows(named=True):
            path = row['path']
            if row_count is None and '/' not in path and not path.endswith('[]'):
                row_count = row['count']
            facts = {key: _observed_fact(key, row[key]) for key in OBSERVED_FACTS if row[key] is not None}
            if facts:
                columns[path] = facts
        entry: dict[str, Any] = {'columns': columns}
        if row_count is not None:
            entry['rowCount'] = row_count
        if sizes is not None and name in sizes:
            entry['bytes'] = sizes[name]
        observed[name] = entry
    return observed


def _document(
    *,
    id: str,
    name: str,
    version: str,
    tenant: str | None,
    status: str,
    servers: Sequence[Mapping[str, Any]],
    purpose: str,
) -> dict[str, Any]:
    """A contract's envelope: everything around its `schema`."""
    document: dict[str, Any] = {
        'apiVersion': API_VERSION,
        'kind': 'DataContract',
        'id': id,
        'name': name,
        'version': version,
        'status': status,
    }
    if tenant:
        document['tenant'] = tenant
    document['description'] = {'purpose': purpose}
    document['context'] = {'instructions': CONTRACT_INSTRUCTIONS}
    if servers:
        document['servers'] = [dict(server) for server in servers]
    return document


def _schema_object(
    spec: DatasetSpec,
    *,
    observed: Mapping[str, Any] | None,
    physical_name: str,
    siblings: Set[str],
) -> dict[str, Any]:
    """One dataset of the contract: its properties, and the foreign keys to the datasets beside it."""
    positions = {name: position for position, name in enumerate(spec.primary_key, start=1)}
    relationships: list[dict[str, Any]] = []
    properties: list[dict[str, Any]] = []
    for field in spec.fields:
        reference = field.node.reference
        related = reference is not None and reference.dataset in siblings
        properties.append(
            _entry(
                field,
                field.node,
                field.name,
                observed=observed,
                position=positions.get(field.name),
                related=related,
            )
        )
        if related and reference is not None:
            relationships.append({
                'type': 'foreignKey',
                'from': f'{spec.name}.{field.name}',
                'to': f'{reference.dataset}.{reference.column}',
            })
    for field, entry in zip(spec.fields, properties, strict=True):
        if field.name in spec.example:
            entry['examples'] = [_jsonable(spec.example[field.name])]

    schema_object: dict[str, Any] = {
        'name': spec.name,
        'logicalType': 'object',
        'physicalType': 'table',
        'physicalName': physical_name,
        'description': spec.description,
        'tags': list(spec.tags),
    }
    observed_here = _observed(observed, None)
    if observed_here:
        schema_object['customProperties'] = _observed_entries(observed_here)
    instructions = _dataset_instructions(spec, observed)
    if instructions:
        schema_object['context'] = {'instructions': instructions}
    if relationships:
        schema_object['relationships'] = relationships
    schema_object['properties'] = properties
    return schema_object


def logical_type(node: Node) -> str:
    """The ODCS logical type of a value: `string`, `integer`, `number`, `boolean`, `date`, `array` or `object`."""
    if node.kind == 'list':
        return 'array'
    if node.kind == 'struct':
        return 'object'
    dtype = node.dtype
    if isinstance(dtype, pl.Enum) or str(dtype) == 'String':
        return 'string'
    if dtype.is_integer():
        return 'integer'
    if dtype.is_float():
        return 'number'
    name = str(dtype)
    if name == 'Boolean':
        return 'boolean'
    if name == 'Date':
        return 'date'
    if name.startswith('Datetime'):
        return 'timestamp'
    raise ValueError(f'no ODCS logical type for {dtype}')


def physical_type(node: Node) -> str:
    """The parquet type of a value, nested ones included: `LIST<STRUCT<type:STRING,score:DOUBLE>>`."""
    if node.kind == 'list':
        assert node.element is not None
        return f'LIST<{physical_type(node.element)}>'
    if node.kind == 'struct':
        return 'STRUCT<' + ','.join(f'{field.name}:{physical_type(field.node)}' for field in node.fields) + '>'
    name = str(node.dtype)
    if isinstance(node.dtype, pl.Enum) or name == 'String':
        return 'STRING'
    if name in _INTEGER_FORMATS:
        return name.upper()
    if name in _FLOAT_TYPES:
        return _FLOAT_TYPES[name][0]
    if name == 'Boolean':
        return 'BOOLEAN'
    if name == 'Date':
        return 'DATE'
    if name.startswith('Datetime'):
        return 'TIMESTAMP'
    raise ValueError(f'no parquet type for {node.dtype}')


def options(node: Node) -> dict[str, Any]:
    """The `logicalTypeOptions` of a value: its constraints in ODCS's names, and the width of a number."""
    constraints = node.constraints
    kind = logical_type(node)
    out: dict[str, Any] = {}
    if kind in {'integer', 'number', 'date'}:
        for source, target in (
            ('ge', 'minimum'),
            ('gt', 'exclusiveMinimum'),
            ('le', 'maximum'),
            ('lt', 'exclusiveMaximum'),
        ):
            value = getattr(constraints, source)
            if value is not None:
                out[target] = value.isoformat() if isinstance(value, dt.date) else value
    if kind == 'integer':
        out['format'] = _INTEGER_FORMATS[str(node.dtype)]
    elif kind == 'number':
        out['format'] = _FLOAT_TYPES[str(node.dtype)][1]
    elif kind == 'date':
        out['format'] = 'yyyy-MM-dd'
    elif kind == 'string':
        if constraints.min_length is not None:
            out['minLength'] = constraints.min_length
        if constraints.max_length is not None:
            out['maxLength'] = constraints.max_length
        if constraints.pattern is not None:
            out['pattern'] = constraints.pattern
    elif kind == 'array':
        if constraints.min_length is not None:
            out['minItems'] = constraints.min_length
        if constraints.max_length is not None:
            out['maxItems'] = constraints.max_length
    return out


def _entry(
    field: FieldSpec | None,
    node: Node,
    path: str,
    *,
    observed: Mapping[str, Any] | None,
    position: int | None = None,
    related: bool = False,
) -> dict[str, Any]:
    """One property, or a list's items (`field` is None there), followed by everything nested in it.

    `related` says the property's reference is stated as the contract's foreign key, so it is not
    repeated as a custom property.
    """
    kind = logical_type(node)
    entry: dict[str, Any] = {}
    if field is not None:
        entry['name'] = field.name
    entry['logicalType'] = kind
    entry['physicalType'] = physical_type(node)
    if field is not None:
        description = with_note(field.description, field.note)
        if description:
            entry['description'] = description
        entry['required'] = field.required and not node.nullable
        if field.primary_key:
            entry['primaryKey'] = True
            entry['primaryKeyPosition'] = position or 1
            entry['unique'] = True
    if kind == 'array':
        assert node.element is not None
        entry['items'] = _entry(None, node.element, f'{path}[]', observed=observed)
    elif kind == 'object':
        entry['properties'] = [
            _entry(sub, sub.node, f'{path}/{sub.name}', observed=observed) for sub in node.fields
        ]
    logical_options = options(node)
    if logical_options:
        entry['logicalTypeOptions'] = logical_options
    if node.constraints.allowed is not None:
        texts = _descriptions(node)
        entry['enum'] = [
            {'value': value, 'description': texts[str(value)]} if str(value) in texts else {'value': value}
            for value in node.constraints.allowed
        ]
    if node.bioregistry:
        entry['authoritativeDefinitions'] = [
            {'url': f'https://bioregistry.io/{node.bioregistry}', 'type': 'id_registry'}
        ]
    custom = _custom(field, node, path, observed, related=related)
    if custom:
        entry['customProperties'] = custom
    return entry


def _descriptions(node: Node) -> dict[str, str]:
    """What each allowed value means: the descriptions of the vocabulary the Enum stores, if it stores one."""
    if not isinstance(node.dtype, pl.Enum):
        return {}
    name = _VOCABULARIES.get(tuple(node.dtype.categories.to_list()))
    return vocabularies.DESCRIPTIONS.get(name, {}) if name else {}


def _custom(
    field: FieldSpec | None,
    node: Node,
    path: str,
    observed: Mapping[str, Any] | None,
    *,
    related: bool = False,
) -> list[dict[str, Any]]:
    """The custom properties of one value, sorted by name: what ODCS has no field for, then what was observed."""
    entries: list[dict[str, Any]] = []
    if field is not None and not field.required:
        entries.append({'property': 'mayBeAbsent', 'value': True})
    if isinstance(node.dtype, pl.Enum):
        name = _VOCABULARIES.get(tuple(node.dtype.categories.to_list()))
        if name:
            entries.append({'property': 'vocabulary', 'value': name})
    if node.reference is not None and not related:
        entries.append({
            'property': 'references',
            'value': {'dataset': node.reference.dataset, 'column': node.reference.column},
        })
    entries.extend(_observed_entries(_observed(observed, path)))
    return sorted(entries, key=lambda entry: entry['property'])


def _observed(observed: Mapping[str, Any] | None, path: str | None) -> dict[str, Any]:
    """The observed facts of a dataset (`path` is None) or of one column."""
    if not observed:
        return {}
    if path is None:
        return {key: value for key, value in observed.items() if key != 'columns'}
    return dict(observed.get('columns', {}).get(path, {}))


def _observed_fact(key: str, value: Any) -> Any:
    """A profile fact as the contract carries it: `topValues` decoded, numeric ranges as numbers."""
    if key == 'topValues':
        return json.loads(value)
    if key in _NUMERIC_FACTS and isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            try:
                return float(value)
            except ValueError:
                return value
    return value


def _observed_entries(facts: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Observed facts as custom properties, namespaced under `observed.`."""
    return [{'property': f'observed.{key}', 'value': value} for key, value in sorted(facts.items())]


def _dataset_instructions(spec: DatasetSpec, observed: Mapping[str, Any] | None) -> str | None:
    """A short reading of a dataset's columns from its observed facts, for AI context.

    Only the notable facts are written, one bullet per path: mostly-null or always-null coverage,
    uniqueness or constant values, the leading values, list length and numeric range.
    """
    if not observed:
        return None
    columns: Mapping[str, Mapping[str, Any]] = observed.get('columns', {})
    header = spec.name
    if 'rowCount' in observed:
        header += f': {observed["rowCount"]:,} rows'
    keys = [field.name for field in spec.fields if field.primary_key]
    if keys:
        header += f'; primary key: {", ".join(keys)}'
    lines = [header]
    for path, _ in walk(spec):
        facts = columns.get(path)
        if not facts:
            continue
        clauses = _clauses(facts)
        if clauses:
            lines.append(f'- {path}: {"; ".join(clauses)}')
    return '\n'.join(lines)


def _clauses(facts: Mapping[str, Any]) -> list[str]:
    """The notable observations of one value, as short clauses."""
    clauses: list[str] = []
    null_fraction = facts.get('nullFraction')
    if null_fraction is not None:
        if null_fraction >= 1:
            clauses.append('always null')
        elif null_fraction >= 0.5:
            clauses.append(f'null in {_percent(null_fraction)} of rows')
    numeric = facts.get('min') is not None or facts.get('max') is not None
    distinct = facts.get('distinctCount')
    non_null = facts.get('count', 0) - facts.get('nullCount', 0)
    if distinct == 1 and 'topValue' in facts:
        clauses.append(f"constant {facts['topValue']!r}")
    elif facts.get('topValues'):
        if distinct == non_null and non_null:
            clauses.append(f'unique ({distinct:,} distinct)')
        elif non_null:
            values = facts['topValues'][:3]
            top = ', '.join(f"{item['value']!r} {_percent(item['count'] / non_null)}" for item in values)
            clauses.append(f'{distinct:,} distinct; top: {top}')
    elif not numeric and facts.get('distinctRatio', 0) >= 0.95 and distinct:
        clauses.append(f'identifier-like ({distinct:,} distinct)')
    elif facts.get('topShare', 0) >= 0.5 and 'topValue' in facts:
        clauses.append(f"led by {facts['topValue']!r} ({_percent(facts['topShare'])})")
    if facts.get('meanElements') is not None:
        p95 = facts.get('p95Elements')
        length = f"list, mean {facts['meanElements']:.1f} elements"
        if p95 is not None:
            length += f' (p95 {p95:.0f})'
        clauses.append(length)
    if numeric:
        span = f"range {facts['min']}..{facts['max']}"
        if facts.get('p50') is not None:
            span += f", median {facts['p50']}"
        clauses.append(span)
    return clauses


def _percent(fraction: float) -> str:
    """A fraction as a percentage, one decimal at most: 0.44 -> `44%`."""
    text = f'{100 * fraction:.1f}'
    return f"{text.removesuffix('.0')}%"


def with_note(description: str | None, note: str | None) -> str | None:
    """The description with the field's `Note` appended as its own sentence."""
    if not note:
        return description
    sentence = note[0].upper() + note[1:]
    sentence += '' if sentence.endswith('.') else '.'
    return f'{description.rstrip().rstrip(".")}. {sentence}' if description else sentence


def _jsonable(value: Any) -> Any:
    """An example value as JSON: a date becomes its ISO form, anything else is left as it is."""
    return value.isoformat() if isinstance(value, dt.date) else value
