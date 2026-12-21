"""The flat column entries of a dataset, read from its model.

A column is keyed by its path: `col`, `col[]` for a list's items, `col[]/field` for a field within them.
Every entry names its `parent`, so nested columns are listed flat, without nesting the document.
"""

from __future__ import annotations

from typing import Any, get_args

import polars as pl
from ot_datamodels import vocabularies
from ot_datamodels.spec import FieldSpec, Node

#: `Constraints` names, as the metadata spells them.
CONSTRAINT_NAMES = {
    'ge': 'minimum',
    'gt': 'exclusiveMinimum',
    'le': 'maximum',
    'lt': 'exclusiveMaximum',
    'pattern': 'pattern',
    'min_length': 'minLength',
    'max_length': 'maxLength',
}

#: The same on a list, where a length is an item count.
LIST_CONSTRAINT_NAMES = {**CONSTRAINT_NAMES, 'min_length': 'minItems', 'max_length': 'maxItems'}

#: Storage types left unsaid: the default of their logical type.
DEFAULT_DTYPES = {'Int64', 'Float64'}

#: A whole vocabulary's values, in order, to its name: an Enum with exactly these categories stores it.
VOCABULARIES = {tuple(get_args(getattr(vocabularies, name))): name for name in vocabularies.__all__}


def logical_type(node: Node) -> str:
    """The metadata type of a node: `string`, `integer`, `float`, `boolean`, `date`, `list` or `struct`."""
    if node.kind != 'primitive':
        return node.kind
    dtype = node.dtype
    if isinstance(dtype, pl.Enum) or dtype == pl.String:
        return 'string'
    if dtype.is_integer():
        return 'integer'
    if dtype.is_float():
        return 'float'
    if dtype == pl.Boolean:
        return 'boolean'
    if dtype == pl.Date:
        return 'date'
    raise ValueError(f'no metadata type for {dtype}')


def with_note(description: str | None, note: str | None) -> str | None:
    """The description with the field's `Note` appended as its own sentence."""
    if not note:
        return description
    sentence = note[0].upper() + note[1:] + ('' if note.endswith('.') else '.')
    return f'{description.rstrip().rstrip(".")}. {sentence}' if description else sentence


def column_entries(field: FieldSpec | None, node: Node, path: str, parent: str | None) -> list[dict[str, Any]]:
    """The entry of one value, followed by those of everything nested in it.

    Args:
        field: the field holding the value; None for a list's items.
        node: the value's node.
        path: the value's path.
        parent: the path of the enclosing list or struct; None at the top level.
    """
    kind = logical_type(node)
    entry: dict[str, Any] = {'path': path, 'parent': parent, 'name': field.name if field else None, 'type': kind}
    if node.kind == 'list':
        assert node.element is not None
        entry['elementType'] = logical_type(node.element)
    if kind in {'integer', 'float'} and str(node.dtype) not in DEFAULT_DTYPES:
        entry['dtype'] = str(node.dtype)
    entry['nullable'] = node.nullable
    if field is not None:
        entry['description'] = with_note(field.description, field.note)
    names = LIST_CONSTRAINT_NAMES if kind == 'list' else CONSTRAINT_NAMES
    constraints = {names[k]: v for k, v in node.constraints.as_dict().items() if k in names}
    if constraints:
        entry['constraints'] = constraints
    if node.constraints.allowed is not None:
        categories = tuple(node.dtype.categories.to_list()) if isinstance(node.dtype, pl.Enum) else None
        if categories in VOCABULARIES:
            entry['vocabulary'] = VOCABULARIES[categories]
        entry['values'] = [{'value': str(value), 'description': None} for value in node.constraints.allowed]
    if node.reference is not None:
        entry['reference'] = {'dataset': node.reference.dataset, 'column': node.reference.column, 'strict': True}
    if node.bioregistry:
        entry['bioregistry'] = node.bioregistry

    entries = [entry]
    if node.kind == 'list':
        assert node.element is not None
        entries += column_entries(None, node.element, f'{path}[]', path)
    elif node.kind == 'struct':
        for sub in node.fields:
            entries += column_entries(sub, sub.node, f'{path}/{sub.name}', path)
    return entries
