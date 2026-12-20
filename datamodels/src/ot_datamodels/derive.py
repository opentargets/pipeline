"""Derive a view's columns from the output columns they copy, so the two cannot drift apart.

A whole output is copied by subclassing it (`class TargetView(Target)`). A single column is copied
with `from_output`, and a nested row of chosen columns with `row_of`. Both return a type to bind to
a module-level name and use as an annotation (type checkers reject a call inside one)::

    Score = from_output(Evidence, 'score')
    HomologueRow = row_of(Homology, ['targetId', 'type'], name='HomologueRow')


    class AssociationView(DatasetModel):
        rowScore: Score
        homologues: list[HomologueRow]

The copy keeps the output field's type, `Annotated` markers, constraints and description; the
column may be renamed. `PrimaryKey` is dropped unless asked for, and nullability is the one
override.
"""

import types
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Union, get_args, get_origin

from pydantic import BaseModel, Field, create_model
from pydantic.fields import FieldInfo

from ot_datamodels.base import Label, PrimaryKey, StructModel
from ot_datamodels.spec import SchemaDefinitionError

#: `FieldInfo` attributes a derived field copies, besides its metadata and default.
_COPIED_ATTRIBUTES = ('description', 'title', 'examples', 'deprecated')


def from_output(model: type[BaseModel], field: str, *, nullable: bool | None = None, primary_key: bool = False) -> Any:
    """The annotation of an output field, to declare a view column (or struct field) as a copy of it.

    Args:
        model: the `DatasetModel` or `StructModel` holding the field.
        field: the field's name.
        nullable: `True` or `False` to override the field's nullability; `None` keeps it.
        primary_key: whether the copy is (part of) the view's primary key.

    Returns:
        `Annotated[<the field's type>, *<its metadata>, Field(<its description, default, ...>)]`.

    Raises:
        SchemaDefinitionError: if `model` has no such field, or it has a `default_factory`.
    """
    info = _info(model, field)
    if info.default_factory is not None:
        raise SchemaDefinitionError(f'{model.__name__}.{field}: a default_factory cannot be copied')
    metadata = [item for item in info.metadata if not isinstance(item, PrimaryKey)]
    if primary_key:
        metadata.append(PrimaryKey())
    kwargs = {name: getattr(info, name) for name in _COPIED_ATTRIBUTES if getattr(info, name) is not None}
    if not info.is_required():
        kwargs['default'] = info.default
    annotation = _with_nullability(info.annotation, nullable)
    return Annotated[annotation, *metadata, Field(**kwargs)]  # ty: ignore[invalid-type-form]


def label_depth(path: str, label: Label) -> int:
    """How many lists deep the label at `path` is: the lists on its key's path below the label's parent.

    Raises:
        SchemaDefinitionError: if the label's parent is not a struct on the key's path.
    """
    parent, _, _ = path.rpartition('/')
    if parent and not label.key.startswith(parent + '/'):
        raise SchemaDefinitionError(f'label {path}: its parent {parent} is not on the path of its key {label.key}')
    return label.key.removeprefix(parent).count('[]')


def label_annotation(label: Label, path: str = '') -> Any:
    """The annotation of the label at `path`, by default a top-level column: the labelled field, nullable.

    A key beside the label (`drugId` for `drugName`) gives the field itself. A key inside lists below the label's
    parent (`ids[]`, `variantFunctionalConsequenceIds[]`) gives a list per list on the way, one label per element in
    order, `[]` where a list is null; an element is null when its key has no label.
    """
    depth = label_depth(path, label)
    if not depth:
        return from_output(label.output, label.field, nullable=True)
    info = _info(label.output, label.field)
    metadata = [item for item in info.metadata if not isinstance(item, PrimaryKey)]
    annotation: Any = Annotated[_with_nullability(info.annotation, False), *metadata] | None  # ty: ignore[invalid-type-form]
    for _ in range(depth):
        annotation = list[annotation]
    description = f'{info.description}, for each `{label.key}` of the row in order; null for an unknown id'
    return Annotated[annotation, Field(description=description)]


def with_labels(annotation: Any, column: str, labels: Mapping[str, Label]) -> Any:
    """`annotation` of the view column `column` with each label under it last in its parent struct.

    The struct models on the way are subclassed, with their fields and the column's own markers kept.

    Raises:
        SchemaDefinitionError: if a label's parent is not a struct in the column, or it names an existing field.
    """
    nested = {path: label_annotation(label, path) for path, label in labels.items() if path.startswith(column)}
    nested = {path: a for path, a in nested.items() if path.split('/')[0].removesuffix('[]') == column}
    if not nested:
        return annotation
    result = _extend(annotation, column, nested)
    placed = {path for path in nested if path.rpartition('/')[0] in _struct_paths(result, column)}
    if placed != set(nested):
        raise SchemaDefinitionError(f'labels {sorted(set(nested) - placed)} have no parent struct in {column}')
    return result


def labelled(model: type[BaseModel], column: str, labels: Mapping[str, Label]) -> Any:
    """`from_output(model, column)` with the labels under `column` in its structs (`with_labels`)."""
    return with_labels(from_output(model, column), column, labels)


def _extend(annotation: Any, path: str, nested: Mapping[str, Any]) -> Any:
    """`annotation`, at `path`, with each of `nested` (label path to annotation) added to its parent struct."""
    if get_origin(annotation) is Annotated:
        inner, *metadata = get_args(annotation)
        return Annotated[_extend(inner, path, nested), *metadata]
    if get_origin(annotation) in {Union, types.UnionType}:
        members = [_extend(m, path, nested) if m is not type(None) else m for m in get_args(annotation)]
        return Union[tuple(members)]
    if get_origin(annotation) is list:
        (item,) = get_args(annotation)
        return list[_extend(item, path + '[]', nested)]  # ty: ignore[invalid-type-form]
    if isinstance(annotation, type) and issubclass(annotation, StructModel):
        fields: dict[str, Any] = {}
        for name in annotation.model_fields:
            child = f'{path}/{name}'
            if any(p.startswith((child + '/', child + '[]/')) for p in nested):
                fields[name] = _extend(from_output(annotation, name), child, nested)
        for label_path, label_annotation_ in nested.items():
            parent, _, name = label_path.rpartition('/')
            if parent != path:
                continue
            if name in annotation.model_fields:
                raise SchemaDefinitionError(f'label {label_path} names a field of {annotation.__name__}')
            fields[name] = label_annotation_
        if not fields:
            return annotation
        return create_model(annotation.__name__, __base__=annotation, __module__=annotation.__module__, **fields)
    return annotation


def _struct_paths(annotation: Any, path: str) -> set[str]:
    """The paths of the struct models in `annotation`, at `path`."""
    if get_origin(annotation) is Annotated or get_origin(annotation) in {Union, types.UnionType}:
        return set().union(*(_struct_paths(a, path) for a in get_args(annotation) if a is not type(None)))
    if get_origin(annotation) is list:
        return _struct_paths(get_args(annotation)[0], path + '[]')
    if isinstance(annotation, type) and issubclass(annotation, StructModel):
        paths = {path}
        for name, info in annotation.model_fields.items():
            paths |= _struct_paths(info.annotation, f'{path}/{name}')
        return paths
    return set()


def labelled_example(example: Mapping[str, Any], labels: Mapping[str, Label]) -> dict[str, Any]:
    """`example` with each label's example value at its path: the labelled field's example once per key value."""
    result: dict[str, Any] = dict(example)
    for path, label in labels.items():
        value = label.output.example[label.field]
        parent, _, name = path.rpartition('/')
        key = label.key.removeprefix(parent).lstrip('/')

        def values(row: Any, steps: list[str], value: Any = value) -> Any:
            if not steps:
                return value
            step, *rest = steps
            inner = (row or {}).get(step.removesuffix('[]'))
            if step.endswith('[]'):
                return [values(item, rest) for item in inner or []]
            return values(inner, rest)

        def place(row: dict[str, Any], steps: list[str], name: str = name, key: str = key) -> dict[str, Any]:
            if not steps:
                return row | {name: values(row, key.split('/'))}
            step, *rest = steps
            field = step.removesuffix('[]')
            inner = row.get(field)
            if inner is None:
                return row
            if step.endswith('[]'):
                return row | {field: [place(dict(item), rest) for item in inner]}
            return row | {field: place(dict(inner), rest)}

        result = place(result, parent.split('/') if parent else [])
    return result


def row_of(
    model: type[BaseModel], fields: Sequence[str], *, name: str, nullable: Mapping[str, bool] | None = None
) -> Any:
    """A `StructModel` holding copies of chosen fields of an output, in the order given.

    Args:
        model: the `DatasetModel` or `StructModel` holding the fields.
        fields: the fields to copy.
        name: the struct's class name, a valid identifier; it only appears in messages and reprs.
        nullable: per field, `True` or `False` to override its nullability.

    Returns:
        A `StructModel` subclass named `name`.

    Raises:
        SchemaDefinitionError: if `name` is not an identifier, `model` lacks a field, or `nullable`
            names one not copied.
    """
    if not name.isidentifier():
        raise SchemaDefinitionError(f'row_of: name {name!r} is not a valid identifier')
    nullable = nullable or {}
    unknown = sorted(set(nullable) - set(fields))
    if unknown:
        raise SchemaDefinitionError(f'row_of {name}: nullable names {", ".join(map(repr, unknown))}, not copied')
    definitions: dict[str, Any] = {f: from_output(model, f, nullable=nullable.get(f)) for f in fields}
    return create_model(name, __base__=StructModel, **definitions)


def _info(model: type[BaseModel], field: str) -> FieldInfo:
    try:
        return model.model_fields[field]
    except KeyError:
        raise SchemaDefinitionError(f'{model.__name__} has no field {field!r}') from None


def _with_nullability(annotation: Any, nullable: bool | None) -> Any:
    members = get_args(annotation) if get_origin(annotation) in {Union, types.UnionType} else (annotation,)
    is_nullable = type(None) in members
    if nullable is None or nullable == is_nullable:
        return annotation
    if nullable:
        return annotation | None
    non_null = [member for member in members if member is not type(None)]
    if len(non_null) != 1:
        raise SchemaDefinitionError(f'cannot make {annotation!r} non-nullable')
    return non_null[0]
