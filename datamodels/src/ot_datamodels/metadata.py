"""The release metadata document: what was released, where to get it, and what each dataset holds.

One JSON document per release, in three parts (opentargets/issues#4782):

* `release` -- release-wide facts: version, date, licence, citation.
* `distributions` -- one per dataset: where its files are, their sizes and checksums, and how its
  columns reference other datasets, with how many referenced values were missing.
* `recordSets` -- one per dataset, in the same order: its primary key, an example row and a flat list
  of its columns, nested ones included and keyed by path (see `Column.path`).

The schema is fixed so the document can be loaded as is: data values are strings, never keys.

These are plain Pydantic models, not `DatasetModel`s: the document is not a parquet dataset, so the
`spec` subset does not apply, and the checks across fields are validators.
"""

import datetime as dt
from collections import Counter
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

NonEmpty = Annotated[str, Field(min_length=1)]
Count = Annotated[int, Field(ge=0)]


class MetadataModel(BaseModel):
    """Base of the metadata models: unknown keys are rejected and instances are immutable."""

    model_config = ConfigDict(extra='forbid', frozen=True)


# --- release -------------------------------------------------------------------------------------


class License(MetadataModel):
    name: NonEmpty = Field(description='SPDX identifier, e.g. CC0-1.0, or the terms when not an open licence.')
    url: str | None = Field(description='Where the licence text is; null when there is none to link to.')


class Citation(MetadataModel):
    text: NonEmpty = Field(description='The formatted reference to cite.')
    doi: str | None = None
    pmid: Annotated[str, Field(pattern=r'^\d+$')] | None = None
    bibtex: str | None = None


class GeneratedBy(MetadataModel):
    tool: NonEmpty = Field(description='What produced the document, with its version.')
    ot_datamodels: NonEmpty = Field(description='Version of the data models the data was checked against.')


class Release(MetadataModel):
    version: str = Field(pattern=r'^\d{2}\.\d{2}$', description='Release version, e.g. 26.12.')
    datePublished: dt.date
    name: NonEmpty
    description: NonEmpty
    url: NonEmpty
    license: License
    citation: Citation
    generatedBy: GeneratedBy


# --- distributions -------------------------------------------------------------------------------


class Location(MetadataModel):
    id: Literal['ftp', 'gcs', 's3']
    url: NonEmpty = Field(description="The dataset's folder.")


class File(MetadataModel):
    path: NonEmpty = Field(description="Path relative to each location's url.")
    bytes: Count
    sha256: str = Field(pattern=r'^[0-9a-f]{64}$')


class DistributionReference(MetadataModel):
    column: NonEmpty = Field(description='Column path in this dataset.')
    referencedDataset: NonEmpty
    referencedColumn: NonEmpty
    strict: bool = Field(description='Every value must exist in the referenced column.')
    missing: Count | None = Field(description='Distinct values not found there; null when not checked.')


class Distribution(MetadataModel):
    name: NonEmpty = Field(description='Dataset name, shared with its record set.')
    title: NonEmpty
    description: NonEmpty
    tags: list[NonEmpty]
    locations: Annotated[list[Location], Field(min_length=1)]
    format: Literal['parquet']
    rows: Count
    bytes: Count = Field(description="Sum of the files' bytes.")
    files: Annotated[list[File], Field(min_length=1)]
    references: list[DistributionReference]

    @model_validator(mode='after')
    def _check(self) -> Self:
        _unique([location.id for location in self.locations], f'{self.name}: location ids')
        _unique([file.path for file in self.files], f'{self.name}: file paths')
        if self.bytes != sum(file.bytes for file in self.files):
            raise ValueError(f"{self.name}: bytes is not the sum of the files' bytes")
        return self


# --- record sets ---------------------------------------------------------------------------------

LogicalType = Literal['string', 'integer', 'float', 'boolean', 'date', 'list', 'struct']
Dtype = Literal['Int8', 'Int16', 'Int32', 'Int64', 'Float32', 'Float64']

#: The `dtype` prefix each logical type allows.
_DTYPE_PREFIX = {'integer': 'Int', 'float': 'Float'}


class Constraints(MetadataModel):
    minimum: float | None = None
    exclusiveMinimum: float | None = None
    maximum: float | None = None
    exclusiveMaximum: float | None = None
    pattern: str | None = None
    minLength: Count | None = Field(None, description="A string's length, in characters.")
    maxLength: Count | None = None
    minItems: Count | None = Field(None, description="A list's item count.")
    maxItems: Count | None = None


class Value(MetadataModel):
    value: str
    description: str | None = None


class ColumnReference(MetadataModel):
    dataset: NonEmpty
    column: NonEmpty
    strict: bool


class ValueCount(MetadataModel):
    value: str
    count: Count = Field(description='Non-null occurrences of the value.')


class Statistics(MetadataModel):
    nulls: Count
    distinct: Count | None = Field(None, description='Distinct non-null values: strings, integers, booleans, dates.')
    min: str | None = Field(None, description='Smallest value, as a string: numbers and dates.')
    max: str | None = None
    emptyLists: Count | None = Field(None, description='Lists with no items; lists only.')
    minItems: Count | None = Field(None, description='Fewest items in a non-null list; lists only.')
    maxItems: Count | None = Field(None, description='Most items in a non-null list; lists only.')
    valueCounts: list[ValueCount] | None = Field(
        None,
        description=(
            'Occurrences of each value, on a column with `values`: every allowed value in their order, '
            'unobserved ones at 0, then any value outside the set.'
        ),
    )


class Column(MetadataModel):
    path: NonEmpty = Field(description="`col`, `col[]` for a list's items, `col[]/field` for a field within them.")
    parent: str | None = Field(description='Path of the enclosing list or struct; null at the top level.')
    name: str | None = Field(description="Field name; null for a list's items (a path ending in `[]`).")
    type: LogicalType
    elementType: LogicalType | None = Field(None, description="On a list, its items' type.")
    dtype: Dtype | None = Field(None, description='Storage type, when narrower than the logical type.')
    nullable: bool
    description: str | None = None
    constraints: Constraints | None = None
    vocabulary: str | None = Field(None, description='Name of the shared vocabulary `values` come from.')
    values: list[Value] | None = Field(None, description='The closed set of allowed values.')
    reference: ColumnReference | None = None
    bioregistry: str | None = Field(None, description='Bioregistry prefix of the identifiers.')
    statistics: Statistics | None = Field(None, description='Measured on the data; null when the column is not in it.')

    @model_validator(mode='after')
    def _check(self) -> Self:
        if self.path.endswith('[]') != (self.name is None):
            raise ValueError(f'{self.path}: name must be null exactly on list items')
        if (self.type == 'list') != (self.elementType is not None):
            raise ValueError(f'{self.path}: elementType must be set exactly on lists')
        if self.dtype and not self.dtype.startswith(_DTYPE_PREFIX.get(self.type, '-')):
            raise ValueError(f'{self.path}: dtype {self.dtype} does not fit type {self.type}')
        constraints = self.constraints or Constraints()
        if self.type != 'string' and (constraints.minLength, constraints.maxLength) != (None, None):
            raise ValueError(f'{self.path}: minLength and maxLength apply to strings only')
        if self.type != 'list' and (constraints.minItems, constraints.maxItems) != (None, None):
            raise ValueError(f'{self.path}: minItems and maxItems apply to lists only')
        stats = self.statistics
        if self.type != 'list' and stats and (stats.emptyLists, stats.minItems, stats.maxItems) != (None, None, None):
            raise ValueError(f'{self.path}: emptyLists, minItems and maxItems are measured on lists only')
        if stats and stats.valueCounts is not None:
            if self.values is None:
                raise ValueError(f'{self.path}: valueCounts on a column without values')
            counted = [count.value for count in stats.valueCounts]
            _unique(counted, f'{self.path}: valueCounts')
            allowed = [value.value for value in self.values]
            if counted[: len(allowed)] != allowed:
                raise ValueError(f'{self.path}: valueCounts must start with every allowed value, in order')
        if self.vocabulary and not self.values:
            raise ValueError(f'{self.path}: vocabulary without values')
        if self.values is not None:
            _unique([value.value for value in self.values], f'{self.path}: values')
        return self


class RecordSet(MetadataModel):
    name: NonEmpty
    primaryKey: list[NonEmpty]
    example: str | None = Field(description='One row, serialised as JSON.')
    columns: Annotated[list[Column], Field(min_length=1)]

    @model_validator(mode='after')
    def _check(self) -> Self:
        _unique([column.path for column in self.columns], f'{self.name}: column paths')
        by_path = {column.path: column for column in self.columns}
        for column in self.columns:
            if column.parent is None:
                if '/' in column.path or column.path.endswith('[]'):
                    raise ValueError(f'{self.name}: {column.path} is nested but has no parent')
                continue
            parent = by_path.get(column.parent)
            if parent is None:
                raise ValueError(f'{self.name}: {column.path} has unknown parent {column.parent}')
            if parent.type not in {'list', 'struct'}:
                raise ValueError(f'{self.name}: parent {column.parent} of {column.path} is a {parent.type}')
            if column.path.endswith('[]') and column.type != parent.elementType:
                raise ValueError(f'{self.name}: {column.path} is a {column.type}, its list holds {parent.elementType}')
        for key in self.primaryKey:
            if key not in by_path or by_path[key].parent is not None:
                raise ValueError(f'{self.name}: primary key {key} is not a top-level column')
        return self


# --- document ------------------------------------------------------------------------------------


class Metadata(MetadataModel):
    """The metadata document of a release."""

    formatVersion: str = Field(pattern=r'^\d+\.\d+\.\d+$', description='Version of this format (semver).')
    release: Release
    distributions: list[Distribution]
    recordSets: list[RecordSet]

    @model_validator(mode='after')
    def _check(self) -> Self:
        names = [distribution.name for distribution in self.distributions]
        _unique(names, 'distribution names')
        if names != [record_set.name for record_set in self.recordSets]:
            raise ValueError('distributions and recordSets must name the same datasets, in the same order')
        columns = {record_set.name: {c.path: c for c in record_set.columns} for record_set in self.recordSets}
        for distribution in self.distributions:
            for ref in distribution.references:
                column = columns[distribution.name].get(ref.column)
                if column is None or column.reference is None:
                    raise ValueError(f'{distribution.name}: reference from {ref.column}, which has none')
                if (column.reference.dataset, column.reference.column, column.reference.strict) != (
                    ref.referencedDataset,
                    ref.referencedColumn,
                    ref.strict,
                ):
                    raise ValueError(f'{distribution.name}: reference from {ref.column} differs from its column')
        for dataset, by_path in columns.items():
            for column in by_path.values():
                target = column.reference
                if target and target.dataset in columns and target.column not in columns[target.dataset]:
                    raise ValueError(
                        f'{dataset}: {column.path} references unknown column {target.dataset}.{target.column}'
                    )
        return self


def _unique(items: list[str], what: str) -> None:
    duplicates = sorted(item for item, count in Counter(items).items() if count > 1)
    if duplicates:
        raise ValueError(f'duplicate {what}: {duplicates}')
