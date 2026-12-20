r"""Base classes and annotation markers for declaring datasets of the release as Pydantic models.

A dataset is declared once, as a `DatasetModel` subclass, and everything else is derived from it:
the pandera schema written datasets are validated against (`to_pandera` in pts) and the
documentation JSON (`ot_datamodels.docs`). The models are a specification: Pydantic never
validates data with them; pts validates a written dataset through the derived pandera schema.

Facts a Pydantic `Field` has no slot for are attached as `Annotated` markers, so they can sit on a
top-level column, a nested struct field or a list element alike::

    targetId: Annotated[str, Reference('target', 'id'), Bioregistry('ensembl')] = Field(
        pattern=r'^ENSG\d{11}$', description='Open Targets target identifier'
    )
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, NamedTuple

import polars as pl
from pydantic import BaseModel, ConfigDict

from ot_datamodels.indexing import Indexed
from ot_datamodels.serving import Serving


class SchemaModel(BaseModel):
    """Shared configuration of every model making up a dataset schema.

    `strict` keeps Pydantic from coercing types the way pandera never would (`'5'` into an `int`),
    and `extra='forbid'` is what makes the derived pandera schema reject undeclared columns.
    """

    model_config = ConfigDict(strict=True, extra='forbid')


class StructModel(SchemaModel):
    """A struct nested inside a dataset column, or inside another struct.

    Field order is significant: it becomes the order of the Polars struct's fields, and Polars
    struct dtypes only compare equal with their fields in the same order.
    """


@dataclass(frozen=True, eq=False)
class RowCheck:
    """A rule each row must satisfy, across its columns, that no field constraint states.

    Attributes:
        name: the rule's name, e.g. `h3_and_h4_are_exclusive`.
        description: what the rule requires, shown in failures and the documentation.
        passes: a boolean expression over the row's columns, true where the row passes.
    """

    name: str
    description: str
    passes: pl.Expr


class DatasetModel(SchemaModel):
    """One output dataset.

    A concrete dataset sets `dataset_name`, `dataset_title`, `dataset_description` and `example`
    in its own class body, and `dataset_tags` where it has any. A subclass that does not set
    `dataset_name` is an abstract base sharing fields between datasets -- never discovered,
    converted or documented on its own.

    Attributes:
        dataset_name: name of the dataset, matching the output name its step writes.
        dataset_title: human-readable name of the dataset, e.g. `Biosample core annotation`.
        dataset_description: description of the dataset.
        dataset_tags: categories the dataset belongs to, e.g. `Target-Disease`.
        products: the products the dataset is loaded for, a subset of `platform` and `ppp`.
        example: one valid row, used by the test suite and shown in the documentation. Every list
            in it should hold at least one element, so every nested field is exercised.
        row_checks: rules across a row's columns that no field constraint states. Inherited, so a
            dataset adds to its base's with `Base.row_checks + (...)`.
        clickhouse: how a view is served in ClickHouse (`ot_datamodels.serving`); None for a dataset not served
            from its model.
        opensearch: how a search dataset is indexed in OpenSearch (`ot_datamodels.indexing`); None for a dataset not
            indexed.
        labels: the columns a view adds after its output's, written by pts `copy_view`: column -> `Label`.
    """

    dataset_name: ClassVar[str]
    dataset_title: ClassVar[str]
    dataset_description: ClassVar[str]
    dataset_tags: ClassVar[tuple[str, ...]] = ()
    products: ClassVar[tuple[str, ...]] = ('platform', 'ppp')
    example: ClassVar[dict[str, Any]]
    row_checks: ClassVar[tuple[RowCheck, ...]] = ()
    clickhouse: ClassVar[Serving | None] = None
    opensearch: ClassVar[Indexed | None] = None
    labels: ClassVar[Mapping[str, 'Label']] = {}

    @classmethod
    def is_concrete(cls) -> bool:
        """Whether this class is a dataset in its own right, rather than a shared base."""
        return 'dataset_name' in cls.__dict__


class Label(NamedTuple):
    """A view value holding `field` of the `output` row whose one primary key is the view's `key`; null for no row.

    A view's `labels` are keyed by the label's path (`spec.walk` form): a top-level column (`drugName`), or a field
    of a struct on the key's path (`mutatedSamples[]/functionalConsequenceLabel` for the key
    `mutatedSamples[]/functionalConsequenceId`), which then sits beside the key, one label per key value. The key
    may be an earlier label (`studyId`, from a credible set, keying the study's fields), so lookups chain.
    `low_cardinality` serves a string label LowCardinality; set it false for a non-string or a many-valued label.
    """

    output: type[DatasetModel]
    field: str
    key: str
    low_cardinality: bool = True


@dataclass(frozen=True)
class PrimaryKey:
    """Marks a top-level column as (part of) the dataset's primary key.

    A single primary-key column is validated as unique; several are validated as unique together.
    """


@dataclass(frozen=True)
class Reference:
    """Marks values that resolve against another dataset's primary key.

    Documentation only: never enforced on a single dataset, since checking it needs the other one.
    May sit on a top-level column, a nested struct field or a list element.

    Attributes:
        dataset: `dataset_name` of the referenced dataset.
        column: the referenced dataset's primary-key column.
    """

    dataset: str
    column: str


@dataclass(frozen=True)
class Bioregistry:
    """Names the identifier registry (https://bioregistry.io) values belong to. Documentation only.

    Attributes:
        prefix: the bioregistry prefix, e.g. `ensembl`.
    """

    prefix: str


@dataclass(frozen=True)
class Note:
    """A free-text remark about a column or struct field. Documentation only.

    Attributes:
        text: the remark.
    """

    text: str


@dataclass(frozen=True)
class PolarsDtype:
    """Overrides the Polars dtype a primitive maps to, where precision matters.

    Must stay within the annotated type's kind: an integer dtype for `int`, a float dtype for
    `float`.

    Attributes:
        dtype: the Polars dtype, e.g. `pl.Int32`.
    """

    dtype: pl.DataType | type[pl.DataType]
