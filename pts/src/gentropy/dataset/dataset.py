"""The dataset base: a polars frame held with the schema it must match."""

from typing import ClassVar

import polars as pl
from pydantic import BaseModel, ConfigDict, field_validator


class Dataset(BaseModel):
    """A frame whose columns and dtypes match `dataset_schema`, in any column order.

    >>> class Pair(Dataset):
    ...     dataset_schema = pl.Schema({'studyId': pl.String, 'n': pl.Int32})
    >>> frame = pl.DataFrame({'n': [1], 'studyId': ['GCST90002357']}, schema={'n': pl.Int32, 'studyId': pl.String})
    >>> Pair(df=frame).df.columns
    ['n', 'studyId']
    >>> Pair(df=pl.DataFrame({'studyId': ['GCST90002357']}))  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    pydantic_core._pydantic_core.ValidationError: 1 validation error for Pair
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True, use_attribute_docstrings=True)

    dataset_schema: ClassVar[pl.Schema]
    """The columns and dtypes of the dataset."""

    df: pl.DataFrame
    """The dataset frame."""

    @field_validator('df')
    @classmethod
    def _matches_schema(cls, df: pl.DataFrame) -> pl.DataFrame:
        if dict(df.schema) != dict(cls.dataset_schema):
            msg = f'{cls.__name__} frame has columns {dict(df.schema)}, expected {dict(cls.dataset_schema)}'
            raise ValueError(msg)
        return df
