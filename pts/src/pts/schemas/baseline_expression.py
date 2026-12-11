"""Schemas for intermediate baseline expression datasets."""

import polars as pl

PARQUET_COMPRESSION = 'zstd'

UNAGGREGATED_DICE_SCHEMA = pl.Schema({
    'targetId': pl.String(),
    'donorId': pl.String(),
    'expression': pl.Float64(),
    'celltypeBiosampleFromSource': pl.String(),
    'celltypeBiosampleId': pl.String(),
    'unit': pl.String(),
    'datasourceId': pl.String(),
    'datatypeId': pl.String(),
})

UNAGGREGATED_PRIDE_SCHEMA = pl.Schema({
    'targetFromSourceId': pl.String(),
    'donorId': pl.String(),
    'expression': pl.Float64(),
    'tissueBiosampleId': pl.String(),
    'age': pl.String(),
    'sex': pl.String(),
    'tissueBiosampleFromSource': pl.String(),
    'targetId': pl.String(),
    'unit': pl.String(),
    'datatypeId': pl.String(),
    'datasourceId': pl.String(),
})

UNAGGREGATED_GTEX_SCHEMA = pl.Schema({
    'targetId': pl.String(),
    'sampleId': pl.String(),
    'donorId': pl.String(),
    'expression': pl.Float64(),
    'tissueBiosampleFromSource': pl.String(),
    'tissueBiosampleId': pl.String(),
    'age': pl.String(),
    'sex': pl.String(),
    'unit': pl.String(),
    'datasourceId': pl.String(),
    'datatypeId': pl.String(),
})

UNAGGREGATED_CELLXGENE_SCHEMA = pl.Schema({
    'targetId': pl.String(),
    'datasourceId': pl.String(),
    'datatypeId': pl.String(),
    'unit': pl.String(),
    'tissueBiosampleId': pl.String(),
    'tissueBiosampleFromSource': pl.String(),
    'celltypeBiosampleId': pl.String(),
    'celltypeBiosampleFromSource': pl.String(),
    'expression': pl.Float64(),
    'donorId': pl.String(),
    'cellCount': pl.Int32(),
    'sex': pl.String(),
    'age': pl.String(),
    'ethnicity': pl.String(),
})
