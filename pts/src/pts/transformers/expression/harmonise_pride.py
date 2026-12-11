"""PRIDE harmonise transformer: ingest proteomics PPB matrices and SDRF metadata."""

from __future__ import annotations

from typing import Any

import orjson
import polars as pl
from loguru import logger
from otter.config.model import Config
from otter.storage.synchronous.handle import StorageHandle

from pts.schemas.baseline_expression import UNAGGREGATED_PRIDE_SCHEMA
from pts.transformers.utils.dataset import write_dataset

_NON_SAMPLE_COLS = {'proteinId', 'Gene Symbol', 'Protein IDs', 'ENSG'}


def _load_ontology_mapping(path: str) -> pl.DataFrame:
    with StorageHandle(path).open('rb') as f:
        mapping = pl.read_csv(f, separator='\t', infer_schema_length=0, null_values=['', 'NA', 'NaN', '<NA>'])
    mapping = mapping.drop('Count', strict=False)
    tissue_cols = [c for c in mapping.columns if c != 'BiosampleId']
    return (
        mapping
        .unpivot(on=tissue_cols, index='BiosampleId', variable_name='_source', value_name='tissue')
        .select('BiosampleId', 'tissue')
        .filter(pl.col('tissue').is_not_null() & (pl.col('tissue') != ''))
        .unique()
    )


def _load_sdrf(sdrf_path: str, ontology_mapping: pl.DataFrame) -> pl.DataFrame:
    with StorageHandle(sdrf_path).open('rb') as f:
        payload = orjson.loads(f.read())

    rows: list[dict[str, str | None]] = []
    for experiment in payload:
        exp_id = str(experiment['experimentId'])
        for design in experiment.get('experimentalDesigns', []):
            sex = design.get('sex')
            age = design.get('age')
            individual = design.get('individual')
            rows.append({
                'experimentId': exp_id,
                'assayId': None if design.get('assayId') is None else str(design.get('assayId')),
                'individual': None if individual is None else str(individual),
                'tissue': None if design.get('tissue') is None else str(design.get('tissue')),
                'sex': None if sex in (None, 'not available') else str(sex),
                'age': None if age in (None, 'not available') else str(age),
            })

    schema = {
        'experimentId': pl.String(),
        'assayId': pl.String(),
        'individual': pl.String(),
        'tissue': pl.String(),
        'sex': pl.String(),
        'age': pl.String(),
    }
    return (
        pl
        .DataFrame(rows, schema=schema)
        .unique(subset=['assayId'], keep='first', maintain_order=True)
        .with_columns((pl.col('experimentId') + pl.lit('-') + pl.col('individual')).alias('donorId'))
        .join(ontology_mapping, on='tissue', how='inner')
        .filter(pl.col('BiosampleId').is_not_null())
        .select('assayId', 'donorId', 'BiosampleId', 'age', 'sex', 'tissue')
    )


def _read_pride_project(pride_dir: str, pride_code: str, ontology_mapping: pl.DataFrame) -> pl.DataFrame:
    ppb_path = f'{pride_dir}/{pride_code}/{pride_code}_OpenTargets_ppb.txt'
    sdrf_path = f'{pride_dir}/{pride_code}/{pride_code}_OpenTargets_sdrf.json'

    sdrf = _load_sdrf(sdrf_path, ontology_mapping)
    mapped_assays = set(sdrf.get_column('assayId').to_list())

    with StorageHandle(ppb_path).open('rb') as f:
        matrix = pl.read_csv(f, separator='\t', infer_schema_length=0, null_values=['', 'NA', 'NaN', '<NA>'])

    sample_cols = [c for c in matrix.columns if c not in _NON_SAMPLE_COLS and c in mapped_assays]
    if not sample_cols:
        return pl.DataFrame(schema=UNAGGREGATED_PRIDE_SCHEMA)

    split_2 = pl.col('Protein IDs').str.split('|').list.get(1, null_on_oob=True)
    matrix = matrix.with_columns(
        pl.coalesce(split_2.str.replace(r'-\d+$', ''), pl.col('Protein IDs')).alias('proteinId')
    ).select('proteinId', *[pl.col(c).cast(pl.Float64) for c in sample_cols])

    return (
        matrix
        .unpivot(index='proteinId', variable_name='assayId', value_name='expression')
        .join(sdrf, on='assayId', how='inner')
        .select(
            pl.col('proteinId').alias('targetFromSourceId'),
            'donorId',
            'expression',
            pl.col('BiosampleId').alias('tissueBiosampleId'),
            'age',
            'sex',
            pl.col('tissue').alias('tissueBiosampleFromSource'),
            pl.col('proteinId').alias('targetId'),
            pl.lit('PPB (iBAQ)', dtype=pl.String).alias('unit'),
            pl.lit('mass-spectrometry proteomics', dtype=pl.String).alias('datatypeId'),
            pl.lit('PRIDE', dtype=pl.String).alias('datasourceId'),
        )
        .select(UNAGGREGATED_PRIDE_SCHEMA.names())
    )


def harmonise_pride(
    source: dict[str, str],
    destination: dict[str, str],
    settings: dict[str, Any] | None = None,
    _config: Config | None = None,
) -> None:
    """Ingest PRIDE PPB matrices and write unaggregated Parquet to ``<baseline_expression>/parquet``."""
    settings = settings or {}
    pride_dir = source['pride_directory'].rstrip('/')
    pride_codes: list[str] = settings['pride_codes']
    ontology_mapping = _load_ontology_mapping(source['tissue_ontology_mapping_path'])

    frames = []
    for code in pride_codes:
        logger.info(f'Processing PRIDE code: {code}')
        frames.append(_read_pride_project(pride_dir, code, ontology_mapping))

    combined = pl.concat(frames) if frames else pl.DataFrame(schema=UNAGGREGATED_PRIDE_SCHEMA)
    out_dir = f'{destination["baseline_expression"].rstrip("/")}/parquet'
    logger.info(f'Writing PRIDE unaggregated parquet ({combined.height:,} rows) to {out_dir}')
    write_dataset(combined, out_dir)
