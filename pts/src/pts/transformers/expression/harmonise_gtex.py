"""GTEx harmonise transformer: stream .gct.gz into gene-partitioned unaggregated Parquet."""

from __future__ import annotations

import gzip
import io
from typing import IO, Any

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from loguru import logger
from otter.config.model import Config
from otter.storage.synchronous.handle import StorageHandle

from pts.schemas.baseline_expression import PARQUET_COMPRESSION, UNAGGREGATED_GTEX_SCHEMA
from pts.transformers.utils.dataset import check_destinations_absent


def _build_sample_metadata(
    sample_cols: list[str],
    sample_metadata_path: str,
    subject_metadata_path: str,
    *,
    no_efo: bool,
) -> tuple[pl.DataFrame, np.ndarray]:
    with StorageHandle(sample_metadata_path).open('rb') as f:
        meta_sample = pl.read_csv(
            f,
            separator='\t',
            columns=['SAMPID', 'SMTSD', 'SMUBRID'],
            infer_schema_length=0,
            null_values=['', 'NA', 'NaN', '<NA>'],
        ).select(
            pl.col('SAMPID').alias('sampleId'),
            pl.col('SMTSD').alias('tissueBiosampleFromSource'),
            pl.col('SMUBRID').str.replace_all(':', '_').alias('tissueBiosampleId'),
        )

    with StorageHandle(subject_metadata_path).open('rb') as f:
        meta_subject = pl.read_csv(
            f,
            separator='\t',
            columns=['SUBJID', 'AGE', 'SEX'],
            infer_schema_length=0,
            null_values=['', 'NA', 'NaN', '<NA>'],
        ).select(
            pl.col('SUBJID').alias('donorId'),
            pl.col('AGE').alias('age'),
            pl
            .when(pl.col('SEX') == '1')
            .then(pl.lit('M'))
            .when(pl.col('SEX') == '2')
            .then(pl.lit('F'))
            .otherwise(pl.lit('U'))
            .alias('sex'),
        )

    donor_ids = [s.split('-', 2)[0] + '-' + s.split('-', 2)[1] if s.count('-') >= 2 else s for s in sample_cols]
    samples_df = (
        pl
        .DataFrame(
            {'sampleId': sample_cols, 'donorId': donor_ids},
            schema={'sampleId': pl.String, 'donorId': pl.String},
        )
        .with_row_index('_col_idx')
        .join(meta_sample, on='sampleId', how='left')
        .join(meta_subject, on='donorId', how='left')
        .sort('_col_idx')
    )
    if no_efo:
        samples_df = samples_df.filter(~pl.col('tissueBiosampleId').fill_null('').str.starts_with('EFO'))

    keep_indices = samples_df.get_column('_col_idx').to_numpy()
    meta_aligned = samples_df.select(
        'sampleId', 'donorId', 'tissueBiosampleFromSource', 'tissueBiosampleId', 'age', 'sex'
    )
    return meta_aligned, keep_indices


def _open_gct_stream(path: str) -> IO[bytes] | gzip.GzipFile:
    raw = StorageHandle(path).open('rb')
    if path.endswith('.gz'):
        return gzip.GzipFile(fileobj=raw, mode='rb')
    return raw


def harmonise_gtex(
    source: dict[str, str],
    destination: dict[str, str],
    settings: dict[str, Any] | None = None,
    _config: Config | None = None,
) -> None:
    """Stream GTEx ``.gct.gz`` in gene batches and write gene-disjoint Parquet parts."""
    settings = settings or {}
    no_efo = bool(settings.get('no_efo', False))
    gene_batch_size = int(settings.get('gene_batch_size', 1000))

    out_dir = f'{destination["baseline_expression"].rstrip("/")}/parquet'
    check_destinations_absent([out_dir])

    with _open_gct_stream(source['gtex_source_data_path']) as stream:
        # Skip the two GCT preamble lines (#1.2 and dimensions).
        stream.readline()
        stream.readline()
        header_line = stream.readline().decode('utf-8').rstrip('\r\n')
        gct_columns = header_line.split('\t')
        if len(gct_columns) < 3 or gct_columns[0] != 'Name' or gct_columns[1] != 'Description':
            raise ValueError(f'Unexpected GCT header columns: {gct_columns[:5]}')

        all_sample_cols = gct_columns[2:]
        sample_meta, keep_indices = _build_sample_metadata(
            all_sample_cols,
            source['sample_metadata_path'],
            source['subject_metadata_path'],
            no_efo=no_efo,
        )
        kept_sample_cols = [all_sample_cols[i] for i in keep_indices]
        n_samples = len(kept_sample_cols)
        read_schema = {
            'Name': pl.String(),
            'Description': pl.String(),
            **{col: pl.Float64() for col in all_sample_cols},
        }

        part_idx = 0
        total_rows = 0
        seen_genes: set[str] = set()
        while True:
            buf = bytearray()
            lines_read = 0
            while lines_read < gene_batch_size:
                line = stream.readline()
                if not line:
                    break
                if line.strip():
                    buf.extend(line)
                    lines_read += 1
            if lines_read == 0:
                break

            batch_df = pl.read_csv(
                io.BytesIO(buf),
                separator='\t',
                has_header=False,
                new_columns=gct_columns,
                schema=read_schema,
                null_values=['', 'NA', 'NaN', '<NA>'],
            )
            batch_df = (
                batch_df
                .filter(~pl.col('Name').str.ends_with('_PAR_Y'))
                .with_columns(pl.col('Name').str.split('.').list.first().alias('targetId'))
                .sort('targetId')
            )
            if batch_df.is_empty():
                continue

            target_ids = batch_df.get_column('targetId')
            batch_genes = set(target_ids.to_list())
            is_disjoint = seen_genes.isdisjoint(batch_genes)
            seen_genes.update(batch_genes)

            n_genes = len(target_ids)
            expr_values = batch_df.select(kept_sample_cols).to_numpy().ravel()
            sample_idx = np.tile(np.arange(n_samples, dtype=np.uint32), n_genes)

            part_df = (
                pl
                .DataFrame({
                    'targetId': target_ids.repeat_by(n_samples).explode(),
                    'expression': expr_values,
                })
                .hstack(sample_meta[sample_idx])
                .with_columns(
                    pl.lit('TPM', dtype=pl.String).alias('unit'),
                    pl.lit('gtex', dtype=pl.String).alias('datasourceId'),
                    pl.lit('bulk rna-seq', dtype=pl.String).alias('datatypeId'),
                )
                .select(UNAGGREGATED_GTEX_SCHEMA.names())
            )

            table = part_df.to_arrow()
            if is_disjoint:
                table = table.replace_schema_metadata({**(table.schema.metadata or {}), b'pts.gene_disjoint': b'true'})
            part_path = f'{out_dir}/part-{part_idx:05d}.parquet'
            with StorageHandle(part_path).open('wb') as out_f:
                pq.write_table(table, out_f, compression=PARQUET_COMPRESSION)

            total_rows += part_df.height
            part_idx += 1
            logger.info(f'Wrote GTEx part {part_idx} ({n_genes} genes, {part_df.height:,} rows)')

    logger.info(f'Finished GTEx harmonisation: {part_idx} parts, {total_rows:,} total rows in {out_dir}')
