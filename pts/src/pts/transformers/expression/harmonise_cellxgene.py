"""CellxGene harmonise transformer: stream .h5ad /X into pseudobulked Parquet."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import h5py
import numpy as np
import polars as pl
from loguru import logger
from otter.config.model import Config
from otter.storage.synchronous.handle import StorageHandle
from scipy import sparse

from pts.schemas.baseline_expression import PARQUET_COMPRESSION, UNAGGREGATED_CELLXGENE_SCHEMA
from pts.transformers.expression.h5ad import iter_x_chunks, open_local_h5ad, read_obs_columns, read_var_names
from pts.transformers.utils.dataset import check_destinations_absent


@dataclass
class _LevelSpec:
    name: str
    use_tissue: bool
    use_celltype: bool
    candidate_keys: list[tuple[str, str | None, str | None]]
    cell_to_group: np.ndarray
    sex: np.ndarray
    age: np.ndarray
    ethnicity: np.ndarray
    tissue_label: dict[str, str | None]
    celltype_label: dict[str, str | None]


def _normalize_meta(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, float | np.floating) and np.isnan(value):
        return None
    text = str(value)
    if text in ('', 'nan', 'NaN', 'None', '<NA>'):
        return None
    return text


def _prepare_level(
    name: str,
    use_tissue: bool,
    use_celltype: bool,
    is_tech: np.ndarray,
    donor_arr: np.ndarray,
    tissue_arr: np.ndarray | None,
    tissue_label_arr: np.ndarray | None,
    celltype_arr: np.ndarray | None,
    celltype_label_arr: np.ndarray | None,
    sex_arr: np.ndarray | None,
    age_arr: np.ndarray | None,
    ethnicity_arr: np.ndarray | None,
    aggregation_min_cells: int,
) -> _LevelSpec:
    counts: dict[tuple[str, str | None, str | None], int] = {}
    tissue_label: dict[str, str | None] = {}
    celltype_label: dict[str, str | None] = {}

    n_obs = len(is_tech)
    tech_idx = np.flatnonzero(is_tech)
    for idx in tech_idx:
        donor = _normalize_meta(donor_arr[idx])
        if donor is None:
            continue
        t_id = _normalize_meta(tissue_arr[idx]) if use_tissue and tissue_arr is not None else None
        c_id = _normalize_meta(celltype_arr[idx]) if use_celltype and celltype_arr is not None else None
        if use_tissue and t_id is None:
            continue
        if use_celltype and c_id is None:
            continue
        if t_id is not None and t_id not in tissue_label and tissue_label_arr is not None:
            tissue_label[t_id] = _normalize_meta(tissue_label_arr[idx])
        if c_id is not None and c_id not in celltype_label and celltype_label_arr is not None:
            celltype_label[c_id] = _normalize_meta(celltype_label_arr[idx])
        key = (donor, t_id, c_id)
        counts[key] = counts.get(key, 0) + 1

    candidate_keys = [k for k, cnt in counts.items() if cnt >= aggregation_min_cells]
    key_to_id = {k: i for i, k in enumerate(candidate_keys)}
    n_groups = len(candidate_keys)

    cell_to_group = np.full(n_obs, -1, dtype=np.int32)
    sex = np.full(n_groups, None, dtype=object)
    age = np.full(n_groups, None, dtype=object)
    ethnicity = np.full(n_groups, None, dtype=object)
    meta_seen = np.zeros(n_groups, dtype=bool)

    for idx in tech_idx:
        donor = _normalize_meta(donor_arr[idx])
        if donor is None:
            continue
        t_id = _normalize_meta(tissue_arr[idx]) if use_tissue and tissue_arr is not None else None
        c_id = _normalize_meta(celltype_arr[idx]) if use_celltype and celltype_arr is not None else None
        gid = key_to_id.get((donor, t_id, c_id), -1)
        if gid >= 0:
            cell_to_group[idx] = gid
            if not meta_seen[gid]:
                meta_seen[gid] = True
                if sex_arr is not None:
                    sex[gid] = _normalize_meta(sex_arr[idx])
                if age_arr is not None:
                    age[gid] = _normalize_meta(age_arr[idx])
                if ethnicity_arr is not None:
                    ethnicity[gid] = _normalize_meta(ethnicity_arr[idx])

    return _LevelSpec(
        name=name,
        use_tissue=use_tissue,
        use_celltype=use_celltype,
        candidate_keys=candidate_keys,
        cell_to_group=cell_to_group,
        sex=sex,
        age=age,
        ethnicity=ethnicity,
        tissue_label=tissue_label,
        celltype_label=celltype_label,
    )


def _accumulate_chunk(
    chunk: sparse.csr_matrix | np.ndarray,
    group_ids: np.ndarray,
    sums: np.ndarray,
    group_counts: np.ndarray,
) -> None:
    valid = group_ids >= 0
    if not valid.any():
        return
    g_valid = group_ids[valid]
    unique_g, local_codes, counts = np.unique(g_valid, return_inverse=True, return_counts=True)
    group_counts[unique_g] += counts

    sub = chunk[valid]
    if isinstance(sub, sparse.csr_matrix):
        indicator = sparse.csr_matrix(
            (np.ones(len(local_codes), dtype=np.float64), (local_codes, np.arange(len(local_codes)))),
            shape=(len(unique_g), len(local_codes)),
        )
        sums[unique_g] += (indicator @ sub).toarray()
    else:
        sub_arr = np.asarray(sub)
        for local_i, gid in enumerate(unique_g):
            sums[gid] += sub_arr[local_codes == local_i].sum(axis=0)


def _write_level_parquet(
    level: _LevelSpec,
    matrix: np.ndarray,
    group_counts: np.ndarray,
    gene_names: np.ndarray,
    *,
    aggregation_min_cells: int,
    aggregation_method: str,
    datasource_id: str,
    datatype_id: str,
    out_dir: str,
    gene_batch_size: int = 5000,
) -> None:
    valid_groups = np.flatnonzero(group_counts >= aggregation_min_cells)
    if valid_groups.size == 0:
        logger.warning(f'No groups with >= {aggregation_min_cells} cells for {level.name}; skipping write')
        return

    mat = matrix[valid_groups]
    if aggregation_method == 'mean':
        mat = mat / group_counts[valid_groups, None]
        unit = 'pseudobulk mean(logCP10K[counts])'
    else:
        row_sums = mat.sum(axis=1, keepdims=True)
        np.divide(mat * 1_000_000.0, row_sums, out=mat, where=row_sums > 0)
        unit = 'CPM(pseudobulk sum[counts])'

    n_groups = len(valid_groups)
    donors: list[str] = []
    t_ids: list[str | None] = []
    t_labels: list[str | None] = []
    c_ids: list[str | None] = []
    c_labels: list[str | None] = []
    for gid in valid_groups:
        donor, t_id, c_id = level.candidate_keys[int(gid)]
        donors.append(donor)
        t_ids.append(t_id.replace(':', '_') if t_id is not None else None)
        t_labels.append(level.tissue_label.get(t_id) if t_id is not None else None)
        c_ids.append(c_id.replace(':', '_') if c_id is not None else None)
        c_labels.append(level.celltype_label.get(c_id) if c_id is not None else None)

    group_meta = pl.DataFrame(
        {
            'datasourceId': [datasource_id] * n_groups,
            'datatypeId': [datatype_id] * n_groups,
            'unit': [unit] * n_groups,
            'tissueBiosampleId': t_ids,
            'tissueBiosampleFromSource': t_labels,
            'celltypeBiosampleId': c_ids,
            'celltypeBiosampleFromSource': c_labels,
            'donorId': donors,
            'cellCount': group_counts[valid_groups].astype(np.int32),
            'sex': [level.sex[int(gid)] for gid in valid_groups],
            'age': [level.age[int(gid)] for gid in valid_groups],
            'ethnicity': [level.ethnicity[int(gid)] for gid in valid_groups],
        },
        schema={
            col: dtype for col, dtype in UNAGGREGATED_CELLXGENE_SCHEMA.items() if col not in ('targetId', 'expression')
        },
    )

    gene_order = np.argsort(gene_names.astype(str))
    sorted_genes = gene_names[gene_order]
    mat = mat[:, gene_order]

    part_idx = 0
    for start in range(0, len(sorted_genes), gene_batch_size):
        end = min(start + gene_batch_size, len(sorted_genes))
        n_genes = end - start
        expr_values = mat[:, start:end].T.ravel()
        gene_series = pl.Series('targetId', sorted_genes[start:end].tolist(), dtype=pl.String)
        group_idx = np.tile(np.arange(n_groups, dtype=np.uint32), n_genes)

        part_df = (
            pl
            .DataFrame({
                'targetId': gene_series.repeat_by(n_groups).explode(),
                'expression': expr_values,
            })
            .hstack(group_meta[group_idx])
            .select(UNAGGREGATED_CELLXGENE_SCHEMA.names())
        )
        part_path = f'{out_dir}/part-{part_idx:05d}.parquet'
        with StorageHandle(part_path).open('wb') as out_f:
            part_df.write_parquet(out_f, compression=PARQUET_COMPRESSION)
        part_idx += 1

    logger.info(f'Wrote {level.name} ({n_groups} groups, {len(sorted_genes)} genes, {part_idx} parts) to {out_dir}')


def _normalise_chunk_cp10k_log1p(chunk: sparse.csr_matrix | np.ndarray) -> sparse.csr_matrix | np.ndarray:
    if isinstance(chunk, sparse.csr_matrix):
        mat = chunk.astype(np.float64, copy=True)
        row_sums = np.asarray(mat.sum(axis=1)).ravel()
        totals = np.where(row_sums == 0, 1.0, row_sums)
        row_idx = np.repeat(np.arange(mat.shape[0]), np.diff(mat.indptr))
        data = np.asarray(mat.data, dtype=np.float64)
        data /= totals[row_idx]
        data *= 10_000.0
        np.log1p(data, out=data)
        mat.data = data
        return mat
    arr = np.asarray(chunk, dtype=np.float64).copy()
    totals = arr.sum(axis=1, keepdims=True)
    totals[totals == 0] = 1.0
    arr /= totals
    arr *= 10_000.0
    np.log1p(arr, out=arr)
    return arr


def _chunk_counts_and_keep(
    chunk: sparse.csr_matrix | np.ndarray,
    min_genes: int,
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(chunk, sparse.csr_matrix):
        chunk.eliminate_zeros()
        nnz = np.diff(chunk.indptr)
        keep_min_genes = nnz >= min_genes
        gene_counts = np.asarray(chunk[keep_min_genes].getnnz(axis=0)).ravel()
        return keep_min_genes, gene_counts
    pos = chunk > 0
    keep_min_genes = pos.sum(axis=1) >= min_genes
    gene_counts = pos[keep_min_genes].sum(axis=0)
    return keep_min_genes, gene_counts


def harmonise_cellxgene(
    source: dict[str, str],
    destination: dict[str, str],
    settings: dict[str, Any] | None = None,
    _config: Config | None = None,
) -> None:
    """Stream a single-cell ``.h5ad`` file into pseudobulked unaggregated Parquet datasets."""
    settings = settings or {}
    h5ad_path = source['h5ad_path']
    base_dest = destination['baseline_expression'].rstrip('/')

    datasource_id = str(settings.get('datasource_id', 'tabula_sapiens'))
    datatype_id = str(settings.get('datatype_id', 'scrna-seq'))
    min_cells = int(settings.get('min_cells', 5))
    min_genes = int(settings.get('min_genes', 5))
    technology = str(settings.get('technology', '10X'))
    normalise = bool(settings.get('normalise', False))
    aggregation_min_cells = int(settings.get('aggregation_min_cells', 5))
    aggregation_method = str(settings.get('aggregation_method', 'sum'))
    tissue_col = settings.get('tissue_agg_colname', 'tissue_ontology_term_id')
    celltype_col = settings.get('celltype_agg_colname', 'cell_type_ontology_term_id')
    age_col = str(settings.get('age_colname', 'age'))
    sex_col = str(settings.get('sex_colname', 'sex'))
    ethnicity_col = str(settings.get('ethnicity_colname', 'ethnicity'))
    donor_col = str(settings.get('donor_colname', 'donor_id'))
    chunk_size = int(settings.get('chunk_size', 50_000))

    level_configs: list[tuple[str, bool, bool]] = []
    if tissue_col:
        level_configs.append(('tissue', True, False))
    if celltype_col:
        level_configs.append(('celltype', False, True))
    if tissue_col and celltype_col:
        level_configs.append(('tissue_celltype', True, True))
    if not level_configs:
        raise ValueError('Provide at least one aggregation column.')

    out_dirs = {name: f'{base_dest}/{name}/parquet' for name, _, _ in level_configs}
    check_destinations_absent(out_dirs.values())

    with open_local_h5ad(h5ad_path) as local_h5ad, h5py.File(local_h5ad, 'r') as h5f:
        needed_obs = ['method', donor_col, age_col, sex_col, ethnicity_col]
        if tissue_col:
            needed_obs.extend([tissue_col, 'tissue'])
        if celltype_col:
            needed_obs.extend([celltype_col, 'cell_type'])
        obs = read_obs_columns(h5f, list(dict.fromkeys(needed_obs)))
        var_names = read_var_names(h5f)
        n_vars = len(var_names)

        method_arr = obs['method']
        if method_arr is None:
            raise KeyError("Required /obs column 'method' not found in h5ad")
        donor_arr = obs[donor_col]
        if donor_arr is None:
            raise KeyError(f'Required /obs column {donor_col!r} not found in h5ad')
        is_tech = np.asarray([m == technology for m in method_arr], dtype=bool)

        levels = [
            _prepare_level(
                name,
                use_t,
                use_c,
                is_tech,
                donor_arr,
                obs.get(tissue_col) if tissue_col else None,
                obs.get('tissue'),
                obs.get(celltype_col) if celltype_col else None,
                obs.get('cell_type'),
                obs.get(sex_col),
                obs.get(age_col),
                obs.get(ethnicity_col),
                aggregation_min_cells,
            )
            for name, use_t, use_c in level_configs
        ]

        if aggregation_method == 'mean':
            _run_mean_mode(
                h5f,
                levels,
                var_names,
                is_tech=is_tech,
                min_cells=min_cells,
                min_genes=min_genes,
                normalise=normalise,
                aggregation_min_cells=aggregation_min_cells,
                datasource_id=datasource_id,
                datatype_id=datatype_id,
                out_dirs=out_dirs,
                chunk_size=chunk_size,
            )
            return

        total_bytes = sum(len(lvl.candidate_keys) for lvl in levels) * n_vars * 8
        # Bound accumulator RAM to <= ~4 GiB by running levels sequentially if needed.
        max_bytes = int(settings.get('max_accumulator_bytes', 4 * 1024**3))
        if total_bytes <= max_bytes:
            sums = [np.zeros((len(lvl.candidate_keys), n_vars), dtype=np.float64) for lvl in levels]
            group_counts = [np.zeros(len(lvl.candidate_keys), dtype=np.int32) for lvl in levels]
            gene_cell_counts = np.zeros(n_vars, dtype=np.int64)

            for start, end, chunk in iter_x_chunks(h5f, chunk_size=chunk_size):
                keep_min_genes, g_counts = _chunk_counts_and_keep(chunk, min_genes)
                gene_cell_counts += g_counts
                keep_tech = keep_min_genes & is_tech[start:end]
                if not keep_tech.any():
                    continue
                x_kept = chunk[keep_tech]
                for idx, lvl in enumerate(levels):
                    _accumulate_chunk(x_kept, lvl.cell_to_group[start:end][keep_tech], sums[idx], group_counts[idx])

            gene_mask = gene_cell_counts >= min_cells
            kept_genes = var_names[gene_mask]
            for idx, lvl in enumerate(levels):
                mat = sums[idx][:, gene_mask]
                sums[idx] = np.empty((0, 0), dtype=np.float64)
                _write_level_parquet(
                    lvl,
                    mat,
                    group_counts[idx],
                    kept_genes,
                    aggregation_min_cells=aggregation_min_cells,
                    aggregation_method=aggregation_method,
                    datasource_id=datasource_id,
                    datatype_id=datatype_id,
                    out_dir=out_dirs[lvl.name],
                )
        else:
            gene_cell_counts = np.zeros(n_vars, dtype=np.int64)
            keep_cells = np.zeros(len(is_tech), dtype=bool)
            for start, end, chunk in iter_x_chunks(h5f, chunk_size=chunk_size):
                keep_min_genes, g_counts = _chunk_counts_and_keep(chunk, min_genes)
                gene_cell_counts += g_counts
                keep_cells[start:end] = keep_min_genes & is_tech[start:end]

            gene_mask = gene_cell_counts >= min_cells
            kept_genes = var_names[gene_mask]
            for lvl in levels:
                lvl_sums = np.zeros((len(lvl.candidate_keys), int(gene_mask.sum())), dtype=np.float64)
                lvl_counts = np.zeros(len(lvl.candidate_keys), dtype=np.int32)
                for start, end, chunk in iter_x_chunks(h5f, chunk_size=chunk_size):
                    mask = keep_cells[start:end]
                    if not mask.any():
                        continue
                    x_kept = chunk[mask][:, gene_mask]
                    _accumulate_chunk(x_kept, lvl.cell_to_group[start:end][mask], lvl_sums, lvl_counts)
                _write_level_parquet(
                    lvl,
                    lvl_sums,
                    lvl_counts,
                    kept_genes,
                    aggregation_min_cells=aggregation_min_cells,
                    aggregation_method=aggregation_method,
                    datasource_id=datasource_id,
                    datatype_id=datatype_id,
                    out_dir=out_dirs[lvl.name],
                )


def _run_mean_mode(
    h5f: h5py.File,
    levels: list[_LevelSpec],
    var_names: np.ndarray,
    *,
    is_tech: np.ndarray,
    min_cells: int,
    min_genes: int,
    normalise: bool,
    aggregation_min_cells: int,
    datasource_id: str,
    datatype_id: str,
    out_dirs: dict[str, str],
    chunk_size: int,
) -> None:
    n_vars = len(var_names)
    gene_cell_counts = np.zeros(n_vars, dtype=np.int64)
    keep_cells = np.zeros(len(is_tech), dtype=bool)
    col0_sum = 0.0

    for start, end, chunk in iter_x_chunks(h5f, chunk_size=chunk_size):
        keep_min_genes, g_counts = _chunk_counts_and_keep(chunk, min_genes)
        gene_cell_counts += g_counts
        mask = keep_min_genes & is_tech[start:end]
        keep_cells[start:end] = mask
        if normalise and mask.any():
            col0_sum += float(chunk[mask, 0].sum())

    if normalise and col0_sum % 1 != 0:
        raise ValueError('The .X layer is not truly counts')

    gene_mask = gene_cell_counts >= min_cells
    kept_genes = var_names[gene_mask]
    n_kept = int(gene_mask.sum())

    for lvl in levels:
        lvl_sums = np.zeros((len(lvl.candidate_keys), n_kept), dtype=np.float64)
        lvl_counts = np.zeros(len(lvl.candidate_keys), dtype=np.int32)
        for start, end, chunk in iter_x_chunks(h5f, chunk_size=chunk_size):
            mask = keep_cells[start:end]
            if not mask.any():
                continue
            x_kept = chunk[mask][:, gene_mask]
            if normalise:
                x_kept = _normalise_chunk_cp10k_log1p(x_kept)
            _accumulate_chunk(x_kept, lvl.cell_to_group[start:end][mask], lvl_sums, lvl_counts)
        _write_level_parquet(
            lvl,
            lvl_sums,
            lvl_counts,
            kept_genes,
            aggregation_min_cells=aggregation_min_cells,
            aggregation_method='mean',
            datasource_id=datasource_id,
            datatype_id=datatype_id,
            out_dir=out_dirs[lvl.name],
        )
