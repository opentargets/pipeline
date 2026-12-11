"""Parquet metadata helpers for gene-disjoint streaming."""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import pyarrow.parquet as pq
from otter.storage.synchronous.handle import StorageHandle


def ordered_gene_disjoint_parts(parts: Sequence[str], key_col: str = 'targetId') -> list[str] | None:
    """Return ``parts`` sorted by ``key_col`` if every part covers a disjoint key range, else ``None``."""
    if len(parts) <= 1:
        return list(parts)

    ranges: list[tuple[str, str, str]] = []
    all_tagged = True
    for path in parts:
        with StorageHandle(path).open('rb') as f:
            meta = pq.read_metadata(f)
        if not (meta.metadata and meta.metadata.get(b'pts.gene_disjoint') == b'true'):
            all_tagged = False
        if meta.num_rows == 0:
            continue
        col_idx = meta.schema.to_arrow_schema().get_field_index(key_col)
        if col_idx < 0:
            return None
        mins: list[str] = []
        maxs: list[str] = []
        for rg_idx in range(meta.num_row_groups):
            stats = meta.row_group(rg_idx).column(col_idx).statistics
            if stats is None or not stats.has_min_max or stats.min is None or stats.max is None:
                if all_tagged:
                    continue
                return None
            mins.append(str(stats.min))
            maxs.append(str(stats.max))
        if mins and maxs:
            ranges.append((min(mins), max(maxs), path))

    if all_tagged:
        return sorted(parts)

    if not ranges:
        return list(parts)

    ranges.sort(key=lambda item: (item[0], item[1]))
    for (_, prev_max, _), (next_min, _, _) in itertools.pairwise(ranges):
        if prev_max >= next_min:
            return None
    return [path for _, _, path in ranges]
