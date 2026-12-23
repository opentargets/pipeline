"""One cell surface flag per target, combining the sources of ``target_surface_accessibility``.

Kept apart from the step so a consumer (``target_prioritisation``) can import it without the step's own imports.
"""

from __future__ import annotations

import polars as pl

from pts.schemas.dataset.conform import without_enums

KINDS: dict[str, tuple[str, ...]] = {
    'curated_databases': ('uniprot', 'go'),
    'experiments': ('hpa', 'cspa'),
    'prediction': ('surfy',),
    'literature': ('evidence_extraction', 'deliverome_deep_dive', 'deliverome_triage'),
}
"""The kinds of evidence the sources are, each counted once when sources are combined; literature in order of
precedence. The Surfaceome viewer combines them the same way."""


def surface_flags(calls: pl.DataFrame) -> pl.DataFrame:
    """One surface flag per target from ``target_surface_accessibility``: ``targetId`` and ``atSurface``.

    ``atSurface`` is 1 for surface or contextual, 0 for not_surface, null when it is not settled. It is the
    evidence extraction's call when it has one; otherwise each kind of evidence in :py:data:`KINDS` votes once,
    and the majority of the kinds that vote decides, null on a tie. A kind votes its sources' majority, null on a
    tie; literature votes its first source with a call.

    Args:
        calls: ``target_surface_accessibility``, at least ``targetId``, ``datasourceId`` and ``call``.
    """
    vote = {'surface': 1, 'contextual': 1, 'not_surface': 0}
    sources = [source for members in KINDS.values() for source in members]
    wide = (
        without_enums(calls.select('targetId', 'datasourceId', 'call'))
        .with_columns(pl.col('call').replace_strict(vote, default=None, return_dtype=pl.Int8))
        .pivot(on='datasourceId', index='targetId', values='call')
    )
    wide = wide.with_columns(pl.lit(None, pl.Int8).alias(c) for c in sources if c not in wide.columns)

    def majority(columns: list[str]) -> pl.Expr:
        voters = pl.sum_horizontal(pl.col(c).is_not_null().cast(pl.Int8) for c in columns)
        surface = pl.sum_horizontal(pl.col(c).fill_null(0) for c in columns)
        return (
            pl.when((voters == 0) | (surface * 2 == voters)).then(None).when(surface * 2 > voters).then(1).otherwise(0)
        ).cast(pl.Int8)

    kinds = wide.select(
        'targetId',
        'evidence_extraction',
        *(majority(list(members)).alias(kind) for kind, members in KINDS.items() if kind != 'literature'),
        literature=pl.coalesce(KINDS['literature']),
    )
    return kinds.select(
        'targetId',
        atSurface=pl.coalesce('evidence_extraction', majority(list(KINDS))).cast(pl.Int32),
    ).sort('targetId')
