"""Genetic correlation of every pair of representative studies within an ancestry.

Each study's heritability is fitted once, on its own SNPs (`run_heritability`). The pairs of an
ancestry are then cut into tiles: a tile is two blocks of studies, and every pair with one study
in each block (or two in the one block, on the diagonal). `run_tile` loads each of its studies
once and correlates all of its pairs. `pts.pyspark.genetic_correlation_pairs` runs both.

With `heritability: study` a pair fits only its genetic covariance, and takes the two
heritabilities as fitted; with `pair` it refits them on the SNPs the pair shares, as `ldsc --rg`.

With a previous run, the heritabilities and the pairs of studies whose munged files were reused
are copied from it (`assemble`), and only the pairs with a newly munged study are computed.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from pts.schemas.genetic_correlation import genetic_correlation_schema, heritability_schema, parameters_schema
from pts.transformers.genetic_correlation import ldsc
from pts.transformers.genetic_correlation.ldsc import jackknife, regression
from pts.transformers.genetic_correlation.munge import fetch
from pts.transformers.genetic_correlation.settings import PairsSettings

PAIR_KEY = ['ldAncestry', 'leftStudyId', 'rightStudyId']

LDSC_VERSION = 1
"""The version of the regression: a run reuses a previous run's heritabilities and pairs only if
both were computed with the same version and settings. Increment it with any change to `ldsc`,
`study_heritability` or `correlate` that changes their values."""

Heritabilities = Mapping[tuple[str, str], regression.Heritability]
"""The heritability fit of each study that has one, by ancestry and study."""


def parameters(options: PairsSettings) -> pl.DataFrame:
    """This run's `parameters_schema` row. Only the settings that change a value count."""
    values = options.model_dump(exclude={'tile_studies', 'min_tiles'})
    return pl.DataFrame(
        {'settings': [json.dumps(values, sort_keys=True)], 'ldscVersion': [LDSC_VERSION]}, schema=parameters_schema
    )


@dataclass(frozen=True)
class Panel:
    """What the regressions take from an ancestry's LD score panel."""

    n_snps: int
    """The panel's SNPs, the axis the jackknife blocks are fixed on."""
    m_snps: int
    """M, the number of SNPs the LD scores stand for."""


@dataclass(frozen=True)
class Study:
    """A munged study as arrays, sorted by `snp`."""

    snp: np.ndarray
    z: np.ndarray
    sample_size: np.ndarray
    ld_score: np.ndarray

    @classmethod
    def read(cls, munged: str, ancestry: str, study_id: str, scratch: Path) -> Study:
        """Read a study from the `munged` folder, through `scratch` when it is remote."""
        scratch.mkdir(parents=True, exist_ok=True)
        local = fetch(f'{munged}/{ancestry}/{study_id}.parquet', scratch / f'{ancestry}_{study_id}.parquet')
        frame = pl.read_parquet(local)
        if local.is_relative_to(scratch):
            local.unlink()
        return cls(
            frame['snp'].to_numpy(),
            frame['z'].to_numpy(),
            frame['sampleSize'].to_numpy(),
            frame['ldScore'].to_numpy(),
        )


def panel_blocks(position: np.ndarray, panel: Panel, options: PairsSettings) -> jackknife.GenomicBlocks:
    """The jackknife blocks of SNPs at panel rows `position`: `n_blocks` equal runs of the panel's SNPs."""
    return jackknife.GenomicBlocks(position, jackknife.separators(panel.n_snps, options.n_blocks))


def study_heritability(study: Study, panel: Panel, options: PairsSettings) -> regression.Heritability:
    """A study's heritability over its own SNPs, jackknifed over the blocks of the panel."""
    return regression.heritability(
        np.square(study.z),
        study.ld_score,
        study.ld_score,
        study.sample_size,
        panel.m_snps,
        twostep=options.twostep,
        blocks=panel_blocks(study.snp, panel, options),
    )


def heritability_row(fit: regression.Heritability) -> dict[str, Any]:
    """The columns of `heritability_schema` a fit fills."""
    return {
        'h2': fit.total,
        'h2StandardError': fit.total_se,
        'intercept': fit.intercept,
        'interceptStandardError': fit.intercept_se,
        'meanChiSquare': fit.mean_chisq,
        'lambdaGc': fit.lambda_gc,
        'h2DeleteValues': fit.total_delete_values.tolist(),
    }


def heritabilities(rows: pl.DataFrame) -> dict[tuple[str, str], regression.Heritability]:
    """The fits of the rows of a `heritability_schema` frame that have one."""
    return {
        (row['ldAncestry'], row['studyId']): regression.Heritability(
            total=row['h2'],
            total_se=row['h2StandardError'],
            intercept=row['intercept'],
            intercept_se=row['interceptStandardError'],
            total_delete_values=np.asarray(row['h2DeleteValues'], dtype=float),
            mean_chisq=row['meanChiSquare'],
            lambda_gc=row['lambdaGc'],
        )
        for row in rows.filter(pl.col('error').is_null()).iter_rows(named=True)
    }


def run_heritability(
    studies: list[tuple[str, str]], munged: str, panels: Mapping[str, Panel], options: PairsSettings, scratch: Path
) -> list[dict[str, Any]]:
    """Fit the heritability of each of `studies`, given as (ancestry, study).

    Args:
        studies: the studies to fit.
        munged: the munged studies, as `munge.munge_one` writes them.
        panels: each ancestry's panel.
        options: the regression's settings.
        scratch: a local directory for the fetched munged studies.

    Returns:
        One row of `heritability_schema` per study, without `isReused`; a fit that failed leaves
        its estimates null and says why in `error`.
    """
    rows = []
    for ancestry, study_id in studies:
        study = Study.read(munged, ancestry, study_id, scratch)
        row: dict[str, Any] = dict.fromkeys(heritability_schema)
        row.update(studyId=study_id, ldAncestry=ancestry, nSnps=len(study.snp))
        try:
            row.update(heritability_row(study_heritability(study, panels[ancestry], options)))
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            row['error'] = f'{type(error).__name__}: {error}'
        rows.append(row)
    return rows


@dataclass(frozen=True)
class Tile:
    """The pairs between two blocks of an ancestry's studies; on the diagonal, the pairs within one."""

    ancestry: str
    left: tuple[str, ...]
    right: tuple[str, ...]

    @property
    def diagonal(self) -> bool:
        return self.left == self.right

    def pairs(self) -> list[tuple[str, str]]:
        """The tile's pairs, each as `(lower id, higher id)`."""
        if self.diagonal:
            return [(a, b) for i, a in enumerate(self.left) for b in self.left[i + 1 :]]
        return [(min(a, b), max(a, b)) for a in self.left for b in self.right]


def tiles(studies: pl.DataFrame, size: int, reused: pl.DataFrame | None = None) -> list[Tile]:
    """The tiles of each ancestry's studies that cover every pair not reused, in blocks of `size` ids.

    Args:
        studies: `studyId` and `ldAncestry` of every study to correlate.
        size: studies per block.
        reused: `studyId` and `ldAncestry` of the studies whose pairs with each other are reused;
            their pairs with the other studies are still covered.

    Returns:
        The tiles, together covering each pair to compute once.
    """
    reused_keys = set() if reused is None else set(reused.select('ldAncestry', 'studyId').iter_rows())
    out = []
    for (ancestry,), group in studies.sort('ldAncestry').group_by('ldAncestry', maintain_order=True):
        ids = sorted(group['studyId'].unique())
        new = [i for i in ids if (ancestry, i) not in reused_keys]
        old = [i for i in ids if (ancestry, i) in reused_keys]
        new_blocks = [tuple(new[i : i + size]) for i in range(0, len(new), size)]
        old_blocks = [tuple(old[i : i + size]) for i in range(0, len(old), size)]
        out.extend(
            Tile(ancestry, new_blocks[i], new_blocks[j])
            for i in range(len(new_blocks))
            for j in range(i, len(new_blocks))
        )
        out.extend(Tile(ancestry, a, b) for a in new_blocks for b in old_blocks)
    return [tile for tile in out if tile.pairs()]


def shared(left: Study, right: Study) -> tuple[np.ndarray, np.ndarray]:
    """The positions in `left` and in `right` of the SNPs the two studies share, in genomic order."""
    _, i, j = np.intersect1d(left.snp, right.snp, assume_unique=True, return_indices=True)
    return i, j


def correlate(
    left: Study,
    right: Study,
    panel: Panel,
    options: PairsSettings,
    fits: tuple[regression.Heritability | None, regression.Heritability | None] | None = None,
) -> dict[str, Any]:
    """One pair's row of `genetic_correlation_schema`, without the identifiers.

    Args:
        left: the pair's first study.
        right: its second.
        panel: their ancestry's panel.
        options: the regression's settings.
        fits: the two studies' heritability fits, None for a study without one; required with
            `heritability: study`, and unused otherwise.
    """
    m = panel.m_snps
    i, j = shared(left, right)
    n_snps = len(i)
    if n_snps < options.min_overlap_snps:
        return _row('skipped', n_snps, m, skipReason=f'{n_snps} shared SNPs, fewer than {options.min_overlap_snps}')
    if n_snps < options.n_blocks:
        return _row(
            'skipped', n_snps, m, skipReason=f'{n_snps} shared SNPs, fewer than {options.n_blocks} jackknife blocks'
        )
    ld = left.ld_score[i]
    arrays = (left.z[i], right.z[j], left.sample_size[i], right.sample_size[j], ld, ld, m)
    try:
        if options.heritability == 'pair':
            result = ldsc.genetic_correlation(
                *arrays, n_blocks=options.n_blocks, twostep=options.twostep, intercept=options.intercept
            )
        else:
            if fits is None or fits[0] is None or fits[1] is None:
                return _row('error', n_snps, m, skipReason='a study of the pair has no heritability fit')
            result = ldsc.genetic_correlation_given_heritability(
                *arrays,
                fits[0],
                fits[1],
                panel_blocks(left.snp[i], panel, options),
                twostep=options.twostep,
                intercept=options.intercept,
            )
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        return _row('error', n_snps, m, skipReason=f'{type(error).__name__}: {error}')
    return _row(
        'success',
        n_snps,
        m,
        rg=result.rg,
        rgStandardError=result.rg_se,
        geneticCovariance=result.genetic_covariance,
        geneticCovarianceStandardError=result.genetic_covariance_se,
        intercept=result.intercept,
        interceptStandardError=result.intercept_se,
        leftH2=result.h2_1,
        leftH2StandardError=result.h2_1_se,
        rightH2=result.h2_2,
        rightH2StandardError=result.h2_2_se,
    )


def _row(status: str, n_snps: int, m: int, **values: Any) -> dict[str, Any]:
    if unknown := set(values) - set(genetic_correlation_schema):
        raise ValueError(f'not output columns: {sorted(unknown)}')
    row: dict[str, Any] = dict.fromkeys(genetic_correlation_schema)
    row.update(runStatus=status, nSnps=n_snps, mSnps=m, **values)
    return row


def run_tile(
    tile: Tile,
    munged: str,
    panels: Mapping[str, Panel],
    options: PairsSettings,
    scratch: Path,
    fits: Heritabilities | None = None,
) -> list[dict[str, Any]]:
    """Correlate every pair of a tile.

    Args:
        tile: the tile, from `tiles`.
        munged: the munged studies, as `munge.munge_one` writes them.
        panels: each ancestry's panel.
        options: the regression's settings.
        scratch: a local directory for the fetched munged studies.
        fits: the studies' heritability fits, from `heritabilities`; as for `correlate`.

    Returns:
        One row of `genetic_correlation_schema` per pair.
    """
    loaded = {
        study_id: Study.read(munged, tile.ancestry, study_id, scratch)
        for study_id in dict.fromkeys(tile.left + tile.right)
    }
    rows = []
    for left, right in tile.pairs():
        pair_fits = None if fits is None else (fits.get((tile.ancestry, left)), fits.get((tile.ancestry, right)))
        row = correlate(loaded[left], loaded[right], panels[tile.ancestry], options, pair_fits)
        row.update(leftStudyId=left, rightStudyId=right, ldAncestry=tile.ancestry)
        rows.append(row)
    return rows


def results(rows: list[dict[str, Any]]) -> pl.DataFrame:
    """Rows from `run_tile` as current pairs of the output dataset, with undefined estimates null."""
    return (
        pl
        .DataFrame(rows, schema=genetic_correlation_schema)
        .with_columns(pl.col(pl.Float64).fill_nan(None), pl.lit(False).alias('isDeprecated'))
        .sort(PAIR_KEY)
    )


def assemble(
    computed: pl.DataFrame,
    studies: pl.DataFrame,
    previous: pl.DataFrame | None,
    reused: pl.DataFrame | None,
) -> pl.DataFrame:
    """The output dataset: computed pairs, the previous run's reused pairs, and its other pairs deprecated.

    Args:
        computed: the pairs computed in this run, from `results`.
        studies: this run's munged study index: `studyId`, `ldAncestry`, `error` and `isUsable`.
        previous: the previous run's output, or None.
        reused: `studyId` and `ldAncestry` of the studies whose pairs with each other are copied
            from `previous`, or None.

    Returns:
        One row per pair, current pairs first in key order, then deprecated ones.
    """
    if previous is None:
        return computed
    current = computed
    if reused is not None and reused.height:
        keys = reused.select('ldAncestry', 'studyId')
        copied = (
            previous
            .filter(~pl.col('isDeprecated'))
            .join(keys.rename({'studyId': 'leftStudyId'}), on=['ldAncestry', 'leftStudyId'], how='semi')
            .join(keys.rename({'studyId': 'rightStudyId'}), on=['ldAncestry', 'rightStudyId'], how='semi')
        )
        current = pl.concat([computed, copied])
    status = studies.select(
        'ldAncestry',
        'studyId',
        pl
        .when(pl.col('isUsable'))
        .then(None)
        .when(pl.col('error').is_not_null())
        .then(pl.lit('could not be munged'))
        .otherwise(pl.lit('has too few panel SNPs'))
        .alias('unusable'),
        pl.lit(True).alias('known'),
    )

    def reason(side: str) -> pl.Expr:
        study = pl.col(f'{side}StudyId')
        return (
            pl
            .when(pl.col(f'_{side}_known').is_null())
            .then(pl.format('{} is no longer a representative study', study))
            .when(pl.col(f'_{side}_unusable').is_not_null())
            .then(pl.format('{} {}', study, f'_{side}_unusable'))
        )

    def side_status(side: str) -> pl.DataFrame:
        return status.rename({'studyId': f'{side}StudyId', 'unusable': f'_{side}_unusable', 'known': f'_{side}_known'})

    deprecated = (
        previous
        .join(current.select(PAIR_KEY), on=PAIR_KEY, how='anti')
        .join(side_status('left'), on=['ldAncestry', 'leftStudyId'], how='left')
        .join(side_status('right'), on=['ldAncestry', 'rightStudyId'], how='left')
        .with_columns(
            pl.lit(True).alias('isDeprecated'),
            pl.coalesce(
                'deprecationReason', pl.concat_str([reason('left'), reason('right')], separator='; ', ignore_nulls=True)
            ),
        )
        .select(list(genetic_correlation_schema))
    )
    return pl.concat([current.sort(PAIR_KEY), deprecated.sort(PAIR_KEY)])
