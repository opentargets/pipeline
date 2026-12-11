"""Each representative study's heritability, then the genetic correlation of every pair, as Spark tasks.

A heritability is fitted once per study, in tasks of a few studies; the pairs are computed in tiles.
With a previous run computed with the same parameters, the heritabilities and the pairs of studies
whose munged files were reused are copied from it, and the previous pairs no longer current are
kept as deprecated.
"""

from __future__ import annotations

import math
import tempfile
import time
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl
from loguru import logger

from pts.pyspark.common.session import Session
from pts.schemas.genetic_correlation import heritability_schema
from pts.transformers.genetic_correlation.pairs import (
    PAIR_KEY,
    Heritabilities,
    Panel,
    Tile,
    assemble,
    heritabilities,
    parameters,
    results,
    run_heritability,
    run_tile,
    tiles,
)
from pts.transformers.genetic_correlation.previous import previous_path
from pts.transformers.genetic_correlation.settings import PairsDestination, PairsSettings, PairsSource
from pts.transformers.utils.dataset import check_destinations_absent, list_parts, write_dataset

if TYPE_CHECKING:
    from pyspark import Broadcast, SparkContext

STUDY_KEY = ['ldAncestry', 'studyId']

_HERITABILITY_STUDIES = 10
"""Studies whose heritability one Spark task fits."""

_scratch = Path(tempfile.mkdtemp(prefix='genetic_correlation_'))
"""A Python worker's directory for the munged studies it fetches."""


def _heritability_task(
    studies: list[tuple[str, str]], munged: str, panels: dict[str, Panel], options: PairsSettings
) -> list[dict[str, Any]]:
    """Fit the heritability of a few studies on an executor."""
    return run_heritability(studies, munged, panels, options, _scratch)


def _pairs_task(
    tile: Tile,
    munged: str,
    panels: dict[str, Panel],
    options: PairsSettings,
    fits: Broadcast[Heritabilities] | None,
) -> list[dict[str, Any]]:
    """Correlate one tile on an executor, with the seconds it took on its first row."""
    start = time.monotonic()
    rows = run_tile(tile, munged, panels, options, _scratch, None if fits is None else fits.value)
    rows[0]['_seconds'] = time.monotonic() - start
    return rows


def _tile_size(studies: pl.DataFrame, largest: int, min_tiles: int) -> int:
    """The largest tile size up to `largest` that gives at least `min_tiles` tiles."""
    biggest_ancestry = int(studies.group_by('ldAncestry').len()['len'].max() or 1)
    # an ancestry of n studies in blocks of s has about (n / s)^2 / 2 tiles
    size = math.floor(biggest_ancestry / math.sqrt(2 * min_tiles))
    return max(1, min(largest, size))


def _read(path: str) -> pl.DataFrame:
    return pl.read_parquet(list_parts(path, '*.parquet'))


def _previous(
    sources: PairsSource, destinations: PairsDestination, studies: pl.DataFrame, options: PairsSettings
) -> tuple[pl.DataFrame | None, pl.DataFrame | None, pl.DataFrame | None]:
    """What a run takes from the previous one.

    A study is reused if it is usable, its munged file was reused, it was correlated in the
    previous run, and that run fitted its heritability with the same parameters.

    Returns:
        The previous run's pairs; the keys of the reused studies, whose pairs with each other are
        copied; and the heritability rows of those studies. All None without a previous run, the
        last two None when it used other parameters.
    """
    previous_output = previous_path(sources.previous_output, destinations.genetic_correlation)
    if previous_output is None:
        return None, None, None
    previous = _read(previous_output)
    previous_parameters = _read(str(previous_path(sources.previous_output, destinations.parameters)))
    if not previous_parameters.equals(parameters(options)):
        logger.warning('the previous run used other parameters: every heritability and pair is recomputed')
        return previous, None, None
    previous_studies = _read(str(previous_path(sources.previous_output, sources.studies)))
    previous_fits = _read(str(previous_path(sources.previous_output, destinations.heritability)))
    reused = (
        studies
        .filter(pl.col('isUsable'), pl.col('isReused'))
        .join(previous_studies.filter(pl.col('isUsable')), on=STUDY_KEY, how='semi')
        .join(previous_fits, on=STUDY_KEY, how='semi')
        .select(STUDY_KEY)
    )
    return previous, reused, previous_fits.join(reused, on=STUDY_KEY, how='semi')


def _heritability(
    context: SparkContext,
    studies: pl.DataFrame,
    reused: pl.DataFrame | None,
    munged: str,
    panels: dict[str, Panel],
    options: PairsSettings,
) -> pl.DataFrame:
    """The heritability of every one of `studies`: the `reused` rows, and a fit of each other study."""
    copied = pl.DataFrame(schema=heritability_schema) if reused is None else reused
    keys = list(studies.join(copied, on=STUDY_KEY, how='anti').select(STUDY_KEY).sort(STUDY_KEY).iter_rows())
    work = [keys[i : i + _HERITABILITY_STUDIES] for i in range(0, len(keys), _HERITABILITY_STUDIES)]
    rows: list[dict[str, Any]] = []
    if work:
        task = partial(_heritability_task, munged=munged, panels=panels, options=options)
        rows = context.parallelize(work, numSlices=len(work)).flatMap(task).collect()
    fitted = pl.DataFrame(rows, schema=heritability_schema).with_columns(pl.lit(False).alias('isReused'))
    return pl.concat([fitted, copied.with_columns(pl.lit(True).alias('isReused'))]).sort(STUDY_KEY)


def genetic_correlation_pairs(
    source: dict[str, str],
    destination: dict[str, str],
    settings: dict[str, Any],
    properties: dict[str, str],
) -> None:
    """Fit each usable munged study's heritability, and correlate every pair of them within an ancestry.

    Args:
        source: the `PairsSource` paths.
        destination: the `PairsDestination` paths.
        settings: the `PairsSettings`.
        properties: Spark properties.

    Raises:
        ValueError: if the current pairs are not every pair of the usable studies, once each.
    """
    sources = PairsSource.model_validate(source)
    destinations = PairsDestination.model_validate(destination)
    options = PairsSettings.model_validate(settings)
    check_destinations_absent([destinations.heritability, destinations.genetic_correlation, destinations.parameters])
    index = _read(sources.studies)
    studies = index.filter(pl.col('isUsable'))
    panels = {
        row['ldAncestry']: Panel(n_snps=row['nSnps'], m_snps=row['mSnps'])
        for row in _read(sources.panels).iter_rows(named=True)
    }
    previous, reused, reused_fits = _previous(sources, destinations, index, options)
    context = Session(app_name='genetic_correlation_pairs', properties=properties).spark.sparkContext

    start = time.monotonic()
    fits = _heritability(context, studies, reused_fits, sources.munged, panels, options)
    failed = fits.filter(pl.col('error').is_not_null())
    logger.info(
        f'heritability of {fits.height} studies: {fits.height - fits["isReused"].sum()} fitted, '
        f'{fits["isReused"].sum()} copied, {failed.height} failed, in {time.monotonic() - start:.0f} s'
    )
    if failed.height:
        logger.warning(f'no heritability fit for {failed["studyId"].to_list()}')

    size = _tile_size(studies, options.tile_studies, options.min_tiles)
    work = tiles(studies, size, reused)
    n_pairs = sum(len(tile.pairs()) for tile in work)
    n_reused = 0 if reused is None else reused.height
    logger.info(
        f'{studies.height} studies ({n_reused} reused): computing {n_pairs} pairs in {len(work)} tiles of up '
        f'to {size} studies a side, heritability by {options.heritability}'
    )
    rows: list[dict[str, Any]] = []
    if work:
        broadcast = context.broadcast(heritabilities(fits)) if options.heritability == 'study' else None
        task = partial(_pairs_task, munged=sources.munged, panels=panels, options=options, fits=broadcast)
        rows = context.parallelize(work, numSlices=len(work)).flatMap(task).collect()
    seconds = sum(row.pop('_seconds', 0.0) for row in rows)
    computed = results(rows)
    output = assemble(computed, index, previous, reused)

    current = output.filter(~pl.col('isDeprecated'))
    expected = sum(n * (n - 1) // 2 for n in studies.group_by('ldAncestry').len()['len'])
    if current.height != expected or current.select(PAIR_KEY).is_duplicated().any():
        raise ValueError(f'{current.height} current pairs, but {studies.height} studies have {expected} pairs')
    logger.info(
        f'{current.height} current pairs ({computed.height} computed, {current.height - computed.height} '
        f'copied), {output.height - current.height} deprecated; computed: '
        f'{dict(computed.group_by("runStatus").len().iter_rows())}, {seconds / 3600:.2f} task hours, '
        f'{seconds / max(computed.height, 1):.2f} s per pair'
    )
    write_dataset(fits, destinations.heritability)
    write_dataset(output, destinations.genetic_correlation)
    write_dataset(parameters(options), destinations.parameters)
