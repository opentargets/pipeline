"""Candidate genes: the targets UniProt, HPA or GO already place at the cell surface.

The calls come from the target dataset of the input release, so a candidate's id can lag the release
being built by one release. Which locations and terms count is data (``data/surface_terms.json``):

* UniProt and HPA: a ``subcellularLocations`` row whose ``termSL`` is one of the ``uniprot_roots`` terms or
  below one in the UniProt location vocabulary. ``Cell membrane`` is the rule ``target_prioritisation`` uses
  for its membrane flag; ``Cell surface`` (SL-0310) is added because the vocabulary does not place it under
  ``Cell membrane``. HPA rows count only from ``hpa_sources``.
* GO: a cellular component annotation to one of ``go_terms``. The target dataset holds direct
  annotations only, so a descendant term not listed there does not count.
"""

from __future__ import annotations

import json
from importlib import resources
from typing import Any

import polars as pl

from pts.schemas.dataset.conform import without_enums
from pts.schemas.surfaceome import SURFACE_CALL
from pts.transformers.target_prioritisation import find_parent_child_cousins, search_terms

DATA_PACKAGE = 'pts.transformers.surfaceome.data'

TARGET_COLUMNS = [
    'id',
    'approvedSymbol',
    'symbolSynonyms',
    'obsoleteSymbols',
    'proteinIds',
    'functionDescriptions',
    'subcellularLocations',
    'go',
]
"""Columns read from the target dataset."""

UNIPROT_ISOFORM = r'^[A-Z0-9]+-\d+$'
"""A UniProt isoform accession, as a GO gene product names it."""


def load_surface_terms() -> dict[str, Any]:
    """The packaged surface terms: ``uniprot_roots``, ``hpa_sources`` and ``go_terms`` (id to label)."""
    return json.loads((resources.files(DATA_PACKAGE) / 'surface_terms.json').read_text(encoding='utf-8'))


def surface_sl_terms(uniprot_slterms: pl.DataFrame, root: str) -> list[str]:
    """The UniProt location terms at or below ``root``, sorted.

    Args:
        uniprot_slterms: The UniProt location vocabulary, as ``target_prioritisation`` reads it.
        root: The ``Name`` of the top term.

    Raises:
        ValueError: If ``root`` names no term of the vocabulary.
    """
    terms = search_terms(find_parent_child_cousins(uniprot_slterms), root)
    if not terms:
        raise ValueError(f'{root!r} names no term of the UniProt location vocabulary')
    return sorted(set(terms))


def location_calls(targets: pl.DataFrame, sl_terms: list[str], hpa_sources: list[str]) -> pl.DataFrame:
    """The UniProt and HPA surface calls: ``targetId`` and the ``SURFACE_CALL`` fields, one row per location."""
    source = pl.col('source')
    return (
        targets
        .select(targetId='id', loc='subcellularLocations')
        .explode('loc', empty_as_null=False, keep_nulls=False)
        .unnest('loc')
        .filter(pl.col('termSL').is_in(sl_terms) & ((source == 'uniprot') | source.is_in(hpa_sources)))
        .select(
            'targetId',
            source=pl.when(source == 'uniprot').then(pl.lit('uniprot')).otherwise(pl.lit('hpa')),
            isoform=pl.col('targetModifier'),
            location=pl.col('location'),
        )
    )


def uniprot_locations(targets: pl.DataFrame) -> pl.DataFrame:
    """Every UniProt location of each target, surface or not: ``targetId`` and ``uniprotLocations``.

    ``uniprotLocations`` is a distinct, sorted list of ``SURFACE_CALL`` with source ``uniprot``; the request
    shows it so the model can cite where UniProt places the protein, inside the cell included.
    """
    return (
        targets
        .select(targetId='id', loc='subcellularLocations')
        .explode('loc', empty_as_null=False, keep_nulls=False)
        .unnest('loc')
        .filter(pl.col('source') == 'uniprot')
        .select('targetId', source=pl.lit('uniprot'), isoform=pl.col('targetModifier'), location=pl.col('location'))
        .unique()
        .sort('targetId', 'isoform', 'location', nulls_last=False)
        .group_by('targetId', maintain_order=True)
        .agg(uniprotLocations=pl.struct('source', 'isoform', 'location'))
        .with_columns(pl.col('uniprotLocations').cast(pl.List(SURFACE_CALL)))
    )


def go_calls(targets: pl.DataFrame, go_terms: dict[str, str]) -> pl.DataFrame:
    """The GO surface calls: ``targetId`` and the ``SURFACE_CALL`` fields, one row per annotation.

    ``isoform`` is the annotation's gene product when that is a UniProt isoform accession.
    """
    return (
        targets
        .select(targetId='id', annotation='go')
        .explode('annotation', empty_as_null=False, keep_nulls=False)
        .unnest('annotation')
        .filter((pl.col('aspect') == 'C') & pl.col('id').is_in(list(go_terms)))
        .select(
            'targetId',
            source=pl.lit('go'),
            isoform=pl.when(pl.col('geneProduct').str.contains(UNIPROT_ISOFORM)).then(pl.col('geneProduct')),
            location=pl.col('id').replace_strict(go_terms, return_dtype=pl.String),
        )
    )


def candidates(
    targets: pl.DataFrame,
    uniprot_slterms: pl.DataFrame,
    terms: dict[str, Any] | None = None,
    all_targets: bool = False,
) -> pl.DataFrame:
    """One row per target that at least one source places at the cell surface.

    Args:
        targets: The target dataset, at least ``TARGET_COLUMNS``; Enums are read as strings.
        uniprot_slterms: The UniProt location vocabulary.
        terms: The surface terms, :py:func:`load_surface_terms` when ``None``.
        all_targets: Keep every target, with null ``sources`` and ``surfaceCalls`` when no source places it
            at the surface. The evaluation harness uses it for benchmark genes that are not candidates.

    Returns:
        pl.DataFrame: ``targetId``, ``approvedSymbol``, ``symbols`` (synonyms and obsolete symbols,
        sorted, without the approved symbol), ``uniprotIds`` (Swiss-Prot, sorted),
        ``functionDescriptions``, ``uniprotLocations`` (every UniProt location, distinct, sorted; null when
        none), ``sources`` (sorted) and ``surfaceCalls`` (distinct, sorted), sorted by ``targetId``.
    """
    terms = terms or load_surface_terms()
    targets = without_enums(targets.select(TARGET_COLUMNS))
    sl_terms = sorted({t for root in terms['uniprot_roots'] for t in surface_sl_terms(uniprot_slterms, root)})
    calls = (
        pl
        .concat([location_calls(targets, sl_terms, terms['hpa_sources']), go_calls(targets, terms['go_terms'])])
        .unique()
        .sort('targetId', 'source', 'isoform', 'location', nulls_last=False)
        .group_by('targetId', maintain_order=True)
        .agg(
            sources=pl.col('source').unique().sort(),
            surfaceCalls=pl.struct('source', 'isoform', 'location'),
        )
        .with_columns(pl.col('surfaceCalls').cast(pl.List(SURFACE_CALL)))
    )
    labels = targets.select(
        targetId='id',
        approvedSymbol='approvedSymbol',
        symbols=pl.concat_list(
            pl.col('symbolSynonyms').list.eval(pl.element().struct.field('label')),
            pl.col('obsoleteSymbols').list.eval(pl.element().struct.field('label')),
        ),
        uniprotIds=pl.col('proteinIds').list.eval(
            pl.element().filter(pl.element().struct.field('source') == 'uniprot_swissprot').struct.field('id')
        ),
        functionDescriptions='functionDescriptions',
    ).with_columns(
        symbols=pl.col('symbols').list.set_difference(pl.concat_list('approvedSymbol')).list.unique().list.sort(),
        uniprotIds=pl.col('uniprotIds').list.unique().list.sort(),
    )
    return (
        labels
        .join(calls, on='targetId', how='left' if all_targets else 'inner')
        .join(uniprot_locations(targets), on='targetId', how='left')
        .select(
            'targetId',
            'approvedSymbol',
            'symbols',
            'uniprotIds',
            'functionDescriptions',
            'uniprotLocations',
            'sources',
            'surfaceCalls',
        )
        .sort('targetId')
    )
