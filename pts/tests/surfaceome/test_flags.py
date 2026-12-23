"""The surface flag per target that target_prioritisation's isInMembrane is."""

from __future__ import annotations

import polars as pl

from pts.transformers.surfaceome.flags import surface_flags


def _calls(rows: list[tuple[str, str, str]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=['targetId', 'datasourceId', 'call'], orient='row')


def test_the_extraction_decides_when_it_has_a_call() -> None:
    calls = _calls([
        ('A', 'evidence_extraction', 'contextual'),
        ('A', 'uniprot', 'not_surface'),
        ('A', 'hpa', 'not_surface'),
    ])

    assert surface_flags(calls).rows() == [('A', 1)]


def test_otherwise_each_kind_of_evidence_votes_once() -> None:
    calls = _calls([
        # unclear extraction: databases 2 to 0 yes, experiments no, prediction yes, literature (deep dive) yes
        ('A', 'evidence_extraction', 'unclear'),
        ('A', 'uniprot', 'surface'),
        ('A', 'go', 'surface'),
        ('A', 'hpa', 'not_surface'),
        ('A', 'surfy', 'surface'),
        ('A', 'deliverome_deep_dive', 'surface'),
        ('A', 'deliverome_triage', 'not_surface'),
        # three Deliverome-free kinds would not outvote: one yes, one no is a tie
        ('B', 'uniprot', 'surface'),
        ('B', 'hpa', 'not_surface'),
        # a split kind does not vote: databases split, triage alone says no
        ('C', 'uniprot', 'surface'),
        ('C', 'go', 'not_surface'),
        ('C', 'deliverome_triage', 'not_surface'),
        # nothing settled
        ('D', 'uniprot', 'unclear'),
    ])

    assert surface_flags(calls).rows() == [('A', 1), ('B', None), ('C', 0), ('D', None)]


def test_the_deep_dive_comes_before_the_triage() -> None:
    calls = _calls([('A', 'deliverome_deep_dive', 'not_surface'), ('A', 'deliverome_triage', 'surface')])

    assert surface_flags(calls).rows() == [('A', 0)]
