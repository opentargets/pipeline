"""Candidate genes from the UniProt, HPA and GO surface calls of the target dataset."""

from __future__ import annotations

import polars as pl
import pytest

from pts.transformers.surfaceome import candidates as c

SLTERMS = pl.DataFrame(
    {
        'Name': ['Cell membrane', 'Apical cell membrane', 'Nucleus', 'Cell surface'],
        'Subcellular location ID': ['SL-0039', 'SL-0020', 'SL-0191', 'SL-0310'],
        'Category': ['Cellular component'] * 4,
        'Is part of': [None, None, None, None],
        'Is a': [None, 'SL-0039; Cell membrane', None, None],
    },
    schema=dict.fromkeys(['Name', 'Subcellular location ID', 'Category', 'Is part of', 'Is a'], pl.String),
)

LOC = pl.Struct({
    'location': pl.String,
    'source': pl.String,
    'termSL': pl.String,
    'labelSL': pl.String,
    'targetModifier': pl.String,
})
GO = pl.Struct({
    'id': pl.String,
    'source': pl.String,
    'evidence': pl.String,
    'aspect': pl.String,
    'geneProduct': pl.String,
    'ecoId': pl.String,
})
LABEL = pl.Struct({'label': pl.String, 'source': pl.String})
PROTEIN = pl.Struct({'id': pl.String, 'source': pl.String})


def _loc(location: str, source: str, term: str, modifier: str | None = None) -> dict:
    return {'location': location, 'source': source, 'termSL': term, 'labelSL': None, 'targetModifier': modifier}


def _go(term: str, aspect: str, product: str) -> dict:
    return {'id': term, 'source': 'GO_REF', 'evidence': 'IEA', 'aspect': aspect, 'geneProduct': product, 'ecoId': None}


def _targets() -> pl.DataFrame:
    rows = [
        {
            'id': 'ENSG01',
            'approvedSymbol': 'AAA',
            'symbolSynonyms': [{'label': 'AAA1', 'source': 'HGNC'}, {'label': 'AAA', 'source': 'uniprot'}],
            'obsoleteSymbols': [{'label': 'OLD1', 'source': 'HGNC'}],
            'proteinIds': [{'id': 'P00001', 'source': 'uniprot_swissprot'}, {'id': 'X1', 'source': 'uniprot_trembl'}],
            'functionDescriptions': ['A receptor.'],
            'subcellularLocations': [
                _loc('Apical cell membrane', 'uniprot', 'SL-0020', 'Isoform 2'),
                _loc('Nucleus', 'uniprot', 'SL-0191'),
            ],
            'go': [_go('GO:0005634', 'C', 'P00001')],
        },
        {
            'id': 'ENSG02',
            'approvedSymbol': 'BBB',
            'symbolSynonyms': [],
            'obsoleteSymbols': [],
            'proteinIds': [{'id': 'P00002', 'source': 'uniprot_swissprot'}],
            'functionDescriptions': None,
            'subcellularLocations': [_loc('Plasma membrane', 'HPA_additional', 'SL-0039')],
            'go': [_go('GO:0009986', 'C', 'P00002-3'), _go('GO:0009986', 'F', 'P00002')],
        },
        {
            'id': 'ENSG03',
            'approvedSymbol': 'CCC',
            'symbolSynonyms': [],
            'obsoleteSymbols': [],
            'proteinIds': None,
            'functionDescriptions': None,
            'subcellularLocations': [_loc('Plasma membrane', 'HPA_extracellular_location', 'SL-0039')],
            'go': [_go('GO:0005634', 'C', 'P00003')],
        },
    ]
    return pl.DataFrame(
        rows,
        schema={
            'id': pl.String,
            'approvedSymbol': pl.String,
            'symbolSynonyms': pl.List(LABEL),
            'obsoleteSymbols': pl.List(LABEL),
            'proteinIds': pl.List(PROTEIN),
            'functionDescriptions': pl.List(pl.String),
            'subcellularLocations': pl.List(LOC),
            'go': pl.List(GO),
        },
    )


def test_the_packaged_terms_name_the_uniprot_roots_hpa_sources_and_go_terms() -> None:
    terms = c.load_surface_terms()

    assert terms['uniprot_roots'] == ['Cell membrane', 'Cell surface']
    assert terms['hpa_sources'] == ['HPA_main', 'HPA_additional']
    assert set(terms['go_terms']) == {'GO:0005886', 'GO:0009986', 'GO:0009897'}


def test_surface_sl_terms_take_the_root_and_its_children() -> None:
    assert c.surface_sl_terms(SLTERMS, 'Cell membrane') == ['SL-0020', 'SL-0039']


def test_surface_sl_terms_refuse_an_unknown_root() -> None:
    with pytest.raises(ValueError, match='names no term'):
        c.surface_sl_terms(SLTERMS, 'Nowhere')


def test_candidates_keep_targets_with_a_surface_call_and_their_isoforms() -> None:
    out = c.candidates(_targets(), SLTERMS)

    assert out['targetId'].to_list() == ['ENSG01', 'ENSG02']
    first, second = out.to_dicts()
    assert first['symbols'] == ['AAA1', 'OLD1']
    assert first['uniprotIds'] == ['P00001']
    assert first['sources'] == ['uniprot']
    assert first['surfaceCalls'] == [{'source': 'uniprot', 'isoform': 'Isoform 2', 'location': 'Apical cell membrane'}]
    assert second['sources'] == ['go', 'hpa']
    assert second['surfaceCalls'] == [
        {'source': 'go', 'isoform': 'P00002-3', 'location': 'cell surface'},
        {'source': 'hpa', 'isoform': None, 'location': 'Plasma membrane'},
    ]


def test_candidates_ignore_hpa_extracellular_and_non_component_go() -> None:
    out = c.candidates(_targets(), SLTERMS)

    assert 'ENSG03' not in out['targetId'].to_list()
    go_rows = [call for call in out.row(1, named=True)['surfaceCalls'] if call['source'] == 'go']
    assert len(go_rows) == 1


def test_candidates_do_not_depend_on_row_order() -> None:
    targets = _targets()

    assert c.candidates(targets.reverse(), SLTERMS).equals(c.candidates(targets, SLTERMS))


def test_candidates_can_keep_every_target_for_the_evaluation() -> None:
    out = c.candidates(_targets(), SLTERMS, all_targets=True)

    assert out['targetId'].to_list() == ['ENSG01', 'ENSG02', 'ENSG03']
    assert out.filter(pl.col('targetId') == 'ENSG03')['surfaceCalls'].to_list() == [None]


def test_candidates_carry_every_uniprot_location_inside_the_cell_included() -> None:
    out = c.candidates(_targets(), SLTERMS)

    first, second = out.to_dicts()
    assert first['uniprotLocations'] == [
        {'source': 'uniprot', 'isoform': None, 'location': 'Nucleus'},
        {'source': 'uniprot', 'isoform': 'Isoform 2', 'location': 'Apical cell membrane'},
    ]
    assert second['uniprotLocations'] is None


def test_a_uniprot_cell_surface_location_counts() -> None:
    targets = _targets()
    row = targets.filter(pl.col('id') == 'ENSG03').with_columns(
        id=pl.lit('ENSG04'),
        subcellularLocations=pl.lit([_loc('Cell surface', 'uniprot', 'SL-0310')], dtype=pl.List(LOC)),
    )
    out = c.candidates(pl.concat([targets, row]), SLTERMS)

    fourth = out.filter(pl.col('targetId') == 'ENSG04').to_dicts()
    assert fourth[0]['sources'] == ['uniprot']
    assert fourth[0]['surfaceCalls'] == [{'source': 'uniprot', 'isoform': None, 'location': 'Cell surface'}]
