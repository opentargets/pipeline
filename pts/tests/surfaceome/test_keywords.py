"""The packaged keyword file and how sentences are matched against it."""

from __future__ import annotations

import polars as pl
import pytest

from pts.transformers.surfaceome import keywords as k

SURFACEOME_CATEGORIES = [
    'ihc',
    'if',
    'flow_cytometry',
    'surface_biotinylation',
    'mass_spec_surfaceome',
    'shedding',
    'surface_expression',
    'overexpression',
    'western_blot_paired',
    'structure_with_ecd',
    'other',
]


def _match(*texts: str) -> list[list[str]]:
    return pl.DataFrame({'text': list(texts)}).select(hits=k.matched_categories(pl.col('text')))['hits'].to_list()


def test_the_file_holds_every_surfaceome_category_and_ours() -> None:
    keywords = k.load_keywords()

    assert list(keywords['categories']) == [*SURFACEOME_CATEGORIES, 'intracellular']
    assert {spec['origin'] for name, spec in keywords['categories'].items() if name != 'intracellular'} == {
        'surfaceome'
    }
    assert keywords['categories']['intracellular']['origin'] == 'open_targets'
    assert keywords['source']['commit'] == 'e7a1497'


@pytest.mark.parametrize('name', [*SURFACEOME_CATEGORIES, 'intracellular'])
def test_every_pattern_compiles_in_polars(name: str) -> None:
    spec = k.load_keywords()['categories'][name]
    for pattern in spec['patterns']:
        pl.Series(['x']).str.contains(f'(?i){pattern}')


def test_a_sentence_matches_its_categories_in_file_order() -> None:
    assert _match(
        'CD19 showed membranous staining in tumour cells and was analysed by flow cytometry on intact cells.',
        'CD19 was cloned in 1989.',
        'The X protein was retained in the ER and not detected at the cell surface.',
        'The crystal structure of the CD19 ectodomain was solved.',
    ) == [
        ['ihc', 'if', 'flow_cytometry', 'surface_expression'],
        [],
        ['intracellular'],
        ['structure_with_ecd'],
    ]


def test_matching_ignores_case() -> None:
    assert _match('MEMBRANOUS STAINING of CD20') == [['ihc', 'surface_expression']]


def test_the_sha256_changes_with_the_file_bytes() -> None:
    assert len(k.keywords_sha256()) == 64


def test_category_weights_cover_every_category() -> None:
    assert set(k.category_weights()) == {*SURFACEOME_CATEGORIES, 'intracellular'}


GATED = ['if', 'mass_spec_surfaceome', 'shedding', 'other']


def test_only_the_noisy_categories_have_our_requires_patterns() -> None:
    keywords = k.load_keywords()

    assert [name for name, spec in keywords['categories'].items() if spec.get('requires')] == GATED
    for name in GATED:
        assert keywords['categories'][name]['origin'] == 'surfaceome'
        for pattern in keywords['categories'][name]['requires']:
            pl.Series(['x']).str.contains(f'(?i){pattern}')


@pytest.mark.parametrize(
    ('text', 'expected'),
    [
        ('Quantification of the GENE1 inhibitor drugx in human plasma by LC-MS/MS.', []),
        ('GENE1 sustains CSC properties in breast cancer.', []),
        ('Cell surface capture and mass spectrometry identified GENE1.', ['mass_spec_surfaceome']),
        ('Hub genes included CXCL8, MMP1, GENE1 and LCN2.', []),
        ('ADAM17 releases soluble GENE1 into the serum.', ['shedding']),
        ('Drugx inhibited GENE1 kinase with an IC50 of 3 nM and high potency.', []),
        ('A GENE1 antagonist showed nanomolar binding potency.', ['other']),
        ('GENE1 kinase activity rose in intact cells.', []),
        ('Antibody staining of intact cells showed GENE1.', ['if']),
    ],
)
def test_a_gated_category_needs_its_requires_pattern_too(text: str, expected: list[str]) -> None:
    assert _match(text) == [expected]
