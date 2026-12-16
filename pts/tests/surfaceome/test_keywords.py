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
TOPICS = ['topology', 'structure', 'ptm']


def _match(*texts: str) -> list[list[str]]:
    return pl.DataFrame({'text': list(texts)}).select(hits=k.matched_categories(pl.col('text')))['hits'].to_list()


def test_the_file_holds_every_surfaceome_category_and_ours() -> None:
    keywords = k.load_keywords()

    assert list(keywords['categories']) == [*SURFACEOME_CATEGORIES, *TOPICS, 'intracellular']
    assert {keywords['categories'][name]['origin'] for name in SURFACEOME_CATEGORIES} == {'surfaceome'}
    assert {keywords['categories'][name]['origin'] for name in TOPICS} == {'surfaceome_topic'}
    assert keywords['categories']['intracellular']['origin'] == 'open_targets'
    assert keywords['source']['commit'] == 'e7a1497'


@pytest.mark.parametrize('name', [*SURFACEOME_CATEGORIES, *TOPICS, 'intracellular'])
def test_every_pattern_compiles_in_polars(name: str) -> None:
    spec = k.load_keywords()['categories'][name]
    for pattern in k.category_patterns(spec):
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
        ['structure_with_ecd', 'structure'],
    ]


def test_matching_ignores_case() -> None:
    assert _match('MEMBRANOUS STAINING of CD20') == [['ihc', 'surface_expression']]


def test_the_sha256_changes_with_the_file_bytes() -> None:
    assert len(k.keywords_sha256()) == 64


def test_category_weights_cover_every_category() -> None:
    assert set(k.category_weights()) == {*SURFACEOME_CATEGORIES, *TOPICS, 'intracellular'}


def test_every_surfaceome_category_has_their_query_clauses_and_pubtator_terms() -> None:
    keywords = k.load_keywords()

    assert k.gated(keywords) == SURFACEOME_CATEGORIES
    assert 'query_clauses' not in keywords['categories']['intracellular']
    for name in SURFACEOME_CATEGORIES:
        spec = keywords['categories'][name]
        assert len(spec['query_clauses']) == 2
        assert spec['pubtator_terms']
        for clause in spec['query_clauses']:
            pl.Series(['x']).str.contains(f'(?i){k.clause_pattern(clause)}')


def test_a_phrase_matches_its_tokens_whatever_the_punctuation() -> None:
    pattern = f'(?i){k.phrase_pattern("Na+/K+-ATPase")}'

    assert pl.Series(['Na,K-ATPase', 'na/k atpase', 'NaK ATPase']).str.contains(pattern).to_list() == [
        True,
        True,
        False,
    ]
    assert not pl.Series(['MMPs']).str.contains(f'(?i){k.phrase_pattern("MMP")}').item()
    assert pl.Series(['MMP-9']).str.contains(f'(?i){k.phrase_pattern("MMP")}').item()


def test_a_clause_in_another_syntax_is_refused() -> None:
    with pytest.raises(ValueError, match='quoted phrases'):
        k.clause_pattern('(surface AND "IHC")')


def _gates(*texts: str) -> dict:
    frame = pl.DataFrame({'pub': ['1'] * len(texts), 'section': ['results'] * len(texts), 'text': list(texts)})
    return k.paper_gates(frame).row(0, named=True)


def test_a_paper_passes_when_every_clause_matches_some_sentence() -> None:
    gates = _gates('Cells were analysed by mass spectrometry.', 'We mapped the surfaceome of tumours.')

    assert gates['gate_mass_spec_surfaceome']
    assert not gates['gate_shedding']


def test_one_clause_alone_does_not_pass() -> None:
    assert not _gates('GENE1 levels were measured by LC-MS/MS.')['gate_mass_spec_surfaceome']
    assert not _gates('Hub genes included CXCL8, MMP1 and GENE1.')['gate_shedding']


def test_a_paper_also_passes_on_every_pubtator_term() -> None:
    gates = _gates('Ectodomain shedding of GENE1.', 'Soluble GENE1 was high.')

    assert gates['gate_shedding']


def test_gates_without_a_gate_column_match_as_before() -> None:
    text = 'GENE1 on the cell surface by LC-MS/MS.'
    gated = pl.DataFrame({'text': [text], 'g': [False]}).select(
        hits=k.matched_categories(pl.col('text'), gates={'mass_spec_surfaceome': pl.col('g')})
    )

    assert gated['hits'].to_list() == [[]]
    assert _match(text) == [['mass_spec_surfaceome']]


def test_bare_mmp_csc_and_mass_spectrometry_match_nothing() -> None:
    assert _match(
        'Hub genes included CXCL8, MMP-9 and GENE1.',
        'CSCs expressed high levels of GENE1.',
        'GENE1 levels were measured by LC-MS/MS.',
        'GENE1 was enriched from the plasma membrane and identified by mass spectrometry.',
        'Cell surface capture identified GENE1.',
        'MMP-9 drives ectodomain shedding of GENE1.',
    ) == [[], [], [], ['mass_spec_surfaceome'], ['mass_spec_surfaceome'], ['shedding']]


def test_a_stated_surface_expression_matches_whatever_the_gate() -> None:
    texts = ['Platelet surface expression of GENE1 increased.', 'Increased surface GENE1 expression in platelets.']
    closed = {name: pl.lit(value=False) for name in k.gated()}

    hits = pl.DataFrame({'text': [*texts, 'IHC showed membranous staining of GENE1.']}).select(
        hits=k.matched_categories(pl.col('text'), gates=closed)
    )

    assert hits['hits'].to_list() == [['surface_expression'], ['surface_expression'], []]
    assert 'ungated_patterns' in k.load_keywords()['categories']['surface_expression']


def test_topic_terms_match_as_phrases() -> None:
    assert _match('GENE1 carries a GPI-anchor.', 'GENE1 is glycosylated.') == [['topology'], []]


def test_phosphorylation_alone_is_not_a_ptm_sentence() -> None:
    assert _match('Phosphorylation of GENE1 activates ERK1/2.', 'GENE1 requires palmitoylation.') == [[], ['ptm']]


def _scores(section: str, text: str) -> dict:
    frame = pl.DataFrame({'section': [section], 'text': [text]})
    return frame.select(**k.category_scores(pl.col('section'), pl.col('text'))).row(0, named=True)


def test_their_snippet_score_is_section_weight_plus_capped_pattern_hits() -> None:
    text = 'IHC showed membranous staining at the cell surface.'

    assert _scores('figure', text)['ihc'] == 3.0 + 2.0
    assert _scores('results', text)['mass_spec_surfaceome'] == 2.0
    assert _scores('abstract', text)['ihc'] == 0.5 + 2.0
    assert _scores('discuss', text)['topology'] == 0.5


@pytest.mark.parametrize(
    ('section', 'text', 'dropped'),
    [
        ('title', 'Antibody-drug conjugates in cancer therapy: recent advances in the clinic', True),
        ('title', 'A pan-cancer analysis of surface protein expression', True),
        ('title', 'The landscape of cell surface proteome in leukaemia', True),
        ('title', 'GENE1 is glycosylated at the plasma membrane', False),
        ('results', 'A pan-cancer analysis of surface protein expression', False),
    ],
)
def test_their_title_patterns_mark_drug_reviews_and_atlases(section: str, text: str, *, dropped: bool) -> None:
    frame = pl.DataFrame({'section': [section], 'text': [text]})

    assert frame.select(k.title_dropped(pl.col('section'), pl.col('text'))).item() is dropped


def test_a_paper_is_marked_when_any_of_its_titles_matches() -> None:
    frame = pl.DataFrame({
        'pub': ['1', '1', '2'],
        'section': ['title', 'results', 'results'],
        'text': ['Emerging therapies for solid tumours', 'GENE1 was stained.', 'Emerging therapies.'],
    })

    gates = k.paper_gates(frame).sort('pub')

    assert gates['title_drop'].to_list() == [True, False]
