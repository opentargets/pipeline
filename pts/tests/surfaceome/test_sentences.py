"""Keyword filter, prioritisation and cap of each gene's sentences."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from pts.transformers.surfaceome import keywords as kw
from pts.transformers.surfaceome import sentences as s

if TYPE_CHECKING:
    from pathlib import Path

FLOW = 'GENE1 was detected by flow cytometry on the surface of intact cells.'
IHC = 'GENE1 showed membranous staining by immunohistochemistry in the tumour.'
SHED = 'The soluble form of GENE1 released by shedding was measured in serum.'
PLAIN = 'GENE1 was cloned from a cDNA library in 1999.'

SCHEMA = {
    'pmid': pl.String,
    'pmcid': pl.String,
    'section': pl.String,
    'year': pl.Int32,
    'type': pl.String,
    'mappedId': pl.String,
    'label': pl.String,
    'text': pl.String,
    'isValid': pl.Boolean,
}


def _row(pmid: str | None, text: str, section: str = 'results', year: int | None = 2020, **kw_: object) -> dict:
    row = {
        'pmid': pmid,
        'pmcid': None if pmid else 'PMC1',
        'section': section,
        'year': year,
        'type': 'GP',
        'mappedId': 'ENSG1',
        'label': 'GENE1',
        'text': text,
        'isValid': True,
    }
    return {**row, **kw_}


def _match(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=SCHEMA)


def test_keep_sentences_needs_a_valid_candidate_gene_match_and_a_keyword() -> None:
    match = _match([
        _row('1', FLOW),
        _row('2', PLAIN),
        _row('3', IHC, isValid=False),
        _row('4', IHC, type='CD'),
        _row('5', IHC, mappedId='ENSG9'),
    ])

    kept = s.keep_sentences(match, ['ENSG1'], kw.load_keywords())

    assert kept['pub'].to_list() == ['1']
    assert kept.columns == s.ROW_COLUMNS
    assert kept.row(0, named=True)['score'] == 3.0


def test_keep_sentences_scores_by_the_best_category_weight() -> None:
    kept = s.keep_sentences(_match([_row('1', SHED)]), ['ENSG1'], kw.load_keywords())

    assert kept.row(0, named=True)['categories'] == ['shedding']
    assert kept.row(0, named=True)['score'] == 1.0


def test_each_category_has_its_own_paper_budget() -> None:
    rows = [_row(str(i), f'{IHC} Variant {i}.', year=2000 + i) for i in range(6)] + [_row('9', SHED)]
    kept = s.keep_sentences(_match(rows), ['ENSG1'], kw.load_keywords())

    picked = s.select_sentences(kept, papers_per_category=5)

    assert picked['doc'].to_list() == ['pmid5', 'pmid4', 'pmid3', 'pmid2', 'pmid1', 'pmid9']
    assert picked['category'].to_list() == ['ihc'] * 5 + ['shedding']


def test_select_caps_sentences_per_publication() -> None:
    rows = [_row('1', f'{IHC} Variant {i}.') for i in range(5)]
    kept = s.keep_sentences(_match(rows), ['ENSG1'], kw.load_keywords())

    assert s.select_sentences(kept, per_pub=3).height == 3


def test_select_ranks_by_their_section_weight_then_newer_year() -> None:
    rows = [
        _row('1', IHC + ' A.', section='methods', year=2024),
        _row('2', IHC + ' B.', section='abstract', year=2001),
        _row('3', IHC + ' C.', section='abstract', year=2019),
        _row('4', IHC + ' D.', section='figure', year=None),
    ]
    kept = s.keep_sentences(_match(rows), ['ENSG1'], kw.load_keywords())

    picked = s.select_sentences(kept)

    assert picked['doc'].to_list() == ['pmid4', 'pmid1', 'pmid3', 'pmid2']
    assert picked['cscore'].to_list() == [4.0, 3.0, 1.5, 1.5]


def test_title_and_abstract_take_their_default_weight() -> None:
    rows = [
        _row('1', IHC + ' A.', section='title', year=2024),
        _row('2', IHC + ' B.', section='results', year=2001),
        _row('3', IHC + ' C.', section='abstract', year=2020),
    ]
    kept = s.keep_sentences(_match(rows), ['ENSG1'], kw.load_keywords())

    assert s.select_sentences(kept)['doc'].to_list() == ['pmid2', 'pmid1', 'pmid3']


def test_a_repeated_text_keeps_one_row() -> None:
    rows = [_row('1', FLOW, section='methods'), _row('2', FLOW, section='abstract')]
    kept = s.keep_sentences(_match(rows), ['ENSG1'], kw.load_keywords())

    picked = s.select_sentences(kept)

    assert picked['doc'].to_list() == ['pmid1']


def test_a_sentence_kept_for_two_categories_is_sent_once() -> None:
    text = 'GENE1, a transmembrane protein, showed membranous staining by immunohistochemistry.'
    kept = s.keep_sentences(_match([_row('1', text)]), ['ENSG1'], kw.load_keywords())

    picked = s.select_sentences(kept)

    assert kept['category'].to_list() == ['ihc', 'topology']
    assert picked['category'].to_list() == ['ihc']


def test_a_topology_sentence_needs_no_gate() -> None:
    text = 'GENE1 is a single-pass transmembrane protein with a signal peptide.'

    kept = s.keep_sentences(_match([_row('1', text)]), ['ENSG1'], kw.load_keywords())

    assert kept['categories'].to_list() == [['topology']]


def test_a_sentence_without_pubmed_or_pmc_id_is_left_out() -> None:
    kept = s.keep_sentences(_match([_row(None, FLOW, pmcid=None)]), ['ENSG1'], kw.load_keywords())

    assert kept.height == 0


def test_a_sentence_without_pmid_is_keyed_by_its_pmc_id() -> None:
    kept = s.keep_sentences(_match([_row(None, FLOW)]), ['ENSG1'], kw.load_keywords())

    assert s.select_sentences(kept)['doc'].to_list() == ['pmc1']


def test_selection_does_not_depend_on_row_order() -> None:
    rows = [_row(str(i), f'{IHC} Variant {i}.', year=2000 + i) for i in range(10)]
    keywords = kw.load_keywords()

    forward = s.select_sentences(s.keep_sentences(_match(rows), ['ENSG1'], keywords), papers_per_category=4)
    backward = s.select_sentences(s.keep_sentences(_match(rows[::-1]), ['ENSG1'], keywords), papers_per_category=4)

    assert forward.equals(backward)


def test_the_content_key_ignores_sentence_order() -> None:
    a = [{'doc': 'pmid1', 'sha256': 'x'}, {'doc': 'pmid2', 'sha256': 'y'}]

    assert s.content_key('ENSG1', a) == s.content_key('ENSG1', a[::-1])
    assert s.content_key('ENSG1', a).startswith('ENSG1|')
    assert s.content_key('ENSG1', a) != s.content_key('ENSG1', a[:1])


def test_europe_pmc_section_labels_map_onto_their_section_names() -> None:
    rows = [
        _row('1', IHC + ' A.', section='intro'),
        _row('3', IHC + ' C.', section='figure'),
        _row('4', IHC + ' D.', section='concl'),
    ]
    kept = s.keep_sentences(_match(rows), ['ENSG1'], kw.load_keywords())

    picked = s.select_sentences(kept)

    assert picked['doc'].to_list() == ['pmid3', 'pmid4', 'pmid1']
    assert picked['cscore'].to_list() == [4.0, 1.5, 1.25]


def test_a_preprint_id_is_not_a_pubmed_id() -> None:
    match = _match([_row('PPR123', FLOW), _row('PPR456', IHC, pmcid='PMC7')])

    picked = s.select_sentences(s.keep_sentences(match, ['ENSG1'], kw.load_keywords()))

    assert picked['doc'].to_list() == ['pmc7']
    assert picked['pmid'].to_list() == [None]


def test_a_sentence_counts_for_a_category_only_if_its_paper_passes_the_gate() -> None:
    lone = 'GENE1 levels were measured by LC-MS/MS.'
    rows = [
        _row('1', lone),
        _row('2', lone),
        _row('2', 'A surfaceome screen of tumour cells.', mappedId='ENSG9'),
    ]

    kept = s.keep_sentences(_match(rows), ['ENSG1'], kw.load_keywords())

    assert kept['pub'].to_list() == ['2']
    assert kept['categories'].to_list() == [['mass_spec_surfaceome']]


def test_the_gate_reads_every_sentence_of_the_paper_whatever_it_tagged() -> None:
    rows = [_row('1', 'GENE1 levels were measured by LC-MS/MS.'), _row('1', 'Cell surface proteomics.', type='DS')]

    kept = s.keep_sentences(_match(rows), ['ENSG1'], kw.load_keywords())

    assert kept['pub'].to_list() == ['1']


def test_our_intracellular_category_has_no_gate() -> None:
    kept = s.keep_sentences(
        _match([_row('1', 'GENE1 was retained in the ER of HeLa cells.')]), ['ENSG1'], kw.load_keywords()
    )

    assert kept['categories'].to_list() == [['intracellular']]


def test_a_paper_split_across_match_files_passes_its_gate(tmp_path: Path) -> None:
    match = tmp_path / 'match'
    match.mkdir()
    _match([_row('2', 'GENE1 levels were measured by LC-MS/MS.')]).write_parquet(match / 'part-0.parquet')
    screen = 'A surfaceome screen of tumour cells.'
    _match([_row('2', screen, mappedId='ENSG9')]).write_parquet(match / 'part-1.parquet')
    _match([_row('3', screen, mappedId='ENSG9')]).write_parquet(match / 'part-2.parquet')

    kept_dir = s.sentence_pass(str(match), ['ENSG1'], kw.load_keywords(), workers=2, scratch=tmp_path / 'scratch')
    kept = pl.read_parquet(kept_dir / '*.parquet')

    assert kept['pub'].to_list() == ['2']
    assert kept['categories'].to_list() == [['mass_spec_surfaceome']]


ATLAS = 'A pan-cancer analysis of surface protein expression in tumours.'


def _with_atlas_paper(papers: int) -> list[dict]:
    rows = [_row(str(i), f'{IHC} Variant {i}.') for i in range(1, papers)]
    return [*rows, _row('99', IHC, section='figure'), _row('99', ATLAS, section='title', mappedId='ENSG9')]


def test_a_gene_with_many_papers_loses_atlas_and_drug_review_titles() -> None:
    kept = s.keep_sentences(_match(_with_atlas_paper(50)), ['ENSG1'], kw.load_keywords())

    picked = s.select_sentences(kept)

    assert kept.filter(pl.col('pub') == '99')['title_drop'].all()
    assert '99' not in picked['pub'].to_list()


def test_a_gene_with_few_papers_keeps_them() -> None:
    kept = s.keep_sentences(_match(_with_atlas_paper(49)), ['ENSG1'], kw.load_keywords())

    assert s.select_sentences(kept)['pub'].to_list()[0] == '99'
