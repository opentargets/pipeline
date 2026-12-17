"""Requests, tags, scope and carry-forward of the surfaceome staging step."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import polars as pl
import pytest

from pts.transformers.clinical_mira.record_store import record_schema
from pts.transformers.surfaceome import staging as s

PICKED_SCHEMA = {
    'targetId': pl.String,
    'doc': pl.String,
    'pmid': pl.String,
    'pmcid': pl.String,
    'section': pl.String,
    'year': pl.Int32,
    'label': pl.String,
    'text': pl.String,
    'score': pl.Float64,
}
CANDIDATES = pl.DataFrame(
    {
        'targetId': ['ENSG01', 'ENSG02'],
        'approvedSymbol': ['AAA', 'BBB'],
        'symbols': [[], []],
        'uniprotIds': [['P00001'], []],
        'surfaceCalls': [[{'source': 'uniprot', 'isoform': None, 'location': 'Cell membrane'}], []],
    },
    schema_overrides={'symbols': pl.List(pl.String)},
)
OUTPUT = s.surfaceome_output('claude-haiku-5-5', 'medium')


def _picked(rows: list[tuple[str, str, str, float]]) -> pl.DataFrame:
    """Rows as ``(targetId, pmid, text, score)``."""
    return pl.DataFrame(
        [
            {
                'targetId': t,
                'doc': f'pmid{p}',
                'pmid': p,
                'pmcid': None,
                'section': 'results',
                'year': 2020,
                'label': 'AAA',
                'text': x,
                'score': w,
            }
            for t, p, x, w in rows
        ],
        schema=PICKED_SCHEMA,
    )


def test_the_tag_names_the_model_and_changes_with_effort() -> None:
    assert OUTPUT.tag().startswith('claude-haiku-5-5-p')
    assert OUTPUT.tag() != s.surfaceome_output('claude-haiku-5-5', 'high').tag()
    with pytest.raises(ValueError, match='not one of'):
        s.surfaceome_output('claude-haiku-4-5', 'medium')


def test_scope_by_ids_then_a_stable_sample() -> None:
    many = pl.DataFrame({'targetId': [f'ENSG{i:02d}' for i in range(20)], 'approvedSymbol': ['X'] * 20})

    assert s.scope(many, ['ENSG03', 'ENSG01', 'ENSG99'], None)['targetId'].to_list() == ['ENSG01', 'ENSG03']
    sample = s.scope(many, None, 5)['targetId'].to_list()
    assert len(sample) == 5
    assert s.scope(many.reverse(), None, 5)['targetId'].to_list() == sample
    assert s.scope(many, None, None).height == 20


def test_requests_hold_the_text_key_and_strong_flags() -> None:
    picked = _picked([('ENSG01', '1', 'AAA flow.', 3.0), ('ENSG01', '2', 'AAA shed.', 1.0), ('ENSG09', '3', 'x', 3.0)])

    req = s.requests(picked, CANDIDATES, strong_weight=3.0)

    assert req['targetId'].to_list() == ['ENSG01']
    row = req.row(0, named=True)
    assert row['request'].startswith('Gene: AAA (ENSG01)\n')
    assert [x['strong'] for x in json.loads(row['sentences'])] == [True, False]
    assert row['content_key'].startswith('ENSG01|')


def test_requests_put_the_uniprot_lines_first_and_never_strong() -> None:
    annotated = CANDIDATES.with_columns(
        uniprotLocations=pl.Series([[{'source': 'uniprot', 'isoform': None, 'location': 'Cytoplasm'}], None]),
        functionDescriptions=pl.Series([['A kinase.'], None]),
    )

    req = s.requests(_picked([('ENSG01', '1', 'AAA flow.', 3.0)]), annotated, strong_weight=3.0)

    sentences = json.loads(req.row(0, named=True)['sentences'])
    assert [(x['doc'], x['section'], x['strong']) for x in sentences] == [
        ('uniprot:P00001', 'uniprot_location', False),
        ('uniprot:P00001', 'uniprot_function', False),
        ('pmid1', 'results', True),
    ]
    assert 'Doc: uniprot:P00001 (UniProt annotation)' in req.row(0, named=True)['request']


def test_a_gene_with_uniprot_lines_but_no_sentences_has_no_request() -> None:
    annotated = CANDIDATES.with_columns(functionDescriptions=pl.Series([['A kinase.'], None]))

    assert s.requests(_picked([]), annotated, strong_weight=3.0).height == 0


def _record(content_key: str, sentences: list[dict], cited: int, run_id: str = 'r1') -> dict:
    extraction = {'verdict': 'yes', 'claims': [{'sentence': cited}]}
    return {
        'text_sha256': 'x',
        'text': content_key,
        'model': s.NAME,
        'model_revision': OUTPUT.tag(),
        'output': s.record_output('ENSG01', sentences, extraction, None, None, 'p'),
        'status': 'ok',
        'error': None,
        'computed_at': datetime(2026, 1, 1, tzinfo=UTC),
        'run_id': run_id,
    }


Row = tuple[str, str, str, float]


def _carry(before: list[Row], cited: int, after: list[Row]) -> dict | None:
    """The carried record's output when ``after`` replaces ``before``, whose answer cites ``cited``; else None."""
    old = s.requests(_picked(before), CANDIDATES, 3.0).row(0, named=True)
    records = pl.DataFrame(
        [_record(old['content_key'], json.loads(old['sentences']), cited)], schema=record_schema(pl.String())
    )
    out = s.carry_forward(s.requests(_picked(after), CANDIDATES, 3.0), records, OUTPUT, 'r2-carry')
    if not out.height:
        return None
    parsed = s.parse_output(out['output'][0])
    assert parsed['carried_from'] == old['content_key']
    return parsed


FLOW = ('ENSG01', '1', 'AAA flow.', 3.0)


@pytest.mark.parametrize(('new_score', 'cited', 'carried'), [(1.0, 1, True), (3.0, 1, False), (1.0, 2, False)])
def test_carry_forward_needs_no_new_strong_sentence_and_a_cited_sentence_shown(
    new_score: float, cited: int, carried: bool
) -> None:
    parsed = _carry([FLOW], cited, [FLOW, ('ENSG01', '2', 'AAA new.', new_score)])

    assert (parsed is not None) == carried
    if parsed is not None:
        assert len(parsed['sentences']) == 2


def test_a_carried_answer_cites_its_sentence_by_its_new_number() -> None:
    parsed = _carry([FLOW], 1, [('ENSG01', '2', 'AAA new.', 1.0), FLOW])

    assert parsed is not None
    assert parsed['extraction']['claims'] == [{'sentence': 2}]
    assert parsed['sentences'][1]['text'] == 'AAA flow.'


def test_an_answer_whose_cited_sentence_left_the_selection_is_not_carried() -> None:
    assert _carry([FLOW, ('ENSG01', '2', 'AAA old.', 1.0)], 2, [FLOW, ('ENSG01', '3', 'AAA new.', 1.0)]) is None


def test_an_unchanged_selection_is_not_carried() -> None:
    req = s.requests(_picked([FLOW]), CANDIDATES, 3.0)
    row = req.row(0, named=True)
    records = pl.DataFrame(
        [_record(row['content_key'], json.loads(row['sentences']), 1)], schema=record_schema(pl.String())
    )

    assert s.carry_forward(req, records, OUTPUT, 'r2-carry').height == 0
