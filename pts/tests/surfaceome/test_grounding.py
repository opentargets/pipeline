"""The quote check and the published gene row."""

from __future__ import annotations

import pytest

from pts.transformers.surfaceome import grounding as g
from pts.transformers.surfaceome.schemas import SurfaceExtraction

SENTENCES = [
    {'doc': 'pmid1', 'pmid': '1', 'pmcid': None, 'section': 'results', 'year': 2020, 'text': 'AAA  was on cells.'},
    {'doc': 'pmc7', 'pmid': None, 'pmcid': 'PMC7', 'section': 'abstract', 'year': None, 'text': 'AAA is cytosolic.'},
]
GENE = {'targetId': 'ENSG01', 'approvedSymbol': 'AAA'}


def _extraction(
    claims: list[dict], verdict: str = 'yes', reason: str = 'classical_surface_receptor'
) -> SurfaceExtraction:
    return SurfaceExtraction.model_validate({
        'verdict': verdict,
        'reason': reason,
        'topology': 'unknown',
        'restrictions': [],
        'risks': [],
        'confidence': 'moderate',
        'claims': claims,
    })


def _claim(doc: str, quote: str) -> dict:
    return {
        'doc': doc,
        'claimType': 'surface_expression',
        'direction': 'supports',
        'evidenceType': 'flow_cytometry',
        'quote': quote,
    }


def test_a_quote_is_found_up_to_whitespace_and_takes_its_sentence_fields() -> None:
    rows = g.check_claims('ENSG01', _extraction([_claim('pmid1', 'AAA was on cells.')]), SENTENCES)

    assert rows[0]['valid']
    assert (rows[0]['pmid'], rows[0]['section'], rows[0]['year']) == ('1', 'results', 2020)
    assert rows[0]['sentence'] == SENTENCES[0]['text']


def test_failing_claims_say_why() -> None:
    claims = [_claim('pmid9', 'AAA is cytosolic'), _claim('pmid1', 'AAA is cytosolic'), _claim('pmid1', '  ')]

    rows = g.check_claims('ENSG01', _extraction(claims), SENTENCES)

    assert [r['dropReason'] for r in rows] == ['doc_not_shown', 'quote_not_in_sentence', 'empty_quote']
    assert [r['pmid'] for r in rows] == [None, None, None]


@pytest.mark.parametrize(
    'cited',
    [
        'pmid1',
        'pmid1 (2020)',
        'Doc: pmid1 (2020)',
        '1',
        'PMID1',
        'uniprot:P1 (UniProt annotation)',
        'P1',
        'UniProt:P1',
        'db_annotation:P1',
    ],
)
def test_a_cited_id_may_carry_the_header_text_or_lack_its_prefix(cited: str) -> None:
    sentences = [
        *SENTENCES,
        {
            'doc': 'uniprot:P1',
            'pmid': None,
            'pmcid': None,
            'section': 'uniprot_location',
            'year': None,
            'text': 'AAA was on cells.',
        },
    ]

    rows = g.check_claims('ENSG01', _extraction([_claim(cited, 'AAA was on cells.')]), sentences)

    assert rows[0]['valid']
    assert rows[0]['doc'] == ('uniprot:P1' if 'P1' in cited else 'pmid1')


@pytest.mark.parametrize('cited', ['pmid12', '11', 'pmc1', 'pmid1 2020', 'a single-cell report'])
def test_another_id_is_still_not_shown(cited: str) -> None:
    rows = g.check_claims('ENSG01', _extraction([_claim(cited, 'AAA was on cells.')]), SENTENCES)

    assert rows[0]['dropReason'] == 'doc_not_shown'
    assert rows[0]['doc'] == cited


def test_a_verdict_without_a_valid_claim_is_published_as_insufficient() -> None:
    extraction = _extraction([_claim('pmid9', 'made up')])
    claims = g.check_claims('ENSG01', extraction, SENTENCES)

    row = g.gene_row(GENE, extraction, claims, n_sentences=2, carried=False)

    assert (row['verdict'], row['reason']) == ('insufficient_evidence', 'other')
    assert (row['modelVerdict'], row['modelReason']) == ('yes', 'classical_surface_receptor')
    assert (row['validClaims'], row['droppedClaims']) == (0, 1)


def test_a_grounded_verdict_stands() -> None:
    extraction = _extraction([_claim('pmc7', 'AAA is cytosolic')], verdict='no', reason='cytoplasmic')
    claims = g.check_claims('ENSG01', extraction, SENTENCES)

    row = g.gene_row(GENE, extraction, claims, n_sentences=2, carried=True)

    assert (row['verdict'], row['reason'], row['docIds'], row['carried']) == ('no', 'cytoplasmic', ['pmc7'], True)
    assert row['claims'] == [
        {
            'pmid': None,
            'pmcid': 'PMC7',
            'section': 'abstract',
            'year': None,
            'claimType': 'surface_expression',
            'direction': 'supports',
            'evidenceType': 'flow_cytometry',
        }
    ]
    assert g.gene_frame([row]).height == 1
    assert g.claim_frame(claims).height == 1


def test_insufficient_evidence_without_claims_is_not_a_demotion() -> None:
    extraction = _extraction([], verdict='insufficient_evidence', reason='other')

    row = g.gene_row(GENE, extraction, [], n_sentences=2, carried=False)

    assert row['verdict'] == row['modelVerdict'] == 'insufficient_evidence'
    assert row['reasonFitsVerdict']


def test_a_uniprot_line_can_be_quoted() -> None:
    uniprot = {
        'doc': 'uniprot:P00001',
        'pmid': None,
        'pmcid': None,
        'section': 'uniprot_location',
        'year': None,
        'text': 'Cytoplasm',
    }
    claim = {**_claim('uniprot:P00001', 'Cytoplasm'), 'direction': 'refutes', 'evidenceType': 'db_annotation'}

    rows = g.check_claims('ENSG01', _extraction([claim], 'no', 'cytoplasmic'), [*SENTENCES, uniprot])

    assert rows[0]['valid']
    assert (rows[0]['pmid'], rows[0]['pmcid'], rows[0]['section']) == (None, None, 'uniprot_location')


def _row(extraction: SurfaceExtraction) -> dict:
    return g.gene_row(GENE, extraction, g.check_claims('ENSG01', extraction, SENTENCES), 2, False)


def _with(claim: dict, **fields: str) -> dict:
    return {**claim, **fields}


def test_a_positive_answer_without_a_supporting_claim_is_insufficient() -> None:
    refuting = _with(_claim('pmc7', 'AAA is cytosolic.'), direction='refutes', evidenceType='immunofluorescence')

    row = _row(_extraction([refuting], verdict='contextual', reason='cell_state_induced'))

    assert (row['verdict'], row['reason'], row['postCheck']) == (
        'insufficient_evidence',
        'other',
        'no_supporting_claim',
    )
    assert (row['modelVerdict'], row['modelReason']) == ('contextual', 'cell_state_induced')


def test_dual_localization_without_an_outward_sign_is_insufficient() -> None:
    membrane = _with(_claim('pmid1', 'AAA was on cells.'), evidenceType='immunofluorescence')

    row = _row(_extraction([membrane], verdict='contextual', reason='dual_localization'))

    assert (row['verdict'], row['reason'], row['postCheck']) == (
        'insufficient_evidence',
        'other',
        'dual_localization_unsupported',
    )


def test_dual_localization_stands_with_an_intact_cell_assay_or_an_outward_topology() -> None:
    assayed = _row(
        _extraction([_claim('pmid1', 'AAA was on cells.')], verdict='contextual', reason='dual_localization')
    )
    membrane = _with(_claim('pmid1', 'AAA was on cells.'), evidenceType='immunofluorescence')
    multipass = _extraction([membrane], verdict='contextual', reason='dual_localization').model_copy(
        update={'topology': 'multi_pass'}
    )

    assert (assayed['verdict'], assayed['postCheck']) == ('contextual', None)
    assert (_row(multipass)['verdict'], _row(multipass)['postCheck']) == ('contextual', None)


def test_a_stored_reason_the_verdict_does_not_allow_becomes_other() -> None:
    refuting = _with(_claim('pmc7', 'AAA is cytosolic.'), direction='refutes')

    row = _row(_extraction([refuting], verdict='no', reason='lysosomal_exocytosis'))

    assert (row['verdict'], row['reason'], row['postCheck']) == ('no', 'other', 'reason_not_allowed')
    assert row['reasonFitsVerdict'] is False


def test_a_supported_answer_passes_every_rule() -> None:
    row = _row(_extraction([_claim('pmid1', 'AAA was on cells.')]))

    assert (row['verdict'], row['reason'], row['postCheck']) == ('yes', 'classical_surface_receptor', None)
