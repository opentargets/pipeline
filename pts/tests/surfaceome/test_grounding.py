"""The sentence check and the published gene row."""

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


def _claim(sentence: int) -> dict:
    return {
        'sentence': sentence,
        'claimType': 'surface_expression',
        'direction': 'supports',
        'evidenceType': 'flow_cytometry',
    }


def test_a_claim_takes_the_document_fields_and_text_of_the_sentence_it_cites() -> None:
    rows = g.check_claims('ENSG01', _extraction([_claim(1), _claim(2)]), SENTENCES)

    assert [r['valid'] for r in rows] == [True, True]
    assert (rows[0]['doc'], rows[0]['pmid'], rows[0]['section'], rows[0]['year']) == ('pmid1', '1', 'results', 2020)
    assert (rows[1]['doc'], rows[1]['pmcid']) == ('pmc7', 'PMC7')
    assert rows[0]['sentence'] == rows[0]['quote'] == SENTENCES[0]['text']


@pytest.mark.parametrize('number', [0, 3, -1])
def test_a_number_the_gene_was_not_shown_is_dropped(number: int) -> None:
    rows = g.check_claims('ENSG01', _extraction([_claim(number)]), SENTENCES)

    assert not rows[0]['valid']
    assert rows[0]['dropReason'] == 'sentence_not_shown'
    assert (rows[0]['doc'], rows[0]['pmid'], rows[0]['quote']) == (None, None, None)


def test_a_verdict_without_a_valid_claim_is_published_as_insufficient() -> None:
    extraction = _extraction([_claim(9)])
    claims = g.check_claims('ENSG01', extraction, SENTENCES)

    row = g.gene_row(GENE, extraction, claims, n_sentences=2, carried=False)

    assert (row['verdict'], row['reason']) == ('insufficient_evidence', 'other')
    assert (row['modelVerdict'], row['modelReason']) == ('yes', 'classical_surface_receptor')
    assert (row['validClaims'], row['droppedClaims']) == (0, 1)


def test_a_grounded_verdict_stands() -> None:
    extraction = _extraction([_claim(2)], verdict='no', reason='cytoplasmic')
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


def test_a_uniprot_line_can_be_cited() -> None:
    uniprot = {
        'doc': 'uniprot:P00001',
        'pmid': None,
        'pmcid': None,
        'section': 'uniprot_location',
        'year': None,
        'text': 'Cytoplasm',
    }
    claim = {**_claim(3), 'direction': 'refutes', 'evidenceType': 'db_annotation'}

    rows = g.check_claims('ENSG01', _extraction([claim], 'no', 'cytoplasmic'), [*SENTENCES, uniprot])

    assert rows[0]['valid']
    assert (rows[0]['pmid'], rows[0]['pmcid'], rows[0]['section']) == (None, None, 'uniprot_location')


def _row(extraction: SurfaceExtraction) -> dict:
    return g.gene_row(GENE, extraction, g.check_claims('ENSG01', extraction, SENTENCES), 2, False)


def _with(claim: dict, **fields: str) -> dict:
    return {**claim, **fields}


def test_a_positive_answer_without_a_supporting_claim_is_insufficient() -> None:
    refuting = _with(_claim(2), direction='refutes', evidenceType='immunofluorescence')

    row = _row(_extraction([refuting], verdict='contextual', reason='cell_state_induced'))

    assert (row['verdict'], row['reason'], row['postCheck']) == (
        'insufficient_evidence',
        'other',
        'no_supporting_claim',
    )
    assert (row['modelVerdict'], row['modelReason']) == ('contextual', 'cell_state_induced')


def test_dual_localization_without_an_outward_sign_is_insufficient() -> None:
    membrane = _with(_claim(1), evidenceType='immunofluorescence')

    row = _row(_extraction([membrane], verdict='contextual', reason='dual_localization'))

    assert (row['verdict'], row['reason'], row['postCheck']) == (
        'insufficient_evidence',
        'other',
        'dual_localization_unsupported',
    )


def test_dual_localization_stands_with_an_intact_cell_assay_or_an_outward_topology() -> None:
    assayed = _row(_extraction([_claim(1)], verdict='contextual', reason='dual_localization'))
    membrane = _with(_claim(1), evidenceType='immunofluorescence')
    multipass = _extraction([membrane], verdict='contextual', reason='dual_localization').model_copy(
        update={'topology': 'multi_pass'}
    )

    assert (assayed['verdict'], assayed['postCheck']) == ('contextual', None)
    assert (_row(multipass)['verdict'], _row(multipass)['postCheck']) == ('contextual', None)


def test_a_stored_reason_the_verdict_does_not_allow_becomes_other() -> None:
    refuting = _with(_claim(2), direction='refutes')

    row = _row(_extraction([refuting], verdict='no', reason='lysosomal_exocytosis'))

    assert (row['verdict'], row['reason'], row['postCheck']) == ('no', 'other', 'reason_not_allowed')
    assert row['reasonFitsVerdict'] is False


def test_a_supported_answer_passes_every_rule() -> None:
    row = _row(_extraction([_claim(1)]))

    assert (row['verdict'], row['reason'], row['postCheck']) == ('yes', 'classical_surface_receptor', None)
