"""The text sent to the extractor and the judge."""

from __future__ import annotations

from pts.transformers.surfaceome import request as r
from pts.transformers.surfaceome.schemas import SurfaceExtraction

GENE = {
    'targetId': 'ENSG1',
    'approvedSymbol': 'GENE1',
    'symbols': ['G1', 'OLD1'],
    'uniprotIds': ['P00001'],
    'surfaceCalls': [
        {'source': 'go', 'isoform': 'P00001-2', 'location': 'plasma membrane'},
        {'source': 'uniprot', 'isoform': None, 'location': 'Cell membrane'},
    ],
}
SENTENCES = [
    {'doc': 'pmid2', 'year': 2020, 'section': 'abstract', 'label': 'GENE1', 'text': 'GENE1 is on the surface.'},
    {'doc': 'pmc9', 'year': None, 'section': None, 'label': 'G1', 'text': 'G1 stains membranes.'},
    {'doc': 'pmid2', 'year': 2020, 'section': 'results', 'label': 'GENE1', 'text': 'Flow showed GENE1.'},
]


def test_the_extract_request_layout() -> None:
    assert r.extract_request(GENE, SENTENCES) == (
        'Gene: GENE1 (ENSG1)\n'
        'Other names: G1, OLD1\n'
        'UniProt: P00001\n'
        'Names of the gene in these sentences: G1, GENE1\n'
        'Database surface calls (context, not evidence):\n'
        '- go: plasma membrane (isoform P00001-2)\n'
        '- uniprot: Cell membrane\n'
        '\n'
        'Publications:\n'
        'Doc: pmid2 (2020)\n'
        'Sentences:\n'
        '[abstract] GENE1 is on the surface.\n'
        '[results] Flow showed GENE1.\n'
        '---\n'
        'Doc: pmc9 (year unknown)\n'
        'Sentences:\n'
        '[unknown] G1 stains membranes.\n'
    )


def test_a_gene_without_other_names_says_none() -> None:
    text = r.extract_request({**GENE, 'symbols': [], 'uniprotIds': None}, SENTENCES[:1])

    assert 'Other names: none\n' in text
    assert 'UniProt: none\n' in text


def test_the_judge_request_holds_the_extract_input_and_the_answer() -> None:
    extraction = SurfaceExtraction.model_validate({
        'verdict': 'insufficient_evidence',
        'reason': 'other',
        'topology': 'unknown',
        'restrictions': [],
        'risks': [],
        'confidence': 'low',
        'claims': [],
    })
    extract_text = r.extract_request(GENE, SENTENCES)

    text = r.judge_request(extract_text, extraction)

    assert text.startswith(f'SENTENCES:\n{extract_text}\nANNOTATION:\n')
    assert '"verdict": "insufficient_evidence"' in text
