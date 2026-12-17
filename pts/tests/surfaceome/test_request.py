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
        'HPA and GO surface calls (context, not evidence):\n'
        '- go: plasma membrane (isoform P00001-2)\n'
        '\n'
        'Publications:\n'
        'Doc: pmid2 (2020)\n'
        'Sentences:\n'
        'S1 [abstract] GENE1 is on the surface.\n'
        'S3 [results] Flow showed GENE1.\n'
        '---\n'
        'Doc: pmc9 (year unknown)\n'
        'Sentences:\n'
        'S2 [unknown] G1 stains membranes.\n'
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


ANNOTATED = {
    **GENE,
    'uniprotIds': ['P00009', 'P00001'],
    'uniprotLocations': [
        {'source': 'uniprot', 'isoform': None, 'location': 'Cytoplasm'},
        {'source': 'uniprot', 'isoform': 'Isoform 2', 'location': 'Cell membrane'},
    ],
    'functionDescriptions': ['A kinase of the non-receptor type (PubMed:1, PubMed:2). Binds X (By similarity). .'],
}


def test_uniprot_lines_hold_every_location_then_the_function_text_without_references() -> None:
    rows = r.uniprot_lines(ANNOTATED)

    assert {row['doc'] for row in rows} == {'uniprot:P00001'}
    assert [(row['section'], row['text']) for row in rows] == [
        ('uniprot_location', 'Cytoplasm'),
        ('uniprot_location', 'Cell membrane (isoform Isoform 2)'),
        ('uniprot_function', 'A kinase of the non-receptor type. Binds X (By similarity).'),
    ]
    assert {(row['pmid'], row['pmcid'], row['year'], row['score']) for row in rows} == {(None, None, None, 0.0)}


def test_a_gene_without_a_swissprot_accession_or_annotation_has_no_uniprot_lines() -> None:
    assert r.uniprot_lines({**ANNOTATED, 'uniprotIds': []}) == []
    assert r.uniprot_lines({**GENE, 'uniprotLocations': None, 'functionDescriptions': None}) == []


def test_the_uniprot_block_comes_first_and_says_it_is_an_annotation() -> None:
    text = r.extract_request(ANNOTATED, r.uniprot_lines(ANNOTATED) + SENTENCES[:1])

    assert (
        'Publications:\nDoc: uniprot:P00001 (UniProt annotation)\nSentences:\nS1 [uniprot_location] Cytoplasm\n'
    ) in text
    assert '---\nDoc: pmid2 (2020)\nSentences:\nS4 [abstract] GENE1 is on the surface.\n' in text
    assert 'Names of the gene in these sentences: GENE1\n' in text
