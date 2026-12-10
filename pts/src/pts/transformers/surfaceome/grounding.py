"""The mechanical check that every claim quotes one of the sentences its gene was shown.

A quote counts only if it cites a document the gene was shown and occurs, up to whitespace, in one of
that document's sentences. The sentence it occurs in gives the claim its PubMed id, PMC id, section and
year. A verdict other than ``insufficient_evidence`` with no valid claim left is published as
``insufficient_evidence`` with reason ``other``; the model's verdict and reason are kept beside it.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import polars as pl

from pts.schemas.surfaceome import CLAIM_SCHEMA, GENE_SCHEMA, RELEASE_CLAIM
from pts.transformers.clinical_mira.moa.quotes import clean_quote
from pts.transformers.surfaceome.schemas import SurfaceExtraction, reason_fits_verdict

RELEASE_CLAIM_FIELDS = [field.name for field in RELEASE_CLAIM.fields]

DEMOTED_VERDICT = 'insufficient_evidence'
DEMOTED_REASON = 'other'


def _ws(text: str) -> str:
    return re.sub(r'\s+', ' ', text).strip()


def _find(doc: str, quote: str, sentences: list[Mapping[str, Any]]) -> tuple[Mapping[str, Any] | None, str | None]:
    """The first sentence of ``doc`` containing ``quote``, and why none does."""
    quote = _ws(clean_quote(quote))
    if not quote:
        return None, 'empty_quote'
    shown = [s for s in sentences if s['doc'] == doc]
    if not shown:
        return None, 'doc_not_shown'
    for sentence in shown:
        if quote in _ws(sentence['text']):
            return sentence, None
    return None, 'quote_not_in_sentence'


def check_claims(target_id: str, extraction: SurfaceExtraction, sentences: list[Mapping[str, Any]]) -> list[dict]:
    """One row per claim, in the order of the extraction, with ``CLAIM_SCHEMA`` fields.

    Args:
        target_id: The gene.
        extraction: The gene's extraction.
        sentences: The sentences the gene was shown, with ``doc``, ``text``, ``pmid``, ``pmcid``, ``section``
            and ``year``.
    """
    rows = []
    for idx, claim in enumerate(extraction.claims):
        found, problem = _find(claim.doc, claim.quote, sentences)
        source = found or {}
        rows.append({
            'targetId': target_id,
            'claimIdx': idx,
            'doc': claim.doc,
            'pmid': source.get('pmid'),
            'pmcid': source.get('pmcid'),
            'section': source.get('section'),
            'year': source.get('year'),
            'claimType': claim.claim_type,
            'direction': claim.direction,
            'evidenceType': claim.evidence_type,
            'quote': claim.quote,
            'sentence': source.get('text'),
            'valid': problem is None,
            'dropReason': problem,
        })
    return rows


def gene_row(
    gene: Mapping[str, Any], extraction: SurfaceExtraction, claims: list[dict], n_sentences: int, carried: bool
) -> dict:
    """The published answer of one gene, with ``GENE_SCHEMA`` fields; ``claims`` from :py:func:`check_claims`."""
    valid = [c for c in claims if c['valid']]
    demote = extraction.verdict != DEMOTED_VERDICT and not valid
    return {
        'targetId': gene['targetId'],
        'approvedSymbol': gene['approvedSymbol'],
        'verdict': DEMOTED_VERDICT if demote else extraction.verdict,
        'reason': DEMOTED_REASON if demote else extraction.reason,
        'modelVerdict': extraction.verdict,
        'modelReason': extraction.reason,
        'reasonFitsVerdict': reason_fits_verdict(extraction),
        'topology': extraction.topology,
        'restrictions': [r.model_dump(mode='json') for r in extraction.restrictions],
        'risks': list(extraction.risks),
        'confidence': extraction.confidence,
        'claims': [{k: c[k] for k in RELEASE_CLAIM_FIELDS} for c in valid],
        'validClaims': len(valid),
        'droppedClaims': len(claims) - len(valid),
        'docIds': sorted({c['doc'] for c in valid}),
        'sentences': n_sentences,
        'carried': carried,
    }


def no_sentence_row(gene: Mapping[str, Any]) -> dict:
    """The published answer of a gene no sentence was selected for, with ``GENE_SCHEMA`` fields.

    It is never sent to the model: ``insufficient_evidence`` and ``other``, no claims, no model verdict.
    """
    return {
        'targetId': gene['targetId'],
        'approvedSymbol': gene['approvedSymbol'],
        'verdict': DEMOTED_VERDICT,
        'reason': DEMOTED_REASON,
        'modelVerdict': None,
        'modelReason': None,
        'reasonFitsVerdict': None,
        'topology': 'unknown',
        'restrictions': [],
        'risks': [],
        'confidence': 'low',
        'claims': [],
        'validClaims': 0,
        'droppedClaims': 0,
        'docIds': [],
        'sentences': 0,
        'carried': False,
    }


def claim_frame(rows: list[dict]) -> pl.DataFrame:
    """Claim rows as a frame of ``CLAIM_SCHEMA``."""
    return pl.DataFrame(rows, schema=CLAIM_SCHEMA)


def gene_frame(rows: list[dict]) -> pl.DataFrame:
    """Gene rows as a frame of ``GENE_SCHEMA``, sorted by ``targetId``."""
    return pl.DataFrame(rows, schema=GENE_SCHEMA).sort('targetId')
