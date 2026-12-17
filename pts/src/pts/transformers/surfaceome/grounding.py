"""The mechanical check that every claim cites one of the sentences its gene was shown.

A claim cites a sentence by its number in the request (``S<n>``, its 1-based position in the gene's sentence
list), and counts only if the gene was shown a sentence with that number. That sentence gives the claim its
document, PubMed id, PMC id, section, year and quote (the whole sentence). The answer published is the
model's, unless one of these rules, checked in this order, changes it (``postCheck`` names the one that did;
the model's verdict and reason are kept beside it):

1. ``no_valid_claim``: a verdict other than ``insufficient_evidence`` with no valid claim left becomes
   ``insufficient_evidence`` with reason ``other``.
2. ``no_supporting_claim`` (R1): a ``yes`` or ``contextual`` with no valid claim that supports surface
   becomes ``insufficient_evidence`` with reason ``other``.
3. ``dual_localization_unsupported`` (R2): a ``contextual`` with reason ``dual_localization`` becomes
   ``insufficient_evidence`` with reason ``other``, unless a valid supporting claim is a surface assay on intact cells
   (``INTACT_CELL_ASSAYS``) or the topology has an outward part (``OUTWARD_TOPOLOGIES``). A plasma membrane
   location alone can be the inner face.
4. ``reason_not_allowed``: a reason the verdict does not allow becomes ``other``, keeping the verdict. The
   extraction schema prevents this for new answers; it catches answers stored before.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import polars as pl

from pts.schemas.surfaceome import CLAIM_SCHEMA, GENE_SCHEMA, RELEASE_CLAIM
from pts.transformers.surfaceome.schemas import SurfaceExtraction, reason_fits_verdict

RELEASE_CLAIM_FIELDS = [field.name for field in RELEASE_CLAIM.fields]

DEMOTED_VERDICT = 'insufficient_evidence'
DEMOTED_REASON = 'other'

INTACT_CELL_ASSAYS = frozenset({'flow_cytometry', 'surface_biotinylation', 'mass_spec_surfaceome'})
"""Evidence types that show a protein on the outside of intact cells."""

OUTWARD_TOPOLOGIES = frozenset({
    'single_pass_T1',
    'single_pass_T2',
    'multi_pass',
    'GPCR',
    'GPI_anchored',
    'tetraspanin',
    'peripheral_outer',
})
"""Topologies with a part on the outer face of the membrane."""


def cited_sentence(number: int, sentences: list[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    """The sentence at 1-based position ``number`` of a gene's sentence list, or None when there is none."""
    return sentences[number - 1] if 1 <= number <= len(sentences) else None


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
        found = cited_sentence(claim.sentence, sentences)
        source = found or {}
        rows.append({
            'targetId': target_id,
            'claimIdx': idx,
            'doc': source.get('doc'),
            'pmid': source.get('pmid'),
            'pmcid': source.get('pmcid'),
            'section': source.get('section'),
            'year': source.get('year'),
            'claimType': claim.claim_type,
            'direction': claim.direction,
            'evidenceType': claim.evidence_type,
            'quote': source.get('text'),
            'sentence': source.get('text'),
            'valid': found is not None,
            'dropReason': None if found is not None else 'sentence_not_shown',
        })
    return rows


def post_check(extraction: SurfaceExtraction, valid: list[dict]) -> tuple[str, str, str | None]:
    """The published verdict and reason, and the rule that changed the model's, if one did (module docstring).

    Args:
        extraction: The gene's extraction.
        valid: Its claims that passed the sentence check, from :py:func:`check_claims`.
    """
    verdict, reason = extraction.verdict, extraction.reason
    supporting = [c for c in valid if c['direction'] == 'supports']
    if verdict != DEMOTED_VERDICT and not valid:
        return DEMOTED_VERDICT, DEMOTED_REASON, 'no_valid_claim'
    if verdict in {'yes', 'contextual'} and not supporting:
        return DEMOTED_VERDICT, DEMOTED_REASON, 'no_supporting_claim'
    if (
        verdict == 'contextual'
        and reason == 'dual_localization'
        and extraction.topology not in OUTWARD_TOPOLOGIES
        and not any(c['evidenceType'] in INTACT_CELL_ASSAYS for c in supporting)
    ):
        return DEMOTED_VERDICT, DEMOTED_REASON, 'dual_localization_unsupported'
    if not reason_fits_verdict(extraction):
        return verdict, DEMOTED_REASON, 'reason_not_allowed'
    return verdict, reason, None


def gene_row(
    gene: Mapping[str, Any], extraction: SurfaceExtraction, claims: list[dict], n_sentences: int, carried: bool
) -> dict:
    """The published answer of one gene, with ``GENE_SCHEMA`` fields; ``claims`` from :py:func:`check_claims`."""
    valid = [c for c in claims if c['valid']]
    verdict, reason, rule = post_check(extraction, valid)
    return {
        'targetId': gene['targetId'],
        'approvedSymbol': gene['approvedSymbol'],
        'verdict': verdict,
        'reason': reason,
        'modelVerdict': extraction.verdict,
        'modelReason': extraction.reason,
        'reasonFitsVerdict': reason_fits_verdict(extraction),
        'postCheck': rule,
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
        'postCheck': None,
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
