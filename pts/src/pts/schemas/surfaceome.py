"""Intermediate schemas of the surfaceome staging step."""

import polars as pl

SURFACE_CALL = pl.Struct({'source': pl.String, 'isoform': pl.String, 'location': pl.String})
"""One source's surface call: ``uniprot``, ``hpa`` or ``go``; the isoform it is limited to, if any; the location."""

RESTRICTION = pl.Struct({'kind': pl.String, 'context': pl.String, 'trigger': pl.String})
"""A cell type, tissue or cell state the surface form is limited to; ``trigger`` only for a cell state."""

RELEASE_CLAIM = pl.Struct({
    'pmid': pl.String,
    'pmcid': pl.String,
    'section': pl.String,
    'year': pl.Int32,
    'claimType': pl.String,
    'direction': pl.String,
    'evidenceType': pl.String,
})
"""A valid claim as the release publishes it: where it is from and what it says, without the quote (D7)."""

CLAIM_SCHEMA = pl.Schema({
    'targetId': pl.String,
    'claimIdx': pl.UInt32,
    'doc': pl.String,
    'pmid': pl.String,
    'pmcid': pl.String,
    'section': pl.String,
    'year': pl.Int32,
    'claimType': pl.String,
    'direction': pl.String,
    'evidenceType': pl.String,
    'quote': pl.String,
    'sentence': pl.String,
    'valid': pl.Boolean,
    'dropReason': pl.String,
})
"""One claim of one gene's extraction; ``pmid`` to ``sentence`` come from the sentence the claim cites, and
``quote`` is that whole sentence."""

GENE_SCHEMA = pl.Schema({
    'targetId': pl.String,
    'approvedSymbol': pl.String,
    'verdict': pl.String,
    'reason': pl.String,
    'modelVerdict': pl.String,
    'modelReason': pl.String,
    'reasonFitsVerdict': pl.Boolean,
    'postCheck': pl.String,
    'topology': pl.String,
    'restrictions': pl.List(RESTRICTION),
    'risks': pl.List(pl.String),
    'confidence': pl.String,
    'claims': pl.List(RELEASE_CLAIM),
    'validClaims': pl.UInt32,
    'droppedClaims': pl.UInt32,
    'docIds': pl.List(pl.String),
    'sentences': pl.UInt32,
    'carried': pl.Boolean,
})
"""One gene's published answer. ``verdict`` and ``reason`` are the model's unless a post-check rule changed
them (``postCheck`` names it; see ``grounding``); ``modelVerdict`` and ``modelReason`` are the model's.
A gene with no selected sentence is never sent: ``insufficient_evidence`` and ``other``, no claims, and null
``modelVerdict``, ``modelReason``, ``reasonFitsVerdict`` and ``postCheck``."""

STATUS_SCHEMA = pl.Schema({
    'targetId': pl.String,
    'approvedSymbol': pl.String,
    'sentences': pl.UInt32,
    'status': pl.String,
    'carried': pl.Boolean,
    'model': pl.String,
})
"""One row per candidate gene: ``extracted`` or ``failed`` when sent to the model, ``no_sentences`` when no sentence
was selected, whether its answer was carried forward, and the model whose answer is published (the extraction,
fallback or recheck model; null when none answered)."""
