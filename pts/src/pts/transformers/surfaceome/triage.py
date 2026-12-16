"""The triage gate: which protein-coding genes no database places at the surface are read at all.

The model answers from its own knowledge of the gene, given only the gene's target record (symbol, name, other
names, UniProt accession and UniProt function text), with no sentences. A ``yes`` or ``contextual`` sends the
gene to the literature step beside the database candidates; ``no`` leaves it out. The idea is theirs
(accessible-surfaceome's surface triage); the triage answer is never published, only the literature answer is.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import polars as pl
from loguru import logger

from pts.transformers.clinical_mira.moa.claude import run_batch_cached
from pts.transformers.surfaceome.schemas import TriageAnswer, load_prompt

TRIAGE_COLUMNS = ['id', 'approvedSymbol', 'approvedName', 'biotype', 'nameSynonyms']
"""Target columns the gate reads beside ``candidates.TARGET_COLUMNS``."""

PASSING = ('yes', 'contextual')
"""Triage verdicts that send a gene to the literature step."""

TRIAGE_SCHEMA = pl.Schema({
    'targetId': pl.String,
    'approvedSymbol': pl.String,
    'verdict': pl.String,
    'reason': pl.String,
    'confidence': pl.String,
    'error': pl.String,
})
"""One triaged gene: the model's verdict, reason and confidence, or the error that left it unanswered."""


def pool(universe: pl.DataFrame, targets: pl.DataFrame) -> pl.DataFrame:
    """The genes to triage: protein-coding targets of ``universe`` that no database places at the surface.

    Args:
        universe: ``candidates.candidates(..., all_targets=True)``, already scoped; ``sources`` is null for a
            target no database places at the surface.
        targets: The target dataset, at least ``TRIAGE_COLUMNS``.

    Returns:
        pl.DataFrame: The ``universe`` rows to triage, with ``approvedName`` and ``nameSynonyms`` added.
    """
    return with_names(universe.filter(pl.col('sources').is_null()), targets)


def with_names(genes: pl.DataFrame, targets: pl.DataFrame) -> pl.DataFrame:
    """The protein-coding ``genes`` (rows of ``candidates.candidates``) with ``approvedName`` and ``nameSynonyms``."""
    coding = targets.filter(pl.col('biotype') == 'protein_coding').select(
        targetId='id',
        approvedName='approvedName',
        nameSynonyms=pl.col('nameSynonyms').list.eval(pl.element().struct.field('label')),
    )
    return genes.join(coding, on='targetId', how='inner').sort('targetId')


def _names(values: list[str] | None) -> str:
    """The values once each, case ignored, in their first spelling; ``none`` when there are none."""
    first = {}
    for value in values or []:
        if value:
            first.setdefault(value.lower(), value)
    return ', '.join(first.values()) or 'none'


def request(gene: dict[str, Any]) -> str:
    """The triage input of one gene, a row of :py:func:`pool`."""
    lines = [
        f'Gene: {gene["approvedSymbol"]} ({gene["targetId"]})',
        f'Name: {gene.get("approvedName") or "none"}',
        f'Other symbols: {_names(gene.get("symbols"))}',
        f'Other names: {_names(gene.get("nameSynonyms"))}',
        f'UniProt: {_names(gene.get("uniprotIds"))}',
        'UniProt function:',
        *[f'- {text}' for text in gene.get('functionDescriptions') or []],
    ]
    if not gene.get('functionDescriptions'):
        lines.append('- none')
    return '\n'.join(lines) + '\n'


def run_triage(
    genes: pl.DataFrame,
    *,
    model: str,
    effort: str,
    scratch: Path,
    state_uri: str,
    client: Any = None,
    prompt: Literal['triage', 'knowledge'] = 'triage',
) -> pl.DataFrame:
    """Triage ``genes`` (rows of :py:func:`pool` or :py:func:`with_names`) through Claude batches.

    Answers are cached in ``scratch`` as ``<prompt>_cache.jsonl``; the caller keeps that file in the store, so
    a new run sends only the genes whose request, prompt or model changed. ``prompt`` ``knowledge`` asks the
    same question of a gene whose literature gave no sentence.

    Returns:
        pl.DataFrame: One row per gene with ``TRIAGE_SCHEMA``.
    """
    rows = genes.to_dicts()
    results, errors = run_batch_cached(
        [(row['targetId'], request(row)) for row in rows],
        system_prompt=load_prompt(prompt),
        response_model=TriageAnswer,
        model=model,
        cache_path=scratch / f'{prompt}_cache.jsonl',
        state_uri=state_uri,
        effort=effort,
        client=client,
    )
    out = []
    for row in rows:
        answer = results.get(row['targetId'])
        out.append({
            'targetId': row['targetId'],
            'approvedSymbol': row['approvedSymbol'],
            'verdict': answer.verdict if isinstance(answer, TriageAnswer) else None,
            'reason': answer.reason if isinstance(answer, TriageAnswer) else None,
            'confidence': answer.confidence if isinstance(answer, TriageAnswer) else None,
            'error': None if answer is not None else errors.get(row['targetId'], 'missing'),
        })
    frame = pl.DataFrame(out, schema=TRIAGE_SCHEMA)
    logger.info(f'triaged {frame.height} genes: {dict(frame["verdict"].value_counts().iter_rows())}')
    return frame


def passing(triaged: pl.DataFrame) -> list[str]:
    """The triaged genes the literature step reads."""
    return triaged.filter(pl.col('verdict').is_in(PASSING))['targetId'].to_list()
