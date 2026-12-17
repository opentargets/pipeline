"""The staging judge: a second model checks the ``contextual`` answers with reason ``dual_localization``.

These are the answers the extractor most often gets wrong, by reading a location on the inner face of the
plasma membrane as surface. After the sentence check and the post-check rules, each one left goes to the judge
with the sentences the extractor read and its answer. When the judge finds no sentence showing a pool
reachable from outside the cell (``not_shown``), the answer becomes ``insufficient_evidence``, as a failed
sentence check does; ``shown`` and ``unclear`` keep it. The judge's answers are written beside the snapshot.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import polars as pl
from loguru import logger

from pts.transformers.clinical_mira.moa.claude import run_batch_cached
from pts.transformers.surfaceome.grounding import DEMOTED_REASON, DEMOTED_VERDICT
from pts.transformers.surfaceome.request import judge_request
from pts.transformers.surfaceome.schemas import OutwardJudgement, load_prompt

if TYPE_CHECKING:
    from pathlib import Path

    from pts.transformers.surfaceome.schemas import SurfaceExtraction

RULE = 'judge_not_shown'
"""The ``postCheck`` of an answer the judge demoted."""

JUDGEMENT_SCHEMA = pl.Schema({
    'targetId': pl.String,
    'approvedSymbol': pl.String,
    'outwardPool': pl.String,
    'rationale': pl.String,
    'error': pl.String,
})
"""One judged gene: the judge's answer, or the error that left it unjudged."""


def judged(row: dict[str, Any]) -> bool:
    """Whether a published gene row goes to the judge."""
    return row['verdict'] == 'contextual' and row['reason'] == 'dual_localization'


def run_judge(
    asked: list[tuple[dict[str, Any], str, SurfaceExtraction]],
    *,
    model: str,
    effort: str,
    scratch: Path,
    state_uri: str,
    client: Any = None,
) -> pl.DataFrame:
    """Judge each ``(gene row, extraction request, extraction)`` through Claude batches.

    Returns:
        pl.DataFrame: One row per gene with ``JUDGEMENT_SCHEMA``.
    """
    results, errors = run_batch_cached(
        [(row['targetId'], judge_request(text, extraction)) for row, text, extraction in asked],
        system_prompt=load_prompt('outward'),
        response_model=OutwardJudgement,
        model=model,
        cache_path=scratch / 'outward_cache.jsonl',
        state_uri=state_uri,
        effort=effort,
        client=client,
    )
    out = []
    for row, _, _ in asked:
        answer = results.get(row['targetId'])
        out.append({
            'targetId': row['targetId'],
            'approvedSymbol': row['approvedSymbol'],
            'outwardPool': answer.outward_pool if isinstance(answer, OutwardJudgement) else None,
            'rationale': answer.rationale if isinstance(answer, OutwardJudgement) else None,
            'error': None if answer is not None else errors.get(row['targetId'], 'missing'),
        })
    frame = pl.DataFrame(out, schema=JUDGEMENT_SCHEMA)
    logger.info(f'judged {frame.height} genes: {dict(frame["outwardPool"].value_counts().iter_rows())}')
    return frame


def apply(rows: list[dict[str, Any]], judgements: pl.DataFrame) -> list[dict[str, Any]]:
    """The gene rows with each answer the judge found ``not_shown`` made ``insufficient_evidence``.

    An unjudged gene (an error) keeps its answer.
    """
    demoted = set(judgements.filter(pl.col('outwardPool') == 'not_shown')['targetId'].to_list())
    return [
        {**row, 'verdict': DEMOTED_VERDICT, 'reason': DEMOTED_REASON, 'postCheck': RULE}
        if row['targetId'] in demoted
        else row
        for row in rows
    ]
