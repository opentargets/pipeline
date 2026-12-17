"""Surface records keyed by a gene's selected sentences: the requests, carry-forward and the Claude compute.

A gene is one record in the store, keyed by its content key (gene id and the hash of its selected
sentences) at the revision :py:func:`surfaceome_output` tags. A gene whose selection did not change is
not sent again. A changed selection none of whose new sentences has a strongest-weight keyword category
(a direct surface assay) carries the gene's previous answer forward, as long as every sentence that
answer's claims cite is still selected; the claims are renumbered to the new selection.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import polars as pl
from loguru import logger

from pts.transformers.clinical_mira.moa import claude
from pts.transformers.clinical_mira.moa.claude import read_usage, run_batch_cached
from pts.transformers.clinical_mira.record_store import record_schema, text_sha256
from pts.transformers.clinical_mira.staged_outputs import MoaOutput, schema_digest
from pts.transformers.surfaceome import keywords as kw
from pts.transformers.surfaceome import sentences as st
from pts.transformers.surfaceome.request import extract_request, uniprot_lines
from pts.transformers.surfaceome.schemas import SurfaceExtraction, load_prompt, ruleset_sha256

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

NAME = 'surfaceome_literature'

MODELS = ('claude-haiku-5-5', 'claude-sonnet-5-5', 'claude-opus-5-5', 'claude-opus-4-8')
"""The models the step may run. The full run is Haiku; Sonnet re-asks the uncertain answers, and a refused gene
is asked once more on another model (Opus 4.8 by default)."""

LOGIC_VERSION = 3
"""Bump on any change to the request text or the record layout that ``params`` does not cover."""


def surfaceome_output(model: str, effort: str) -> MoaOutput:
    """The staged output kind of one model and effort; its tag names the model and digests everything else."""
    if model not in MODELS:
        raise ValueError(f'model {model!r} is not one of {", ".join(MODELS)}')
    return MoaOutput(
        name=NAME,
        model=model,
        params={
            'papers_per_category': st.PAPERS_PER_CATEGORY,
            'per_pub': st.PER_PUB,
            'min_chars': st.MIN_CHARS,
            'max_chars': st.MAX_CHARS,
            'keywords_sha256': kw.keywords_sha256(),
            'carry_forward': True,
            'effort': effort,
            'extract_prompt_sha256': ruleset_sha256('extract'),
            'schema_sha256': schema_digest(SurfaceExtraction),
        },
        logic_version=LOGIC_VERSION,
    )


def prompt_sha256(prompt: str) -> str:
    """The sha256 hex of a system prompt."""
    return hashlib.sha256(prompt.encode('utf-8')).hexdigest()


def scope(candidates: pl.DataFrame, target_ids: list[str] | None, sample_size: int | None) -> pl.DataFrame:
    """The candidates a run is limited to.

    Args:
        candidates: Output of ``candidates.candidates``.
        target_ids: Only these genes, or every candidate when ``None``. Ids that are not candidates are logged.
        sample_size: Then at most this many genes, those with the smallest sha256 of their id, or all when ``None``.
    """
    if target_ids is not None:
        missing = sorted(set(target_ids) - set(candidates['targetId'].to_list()))
        if missing:
            logger.warning(f'{len(missing)} target_ids are not candidates: {", ".join(missing[:20])}')
        candidates = candidates.filter(pl.col('targetId').is_in(target_ids))
    if sample_size is not None:
        ids = sorted(candidates['targetId'].to_list(), key=lambda i: hashlib.sha256(i.encode('utf-8')).hexdigest())
        candidates = candidates.filter(pl.col('targetId').is_in(ids[:sample_size]))
    return candidates.sort('targetId')


def requests(picked: pl.DataFrame, candidates: pl.DataFrame, strong_weight: float) -> pl.DataFrame:
    """Build the extraction request of each gene from its UniProt annotation and selected sentences.

    Args:
        picked: Output of ``sentences.select_sentences``, in selection order.
        candidates: The candidates in scope.
        strong_weight: The category weight that makes a sentence strong for carry-forward.

    Returns:
        pl.DataFrame: ``targetId``, ``approvedSymbol``, ``request``, ``content_key`` and ``sentences`` (a JSON
        list of ``{doc, sha256, strong, pmid, pmcid, section, year, text}``: the UniProt lines, never strong,
        then the sentences in selection order), one row per candidate with at least one selected sentence,
        ordered by ``targetId``.
    """
    genes = {row['targetId']: row for row in candidates.to_dicts()}
    by_gene: dict[str, list[dict]] = {}
    columns = ['targetId', 'doc', 'pmid', 'pmcid', 'section', 'year', 'label', 'text', 'score']
    for row in picked.select(columns).to_dicts():
        if row['targetId'] in genes:
            by_gene.setdefault(row['targetId'], []).append(row)
    rows = []
    for target_id in sorted(by_gene):
        shown = uniprot_lines(genes[target_id]) + by_gene[target_id]
        sentences = [
            {
                'doc': s['doc'],
                'sha256': st.sha256(s['text']),
                'strong': s['score'] >= strong_weight,
                'pmid': s['pmid'],
                'pmcid': s['pmcid'],
                'section': s['section'],
                'year': s['year'],
                'text': s['text'],
            }
            for s in shown
        ]
        rows.append({
            'targetId': target_id,
            'approvedSymbol': genes[target_id]['approvedSymbol'],
            'request': extract_request(genes[target_id], shown),
            'content_key': st.content_key(target_id, sentences),
            'sentences': json.dumps(sentences),
        })
    schema = dict.fromkeys(('targetId', 'approvedSymbol', 'request', 'content_key', 'sentences'), pl.String)
    return pl.DataFrame(rows, schema=schema)


def record_output(
    target_id: str,
    sentences: list[dict],
    extraction: dict,
    usage: dict | None,
    carried_from: str | None,
    prompt_sha: str | None,
) -> str:
    """The JSON a record stores as its ``output``."""
    return json.dumps({
        'targetId': target_id,
        'sentences': sentences,
        'extraction': extraction,
        'usage': usage,
        'carried_from': carried_from,
        'prompt_sha256': prompt_sha,
    })


def parse_output(output: str) -> dict[str, Any]:
    """The fields of a record's ``output``."""
    return json.loads(output)


def renumbered(extraction: dict, before: list[dict], after: list[dict]) -> dict | None:
    """``extraction`` with each claim's sentence number moved from the list ``before`` to the list ``after``.

    A sentence is the same in both when its ``doc`` and ``sha256`` are. None when a cited number is not in
    ``before`` or its sentence is not in ``after``.
    """
    position = {(s['doc'], s['sha256']): n for n, s in enumerate(after, start=1)}
    claims = []
    for claim in extraction.get('claims') or []:
        number = claim['sentence']
        if not 1 <= number <= len(before):
            return None
        moved = position.get((before[number - 1]['doc'], before[number - 1]['sha256']))
        if moved is None:
            return None
        claims.append({**claim, 'sentence': moved})
    return {**extraction, 'claims': claims}


def carry_forward(requests: pl.DataFrame, records: pl.DataFrame, output: MoaOutput, run_id: str) -> pl.DataFrame:
    """Carry a gene's latest answer to its changed selection when no new sentence is strong.

    A gene is carried when its ``content_key`` has no ``ok`` record at the output's tag, an ``ok`` record at
    that tag exists for the gene, no sentence of the current selection missing (by ``doc`` and ``sha256``)
    from the latest such record (by ``computed_at`` then ``run_id``) is ``strong``, and every sentence the
    latest answer's claims cite is still selected (:py:func:`renumbered`).

    Returns:
        pl.DataFrame: Records ready for ``write_run``, with the gene's current sentences, the previous
        extraction renumbered to them, the previous prompt sha, no usage and ``carried_from`` the previous
        content key.
    """
    tag = output.tag()
    ok = records.filter((pl.col('status') == 'ok') & (pl.col('model_revision') == tag))
    done = set(ok['text'].to_list())
    latest: dict[str, dict] = {}
    for record in ok.sort('computed_at', 'run_id', maintain_order=True).to_dicts():
        parsed = parse_output(record['output'])
        latest[parsed['targetId']] = {**parsed, 'content_key': record['text']}

    now = datetime.now(UTC)
    rows = []
    for gene in requests.select('targetId', 'content_key', 'sentences').to_dicts():
        previous = latest.get(gene['targetId'])
        if gene['content_key'] in done or previous is None:
            continue
        sentences = json.loads(gene['sentences'])
        known = {(s['doc'], s['sha256']) for s in previous['sentences']}
        if any(s['strong'] for s in sentences if (s['doc'], s['sha256']) not in known):
            continue
        extraction = renumbered(previous['extraction'], previous['sentences'], sentences)
        if extraction is None:
            continue
        rows.append({
            'text_sha256': text_sha256(gene['content_key']),
            'text': gene['content_key'],
            'model': output.name,
            'model_revision': tag,
            'output': record_output(
                gene['targetId'],
                sentences,
                extraction,
                None,
                previous['content_key'],
                previous['prompt_sha256'],
            ),
            'status': 'ok',
            'error': None,
            'computed_at': now,
            'run_id': run_id,
        })
    logger.info(f'{len(rows)} of {requests.height} genes carried forward')
    return pl.DataFrame(rows, schema=record_schema(pl.String()))


def surfaceome_compute(
    requests: pl.DataFrame,
    output: MoaOutput,
    state_uri: str,
    scratch: Path,
    client: Any = None,
    cache_name: str = f'{NAME}_cache.jsonl',
    **batch_kwargs: Any,
) -> Callable[[list[str]], list[tuple[str | None, str | None]]]:
    """Build the ``compute`` of ``map_texts`` that asks Claude about each gene's sentences.

    Args:
        requests: Output of :py:func:`requests`.
        output: The staged output kind, which names the model and effort.
        state_uri: Where the submitted batch ids are recorded, a path or URI.
        scratch: Local directory for the result cache.
        client: The Anthropic client, ``AnthropicGoogleCloud()`` when ``None``.
        cache_name: The result cache's file name in ``scratch``; one per model keeps each run's cost apart.
        **batch_kwargs: Passed to ``run_batch_cached``.

    Returns:
        A function from content keys to ``(output, error)`` in the order of the keys.
    """
    system_prompt = load_prompt('extract')
    listed = {
        row['content_key']: row for row in requests.select('targetId', 'content_key', 'request', 'sentences').to_dicts()
    }
    cache_path = scratch / cache_name
    prompt_sha = prompt_sha256(system_prompt)

    def compute(keys: list[str]) -> list[tuple[str | None, str | None]]:
        results, errors = run_batch_cached(
            [(key, listed[key]['request']) for key in keys],
            system_prompt=system_prompt,
            response_model=SurfaceExtraction,
            model=output.model,
            effort=output.params['effort'],
            cache_path=cache_path,
            state_uri=state_uri,
            client=client,
            **batch_kwargs,
        )
        usage = read_usage(cache_path)
        out: list[tuple[str | None, str | None]] = []
        for key in keys:
            if key not in results:
                out.append((None, errors.get(key, 'missing')))
                continue
            gene = listed[key]
            result_key = claude.result_key(gene['request'], system_prompt, SurfaceExtraction, output.model)
            out.append((
                record_output(
                    gene['targetId'],
                    json.loads(gene['sentences']),
                    results[key].model_dump(mode='json', by_alias=True),
                    usage.get(result_key),
                    None,
                    prompt_sha,
                ),
                None,
            ))
        return out

    return compute
