"""The text sent to the extractor and to the judge for one gene.

The layout follows the clinical MoA literature input (``clinical_mira/moa/prompts/extract_literature_addendum.txt``):
one block per publication, ``Doc: <id>``, then its sentences one per line. The prompts in ``prompts/`` describe
this layout, so a change here goes with a change there.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from pts.transformers.surfaceome.schemas import SurfaceExtraction

DOC_SEPARATOR = '---'


def _names(values: Iterable[str | None]) -> str:
    distinct = sorted({v for v in values if v})
    return ', '.join(distinct) if distinct else 'none'


def _call(call: Mapping[str, Any]) -> str:
    isoform = f' (isoform {call["isoform"]})' if call.get('isoform') else ''
    return f'- {call["source"]}: {call["location"]}{isoform}'


def _publications(sentences: Sequence[Mapping[str, Any]]) -> list[str]:
    """One block per publication, in the order of each one's first sentence."""
    docs: dict[str, list[Mapping[str, Any]]] = {}
    for sentence in sentences:
        docs.setdefault(sentence['doc'], []).append(sentence)
    blocks = []
    for doc, rows in docs.items():
        year = rows[0].get('year')
        lines = [f'Doc: {doc} ({year if year is not None else "year unknown"})', 'Sentences:']
        lines += [f'[{row.get("section") or "unknown"}] {row["text"]}' for row in rows]
        blocks.append('\n'.join(lines))
    return blocks


def extract_request(gene: Mapping[str, Any], sentences: Sequence[Mapping[str, Any]]) -> str:
    """The extractor's input for one gene.

    Args:
        gene: A row of ``candidates``: ``targetId``, ``approvedSymbol``, ``symbols``, ``uniprotIds`` and
            ``surfaceCalls``.
        sentences: The gene's rows of ``select_sentences``, in selection order: ``doc``, ``year``,
            ``section``, ``label`` and ``text``.

    Returns:
        str: The gene, the names the text-mining tool matched, the database surface calls, then the
        publications separated by ``---``.
    """
    header = [
        f'Gene: {gene["approvedSymbol"]} ({gene["targetId"]})',
        f'Other names: {_names(gene.get("symbols") or [])}',
        f'UniProt: {_names(gene.get("uniprotIds") or [])}',
        f'Names of the gene in these sentences: {_names(s.get("label") for s in sentences)}',
        'Database surface calls (context, not evidence):',
        *[_call(call) for call in gene.get('surfaceCalls') or []],
        '',
        'Publications:',
    ]
    return '\n'.join(header) + '\n' + f'\n{DOC_SEPARATOR}\n'.join(_publications(sentences)) + '\n'


def judge_request(extract_text: str, extraction: SurfaceExtraction) -> str:
    """The judge's input: the extractor's input unchanged, then the extraction as JSON."""
    answer = json.dumps(extraction.model_dump(mode='json', by_alias=True), indent=1, sort_keys=False)
    return f'SENTENCES:\n{extract_text}\nANNOTATION:\n{answer}\n'
