"""The text sent to the extractor and to the judge for one gene.

The layout follows the clinical MoA literature input (``clinical_mira/moa/prompts/extract_literature_addendum.txt``):
one block per publication, ``Doc: <id>``, then its sentences one per line. The gene's UniProt annotation comes
first as one more block, ``Doc: uniprot:<accession>``, whose lines (its locations and function text) can be
cited like sentences. Every line starts with its number, ``S<n>``: its position, from 1, in the gene's sentence
list, which a claim cites (:py:func:`sentence_label`). The prompts in ``prompts/`` describe this layout, so a change
here goes with a change there.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from pts.transformers.surfaceome.schemas import SurfaceExtraction

DOC_SEPARATOR = '---'

UNIPROT_DOC = 'uniprot:'
"""The prefix of the UniProt block's doc id; the accession follows."""

UNIPROT_SECTIONS = ('uniprot_location', 'uniprot_function')
"""The section of a UniProt line: a subcellular location, or function text."""

_PUBMED_REFS = re.compile(r'\s*\((?:PubMed|ECO):[^()]*\)')


def _names(values: Iterable[str | None]) -> str:
    distinct = sorted({v for v in values if v})
    return ', '.join(distinct) if distinct else 'none'


def _call(call: Mapping[str, Any]) -> str:
    isoform = f' (isoform {call["isoform"]})' if call.get('isoform') else ''
    return f'- {call["source"]}: {call["location"]}{isoform}'


def _function_text(text: str) -> str:
    """UniProt function text without its PubMed and evidence references."""
    text = re.sub(r'\s+', ' ', _PUBMED_REFS.sub('', text)).strip()
    return re.sub(r'\.{2,}$', '.', re.sub(r'\s+([.,;])', r'\1', text))


def uniprot_lines(gene: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The gene's UniProt annotation as sentence rows of one doc, ``uniprot:<first Swiss-Prot accession>``.

    One ``uniprot_location`` row per UniProt location (with its isoform, if any), then one ``uniprot_function``
    row per function text, references removed. The rows have ``doc``, ``pmid`` and ``pmcid`` (null),
    ``section``, ``year`` (null), ``label`` (null), ``text`` and ``score`` (0, never strong). Empty when the
    gene has no Swiss-Prot accession or no annotation.
    """
    accessions = sorted(gene.get('uniprotIds') or [])
    if not accessions:
        return []
    texts = [
        ('uniprot_location', call['location'] + (f' (isoform {call["isoform"]})' if call.get('isoform') else ''))
        for call in gene.get('uniprotLocations') or []
    ]
    texts += [('uniprot_function', _function_text(text)) for text in gene.get('functionDescriptions') or []]
    doc = f'{UNIPROT_DOC}{accessions[0]}'
    rows, seen = [], set()
    for section, text in texts:
        if text and (section, text) not in seen:
            seen.add((section, text))
            rows.append({
                'doc': doc,
                'pmid': None,
                'pmcid': None,
                'section': section,
                'year': None,
                'label': None,
                'text': text,
                'score': 0.0,
            })
    return rows


def literature_count(sentences: Sequence[Mapping[str, Any]]) -> int:
    """How many of a request's sentences are from publications, not the UniProt block."""
    return sum(not s['doc'].startswith(UNIPROT_DOC) for s in sentences)


def sentence_label(number: int) -> str:
    """The label of the sentence at 1-based position ``number`` of a gene's sentence list."""
    return f'S{number}'


def _publications(sentences: Sequence[Mapping[str, Any]]) -> list[str]:
    """One block per publication, in the order of each one's first sentence; each line numbered by its position."""
    docs: dict[str, list[tuple[int, Mapping[str, Any]]]] = {}
    for number, sentence in enumerate(sentences, start=1):
        docs.setdefault(sentence['doc'], []).append((number, sentence))
    blocks = []
    for doc, rows in docs.items():
        year = rows[0][1].get('year')
        if doc.startswith(UNIPROT_DOC):
            lines = [f'Doc: {doc} (UniProt annotation)', 'Sentences:']
        else:
            lines = [f'Doc: {doc} ({year if year is not None else "year unknown"})', 'Sentences:']
        lines += [f'{sentence_label(n)} [{row.get("section") or "unknown"}] {row["text"]}' for n, row in rows]
        blocks.append('\n'.join(lines))
    return blocks


def extract_request(gene: Mapping[str, Any], sentences: Sequence[Mapping[str, Any]]) -> str:
    """The extractor's input for one gene.

    Args:
        gene: A row of ``candidates``: ``targetId``, ``approvedSymbol``, ``symbols``, ``uniprotIds`` and
            ``surfaceCalls``.
        sentences: The gene's :py:func:`uniprot_lines`, then its rows of ``select_sentences`` in selection
            order: ``doc``, ``year``, ``section``, ``label`` and ``text``. A line's number is its position here.

    Returns:
        str: The gene, the names the text-mining tool matched, the HPA and GO surface calls (UniProt's are
        in the UniProt block), then the UniProt block and the publications separated by ``---``.
    """
    header = [
        f'Gene: {gene["approvedSymbol"]} ({gene["targetId"]})',
        f'Other names: {_names(gene.get("symbols") or [])}',
        f'UniProt: {_names(gene.get("uniprotIds") or [])}',
        f'Names of the gene in these sentences: {_names(s.get("label") for s in sentences)}',
        'HPA and GO surface calls (context, not evidence):',
        *[_call(call) for call in gene.get('surfaceCalls') or [] if call['source'] != 'uniprot'],
        '',
        'Publications:',
    ]
    return '\n'.join(header) + '\n' + f'\n{DOC_SEPARATOR}\n'.join(_publications(sentences)) + '\n'


def judge_request(extract_text: str, extraction: SurfaceExtraction) -> str:
    """The judge's input: the extractor's input unchanged, then the extraction as JSON."""
    answer = json.dumps(extraction.model_dump(mode='json', by_alias=True), indent=1, sort_keys=False)
    return f'SENTENCES:\n{extract_text}\nANNOTATION:\n{answer}\n'
