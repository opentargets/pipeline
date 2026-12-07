"""Localisation keywords: the categories of cell surface evidence a sentence must show to be sent to the model.

The keywords are data (``data/keywords.json``), so they can be tuned without a code change; the file's
sha256 is part of the staging tag. Every category but ``intracellular`` is a Surfaceome hallmark list
copied verbatim (MIT, see ``SURFACEOME_LICENSE``); ``intracellular`` is ours and finds counter-evidence.
A sentence matches a category when any of its patterns matches the sentence alone and its paper passes the
category's gate. The gate is their discovery, also copied verbatim: they run the patterns only on papers a
Europe PMC search (the gene AND every ``query_clauses`` clause) or a PubTator search (the gene and the
``pubtator_terms``) found. We have no search, so a paper passes when every clause matches one of its matched
sentences, or every PubTator term does. ``intracellular`` has no gate.
"""

from __future__ import annotations

import hashlib
import json
import re
from importlib import resources
from typing import Any

import polars as pl

DATA_PACKAGE = 'pts.transformers.surfaceome.data'
KEYWORDS_FILE = 'keywords.json'

CLAUSE = re.compile(r'\(\s*"[^"]+"(?:\s+OR\s+"[^"]+")*\s*\)')
"""A query clause as their catalog writes them: quoted phrases joined by OR, in parentheses."""


def _raw() -> bytes:
    return (resources.files(DATA_PACKAGE) / KEYWORDS_FILE).read_bytes()


def load_keywords() -> dict[str, Any]:
    """The packaged keyword file: ``version``, ``case_insensitive``, ``source``, ``paper_gate`` and ``categories``."""
    return json.loads(_raw().decode('utf-8'))


def keywords_sha256() -> str:
    """The sha256 hex of the packaged keyword file, as bytes."""
    return hashlib.sha256(_raw()).hexdigest()


def category_pattern(patterns: list[str], case_insensitive: bool) -> str:
    """One regex that matches when any of ``patterns`` does."""
    joined = '|'.join(f'(?:{pattern})' for pattern in patterns)
    return f'(?i){joined}' if case_insensitive else joined


def matched_categories(
    text: pl.Expr, keywords: dict[str, Any] | None = None, gates: dict[str, pl.Expr] | None = None
) -> pl.Expr:
    """The categories ``text`` matches, in file order; an empty list when none.

    Args:
        text: The sentence.
        keywords: The keyword file, :py:func:`load_keywords` when ``None``.
        gates: Whether the sentence's paper passes each gated category's gate (:py:func:`paper_gates`); a
            gated category missing from it, or every one when ``None``, is not gated.
    """
    keywords = keywords or load_keywords()
    flags = keywords['case_insensitive']
    gates = gates or {}
    hits = []
    for name, spec in keywords['categories'].items():
        hit = text.str.contains(category_pattern(spec['patterns'], flags))
        if name in gates:
            hit &= gates[name]
        hits.append(pl.when(hit).then(pl.lit(name)))
    return pl.concat_list(hits).list.drop_nulls()


def phrase_pattern(phrase: str) -> str:
    """A regex for a quoted Europe PMC phrase: its word tokens in order, any punctuation or space between.

    Europe PMC matches a quoted phrase on tokens, ignoring case and punctuation, so ``"Na+/K+-ATPase"`` is
    ``Na K ATPase``. Raises ``ValueError`` for a phrase without a word token.
    """
    tokens = re.findall(r'\w+', phrase)
    if not tokens:
        raise ValueError(f'phrase {phrase!r} has no word token')
    return r'\b' + r'\W+'.join(tokens) + r'\b'


def clause_pattern(clause: str) -> str:
    """One regex that matches when any phrase of a query clause does; raises ``ValueError`` on another syntax."""
    if not CLAUSE.fullmatch(clause.strip()):
        raise ValueError(f'query clause {clause!r} is not quoted phrases joined by OR')
    return '|'.join(f'(?:{phrase_pattern(phrase)})' for phrase in re.findall(r'"([^"]+)"', clause))


def gated(keywords: dict[str, Any] | None = None) -> list[str]:
    """The categories with a paper gate, in file order."""
    keywords = keywords or load_keywords()
    return [name for name, spec in keywords['categories'].items() if spec.get('query_clauses')]


def paper_gates(texts: pl.DataFrame, keywords: dict[str, Any] | None = None) -> pl.DataFrame:
    """Which gated categories each paper passes, from its sentences.

    Args:
        texts: ``pub`` and ``text``, every sentence of the papers to check.
        keywords: The keyword file.

    Returns:
        pl.DataFrame: ``pub`` and one boolean ``gate_<category>`` column per gated category: true when every
        query clause matches some sentence of the paper, or every PubTator term does.
    """
    keywords = keywords or load_keywords()
    flags = '(?i)' if keywords['case_insensitive'] else ''
    columns: dict[str, list[str]] = {}
    checks = []
    for name in gated(keywords):
        spec = keywords['categories'][name]
        clauses = [clause_pattern(c) for c in spec['query_clauses']]
        terms = [phrase_pattern(t) for t in spec['pubtator_terms'].split()]
        columns[name] = []
        for kind, patterns in (('q', clauses), ('t', terms)):
            for i, pattern in enumerate(patterns):
                column = f'_{name}_{kind}{i}'
                columns[name].append(column)
                checks.append(pl.col('text').str.contains(flags + pattern).any().alias(column))
    found = texts.group_by('pub').agg(checks)
    gates = []
    for name in gated(keywords):
        clause_cols = [c for c in columns[name] if c.startswith(f'_{name}_q')]
        term_cols = [c for c in columns[name] if c.startswith(f'_{name}_t')]
        gate = pl.all_horizontal(clause_cols)
        if term_cols:
            gate |= pl.all_horizontal(term_cols)
        gates.append(gate.alias(f'gate_{name}'))
    return found.select('pub', *gates)


def category_weights(keywords: dict[str, Any] | None = None) -> dict[str, float]:
    """The weight of each category."""
    keywords = keywords or load_keywords()
    return {name: float(spec['weight']) for name, spec in keywords['categories'].items()}
