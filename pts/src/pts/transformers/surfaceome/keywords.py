"""Localisation keywords: the categories of cell surface evidence a sentence must show to be sent to the model.

The keywords are data (``data/keywords.json``), so they can be tuned without a code change; the file's
sha256 is part of the staging tag. Every category but ``intracellular`` is a Surfaceome hallmark list
copied verbatim (MIT, see ``SURFACEOME_LICENSE``); ``intracellular`` is ours and finds counter-evidence.
A sentence matches a category when any of its patterns matches the sentence alone and its paper passes the
category's gate. The gate is their discovery, also copied verbatim: they run the patterns only on papers a
Europe PMC search (the gene AND every ``query_clauses`` clause) or a PubTator search (the gene and the
``pubtator_terms``) found. We have no search, so a paper passes when every clause matches one of its matched
sentences, or every PubTator term does. ``intracellular`` has no gate. Ours, recorded under ``amendments`` in
the file: two of their patterns are narrowed, and a category's ``ungated_patterns`` match without the gate.

Three more categories are their topic-search anchors (``topology``, ``structure``, ``ptm``): a sentence matches
when it contains one of their terms. Within a category, a sentence is ranked by their snippet score
(:py:func:`category_scores`).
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
    """The packaged keyword file.

    It holds ``version``, ``case_insensitive``, ``source``, the notes, the ranking constants
    (``default_section_weight``, ``hallmark_cap``, ``section_names``) and ``categories``.
    """
    return json.loads(_raw().decode('utf-8'))


def keywords_sha256() -> str:
    """The sha256 hex of the packaged keyword file, as bytes."""
    return hashlib.sha256(_raw()).hexdigest()


def category_pattern(patterns: list[str], case_insensitive: bool) -> str:
    """One regex that matches when any of ``patterns`` does."""
    joined = '|'.join(f'(?:{pattern})' for pattern in patterns)
    return f'(?i){joined}' if case_insensitive else joined


def category_patterns(spec: dict[str, Any]) -> list[str]:
    """A category's regexes: its ``patterns`` and ``ungated_patterns``, or a topic anchor's ``topic_terms``."""
    if 'patterns' not in spec:
        return [phrase_pattern(term) for term in spec['topic_terms']]
    return [*spec['patterns'], *spec.get('ungated_patterns', [])]


def matched_categories(
    text: pl.Expr, keywords: dict[str, Any] | None = None, gates: dict[str, pl.Expr] | None = None
) -> pl.Expr:
    """The categories ``text`` matches, in file order; an empty list when none.

    Args:
        text: The sentence.
        keywords: The keyword file, :py:func:`load_keywords` when ``None``.
        gates: Whether the sentence's paper passes each gated category's gate (:py:func:`paper_gates`); a
            gated category missing from it, or every one when ``None``, is not gated. A sentence matching
            one of the category's ``ungated_patterns`` (ours) matches whatever its gate.
    """
    keywords = keywords or load_keywords()
    flags = keywords['case_insensitive']
    gates = gates or {}
    hits = []
    for name, spec in keywords['categories'].items():
        hit = text.str.contains(category_pattern(category_patterns(spec), flags))
        if name in gates:
            hit &= gates[name]
            if spec.get('ungated_patterns'):
                hit |= text.str.contains(category_pattern(spec['ungated_patterns'], flags))
        hits.append(pl.when(hit).then(pl.lit(name)))
    return pl.concat_list(hits).list.drop_nulls()


def category_scores(section: pl.Expr, text: pl.Expr, keywords: dict[str, Any] | None = None) -> dict[str, pl.Expr]:
    """Their snippet score of a sentence in each category: section weight plus patterns matched, capped.

    Args:
        section: The sentence's Europe PMC section label (the first, when several).
        text: The sentence.
        keywords: The keyword file.

    Returns:
        dict[str, pl.Expr]: Per category, the weight of the section in that category (``section_names`` maps the
        label to theirs; an unlisted section weighs ``default_section_weight``) plus how many of the category's
        patterns match, at most ``hallmark_cap``. Their bonus for naming the target is left out: every sentence
        here names it.
    """
    keywords = keywords or load_keywords()
    flags = '(?i)' if keywords['case_insensitive'] else ''
    named = section.replace_strict(keywords['section_names'], default=None, return_dtype=pl.String)
    scores = {}
    for name, spec in keywords['categories'].items():
        weights = spec.get('section_weights') or {}
        weight = named.replace_strict(weights, default=keywords['default_section_weight'], return_dtype=pl.Float64)
        hits = pl.sum_horizontal([text.str.contains(flags + p).cast(pl.Float64) for p in category_patterns(spec)])
        scores[name] = weight.fill_null(keywords['default_section_weight']) + pl.min_horizontal(
            hits, pl.lit(keywords['hallmark_cap'])
        )
    return scores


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


def _gate_checks(keywords: dict[str, Any]) -> tuple[dict[str, str], dict[str, tuple[list[str], list[str]]]]:
    """Each gate column's regex, and each gated category's query clause and PubTator term columns."""
    flags = '(?i)' if keywords['case_insensitive'] else ''
    patterns: dict[str, str] = {}
    columns: dict[str, tuple[list[str], list[str]]] = {}
    for name in gated(keywords):
        spec = keywords['categories'][name]
        clauses = [clause_pattern(c) for c in spec['query_clauses']]
        terms = [phrase_pattern(t) for t in spec['pubtator_terms'].split()]
        names = []
        for kind, found in (('q', clauses), ('t', terms)):
            kind_names = [f'_{name}_{kind}{i}' for i in range(len(found))]
            patterns.update({column: flags + pattern for column, pattern in zip(kind_names, found, strict=True)})
            names.append(kind_names)
        columns[name] = (names[0], names[1])
    return patterns, columns


def title_dropped(section: pl.Expr, text: pl.Expr, keywords: dict[str, Any] | None = None) -> pl.Expr:
    """Whether the sentence is a title matching one of their drop patterns (drug review, atlas)."""
    keywords = keywords or load_keywords()
    flags = keywords['case_insensitive']
    return (section == 'title') & text.str.contains(category_pattern(list(keywords['title_patterns'].values()), flags))


def gate_evidence(texts: pl.DataFrame, keywords: dict[str, Any] | None = None) -> pl.DataFrame:
    """Which query clauses and PubTator terms each paper's sentences hold, for one part of the match.

    Args:
        texts: ``pub``, ``section`` (the first Europe PMC label) and ``text``, sentences of the papers to check.
        keywords: The keyword file.

    Returns:
        pl.DataFrame: ``pub``, one boolean column per clause and term, and ``title_drop`` (a title matches their
        drop patterns). The parts of one paper found in several match files are combined by
        :py:func:`combine_gates`.
    """
    keywords = keywords or load_keywords()
    patterns, _ = _gate_checks(keywords)
    return texts.group_by('pub').agg(
        *(pl.col('text').str.contains(pattern).any().alias(column) for column, pattern in patterns.items()),
        title_drop=title_dropped(pl.col('section'), pl.col('text'), keywords).any(),
    )


def combine_gates(evidence: pl.DataFrame, keywords: dict[str, Any] | None = None) -> pl.DataFrame:
    """Which gated categories each paper passes, from its :py:func:`gate_evidence` rows in every file.

    Returns:
        pl.DataFrame: ``pub``, one boolean ``gate_<category>`` column per gated category (true when every
        query clause matches some sentence of the paper, or every PubTator term does) and ``title_drop``.
    """
    keywords = keywords or load_keywords()
    patterns, columns = _gate_checks(keywords)
    gates = []
    for name, (clause_cols, term_cols) in columns.items():
        gate = pl.all_horizontal(clause_cols)
        if term_cols:
            gate |= pl.all_horizontal(term_cols)
        gates.append(gate.alias(f'gate_{name}'))
    return evidence.group_by('pub').agg(pl.col(*patterns, 'title_drop').any()).select('pub', *gates, 'title_drop')


def paper_gates(texts: pl.DataFrame, keywords: dict[str, Any] | None = None) -> pl.DataFrame:
    """Which gated categories each paper passes, from all of its sentences (:py:func:`combine_gates`)."""
    keywords = keywords or load_keywords()
    return combine_gates(gate_evidence(texts, keywords), keywords)


def category_weights(keywords: dict[str, Any] | None = None) -> dict[str, float]:
    """The weight of each category."""
    keywords = keywords or load_keywords()
    return {name: float(spec['weight']) for name, spec in keywords['categories'].items()}
