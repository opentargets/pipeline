"""Localisation keywords: the categories of cell surface evidence a sentence must show to be sent to the model.

The keywords are data (``data/keywords.json``), so they can be tuned without a code change; the file's
sha256 is part of the staging tag. Every category but ``intracellular`` is a Surfaceome hallmark list
copied verbatim (MIT, see ``SURFACEOME_LICENSE``); ``intracellular`` is ours and finds counter-evidence.
A sentence matches a category when any of its patterns matches the sentence alone and, for a category with
``requires`` (ours: their patterns were written for papers already retrieved on a surface query, and on the
whole literature they also match any mass spectrometry, gene list or inhibitor assay), any of those too.
"""

from __future__ import annotations

import hashlib
import json
from importlib import resources
from typing import Any

import polars as pl

DATA_PACKAGE = 'pts.transformers.surfaceome.data'
KEYWORDS_FILE = 'keywords.json'


def _raw() -> bytes:
    return (resources.files(DATA_PACKAGE) / KEYWORDS_FILE).read_bytes()


def load_keywords() -> dict[str, Any]:
    """The packaged keyword file: ``version``, ``case_insensitive``, ``source``, ``requires`` and ``categories``."""
    return json.loads(_raw().decode('utf-8'))


def keywords_sha256() -> str:
    """The sha256 hex of the packaged keyword file, as bytes."""
    return hashlib.sha256(_raw()).hexdigest()


def category_pattern(patterns: list[str], case_insensitive: bool) -> str:
    """One regex that matches when any of ``patterns`` does."""
    joined = '|'.join(f'(?:{pattern})' for pattern in patterns)
    return f'(?i){joined}' if case_insensitive else joined


def matched_categories(text: pl.Expr, keywords: dict[str, Any] | None = None) -> pl.Expr:
    """The categories ``text`` matches, in file order; an empty list when none.

    Args:
        text: The sentence.
        keywords: The keyword file, :py:func:`load_keywords` when ``None``.
    """
    keywords = keywords or load_keywords()
    flags = keywords['case_insensitive']
    hits = []
    for name, spec in keywords['categories'].items():
        hit = text.str.contains(category_pattern(spec['patterns'], flags))
        if spec.get('requires'):
            hit &= text.str.contains(category_pattern(spec['requires'], flags))
        hits.append(pl.when(hit).then(pl.lit(name)))
    return pl.concat_list(hits).list.drop_nulls()


def category_weights(keywords: dict[str, Any] | None = None) -> dict[str, float]:
    """The weight of each category."""
    keywords = keywords or load_keywords()
    return {name: float(spec['weight']) for name, spec in keywords['categories'].items()}
