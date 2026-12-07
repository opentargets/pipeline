"""The sentences each candidate gene sends to the model: keyword filter, prioritisation and cap.

Input is the literature match dataset of the input release, whose gene ids can lag the release being
built by one release. A sentence is kept for a gene when Europe PMC tagged the gene in it (a valid
``GP`` match mapped to the gene), it has a PubMed or PMC id (a Europe PMC preprint's ``PPR`` id, which the
match keeps as its ``pmid``, is not one: the release's ``pmid`` is digits, and their discovery skips preprints
too) and it matches at least one keyword category, its paper passing that category's gate (``keywords``).

The budget is theirs, per category (``evidence_retrieval`` defaults): for each gene and category, the
``papers_per_category`` papers whose best sentence in that category scores highest, and from each the
``per_pub`` best sentences in that category. A sentence ranks by their snippet score in the category
(``keywords.category_scores``), then year (newest first), then a fixed hash. A sentence picked for several
categories is sent once.
"""

from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import polars as pl
from loguru import logger

from pts.transformers.surfaceome import keywords as kw
from pts.transformers.surfaceome.storage import atomic_write, parquet_files

PAPERS_PER_CATEGORY = 5
"""Papers per gene and category: their ``evidence_retrieval`` ``max_papers`` default."""

PER_PUB = 3
"""Sentences per paper and category: their ``max_snippets_per_paper`` default."""

MIN_CHARS = 30
MAX_CHARS = 1200

PMID = r'^\d+$'
"""A PubMed id; any other ``pmid`` of the match is treated as missing."""

MATCH_COLUMNS = ['pmid', 'pmcid', 'section', 'year', 'type', 'mappedId', 'label', 'text', 'isValid']
"""Columns read from the literature match."""

HASH_SEED = 7

ROW_COLUMNS = [
    'targetId', 'category', 'pub', 'pmid', 'pmcid', 'section', 'year', 'label', 'text', 'h', 'categories', 'score',
    'cscore',
]
"""Columns of a kept sentence, one row per category it is kept for. ``categories`` lists every category it
matches; ``score`` is their best weight (ours, for carry-forward); ``cscore`` is their snippet score in
``category``."""

RANK = (['cscore', 'year', 'h', 'text'], [True, True, False, False])
"""The ranking within a category: snippet score, newest year, hash, then text for full determinism."""


def keep_sentences(
    match: pl.DataFrame,
    targets: list[str],
    keywords: dict[str, Any],
    papers_per_category: int = PAPERS_PER_CATEGORY,
    per_pub: int = PER_PUB,
) -> pl.DataFrame:
    """Reduce one match file to the keyword sentences of the candidate genes.

    Keeps, per gene and category, the best ``per_pub`` sentences of each paper and only the papers whose best
    sentence ranks in the top ``papers_per_category`` in this file. Across files this keeps every sentence
    :py:func:`select_sentences` can pick, as long as a paper's matches sit in one file. A paper's gates are read
    from every sentence of the file that has the paper's id, whatever it tagged.

    Args:
        match: Rows of one match file with the ``MATCH_COLUMNS`` columns.
        targets: The candidate gene ids.
        keywords: The keyword file.
        papers_per_category: Papers per gene and category that will be selected.
        per_pub: Sentences per paper and category that will be selected.

    Returns:
        pl.DataFrame: The ``ROW_COLUMNS`` of the kept sentences.
    """
    weights = kw.category_weights(keywords)
    by, descending = RANK
    papers = (
        match
        .with_columns(
            text=pl.col('text').str.strip_chars(),
            pmid=pl.when(pl.col('pmid').str.contains(PMID)).then('pmid'),
        )
        .with_columns(pub=pl.coalesce('pmid', 'pmcid'))
        .filter(pl.col('pub').is_not_null())
    )
    rows = (
        papers
        .filter(pl.col('isValid') & (pl.col('type') == 'GP') & pl.col('mappedId').is_in(targets))
        .filter(pl.col('text').str.len_chars().is_between(MIN_CHARS, MAX_CHARS))
        .with_columns(categories=kw.matched_categories(pl.col('text'), keywords))
        .filter(pl.col('categories').list.len() > 0)
    )
    gates = kw.paper_gates(
        papers.join(rows.select('pub').unique(), on='pub', how='semi').select('pub', 'text').unique(), keywords
    )
    gate_of = {name: pl.col(f'gate_{name}').fill_null(value=False) for name in kw.gated(keywords)}
    scores = kw.category_scores(pl.col('section').str.split(',').list.first(), pl.col('text'), keywords)
    rows = (
        rows
        .join(gates, on='pub', how='left')
        .with_columns(categories=kw.matched_categories(pl.col('text'), keywords, gate_of))
        .filter(pl.col('categories').list.len() > 0)
        .with_columns(
            targetId='mappedId',
            h=pl.col('text').hash(seed=HASH_SEED),
            score=pl
            .col('categories')
            .list.eval(pl.element().replace_strict(weights, return_dtype=pl.Float64))
            .list.max(),
            **{f'_s_{name}': score for name, score in scores.items()},
        )
        .with_columns(category=pl.col('categories'))
        .explode('category')
        .with_columns(cscore=pl.coalesce([pl.when(pl.col('category') == n).then(f'_s_{n}') for n in scores]))
        .sort(
            ['targetId', 'category', 'pub', 'text', *by, 'section'],
            descending=[False, False, False, False, *descending, False],
            nulls_last=True,
        )
        .unique(['targetId', 'category', 'pub', 'text'], keep='first', maintain_order=True)
        .sort(
            ['targetId', 'category', 'pub', *by],
            descending=[False, False, False, *descending],
            nulls_last=True,
            maintain_order=True,
        )
        .filter(pl.int_range(pl.len()).over('targetId', 'category', 'pub') < per_pub)
    )
    best = (
        rows
        .group_by('targetId', 'category', 'pub', maintain_order=True)
        .first()
        .sort(['targetId', 'category', *by, 'pub'], descending=[False, False, *descending, False], nulls_last=True)
        .filter(pl.int_range(pl.len()).over('targetId', 'category') < papers_per_category)
        .select('targetId', 'category', 'pub')
    )
    return rows.join(best, on=['targetId', 'category', 'pub'], how='semi').select(ROW_COLUMNS)


def sentence_pass(
    match_uri: str,
    targets: list[str],
    keywords: dict[str, Any],
    workers: int,
    scratch: Path,
    papers_per_category: int = PAPERS_PER_CATEGORY,
    per_pub: int = PER_PUB,
) -> Path:
    """Run :py:func:`keep_sentences` over every parquet file of a literature match directory.

    Each file is written to ``<scratch>/sentences/<name>.parquet``; a file whose output exists is skipped,
    so a scratch directory belongs to one set of candidates, keywords and limits.

    Returns:
        The directory of the per-file outputs.

    Raises:
        ValueError: If ``match_uri`` holds no parquet files.
    """
    files = parquet_files(match_uri)
    out_dir = scratch / 'sentences'
    out_dir.mkdir(parents=True, exist_ok=True)

    def one(path: str) -> None:
        out = out_dir / f'{Path(path).stem}.parquet'
        if out.exists():
            return
        started = time.time()
        match = pl.read_parquet(path, columns=MATCH_COLUMNS)
        kept = keep_sentences(match, targets, keywords, papers_per_category, per_pub)
        atomic_write(kept, out)
        logger.info(f'{out.stem}: {match.height} rows, {kept.height} kept in {time.time() - started:.0f}s')

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, files))
    return out_dir


def select_sentences(
    sentences: pl.DataFrame,
    papers_per_category: int = PAPERS_PER_CATEGORY,
    per_pub: int = PER_PUB,
    keywords: dict[str, Any] | None = None,
) -> pl.DataFrame:
    """Pick the sentences each gene sends to the model, deterministically.

    Per gene and category: a text repeated across papers keeps its best row; each paper's sentences are
    numbered by rank (``nth_in_pub``) and the first ``per_pub`` kept; papers are ranked by their best sentence
    (``paper_rank``) and the first ``papers_per_category`` kept. A sentence picked for several categories is
    kept once, under the first of them in file order.

    Args:
        sentences: Rows with the ``ROW_COLUMNS`` columns, from every file.
        papers_per_category: Papers per gene and category.
        per_pub: Sentences per paper and category.
        keywords: The keyword file, for the category order.

    Returns:
        pl.DataFrame: The input columns plus ``nth_in_pub``, ``paper_rank`` and ``doc`` (``pmid<id>``, else the
        lowercased PMC id), one row per gene and text, ordered by gene, category, paper rank and ``nth_in_pub``.
    """
    keywords = keywords or kw.load_keywords()
    order = {name: i for i, name in enumerate(keywords['categories'])}
    by, descending = RANK
    ranked = (
        sentences
        .sort(
            ['targetId', 'category', 'text', *by, 'pub', 'section'],
            descending=[False, False, False, *descending, False, False],
            nulls_last=True,
        )
        .unique(['targetId', 'category', 'text'], keep='first', maintain_order=True)
        .sort(['targetId', 'category', 'pub', *by], descending=[False, False, False, *descending], nulls_last=True)
        .with_columns(nth_in_pub=pl.int_range(pl.len()).over('targetId', 'category', 'pub'))
        .filter(pl.col('nth_in_pub') < per_pub)
    )
    papers = (
        ranked
        .filter(pl.col('nth_in_pub') == 0)
        .sort(['targetId', 'category', *by, 'pub'], descending=[False, False, *descending, False], nulls_last=True)
        .with_columns(paper_rank=pl.int_range(pl.len()).over('targetId', 'category'))
        .filter(pl.col('paper_rank') < papers_per_category)
        .select('targetId', 'category', 'pub', 'paper_rank')
    )
    return (
        ranked
        .join(papers, on=['targetId', 'category', 'pub'], how='inner')
        .with_columns(corder=pl.col('category').replace_strict(order, return_dtype=pl.Int32))
        .sort(['targetId', 'corder', 'paper_rank', 'nth_in_pub', 'text'])
        .unique(['targetId', 'text'], keep='first', maintain_order=True)
        .drop('corder')
        .with_columns(
            doc=pl
            .when(pl.col('pmid').is_not_null())
            .then('pmid' + pl.col('pmid'))
            .otherwise(pl.col('pmcid').str.to_lowercase())
        )
    )


def sha256(text: str) -> str:
    """The sha256 hex of a sentence."""
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def content_key(target_id: str, sentences: list[dict[str, Any]]) -> str:
    """Key a gene's request by its selected sentences alone.

    Args:
        target_id: The gene id.
        sentences: Dicts with ``doc`` and ``sha256``, in any order.

    Returns:
        ``<target_id>|`` followed by the sha256 hex of ``json.dumps`` of the sorted ``[doc, sha256]`` pairs.
    """
    pairs = sorted([s['doc'], s['sha256']] for s in sentences)
    return f'{target_id}|{sha256(json.dumps(pairs))}'
