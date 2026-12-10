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
from typing import TYPE_CHECKING, Any

import polars as pl
from loguru import logger

from pts.transformers.surfaceome import keywords as kw
from pts.transformers.surfaceome.storage import atomic_write, parquet_files

if TYPE_CHECKING:
    from collections.abc import Callable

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
    'targetId',
    'category',
    'pub',
    'pmid',
    'pmcid',
    'section',
    'year',
    'label',
    'text',
    'h',
    'categories',
    'score',
    'cscore',
    'title_drop',
]
"""Columns of a kept sentence, one row per category it is kept for. ``categories`` lists every category it
matches; ``score`` is their best weight (ours, for carry-forward); ``cscore`` is their snippet score in
``category``; ``title_drop`` marks a paper whose title matches their drop patterns."""

RANK = (['cscore', 'year', 'h', 'text'], [True, True, False, False])
"""The ranking within a category: snippet score, newest year, hash, then text for full determinism."""


def _papers(match: pl.DataFrame) -> pl.DataFrame:
    """The match rows with a PubMed or PMC id, keyed by ``pub`` (the PubMed id, else the PMC id)."""
    return (
        match
        .with_columns(
            text=pl.col('text').str.strip_chars(),
            pmid=pl.when(pl.col('pmid').str.contains(PMID)).then('pmid'),
        )
        .with_columns(pub=pl.coalesce('pmid', 'pmcid'))
        .filter(pl.col('pub').is_not_null())
    )


def candidate_rows(match: pl.DataFrame, targets: list[str], keywords: dict[str, Any]) -> pl.DataFrame:
    """The sentences of one match file that tag a candidate gene and match a category, before the gates.

    Returns:
        pl.DataFrame: The match columns plus ``pub`` and ``categories`` (every category the text matches).
    """
    return (
        _papers(match)
        .filter(pl.col('isValid') & (pl.col('type') == 'GP') & pl.col('mappedId').is_in(targets))
        .filter(pl.col('text').str.len_chars().is_between(MIN_CHARS, MAX_CHARS))
        .with_columns(categories=kw.matched_categories(pl.col('text'), keywords))
        .filter(pl.col('categories').list.len() > 0)
    )


def gate_evidence(match: pl.DataFrame, pubs: pl.DataFrame, keywords: dict[str, Any]) -> pl.DataFrame:
    """:py:func:`keywords.gate_evidence` of one match file for the papers in ``pubs``.

    Every sentence of the file with the paper's id is read, whatever it tagged.
    """
    texts = (
        _papers(match)
        .join(pubs, on='pub', how='semi')
        .select('pub', pl.col('section').str.split(',').list.first(), 'text')
        .unique()
    )
    return kw.gate_evidence(texts, keywords)


def keep_rows(
    rows: pl.DataFrame, gates: pl.DataFrame, keywords: dict[str, Any], per_pub: int = PER_PUB
) -> pl.DataFrame:
    """Apply the paper gates to :py:func:`candidate_rows`, score each category and keep each paper's best.

    Keeps, per gene, category and paper, the ``per_pub`` best sentences of these rows; across files that is
    every sentence :py:func:`select_sentences` can pick.

    Args:
        rows: :py:func:`candidate_rows` of one or more match files.
        gates: :py:func:`keywords.combine_gates` over every match file.
        keywords: The keyword file.
        per_pub: Sentences per paper and category that will be selected.

    Returns:
        pl.DataFrame: The ``ROW_COLUMNS`` of the kept sentences.
    """
    weights = kw.category_weights(keywords)
    by, descending = RANK
    gate_of = {name: pl.col(f'gate_{name}').fill_null(value=False) for name in kw.gated(keywords)}
    scores = kw.category_scores(pl.col('section').str.split(',').list.first(), pl.col('text'), keywords)
    return (
        rows
        .join(gates, on='pub', how='left')
        .with_columns(categories=kw.matched_categories(pl.col('text'), keywords, gate_of))
        .filter(pl.col('categories').list.len() > 0)
        .with_columns(
            targetId='mappedId',
            h=pl.col('text').hash(seed=HASH_SEED),
            title_drop=pl.col('title_drop').fill_null(value=False),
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
        .select(ROW_COLUMNS)
    )


def keep_sentences(
    match: pl.DataFrame, targets: list[str], keywords: dict[str, Any], per_pub: int = PER_PUB
) -> pl.DataFrame:
    """:py:func:`keep_rows` of a match held whole in one frame, its gates read from every row."""
    rows = candidate_rows(match, targets, keywords)
    evidence = gate_evidence(match, rows.select('pub').unique(), keywords)
    return keep_rows(rows, kw.combine_gates(evidence, keywords), keywords, per_pub)


def sentence_pass(
    match_uri: str,
    targets: list[str],
    keywords: dict[str, Any],
    workers: int,
    scratch: Path,
    per_pub: int = PER_PUB,
) -> Path:
    """Run the selection over every parquet file of a literature match directory, in three passes.

    A paper's sentences are spread over many match files, so its gates need all of them:

    1. :py:func:`candidate_rows` of each file, to ``<scratch>/candidates``.
    2. :py:func:`gate_evidence` of each file for every candidate paper, to ``<scratch>/gate_evidence``,
       then :py:func:`keywords.combine_gates` over all files.
    3. :py:func:`keep_rows` of each candidate file with those gates, to ``<scratch>/kept``.

    A file whose output exists is skipped, so a scratch directory belongs to one set of candidates, keywords
    and limits.

    Returns:
        The directory of the per-file outputs of pass 3.

    Raises:
        ValueError: If ``match_uri`` holds no parquet files.
    """
    files = parquet_files(match_uri)
    dirs = {name: scratch / name for name in ('candidates', 'gate_evidence', 'kept')}
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)

    def each(name: str, paths: list[str], compute: Callable[[str], pl.DataFrame]) -> list[Path]:
        def one(path: str) -> Path:
            out = dirs[name] / f'{Path(path).stem}.parquet'
            if not out.exists():
                started = time.time()
                frame = compute(path)
                atomic_write(frame, out)
                logger.info(f'{name} {out.stem}: {frame.height} rows in {time.time() - started:.0f}s')
            return out

        with ThreadPoolExecutor(workers) as pool:
            return list(pool.map(one, paths))

    def read_match(path: str) -> pl.DataFrame:
        return pl.read_parquet(path, columns=MATCH_COLUMNS)

    candidates = each('candidates', files, lambda path: candidate_rows(read_match(path), targets, keywords))
    pubs = pl.scan_parquet(candidates).select('pub').unique().collect()
    logger.info(f'{pubs.height} candidate papers')
    evidence = each('gate_evidence', files, lambda path: gate_evidence(read_match(path), pubs, keywords))
    gates = kw.combine_gates(pl.scan_parquet(evidence).collect(), keywords)
    each(
        'kept',
        [str(path) for path in candidates],
        lambda path: keep_rows(pl.read_parquet(path), gates, keywords, per_pub),
    )
    return dirs['kept']


def select_sentences(
    sentences: pl.DataFrame,
    papers_per_category: int = PAPERS_PER_CATEGORY,
    per_pub: int = PER_PUB,
    keywords: dict[str, Any] | None = None,
) -> pl.DataFrame:
    """Pick the sentences each gene sends to the model, deterministically.

    A gene with at least ``title_min_papers`` papers first loses the papers whose title matches their drop
    patterns (their pretrim filter). Then, per gene and category: a text repeated across papers keeps its best
    row; each paper's sentences are numbered by rank (``nth_in_pub``) and the first ``per_pub`` kept; papers are
    ranked by their best sentence (``paper_rank``) and the first ``papers_per_category`` kept. A sentence
    picked for several categories is kept once, under the first of them in file order.

    Args:
        sentences: Rows with the ``ROW_COLUMNS`` columns, from every file.
        papers_per_category: Papers per gene and category.
        per_pub: Sentences per paper and category.
        keywords: The keyword file, for the category order and the title filter.

    Returns:
        pl.DataFrame: The input columns plus ``nth_in_pub``, ``paper_rank`` and ``doc`` (``pmid<id>``, else the
        lowercased PMC id), one row per gene and text, ordered by gene, category, paper rank and ``nth_in_pub``.
    """
    keywords = keywords or kw.load_keywords()
    order = {name: i for i, name in enumerate(keywords['categories'])}
    by, descending = RANK
    ranked = (
        sentences
        .filter(~pl.col('title_drop') | (pl.col('pub').n_unique().over('targetId') < keywords['title_min_papers']))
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
