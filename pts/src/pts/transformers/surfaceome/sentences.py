"""The sentences each candidate gene sends to the model: keyword filter, prioritisation and cap.

Input is the literature match dataset of the input release, whose gene ids can lag the release being
built by one release. A sentence is kept for a gene when Europe PMC tagged the gene in it (a valid
``GP`` match mapped to the gene), it has a PubMed or PMC id (a Europe PMC preprint's ``PPR`` id, which the
match keeps as its ``pmid``, is not one: the release's ``pmid`` is digits), it names at most ``MAX_GENES``
genes (more is a gene list) and it matches at least one keyword category. Each gene's sentences are
ranked by their best category weight, then section, then year (newest first), spread across papers
(each paper's best sentence first, at most ``per_pub`` from one paper) and capped at ``per_gene``.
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

PER_GENE = 60
"""Sentences per gene sent to the model."""

PER_PUB = 3
"""Sentences from one publication, at most."""

MIN_CHARS = 30
MAX_CHARS = 1200

PMID = r'^\d+$'
"""A PubMed id; any other ``pmid`` of the match is treated as missing."""

MAX_GENES = 5
"""Distinct genes Europe PMC tagged in a sentence, at most; a sentence naming more is a gene list."""

SECTION_RANK = {
    'abstract': 0,
    'results': 1,
    'figure': 2,
    'table': 3,
    'title': 4,
    'discuss': 5,
    'concl': 6,
    'intro': 7,
    'methods': 8,
}
"""Rank of a match's first section label; any other label ranks 9. The labels are Europe PMC's, as the
``EuropePmcSection`` vocabulary of ``ot_datamodels`` lists them; ``methods`` is not in it but may occur. A title
ranks after results, figures and tables: it states a paper's topic, which is often not the gene's location."""

MATCH_COLUMNS = ['pmid', 'pmcid', 'section', 'year', 'type', 'mappedId', 'label', 'text', 'isValid']
"""Columns read from the literature match."""

HASH_SEED = 7

ROW_COLUMNS = [
    'targetId', 'pub', 'pmid', 'pmcid', 'section', 'year', 'label', 'text', 'h', 'categories', 'score', 'srank',
]
"""Columns of a kept sentence."""


def _rank_keys() -> tuple[list[str], list[bool]]:
    """The ranking of a gene's sentences: best score, section, newest year, hash, then text for full determinism."""
    return ['score', 'srank', 'year', 'h', 'text'], [True, False, True, False, False]


def keep_sentences(
    match: pl.DataFrame,
    targets: list[str],
    keywords: dict[str, Any],
    per_gene: int = PER_GENE,
    per_pub: int = PER_PUB,
    max_genes: int = MAX_GENES,
) -> pl.DataFrame:
    """Reduce one match file to the keyword sentences of the candidate genes.

    Keeps, per gene, the best ``per_pub`` sentences of each publication and only the publications whose
    best sentence ranks in the gene's top ``per_gene`` publications in this file. Across files this keeps
    every sentence :py:func:`select_sentences` can pick, as long as a publication's matches sit in one file.
    A sentence's genes are counted over every valid ``GP`` match of the file, candidate or not.

    Args:
        match: Rows of one match file with the ``MATCH_COLUMNS`` columns.
        targets: The candidate gene ids.
        keywords: The keyword file.
        per_gene: Sentences per gene that will be selected.
        per_pub: Sentences per publication that will be selected.
        max_genes: Distinct genes a kept sentence may name.

    Returns:
        pl.DataFrame: The ``ROW_COLUMNS`` of the kept sentences.
    """
    weights = kw.category_weights(keywords)
    by, descending = _rank_keys()
    genes = (
        match
        .filter(pl.col('isValid') & (pl.col('type') == 'GP'))
        .with_columns(
            text=pl.col('text').str.strip_chars(),
            pmid=pl.when(pl.col('pmid').str.contains(PMID)).then('pmid'),
        )
        .with_columns(pub=pl.coalesce('pmid', 'pmcid'))
        .filter(pl.col('pub').is_not_null())
    )
    rows = (
        genes
        .filter(pl.col('mappedId').is_in(targets))
        .filter(pl.col('text').str.len_chars().is_between(MIN_CHARS, MAX_CHARS))
        .with_columns(categories=kw.matched_categories(pl.col('text'), keywords))
        .filter(pl.col('categories').list.len() > 0)
    )
    crowded = (
        genes
        .join(rows.select('pub', 'text').unique(), on=['pub', 'text'], how='semi')
        .group_by('pub', 'text')
        .agg(n=pl.col('mappedId').n_unique())
        .filter(pl.col('n') > max_genes)
    )
    rows = (
        rows
        .join(crowded, on=['pub', 'text'], how='anti')
        .with_columns(
            targetId='mappedId',
            h=pl.col('text').hash(seed=HASH_SEED),
            score=pl
            .col('categories')
            .list.eval(pl.element().replace_strict(weights, return_dtype=pl.Float64))
            .list.max(),
            srank=pl
            .col('section')
            .str.split(',')
            .list.first()
            .replace_strict(SECTION_RANK, default=9, return_dtype=pl.Int8),
        )
        .sort(
            ['targetId', 'pub', 'text', *by, 'section'],
            descending=[False, False, False, *descending, False],
            nulls_last=True,
        )
        .unique(['targetId', 'pub', 'text'], keep='first', maintain_order=True)
        .sort(['targetId', 'pub', *by], descending=[False, False, *descending], nulls_last=True, maintain_order=True)
        .filter(pl.int_range(pl.len()).over('targetId', 'pub') < per_pub)
    )
    best = (
        rows
        .group_by('targetId', 'pub', maintain_order=True)
        .first()
        .sort(['targetId', *by, 'pub'], descending=[False, *descending, False], nulls_last=True)
        .filter(pl.int_range(pl.len()).over('targetId') < per_gene)
        .select('targetId', 'pub')
    )
    return rows.join(best, on=['targetId', 'pub'], how='semi').select(ROW_COLUMNS)


def sentence_pass(
    match_uri: str,
    targets: list[str],
    keywords: dict[str, Any],
    workers: int,
    scratch: Path,
    per_gene: int = PER_GENE,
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
        kept = keep_sentences(match, targets, keywords, per_gene, per_pub)
        atomic_write(kept, out)
        logger.info(f'{out.stem}: {match.height} rows, {kept.height} kept in {time.time() - started:.0f}s')

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, files))
    return out_dir


def select_sentences(sentences: pl.DataFrame, per_gene: int = PER_GENE, per_pub: int = PER_PUB) -> pl.DataFrame:
    """Pick the sentences each gene sends to the model, deterministically.

    A text repeated within a gene keeps its best row. Each publication's sentences are numbered by rank
    (``nth_in_pub``) and the first ``per_pub`` kept; the gene's sentences are then taken by ``nth_in_pub``
    and rank, so every publication's best sentence comes before any second one, up to ``per_gene``.

    Args:
        sentences: Rows with the ``ROW_COLUMNS`` columns, from every file.
        per_gene: Sentences per gene.
        per_pub: Sentences per publication.

    Returns:
        pl.DataFrame: The input columns plus ``nth_in_pub`` and ``doc`` (``pmid<id>``, else the lowercased
        PMC id), ordered by gene and selection rank.
    """
    by, descending = _rank_keys()
    deduped = (
        sentences
        .sort(
            ['targetId', 'text', *by, 'pub', 'section'],
            descending=[False, False, *descending, False, False],
            nulls_last=True,
        )
        .unique(['targetId', 'text'], keep='first', maintain_order=True)
    )
    return (
        deduped
        .sort(['targetId', 'pub', *by], descending=[False, False, *descending], nulls_last=True)
        .with_columns(nth_in_pub=pl.int_range(pl.len()).over('targetId', 'pub'))
        .filter(pl.col('nth_in_pub') < per_pub)
        .sort(['targetId', 'nth_in_pub', *by, 'pub'], descending=[False, False, *descending, False], nulls_last=True)
        .filter(pl.int_range(pl.len()).over('targetId') < per_gene)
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
