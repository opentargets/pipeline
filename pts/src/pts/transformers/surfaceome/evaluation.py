"""Scoring of the evaluation harness: our answers against SurfaceBench, their release and their replicates.

The reference files are those of accessible-surfaceome e7a1497, pinned in ``gs://surfaceome_staging/eval/e7a1497``:
SurfaceBench (``data/eval/triage_benchmark_v1.tsv``, 147 curated genes), the release verdicts
(``data/processed/catalog/whole_proteome_catalog.tsv``) and the three record sets of 50 genes of
``data/processed/deep_dive_concordance_v1``. The record sets carry no yes/contextual/no verdict; it is
read from their ``surface_call_reason``, which names one verdict for every reason except ``other``.

``insufficient_evidence``, a failed request and a gene without sentences are abstentions. They count against
coverage and against accuracy over all genes, never against accuracy over the answered genes.

Baselines are their own numbers, scored the same way: their release verdicts against SurfaceBench
(``surfacebench_their_release``), their release against their published replicate run (subset
``their_published_replicate``) and their published run against their two other runs (in the pairs table).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import polars as pl
from loguru import logger

from pts.transformers.clinical_mira.moa.benchmark import wilson
from pts.transformers.surfaceome import grounding
from pts.transformers.surfaceome.request import literature_count
from pts.transformers.surfaceome.schemas import REASONS_BY_VERDICT, JudgeVerdict, SurfaceExtraction

ANSWERED = ('yes', 'contextual', 'no')
"""Verdicts that answer the question; anything else is an abstention."""

SURFACE = ('yes', 'contextual')
"""Verdicts that place the protein at the surface, for the two-way surface-or-not score."""

REPLICATE_FILES = {
    'published': 'published.jsonl.gz',
    'full_rerun': 'full_rerun.jsonl.gz',
    'fixed_evidence_replay': 'fixed_evidence_replay.jsonl.gz',
}
"""Their three record sets of the same 50 genes, by the name the pairs table gives them."""

JUDGE_QUESTIONS = {
    'verdictSupported': 'verdict_supported',
    'topologySupported': 'topology_supported',
    'restrictionsSupported': 'restrictions_supported',
    'claimsFaithful': 'claims_faithful',
}
"""The judge's yes/no/unclear answers: column name and ``JudgeVerdict`` field."""

ANSWER_SCHEMA = pl.Schema({
    'targetId': pl.String,
    'approvedSymbol': pl.String,
    'replicate': pl.UInt8,
    'verdict': pl.String,
    'reason': pl.String,
    'modelVerdict': pl.String,
    'modelReason': pl.String,
    'topology': pl.String,
    'confidence': pl.String,
    'validClaims': pl.UInt32,
    'droppedClaims': pl.UInt32,
    'extraction': pl.String,
})
"""One answer of one gene in one replicate: the published verdict and reason (demoted when no claim survived
the sentence check), the model's, and the model's extraction as JSON for the judge."""

JUDGEMENT_SCHEMA = pl.Schema({
    'targetId': pl.String,
    **dict.fromkeys(JUDGE_QUESTIONS, pl.String),
    'missedEvidence': pl.Boolean,
    'rationale': pl.String,
})

METRIC_SCHEMA = pl.Schema({
    'comparison': pl.String,
    'subset': pl.String,
    'metric': pl.String,
    'k': pl.UInt32,
    'n': pl.UInt32,
    'value': pl.Float64,
    'low': pl.Float64,
    'high': pl.Float64,
})
"""One figure: ``k`` of ``n`` with its Wilson 95% interval, or a kappa with no interval."""

PAIR_SCHEMA = pl.Schema({
    'left': pl.String,
    'right': pl.String,
    'n': pl.UInt32,
    'agree': pl.UInt32,
    'agreement': pl.Float64,
    'kappa': pl.Float64,
})
"""Verdict agreement of two runs over the genes both answered."""


def verdict_of_reason(reason: str | None) -> str | None:
    """The one verdict whose reasons include ``reason``, or ``None`` for ``other``, an unknown or no reason."""
    owners = [v for v, reasons in REASONS_BY_VERDICT.items() if v in ANSWERED and reason in reasons]
    return owners[0] if len(owners) == 1 else None


def read_bench(bench: pl.DataFrame) -> pl.DataFrame:
    """SurfaceBench as ``targetId``, ``symbol``, ``benchClass``, ``truthVerdict`` and ``truthReason``.

    Args:
        bench: ``triage_benchmark_v1.tsv`` read as strings.
    """
    out = bench.select(
        targetId='ensembl_gene',
        symbol='gene_symbol',
        benchClass='class',
        truthVerdict='ground_truth_verdict',
        truthReason='ground_truth_reason',
    )
    missing = out.filter(pl.col('targetId').is_null())
    if missing.height:
        logger.warning(f'{missing.height} SurfaceBench genes have no Ensembl id: {missing["symbol"].to_list()}')
    return out.filter(pl.col('targetId').is_not_null()).sort('targetId')


def read_release(catalog: pl.DataFrame) -> pl.DataFrame:
    """Their release verdicts as ``targetId``, ``releaseVerdict`` and ``releaseReason``.

    Rows without an Ensembl id are left out, and so is an Ensembl id given more than one verdict.

    Args:
        catalog: ``whole_proteome_catalog.tsv`` read as strings.
    """
    rows = catalog.select(targetId='ensembl_gene', releaseVerdict='sonnet_verdict', releaseReason='sonnet_reason')
    rows = rows.filter(pl.col('targetId').is_not_null()).unique()
    clash = rows.group_by('targetId').len().filter(pl.col('len') > 1)['targetId']
    if clash.len():
        logger.warning(f'{clash.len()} Ensembl ids have more than one release verdict and are left out')
    return rows.filter(~pl.col('targetId').is_in(clash.to_list())).sort('targetId')


def read_replicates(lines_by_run: Mapping[str, Iterable[str]]) -> pl.DataFrame:
    """Their record sets as ``run``, ``targetId``, ``symbol``, ``reason`` and ``verdict``.

    Args:
        lines_by_run: The JSON lines of each record set, by the run's name. Each line is
            ``{"hgnc_symbol", "sample_batch", "record"}``; the record's ``gene.ensembl_gene`` and
            ``filters.surface_call_reason`` are read.
    """
    rows = []
    for run, lines in lines_by_run.items():
        for line in lines:
            if not line.strip():
                continue
            record = json.loads(line)['record']
            reason = (record.get('filters') or {}).get('surface_call_reason')
            rows.append({
                'run': run,
                'targetId': record['gene']['ensembl_gene'],
                'symbol': record['gene']['hgnc_symbol'],
                'reason': reason,
                'verdict': verdict_of_reason(reason),
            })
    schema = dict.fromkeys(('run', 'targetId', 'symbol', 'reason', 'verdict'), pl.String)
    return pl.DataFrame(rows, schema=schema).sort('run', 'targetId')


def _hash(target_id: str) -> str:
    return hashlib.sha256(target_id.encode('utf-8')).hexdigest()


def disagreements(snapshot: pl.DataFrame, release: pl.DataFrame, n: int) -> pl.DataFrame:
    """The ``n`` genes, by the smallest sha256 of their id, that we and their release answer differently.

    Args:
        snapshot: Our snapshot's ``targetId`` and ``verdict``.
        release: Output of :py:func:`read_release`.
        n: How many genes.

    Returns:
        pl.DataFrame: ``targetId``, ``verdict`` and ``releaseVerdict``; only genes whose verdict both answered.
    """
    differ = (
        snapshot
        .select('targetId', 'verdict')
        .join(release.select('targetId', 'releaseVerdict'), on='targetId')
        .filter(
            pl.col('verdict').is_in(ANSWERED)
            & pl.col('releaseVerdict').is_in(ANSWERED)
            & (pl.col('verdict') != pl.col('releaseVerdict'))
        )
    )
    ids = sorted(differ['targetId'].to_list(), key=_hash)[:n]
    return differ.filter(pl.col('targetId').is_in(ids)).sort('targetId')


def eval_genes(bench: pl.DataFrame, theirs: pl.DataFrame, picked: pl.DataFrame) -> pl.DataFrame:
    """Every gene the harness asks about, with the sets it is in.

    Returns:
        pl.DataFrame: ``targetId``, ``inBench``, ``inReplicates`` and ``inDisagreements``.
    """
    sets = {
        name: set(frame['targetId'].drop_nulls().to_list())
        for name, frame in (('inBench', bench), ('inReplicates', theirs), ('inDisagreements', picked))
    }
    ids = sorted(set().union(*sets.values()))
    return pl.DataFrame({'targetId': ids, **{name: [i in members for i in ids] for name, members in sets.items()}})


def answer_row(request: Mapping[str, Any], replicate: int, extraction: SurfaceExtraction) -> tuple[dict, list[dict]]:
    """One gene's answer in one replicate, its cited sentences checked as in staging, and its claim rows.

    Args:
        request: A row of the harness's ``requests.parquet``.
        replicate: The replicate number, from 1.
        extraction: The model's answer.
    """
    sentences = json.loads(request['sentences'])
    claims = grounding.check_claims(request['targetId'], extraction, sentences)
    gene = grounding.gene_row(request, extraction, claims, literature_count(sentences), False)
    row = {
        'targetId': gene['targetId'],
        'approvedSymbol': gene['approvedSymbol'],
        'replicate': replicate,
        'verdict': gene['verdict'],
        'reason': gene['reason'],
        'modelVerdict': gene['modelVerdict'],
        'modelReason': gene['modelReason'],
        'topology': gene['topology'],
        'confidence': gene['confidence'],
        'validClaims': gene['validClaims'],
        'droppedClaims': gene['droppedClaims'],
        'extraction': json.dumps(extraction.model_dump(mode='json', by_alias=True)),
    }
    return row, [{**claim, 'replicate': replicate} for claim in claims]


def judgement_row(target_id: str, verdict: JudgeVerdict) -> dict:
    """One judge answer as a row of ``JUDGEMENT_SCHEMA``."""
    return {
        'targetId': target_id,
        **{column: getattr(verdict, field) for column, field in JUDGE_QUESTIONS.items()},
        'missedEvidence': verdict.missed_evidence,
        'rationale': verdict.rationale,
    }


def _rate(comparison: str, subset: str, metric: str, k: int, n: int) -> dict:
    low, high = wilson(k, n)
    return {
        'comparison': comparison,
        'subset': subset,
        'metric': metric,
        'k': k,
        'n': n,
        'value': k / n if n else None,
        'low': low if n else None,
        'high': high if n else None,
    }


def cohen_kappa(left: Sequence[str | None], right: Sequence[str | None]) -> float | None:
    """Cohen's kappa of two equally long label lists; ``None`` when empty or when chance agreement is total."""
    n = len(left)
    if n == 0:
        return None
    observed = sum(a == b for a, b in zip(left, right, strict=True)) / n
    counts_left, counts_right = Counter(left), Counter(right)
    expected = sum(counts_left[c] * counts_right[c] for c in counts_left) / (n * n)
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


BASELINE_BENCH = 'surfacebench_their_release'
"""The ``comparison`` of their release scored against SurfaceBench."""


def release_answers(release: pl.DataFrame) -> pl.DataFrame:
    """Their release verdicts in the shape of our first answers, so they are scored as a baseline."""
    return release.select(
        'targetId', verdict='releaseVerdict', reason='releaseReason', replicate=pl.lit(1, dtype=pl.UInt8)
    )


def first_answers(answers: pl.DataFrame) -> pl.DataFrame:
    """Replicate 1, the answer every evaluated gene has."""
    return answers.filter(pl.col('replicate') == 1)


def bench_frame(bench: pl.DataFrame, headers: pl.DataFrame, answers: pl.DataFrame) -> pl.DataFrame:
    """SurfaceBench with whether each gene is a candidate and our replicate-1 ``verdict`` and ``reason``.

    A gene missing from the target dataset is not a candidate; a gene without an answer has null verdict.
    """
    return (
        bench
        .join(headers.select('targetId', 'candidate'), on='targetId', how='left')
        .with_columns(pl.col('candidate').fill_null(False))
        .join(first_answers(answers).select('targetId', 'verdict', 'reason'), on='targetId', how='left')
    )


def bench_metrics(scored: pl.DataFrame, comparison: str = 'surfacebench') -> list[dict]:
    """Coverage and accuracy against SurfaceBench, over all its genes and over the candidates only.

    Args:
        scored: Output of :py:func:`bench_frame`.
        comparison: The ``comparison`` column: ``surfacebench`` for ours, :py:data:`BASELINE_BENCH` for theirs.
    """
    rows = []
    for subset, frame in (('all', scored), ('candidates', scored.filter(pl.col('candidate')))):
        answered = frame.filter(pl.col('verdict').is_in(ANSWERED))
        correct = answered.filter(pl.col('verdict') == pl.col('truthVerdict')).height
        surface = answered.filter(pl.col('verdict').is_in(SURFACE) == pl.col('truthVerdict').is_in(SURFACE)).height
        reason = answered.filter(pl.col('reason') == pl.col('truthReason')).height
        rows += [
            _rate(comparison, subset, 'coverage', answered.height, frame.height),
            _rate(comparison, subset, 'verdict_accuracy_answered', correct, answered.height),
            _rate(comparison, subset, 'verdict_accuracy_all', correct, frame.height),
            _rate(comparison, subset, 'surface_accuracy_answered', surface, answered.height),
            _rate(comparison, subset, 'reason_accuracy_answered', reason, answered.height),
        ]
    return rows


def release_metrics(ours: pl.DataFrame, release: pl.DataFrame, subset: str) -> list[dict]:
    """Agreement and Cohen's kappa with their release verdicts over the genes both answered.

    Args:
        ours: ``targetId`` and ``verdict``: a snapshot, or the harness's replicate-1 answers.
        release: Output of :py:func:`read_release`.
        subset: What ``ours`` is, for the ``subset`` column.
    """
    both = ours.select('targetId', 'verdict').join(release, on='targetId')
    answered = both.filter(pl.col('verdict').is_in(ANSWERED) & pl.col('releaseVerdict').is_in(ANSWERED))
    agree = answered.filter(pl.col('verdict') == pl.col('releaseVerdict')).height
    kappa = cohen_kappa(answered['verdict'].to_list(), answered['releaseVerdict'].to_list())
    return [
        _rate('release', subset, 'answered_by_both', answered.height, both.height),
        _rate('release', subset, 'verdict_agreement', agree, answered.height),
        {
            'comparison': 'release',
            'subset': subset,
            'metric': 'verdict_kappa',
            'k': None,
            'n': answered.height,
            'value': kappa,
            'low': None,
            'high': None,
        },
    ]


def confusion(frame: pl.DataFrame, truth: str, predicted: str, comparison: str) -> pl.DataFrame:
    """Counts of each (truth, predicted) pair; a missing prediction is ``no_answer``."""
    return (
        frame
        .select(truth=pl.col(truth), predicted=pl.col(predicted).fill_null('no_answer'))
        .group_by('truth', 'predicted')
        .len('n')
        .with_columns(comparison=pl.lit(comparison), n=pl.col('n').cast(pl.UInt32))
        .select('comparison', 'truth', 'predicted', 'n')
        .sort('truth', 'predicted')
    )


def _pair(left: str, a: Mapping[str, str | None], right: str, b: Mapping[str, str | None]) -> dict:
    genes = sorted(g for g in set(a) & set(b) if a[g] in ANSWERED and b[g] in ANSWERED)
    la, lb = [a[g] for g in genes], [b[g] for g in genes]
    agree = sum(x == y for x, y in zip(la, lb, strict=True))
    return {
        'left': left,
        'right': right,
        'n': len(genes),
        'agree': agree,
        'agreement': agree / len(genes) if genes else None,
        'kappa': cohen_kappa(la, lb),
    }


def replicate_pairs(answers: pl.DataFrame, theirs: pl.DataFrame) -> pl.DataFrame:
    """Pairwise verdict agreement on their 50 replicate genes.

    Our replicate 1 against each of their runs, their published run against their other two, and each pair
    of our replicates. Each pair counts only the genes both runs answered.

    Args:
        answers: The harness's answers, every replicate.
        theirs: Output of :py:func:`read_replicates`.
    """
    genes = set(theirs['targetId'].to_list())
    runs: dict[str, dict[str, str | None]] = {}
    for (run,), group in theirs.group_by('run', maintain_order=True):
        runs[f'theirs_{run}'] = dict(group.select('targetId', 'verdict').iter_rows())
    ours = answers.filter(pl.col('targetId').is_in(list(genes)))
    for (replicate,), group in ours.sort('replicate').group_by('replicate', maintain_order=True):
        runs[f'ours_r{replicate}'] = dict(group.select('targetId', 'verdict').iter_rows())

    theirs_names = [f'theirs_{run}' for run in REPLICATE_FILES if f'theirs_{run}' in runs]
    ours_names = sorted(name for name in runs if name.startswith('ours_'))
    pairs = []
    if 'ours_r1' in runs:
        pairs += [('ours_r1', name) for name in theirs_names]
    if theirs_names:
        pairs += [(theirs_names[0], name) for name in theirs_names[1:]]
    pairs += [(a, b) for i, a in enumerate(ours_names) for b in ours_names[i + 1 :]]
    return pl.DataFrame([_pair(a, runs[a], b, runs[b]) for a, b in pairs], schema=PAIR_SCHEMA)


def judge_summary(judgements: pl.DataFrame, genes: pl.DataFrame) -> pl.DataFrame:
    """How often the judge answered yes, no or unclear to each question, per gene set.

    Returns:
        pl.DataFrame: ``set`` (``bench`` or ``disagreements``), ``question``, ``answer`` and ``n``.
    """
    frames = []
    for name, column in (('bench', 'inBench'), ('disagreements', 'inDisagreements')):
        ids = genes.filter(pl.col(column))['targetId'].to_list()
        chosen = judgements.filter(pl.col('targetId').is_in(ids))
        long = chosen.with_columns(pl.col('missedEvidence').cast(pl.String)).unpivot(
            [*JUDGE_QUESTIONS, 'missedEvidence'], index='targetId', variable_name='question', value_name='answer'
        )
        frames.append(long.group_by('question', 'answer').len('n').with_columns(set=pl.lit(name)))
    schema = {'set': pl.String, 'question': pl.String, 'answer': pl.String, 'n': pl.UInt32}
    if not frames:
        return pl.DataFrame(schema=schema)
    return (
        pl
        .concat(frames)
        .select('set', 'question', 'answer', pl.col('n').cast(pl.UInt32))
        .sort('set', 'question', 'answer')
    )


def judge_calibration(judgements: pl.DataFrame, scored: pl.DataFrame) -> pl.DataFrame:
    """On SurfaceBench genes, the judge's ``verdictSupported`` against whether our verdict matches the truth.

    Args:
        judgements: The judge's answers.
        scored: Output of :py:func:`bench_frame`.

    Returns:
        pl.DataFrame: ``matchesBench`` (null for an abstention), ``verdictSupported`` and ``n``.
    """
    return (
        scored
        .join(judgements.select('targetId', 'verdictSupported'), on='targetId')
        .select(
            matchesBench=pl.when(pl.col('verdict').is_in(ANSWERED)).then(pl.col('verdict') == pl.col('truthVerdict')),
            verdictSupported='verdictSupported',
        )
        .group_by('matchesBench', 'verdictSupported')
        .len('n')
        .with_columns(pl.col('n').cast(pl.UInt32))
        .sort('matchesBench', 'verdictSupported', nulls_last=True)
    )


def _cell(value: Any) -> str:
    if value is None:
        return ''
    return f'{value:.3f}' if isinstance(value, float) else str(value)


def _table(frame: pl.DataFrame) -> str:
    if frame.is_empty():
        return '_none_\n'
    lines = ['| ' + ' | '.join(frame.columns) + ' |', '|' + '---|' * frame.width]
    lines += ['| ' + ' | '.join(_cell(v) for v in row) + ' |' for row in frame.iter_rows()]
    return '\n'.join(lines) + '\n'


def render_report(
    header: Mapping[str, Any],
    metrics: pl.DataFrame,
    pairs: pl.DataFrame,
    confusions: pl.DataFrame,
    summary: pl.DataFrame,
    calibration: pl.DataFrame,
) -> str:
    """The evaluation report as markdown: the run's settings and counts, then one table per comparison."""
    lines = ['# Surfaceome evaluation', '']
    lines += [f'- {key}: {value}' for key, value in header.items()]
    sections = [
        (
            f'SurfaceBench (ours; their release as the baseline, {BASELINE_BENCH})',
            metrics.filter(pl.col('comparison').str.starts_with('surfacebench')).sort('subset', 'metric', 'comparison'),
        ),
        (
            'Their release (their own baseline: subset their_published_replicate)',
            metrics.filter(pl.col('comparison') == 'release'),
        ),
        ('Replicates (verdict agreement over genes both runs answered; theirs against theirs is the baseline)', pairs),
        ('Confusion', confusions),
        ('Judge answers', summary),
        ('Judge against SurfaceBench', calibration),
    ]
    for title, frame in sections:
        lines += ['', f'## {title}', '', _table(frame)]
    return '\n'.join(lines)
