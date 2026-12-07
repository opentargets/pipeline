"""Command line of the surfaceome evaluation harness.

Each subcommand is one stage. It reads what earlier stages wrote to ``--run-dir`` and the inputs its own
flags name, and writes its results back to ``--run-dir``::

    genes -> requests -> extract -> judge -> evaluate

``genes`` reads accessible-surfaceome's reference files (pinned in ``gs://surfaceome_staging/eval/e7a1497``,
copied to a local directory first) and, if given, our staged snapshot, to choose the genes: SurfaceBench,
their 50 replicate genes and a hash sample of genes our snapshot and their release answer differently.
``requests`` builds those genes' requests from a release's literature match and target dataset exactly as
the staging step does, including SurfaceBench genes that are not candidates. ``extract`` asks the model
``--replicates`` times about the replicate genes and once about the rest, each replicate with its own
cache. ``judge`` asks the judge about the SurfaceBench and disagreement genes' first answer. ``evaluate``
writes the tables and ``report.md``. See :py:mod:`pts.transformers.surfaceome.evaluation`.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import polars as pl
from loguru import logger

from pts.schemas.surfaceome import CLAIM_SCHEMA
from pts.transformers.clinical_mira.moa.claude import cached_results, read_usage, run_batch_cached
from pts.transformers.clinical_mira.moa.literature import read_parquet_dir
from pts.transformers.surfaceome import candidates as cand
from pts.transformers.surfaceome import evaluation as ev
from pts.transformers.surfaceome import keywords as kw
from pts.transformers.surfaceome import sentences as st
from pts.transformers.surfaceome import staging
from pts.transformers.surfaceome.request import judge_request, literature_count
from pts.transformers.surfaceome.schemas import JudgeVerdict, SurfaceExtraction, load_prompt
from pts.transformers.utils.dataset import scan_dataset

if TYPE_CHECKING:
    from pydantic import BaseModel

EXTRACT_MODEL = 'claude-haiku-5-5'
JUDGE_MODEL = 'claude-opus-5-5'
USAGE_FIELDS = ('input_tokens', 'output_tokens', 'cache_read_input_tokens', 'cache_creation_input_tokens')


def _write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding='utf-8')


def _run_llm(
    args: argparse.Namespace,
    run: Path,
    stage: str,
    prompt: Literal['extract', 'judge'],
    requests: list[tuple[str, str]],
    response_model: type[BaseModel],
) -> tuple[dict[str, Any], dict[str, str]]:
    """Run one stage's requests as Claude batches through the stage's own cache, or read the cache only."""
    cache_path = run / f'{stage}_cache.jsonl'
    system_prompt = load_prompt(prompt)
    if args.cached_only:
        return cached_results(
            requests,
            system_prompt=system_prompt,
            response_model=response_model,
            model=args.model,
            cache_path=cache_path,
        )
    return run_batch_cached(
        requests,
        system_prompt=system_prompt,
        response_model=response_model,
        model=args.model,
        cache_path=cache_path,
        state_uri=str(run / f'{stage}_batches.json'),
        effort=args.effort,
        client=args.client,
    )


def _tsv(path: Path) -> pl.DataFrame:
    return pl.read_csv(path, separator='\t', infer_schema=False)


def cmd_genes(run: Path, args: argparse.Namespace) -> None:
    ref = args.reference
    bench = ev.read_bench(_tsv(ref / 'triage_benchmark_v1.tsv'))
    release = ev.read_release(_tsv(ref / 'whole_proteome_catalog.tsv'))
    lines = {}
    for name, file in ev.REPLICATE_FILES.items():
        with gzip.open(ref / 'deep_dive_concordance_v1' / file, 'rt', encoding='utf-8') as handle:
            lines[name] = handle.read().splitlines()
    theirs = ev.read_replicates(lines)
    picked = pl.DataFrame(schema={'targetId': pl.String, 'verdict': pl.String, 'releaseVerdict': pl.String})
    if args.snapshot is not None:
        snapshot = pl.read_parquet(f'{args.snapshot.rstrip("/")}/data.parquet', columns=['targetId', 'verdict'])
        snapshot.write_parquet(run / 'snapshot.parquet')
        picked = ev.disagreements(snapshot, release, args.disagreements)
    genes = ev.eval_genes(bench, theirs, picked)
    for name, frame in (('bench', bench), ('release', release), ('theirs', theirs), ('eval_genes', genes)):
        frame.write_parquet(run / f'{name}.parquet')
    counts = {
        'bench': bench.height,
        'release': release.height,
        'replicate_genes': theirs['targetId'].n_unique(),
        'replicate_records_without_verdict': theirs.filter(pl.col('verdict').is_null()).height,
        'disagreements': picked.height,
        'eval_genes': genes.height,
    }
    _write_json(run / 'gene_counts.json', counts)
    logger.info(f'genes: {counts}')


def cmd_requests(run: Path, args: argparse.Namespace) -> None:
    ids = pl.read_parquet(run / 'eval_genes.parquet')['targetId'].to_list()
    targets = read_parquet_dir(args.target, cand.TARGET_COLUMNS)
    slterms = scan_dataset(args.uniprot_slterms, format='tsv', infer_schema=False).collect()
    genes = cand.candidates(targets, slterms, all_targets=True).filter(pl.col('targetId').is_in(ids))
    missing = sorted(set(ids) - set(genes['targetId'].to_list()))
    if missing:
        logger.warning(f'{len(missing)} evaluation genes are not in the target dataset: {", ".join(missing[:20])}')

    keywords = kw.load_keywords()
    sentence_dir = st.sentence_pass(args.match, genes['targetId'].to_list(), keywords, args.workers, run / 'scratch')
    picked = st.select_sentences(read_parquet_dir(str(sentence_dir), st.ROW_COLUMNS))
    requests = staging.requests(picked, genes, max(kw.category_weights(keywords).values()))
    requests.write_parquet(run / 'requests.parquet')
    shown = pl.DataFrame(
        {
            'targetId': requests['targetId'],
            'sentences': [literature_count(json.loads(text)) for text in requests['sentences']],
        },
        schema={'targetId': pl.String, 'sentences': pl.UInt32},
    )
    headers = (
        genes
        .select('targetId', 'approvedSymbol', candidate=pl.col('sources').is_not_null())
        .join(shown, on='targetId', how='left')
        .with_columns(pl.col('sentences').fill_null(0))
    )
    headers.write_parquet(run / 'headers.parquet')
    logger.info(f'requests: {requests.height} of {len(ids)} evaluation genes have sentences')


def cmd_extract(run: Path, args: argparse.Namespace) -> None:
    requests = pl.read_parquet(run / 'requests.parquet').sort('targetId')
    genes = pl.read_parquet(run / 'eval_genes.parquet')
    repeated = genes.filter(pl.col('inReplicates'))['targetId'].to_list()
    answers, claims, errors = [], [], {}
    for replicate in range(1, args.replicates + 1):
        chosen = requests if replicate == 1 else requests.filter(pl.col('targetId').is_in(repeated))
        if args.limit is not None:
            chosen = chosen.head(args.limit)
        batch = [(row['targetId'], row['request']) for row in chosen.iter_rows(named=True)]
        results, failed = _run_llm(args, run, f'extract_r{replicate}', 'extract', batch, SurfaceExtraction)
        for row in chosen.iter_rows(named=True):
            if row['targetId'] in results:
                answer, rows = ev.answer_row(row, replicate, results[row['targetId']])
                answers.append(answer)
                claims += rows
        errors[f'r{replicate}'] = failed
        logger.info(f'extract r{replicate}: {len(results)} of {chosen.height} genes answered, {len(failed)} failed')
    pl.DataFrame(answers, schema=ev.ANSWER_SCHEMA).write_parquet(run / 'answers.parquet')
    pl.DataFrame(claims, schema={**CLAIM_SCHEMA, 'replicate': pl.UInt8}).write_parquet(run / 'claims.parquet')
    _write_json(run / 'extract_errors.json', errors)


def cmd_judge(run: Path, args: argparse.Namespace) -> None:
    genes = pl.read_parquet(run / 'eval_genes.parquet')
    judged = genes.filter(pl.col('inBench') | pl.col('inDisagreements'))['targetId'].to_list()
    answers = ev.first_answers(pl.read_parquet(run / 'answers.parquet')).filter(pl.col('targetId').is_in(judged))
    request_of = dict(pl.read_parquet(run / 'requests.parquet').select('targetId', 'request').iter_rows())
    batch = [
        (target_id, judge_request(request_of[target_id], SurfaceExtraction.model_validate_json(extraction)))
        for target_id, extraction in answers.select('targetId', 'extraction').sort('targetId').iter_rows()
    ]
    if args.limit is not None:
        batch = batch[: args.limit]
    results, errors = _run_llm(args, run, 'judge', 'judge', batch, JudgeVerdict)
    rows = [ev.judgement_row(target_id, verdict) for target_id, verdict in sorted(results.items())]
    pl.DataFrame(rows, schema=ev.JUDGEMENT_SCHEMA).write_parquet(run / 'judgements.parquet')
    _write_json(run / 'judge_errors.json', errors)
    logger.info(f'judge: {len(rows)} of {len(batch)} genes judged, {len(errors)} failed')


def _usage(run: Path) -> dict[str, dict[str, int]]:
    """Summed token usage per cache file of the run."""
    totals = {}
    for cache in sorted(run.glob('*_cache.jsonl')):
        rows = read_usage(cache).values()
        totals[cache.name.removesuffix('_cache.jsonl')] = {f: sum(r.get(f) or 0 for r in rows) for f in USAGE_FIELDS}
    return totals


def cmd_evaluate(run: Path, args: argparse.Namespace) -> None:
    genes = pl.read_parquet(run / 'eval_genes.parquet')
    bench = pl.read_parquet(run / 'bench.parquet')
    release = pl.read_parquet(run / 'release.parquet')
    theirs = pl.read_parquet(run / 'theirs.parquet')
    headers = pl.read_parquet(run / 'headers.parquet')
    answers = pl.read_parquet(run / 'answers.parquet')
    first = ev.first_answers(answers)

    scored = ev.bench_frame(bench, headers, answers)
    baseline = ev.bench_frame(bench, headers, ev.release_answers(release))
    published = theirs.filter(pl.col('run') == 'published')
    metrics = [
        *ev.bench_metrics(scored),
        *ev.bench_metrics(baseline, ev.BASELINE_BENCH),
        *ev.release_metrics(first, release, 'evaluation_genes'),
        *ev.release_metrics(published, release, 'their_published_replicate'),
    ]
    confusions = [
        ev.confusion(scored, 'truthVerdict', 'verdict', 'surfacebench'),
        ev.confusion(baseline, 'truthVerdict', 'verdict', ev.BASELINE_BENCH),
        ev.confusion(first.join(release, on='targetId'), 'releaseVerdict', 'verdict', 'release_evaluation_genes'),
    ]
    snapshot_path = run / 'snapshot.parquet'
    if snapshot_path.exists():
        snapshot = pl.read_parquet(snapshot_path)
        metrics += ev.release_metrics(snapshot, release, 'snapshot')
        confusions.append(
            ev.confusion(snapshot.join(release, on='targetId'), 'releaseVerdict', 'verdict', 'release_snapshot')
        )
    metric_frame = pl.DataFrame(metrics, schema=ev.METRIC_SCHEMA)
    pairs = ev.replicate_pairs(answers, theirs)
    confusion_frame = pl.concat(confusions)

    judgements_path = run / 'judgements.parquet'
    judgements = (
        pl.read_parquet(judgements_path) if judgements_path.exists() else pl.DataFrame(schema=ev.JUDGEMENT_SCHEMA)
    )
    summary = ev.judge_summary(judgements, genes)
    calibration = ev.judge_calibration(judgements, scored)

    metric_frame.write_csv(run / 'metrics.tsv', separator='\t')
    pairs.write_csv(run / 'pairs.tsv', separator='\t')
    confusion_frame.write_csv(run / 'confusion.tsv', separator='\t')
    summary.write_csv(run / 'judge_summary.tsv', separator='\t')
    calibration.write_csv(run / 'judge_calibration.tsv', separator='\t')
    usage = _usage(run)
    _write_json(run / 'usage.json', usage)
    header = {
        'evaluation genes': genes.height,
        'answered in replicate 1': first.height,
        'replicates': answers['replicate'].n_unique(),
        'judged': judgements.height,
        'usage': json.dumps(usage),
    }
    report = ev.render_report(header, metric_frame, pairs, confusion_frame, summary, calibration)
    (run / 'report.md').write_text(report, encoding='utf-8')
    logger.info(f'evaluate: report at {run / "report.md"}')


def build_parser() -> argparse.ArgumentParser:
    """The harness's argument parser, one subcommand per stage."""
    parser = argparse.ArgumentParser(prog='python -m pts.transformers.surfaceome', description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)

    def command(name: str, handler: object) -> argparse.ArgumentParser:
        sub = commands.add_parser(name)
        sub.add_argument('--run-dir', required=True, type=Path)
        sub.set_defaults(handler=handler)
        return sub

    genes = command('genes', cmd_genes)
    genes.add_argument('--reference', required=True, type=Path, help='local copy of the pinned reference files')
    genes.add_argument('--snapshot', default=None, help='our snapshot directory or URI, for the disagreements')
    genes.add_argument('--disagreements', type=int, default=100)

    requests = command('requests', cmd_requests)
    requests.add_argument('--match', required=True, help='literature match directory of the input release')
    requests.add_argument('--target', required=True, help='target directory of the input release')
    requests.add_argument('--uniprot-slterms', required=True, help='UniProt location vocabulary TSV')
    requests.add_argument('--workers', type=int, default=8)

    for name, handler, model in (('extract', cmd_extract, EXTRACT_MODEL), ('judge', cmd_judge, JUDGE_MODEL)):
        sub = command(name, handler)
        sub.add_argument('--model', default=model, choices=staging.MODELS)
        sub.add_argument('--effort', default='medium', choices=('low', 'medium', 'high'))
        sub.add_argument('--limit', type=int, default=None, help='only the first genes, by id, for a smoke test')
        sub.add_argument('--cached-only', action='store_true', help='use cached results only; call no model')
        if name == 'extract':
            sub.add_argument('--replicates', type=int, default=3, help='answers per replicate gene')

    command('evaluate', cmd_evaluate)
    return parser


def main(argv: list[str] | None = None, client: Any = None) -> None:
    """Run one stage; ``client`` replaces the Anthropic client, for tests."""
    args = build_parser().parse_args(argv)
    args.client = client
    args.run_dir.mkdir(parents=True, exist_ok=True)
    args.handler(args.run_dir, args)


if __name__ == '__main__':
    main()
