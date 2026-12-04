"""The evaluation harness's command line end to end, with a stand-in for the Message Batches API."""

from __future__ import annotations

import gzip
import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import polars as pl

from pts.transformers.surfaceome.__main__ import main
from tests.surfaceome.test_surfaceome_literature import _answer, _inputs, _symbol

JUDGE_ANSWER = {
    'verdictSupported': 'yes',
    'topologySupported': 'yes',
    'restrictionsSupported': 'yes',
    'claimsFaithful': 'yes',
    'missedEvidence': False,
    'rationale': 'The flow cytometry sentence supports it.',
}


class Batches:
    """Message Batches stand-in answering each request with ``answer(request)``."""

    def __init__(self, answer: Callable[[dict], dict]) -> None:
        self.answer = answer
        self.created: list[list[dict]] = []

    def create(self, *, requests: list[dict]) -> SimpleNamespace:
        self.created.append(requests)
        return SimpleNamespace(id=f'batch_{len(self.created)}', processing_status='ended')

    def retrieve(self, batch_id: str) -> SimpleNamespace:
        return SimpleNamespace(id=batch_id, processing_status='ended', request_counts=SimpleNamespace(processing=0))

    def results(self, batch_id: str):
        for request in self.created[int(batch_id.split('_')[1]) - 1]:
            message = SimpleNamespace(
                stop_reason='end_turn',
                content=[SimpleNamespace(type='text', text=json.dumps(self.answer(request)))],
                usage=SimpleNamespace(
                    input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0
                ),
            )
            yield SimpleNamespace(
                custom_id=request['custom_id'], result=SimpleNamespace(type='succeeded', message=message)
            )


def _client(batches: Batches) -> SimpleNamespace:
    return SimpleNamespace(messages=SimpleNamespace(batches=batches))


def _replicate(symbol: str, target_id: str, reason: str) -> str:
    record = {'gene': {'hgnc_symbol': symbol, 'ensembl_gene': target_id}, 'filters': {'surface_call_reason': reason}}
    return json.dumps({'hgnc_symbol': symbol, 'sample_batch': 1, 'record': record}) + '\n'


def _reference(root: Path) -> Path:
    ref = root / 'reference'
    (ref / 'deep_dive_concordance_v1').mkdir(parents=True)
    pl.DataFrame({
        'gene_symbol': ['AAA', 'BBB', 'CCC'],
        'class': ['validated_positive', 'tissue_restricted', 'intracellular_negative'],
        'ground_truth_verdict': ['yes', 'contextual', 'no'],
        'ground_truth_reason': ['classical_surface_receptor', 'tissue_restricted_surface', 'cytoplasmic'],
        'ensembl_gene': ['ENSG01', 'ENSG02', 'ENSG03'],
    }).write_csv(ref / 'triage_benchmark_v1.tsv', separator='\t')
    pl.DataFrame({
        'hgnc_symbol': ['AAA', 'BBB', 'CCC'],
        'ensembl_gene': ['ENSG01', 'ENSG02', 'ENSG03'],
        'sonnet_verdict': ['yes', 'no', 'no'],
        'sonnet_reason': ['classical_surface_receptor', 'cytoplasmic', 'cytoplasmic'],
    }).write_csv(ref / 'whole_proteome_catalog.tsv', separator='\t')
    reasons = {
        'published': 'classical_surface_receptor',
        'full_rerun': 'gpi_anchored',
        'fixed_evidence_replay': 'cytoplasmic',
    }
    for run, reason in reasons.items():
        with gzip.open(ref / 'deep_dive_concordance_v1' / f'{run}.jsonl.gz', 'wt', encoding='utf-8') as handle:
            handle.write(_replicate('AAA', 'ENSG01', reason))
    return ref


def _snapshot(root: Path) -> Path:
    snapshot = root / 'snapshot'
    snapshot.mkdir()
    pl.DataFrame({'targetId': ['ENSG01', 'ENSG02'], 'verdict': ['yes', 'contextual']}).write_parquet(
        snapshot / 'data.parquet'
    )
    return snapshot


def test_the_harness_runs_every_stage(tmp_path: Path) -> None:
    run = tmp_path / 'run'
    match, target, slterms = _inputs(tmp_path / 'inputs')
    ref, snapshot = _reference(tmp_path), _snapshot(tmp_path)

    main(['genes', '--run-dir', str(run), '--reference', str(ref), '--snapshot', str(snapshot)])
    main([
        'requests', '--run-dir', str(run), '--match', match, '--target', target,
        '--uniprot-slterms', slterms, '--workers', '1',
    ])  # fmt: skip
    extract = Batches(lambda request: _answer(_symbol(request)))
    main(['extract', '--run-dir', str(run), '--replicates', '2'], client=_client(extract))
    judge = Batches(lambda _request: JUDGE_ANSWER)
    main(['judge', '--run-dir', str(run)], client=_client(judge))
    main(['evaluate', '--run-dir', str(run)])

    genes = pl.read_parquet(run / 'eval_genes.parquet')
    assert genes.to_dicts() == [
        {'targetId': 'ENSG01', 'inBench': True, 'inReplicates': True, 'inDisagreements': False},
        {'targetId': 'ENSG02', 'inBench': True, 'inReplicates': False, 'inDisagreements': True},
        {'targetId': 'ENSG03', 'inBench': True, 'inReplicates': False, 'inDisagreements': False},
    ]
    headers = pl.read_parquet(run / 'headers.parquet').sort('targetId')
    assert headers['candidate'].to_list() == [True, True, False]
    assert headers['sentences'].to_list() == [1, 1, 0]

    assert [len(batch) for batch in extract.created] == [2, 1]
    answers = pl.read_parquet(run / 'answers.parquet')
    assert answers.select('targetId', 'replicate', 'verdict').sort('replicate', 'targetId').rows() == [
        ('ENSG01', 1, 'yes'),
        ('ENSG02', 1, 'insufficient_evidence'),
        ('ENSG01', 2, 'yes'),
    ]
    assert [len(batch) for batch in judge.created] == [2]
    assert pl.read_parquet(run / 'judgements.parquet')['targetId'].to_list() == ['ENSG01', 'ENSG02']

    metrics = pl.read_csv(run / 'metrics.tsv', separator='\t')
    coverage = metrics.filter(
        (pl.col('comparison') == 'surfacebench') & (pl.col('subset') == 'all') & (pl.col('metric') == 'coverage')
    )
    assert coverage.select('k', 'n').rows() == [(1, 3)]
    assert set(metrics.filter(pl.col('comparison') == 'release')['subset']) == {
        'evaluation_genes',
        'snapshot',
        'their_published_replicate',
    }
    baseline = metrics.filter(
        (pl.col('comparison') == 'surfacebench_their_release')
        & (pl.col('subset') == 'all')
        & pl.col('metric').is_in(['coverage', 'verdict_accuracy_answered'])
    ).sort('metric')
    assert baseline.select('metric', 'k', 'n').rows() == [('coverage', 3, 3), ('verdict_accuracy_answered', 2, 3)]
    own = metrics.filter((pl.col('subset') == 'their_published_replicate') & (pl.col('metric') == 'verdict_agreement'))
    assert own.select('k', 'n').rows() == [(1, 1)]
    pairs = pl.read_csv(run / 'pairs.tsv', separator='\t')
    published = pairs.filter((pl.col('left') == 'ours_r1') & (pl.col('right') == 'theirs_published'))
    assert published.select('n', 'agree').rows() == [(1, 1)]
    replay = pairs.filter((pl.col('left') == 'ours_r1') & (pl.col('right') == 'theirs_fixed_evidence_replay'))
    assert replay.select('n', 'agree').rows() == [(1, 0)]
    assert json.loads((run / 'usage.json').read_text())['extract_r1']['input_tokens'] == 20
    assert '## SurfaceBench' in (run / 'report.md').read_text()


def test_extract_can_reread_its_cache_without_a_client(tmp_path: Path) -> None:
    run = tmp_path / 'run'
    match, target, slterms = _inputs(tmp_path / 'inputs')
    main(['genes', '--run-dir', str(run), '--reference', str(_reference(tmp_path))])
    main([
        'requests', '--run-dir', str(run), '--match', match, '--target', target,
        '--uniprot-slterms', slterms, '--workers', '1',
    ])  # fmt: skip
    batches = Batches(lambda request: _answer(_symbol(request)))
    main(['extract', '--run-dir', str(run), '--replicates', '1'], client=_client(batches))
    first = pl.read_parquet(run / 'answers.parquet')

    main(['extract', '--run-dir', str(run), '--replicates', '1', '--cached-only'])

    assert pl.read_parquet(run / 'answers.parquet').equals(first)
    assert pl.read_parquet(run / 'eval_genes.parquet')['inDisagreements'].to_list() == [False, False, False]
