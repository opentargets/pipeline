"""Scoring of the evaluation harness."""

from __future__ import annotations

import json

import polars as pl
import pytest

from pts.transformers.surfaceome import evaluation as ev
from pts.transformers.surfaceome.schemas import JudgeVerdict, SurfaceExtraction


@pytest.mark.parametrize(
    ('reason', 'verdict'),
    [
        ('gpi_anchored', 'yes'),
        ('cell_state_induced', 'contextual'),
        ('secreted_only', 'no'),
        ('other', None),
        ('not_a_reason', None),
        (None, None),
    ],
)
def test_the_verdict_of_a_reason_is_the_one_verdict_that_allows_it(reason: str | None, verdict: str | None) -> None:
    assert ev.verdict_of_reason(reason) == verdict


def test_read_bench_renames_and_drops_genes_without_an_ensembl_id() -> None:
    bench = pl.DataFrame({
        'gene_symbol': ['B', 'A', 'C'],
        'class': ['validated_positive', 'secreted_negative', 'x'],
        'ground_truth_verdict': ['yes', 'no', 'no'],
        'ground_truth_reason': ['gpi_anchored', 'secreted_only', 'cytoplasmic'],
        'ensembl_gene': ['ENSG2', 'ENSG1', None],
    })

    out = ev.read_bench(bench)

    assert out.columns == ['targetId', 'symbol', 'benchClass', 'truthVerdict', 'truthReason']
    assert out['targetId'].to_list() == ['ENSG1', 'ENSG2']


def test_read_release_drops_ids_with_two_verdicts() -> None:
    catalog = pl.DataFrame({
        'hgnc_symbol': ['A', 'B', 'B2', 'C'],
        'ensembl_gene': ['ENSG1', 'ENSG2', 'ENSG2', None],
        'sonnet_verdict': ['yes', 'no', 'yes', 'no'],
        'sonnet_reason': ['gpi_anchored', 'cytoplasmic', 'gpi_anchored', 'nuclear'],
    })

    out = ev.read_release(catalog)

    assert out.to_dicts() == [{'targetId': 'ENSG1', 'releaseVerdict': 'yes', 'releaseReason': 'gpi_anchored'}]


def _record(symbol: str, target_id: str, reason: str) -> str:
    record = {'gene': {'hgnc_symbol': symbol, 'ensembl_gene': target_id}, 'filters': {'surface_call_reason': reason}}
    return json.dumps({'hgnc_symbol': symbol, 'sample_batch': 1, 'record': record})


def test_read_replicates_reads_the_verdict_from_the_reason() -> None:
    out = ev.read_replicates({
        'published': [_record('A', 'ENSG1', 'gpi_anchored'), ''],
        'full_rerun': [_record('A', 'ENSG1', 'other')],
    })

    assert out.select('run', 'targetId', 'verdict').to_dicts() == [
        {'run': 'full_rerun', 'targetId': 'ENSG1', 'verdict': None},
        {'run': 'published', 'targetId': 'ENSG1', 'verdict': 'yes'},
    ]


def test_disagreements_take_answered_genes_that_differ_by_hash() -> None:
    snapshot = pl.DataFrame({
        'targetId': ['ENSG1', 'ENSG2', 'ENSG3', 'ENSG4'],
        'verdict': ['yes', 'no', 'insufficient_evidence', 'yes'],
    })
    release = pl.DataFrame({
        'targetId': ['ENSG1', 'ENSG2', 'ENSG3', 'ENSG4'],
        'releaseVerdict': ['yes', 'yes', 'no', 'contextual'],
        'releaseReason': ['x'] * 4,
    })

    every = ev.disagreements(snapshot, release, 10)
    one = ev.disagreements(snapshot, release, 1)

    assert every['targetId'].to_list() == ['ENSG2', 'ENSG4']
    assert one.height == 1
    assert one['targetId'][0] in {'ENSG2', 'ENSG4'}
    assert one.equals(ev.disagreements(snapshot, release, 1))


def test_eval_genes_flag_each_set() -> None:
    out = ev.eval_genes(
        pl.DataFrame({'targetId': ['ENSG1', 'ENSG2']}),
        pl.DataFrame({'targetId': ['ENSG2', 'ENSG2', 'ENSG3']}),
        pl.DataFrame({'targetId': ['ENSG4']}, schema={'targetId': pl.String}),
    )

    assert out.to_dicts() == [
        {'targetId': 'ENSG1', 'inBench': True, 'inReplicates': False, 'inDisagreements': False},
        {'targetId': 'ENSG2', 'inBench': True, 'inReplicates': True, 'inDisagreements': False},
        {'targetId': 'ENSG3', 'inBench': False, 'inReplicates': True, 'inDisagreements': False},
        {'targetId': 'ENSG4', 'inBench': False, 'inReplicates': False, 'inDisagreements': True},
    ]


def _extraction(verdict: str, reason: str, quote: str) -> SurfaceExtraction:
    return SurfaceExtraction.model_validate({
        'verdict': verdict,
        'reason': reason,
        'topology': 'unknown',
        'restrictions': [],
        'risks': [],
        'confidence': 'low',
        'claims': [
            {
                'doc': 'pmid1',
                'claimType': 'surface_expression',
                'direction': 'supports',
                'evidenceType': 'flow_cytometry',
                'quote': quote,
            }
        ],
    })


REQUEST = {
    'targetId': 'ENSG1',
    'approvedSymbol': 'A',
    'sentences': json.dumps([
        {'doc': 'pmid1', 'pmid': '1', 'pmcid': None, 'section': 'results', 'year': 2020, 'text': 'A is on the surface.'}
    ]),
}


def test_an_answer_row_checks_quotes_as_staging_does() -> None:
    kept, kept_claims = ev.answer_row(REQUEST, 2, _extraction('yes', 'gpi_anchored', 'A is on the surface'))
    demoted, _ = ev.answer_row(REQUEST, 1, _extraction('yes', 'gpi_anchored', 'not in any sentence'))

    assert (kept['verdict'], kept['replicate'], kept['validClaims']) == ('yes', 2, 1)
    assert kept_claims[0]['replicate'] == 2
    assert (demoted['verdict'], demoted['reason'], demoted['modelVerdict']) == ('insufficient_evidence', 'other', 'yes')
    assert SurfaceExtraction.model_validate_json(demoted['extraction']).verdict == 'yes'
    pl.DataFrame([kept, demoted], schema=ev.ANSWER_SCHEMA)


def test_cohen_kappa() -> None:
    assert ev.cohen_kappa([], []) is None
    assert ev.cohen_kappa(['yes', 'yes'], ['yes', 'yes']) is None
    assert ev.cohen_kappa(['yes', 'no'], ['yes', 'no']) == 1.0
    assert ev.cohen_kappa(['yes', 'no'], ['no', 'yes']) == -1.0
    assert ev.cohen_kappa(['yes', 'yes', 'no', 'no'], ['yes', 'no', 'no', 'no']) == pytest.approx(0.5)


def _answers(rows: list[tuple[str, int, str]]) -> pl.DataFrame:
    return pl.DataFrame(
        [{'targetId': t, 'replicate': r, 'verdict': v, 'reason': 'other'} for t, r, v in rows],
        schema={'targetId': pl.String, 'replicate': pl.UInt8, 'verdict': pl.String, 'reason': pl.String},
    )


BENCH = pl.DataFrame({
    'targetId': ['ENSG1', 'ENSG2', 'ENSG3', 'ENSG4'],
    'symbol': ['A', 'B', 'C', 'D'],
    'benchClass': ['x'] * 4,
    'truthVerdict': ['yes', 'contextual', 'no', 'no'],
    'truthReason': ['gpi_anchored', 'cell_state_induced', 'cytoplasmic', 'nuclear'],
})
HEADERS = pl.DataFrame({'targetId': ['ENSG1', 'ENSG2', 'ENSG3'], 'candidate': [True, True, False]})


def test_bench_metrics_keep_abstentions_out_of_answered_accuracy() -> None:
    answers = _answers([('ENSG1', 1, 'yes'), ('ENSG2', 1, 'no'), ('ENSG3', 1, 'insufficient_evidence')])
    scored = ev.bench_frame(BENCH, HEADERS, answers)

    rows = {(r['subset'], r['metric']): (r['k'], r['n']) for r in ev.bench_metrics(scored)}

    assert rows['all', 'coverage'] == (2, 4)
    assert rows['all', 'verdict_accuracy_answered'] == (1, 2)
    assert rows['all', 'verdict_accuracy_all'] == (1, 4)
    assert rows['all', 'surface_accuracy_answered'] == (1, 2)
    assert rows['candidates', 'coverage'] == (2, 2)
    assert scored.filter(pl.col('targetId') == 'ENSG4')['candidate'].to_list() == [False]
    pl.DataFrame(ev.bench_metrics(scored), schema=ev.METRIC_SCHEMA)


def test_their_release_is_scored_as_a_baseline_like_our_answers() -> None:
    release = pl.DataFrame({
        'targetId': ['ENSG1', 'ENSG2', 'ENSG3'],
        'releaseVerdict': ['yes', 'no', 'no'],
        'releaseReason': ['gpi_anchored', 'cytoplasmic', 'cytoplasmic'],
    })
    scored = ev.bench_frame(BENCH, HEADERS, ev.release_answers(release))

    rows = ev.bench_metrics(scored, ev.BASELINE_BENCH)

    assert {r['comparison'] for r in rows} == {ev.BASELINE_BENCH}
    by_metric = {(r['subset'], r['metric']): (r['k'], r['n']) for r in rows}
    assert by_metric['all', 'coverage'] == (3, 4)
    assert by_metric['all', 'verdict_accuracy_answered'] == (2, 3)


def test_release_metrics_count_genes_both_answered() -> None:
    ours = pl.DataFrame({'targetId': ['ENSG1', 'ENSG2', 'ENSG3'], 'verdict': ['yes', 'no', 'insufficient_evidence']})
    release = pl.DataFrame({
        'targetId': ['ENSG1', 'ENSG2', 'ENSG3'],
        'releaseVerdict': ['yes', 'yes', 'no'],
        'releaseReason': ['x'] * 3,
    })

    rows = {r['metric']: r for r in ev.release_metrics(ours, release, 'snapshot')}

    assert (rows['answered_by_both']['k'], rows['answered_by_both']['n']) == (2, 3)
    assert (rows['verdict_agreement']['k'], rows['verdict_agreement']['n']) == (1, 2)
    assert rows['verdict_kappa']['value'] == pytest.approx(0.0)
    pl.DataFrame(list(rows.values()), schema=ev.METRIC_SCHEMA)


def test_confusion_names_a_missing_answer() -> None:
    frame = pl.DataFrame({'truth': ['yes', 'no'], 'verdict': ['yes', None]})

    out = ev.confusion(frame, 'truth', 'verdict', 'bench')

    assert out.select('truth', 'predicted', 'n').to_dicts() == [
        {'truth': 'no', 'predicted': 'no_answer', 'n': 1},
        {'truth': 'yes', 'predicted': 'yes', 'n': 1},
    ]


def test_replicate_pairs_compare_ours_theirs_and_our_replicates() -> None:
    theirs = pl.DataFrame({
        'run': ['published', 'published', 'full_rerun', 'full_rerun'],
        'targetId': ['ENSG1', 'ENSG2', 'ENSG1', 'ENSG2'],
        'symbol': ['A', 'B', 'A', 'B'],
        'reason': ['x'] * 4,
        'verdict': ['yes', 'no', 'yes', None],
    })
    answers = _answers([
        ('ENSG1', 1, 'yes'),
        ('ENSG2', 1, 'yes'),
        ('ENSG1', 2, 'yes'),
        ('ENSG2', 2, 'insufficient_evidence'),
        ('ENSG9', 1, 'no'),
    ])

    pairs = {(r['left'], r['right']): r for r in ev.replicate_pairs(answers, theirs).to_dicts()}

    assert set(pairs) == {
        ('ours_r1', 'theirs_published'),
        ('ours_r1', 'theirs_full_rerun'),
        ('theirs_published', 'theirs_full_rerun'),
        ('ours_r1', 'ours_r2'),
    }
    assert (pairs['ours_r1', 'theirs_published']['n'], pairs['ours_r1', 'theirs_published']['agree']) == (2, 1)
    assert pairs['theirs_published', 'theirs_full_rerun']['n'] == 1
    assert pairs['ours_r1', 'ours_r2']['n'] == 1


def _judgement(target_id: str, supported: str) -> dict:
    verdict = JudgeVerdict.model_validate({
        'verdictSupported': supported,
        'topologySupported': 'yes',
        'restrictionsSupported': 'yes',
        'claimsFaithful': 'unclear',
        'missedEvidence': False,
        'rationale': 'r',
    })
    return ev.judgement_row(target_id, verdict)


def test_judge_summary_and_calibration() -> None:
    judgements = pl.DataFrame(
        [_judgement('ENSG1', 'yes'), _judgement('ENSG2', 'no'), _judgement('ENSG5', 'yes')],
        schema=ev.JUDGEMENT_SCHEMA,
    )
    genes = pl.DataFrame({
        'targetId': ['ENSG1', 'ENSG2', 'ENSG5'],
        'inBench': [True, True, False],
        'inReplicates': [False] * 3,
        'inDisagreements': [False, False, True],
    })
    scored = ev.bench_frame(BENCH, HEADERS, _answers([('ENSG1', 1, 'yes'), ('ENSG2', 1, 'no')]))

    summary = ev.judge_summary(judgements, genes)
    calibration = ev.judge_calibration(judgements, scored)

    supported = summary.filter(pl.col('question') == 'verdictSupported')
    assert supported.select('set', 'answer', 'n').to_dicts() == [
        {'set': 'bench', 'answer': 'no', 'n': 1},
        {'set': 'bench', 'answer': 'yes', 'n': 1},
        {'set': 'disagreements', 'answer': 'yes', 'n': 1},
    ]
    assert calibration.to_dicts() == [
        {'matchesBench': False, 'verdictSupported': 'no', 'n': 1},
        {'matchesBench': True, 'verdictSupported': 'yes', 'n': 1},
    ]


def test_the_report_has_a_section_per_comparison() -> None:
    empty = pl.DataFrame(schema=ev.METRIC_SCHEMA)

    report = ev.render_report(
        {'genes': 3}, empty, pl.DataFrame(schema=ev.PAIR_SCHEMA), pl.DataFrame(), pl.DataFrame(), pl.DataFrame()
    )

    assert report.startswith('# Surfaceome evaluation')
    assert '## SurfaceBench' in report
    assert '## Judge against SurfaceBench' in report
