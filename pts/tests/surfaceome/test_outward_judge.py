"""The staging judge on ``contextual`` answers with reason ``dual_localization``."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest
from otter.config.model import Config

from pts.transformers.clinical_mira.staging_errors import ComputeTooLarge
from pts.transformers.surfaceome import outward_judge as oj
from pts.transformers.surfaceome import staging
from pts.transformers.surfaceome.surfaceome_literature import (
    SurfaceomeLiteratureSettings,
    stage_surfaceome_literature,
)
from tests.surfaceome.test_surfaceome_literature import _answer, _inputs, _symbol

SNAPSHOT = ('26.12', 'surfaceome_literature', staging.surfaceome_output('claude-haiku-5-5', 'medium').tag())


def _dual(request: dict) -> dict:
    """AAA: ``contextual`` ``dual_localization``, multi-pass with a grounded claim, so it passes the rules."""
    answer = _answer(request)
    if _symbol(request) == 'AAA':
        answer.update(verdict='contextual', reason='dual_localization', topology='multi_pass')
    return answer


class JudgeBatches:
    """Message Batches stand-in: extraction requests get ``_dual``, judge requests ``outward_pool``."""

    def __init__(self, outward_pool: str) -> None:
        self.outward_pool = outward_pool
        self.created: list[list[dict]] = []

    def create(self, *, requests: list[dict]) -> SimpleNamespace:
        self.created.append(requests)
        return SimpleNamespace(id=f'batch_{len(self.created)}', processing_status='ended')

    def retrieve(self, batch_id: str) -> SimpleNamespace:
        return SimpleNamespace(id=batch_id, processing_status='ended', request_counts=SimpleNamespace(processing=0))

    def results(self, batch_id: str):
        for request in self.created[int(batch_id.split('_')[1]) - 1]:
            if _is_judge(request):
                answer: dict[str, Any] = {'outwardPool': self.outward_pool, 'rationale': 'pmid1 says so.'}
            else:
                answer = _dual(request)
            message = SimpleNamespace(
                stop_reason='end_turn',
                content=[SimpleNamespace(type='text', text=json.dumps(answer))],
                usage=SimpleNamespace(
                    input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0
                ),
            )
            yield SimpleNamespace(
                custom_id=request['custom_id'], result=SimpleNamespace(type='succeeded', message=message)
            )

    @property
    def judged(self) -> list[str]:
        return [
            r['params']['messages'][0]['content'].split('\n', 2)[1].split(' ')[1]
            for requests in self.created
            for r in requests
            if _is_judge(r)
        ]


def _is_judge(request: dict) -> bool:
    return 'outwardPool' in request['params']['output_config']['format']['schema']['properties']


def _stage(tmp_path: Path, batches: JudgeBatches, **settings: Any) -> dict[str, Any]:
    match, target, slterms = _inputs(tmp_path / 'inputs')
    return stage_surfaceome_literature(
        match,
        target,
        slterms,
        str(tmp_path / 'out'),
        SurfaceomeLiteratureSettings(
            store_uri=str(tmp_path / 'store'), input_release='26.12', workers=1, judge=True, **settings
        ),
        Config(step='test', steps=['test'], work_path=tmp_path / 'work'),
        client=SimpleNamespace(messages=SimpleNamespace(batches=batches)),
    )


def _published(tmp_path: Path) -> dict[str, tuple]:
    data = pl.read_parquet(tmp_path.joinpath('out', *SNAPSHOT, 'data.parquet'))
    return {r['targetId']: (r['verdict'], r['reason'], r['postCheck']) for r in data.to_dicts()}


def test_only_contextual_dual_localization_is_judged() -> None:
    assert oj.judged({'verdict': 'contextual', 'reason': 'dual_localization'})
    assert not oj.judged({'verdict': 'contextual', 'reason': 'cell_state_induced'})
    assert not oj.judged({'verdict': 'insufficient_evidence', 'reason': 'other'})


def test_an_answer_the_judge_finds_not_shown_becomes_insufficient(tmp_path: Path) -> None:
    batches = JudgeBatches('not_shown')

    stats = _stage(tmp_path, batches)

    assert batches.judged == ['AAA']
    assert _published(tmp_path)['ENSG01'] == ('insufficient_evidence', 'other', oj.RULE)
    judge = pl.read_parquet(tmp_path.joinpath('out', *SNAPSHOT, 'judge.parquet'))
    assert judge.select('targetId', 'outwardPool').rows() == [('ENSG01', 'not_shown')]
    assert json.loads(tmp_path.joinpath('out', *SNAPSHOT, 'metadata.json').read_text())['judge']['model'] == (
        'claude-opus-5-5'
    )
    assert stats['judged'] == 1


@pytest.mark.parametrize('outward_pool', ['shown', 'unclear'])
def test_an_answer_the_judge_does_not_reject_stands(tmp_path: Path, outward_pool: str) -> None:
    _stage(tmp_path, JudgeBatches(outward_pool))

    assert _published(tmp_path)['ENSG01'] == ('contextual', 'dual_localization', None)


def test_max_judge_aborts_before_any_judge_batch(tmp_path: Path) -> None:
    batches = JudgeBatches('shown')

    with pytest.raises(ComputeTooLarge):
        _stage(tmp_path, batches, max_judge=0)
    assert batches.judged == []
