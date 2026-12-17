"""The run options around the extraction: stored caches, cost, fallback, recheck, knowledge and the snapshot path."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import polars as pl
import pytest
from otter.config.model import Config

from pts.transformers.clinical_mira.staging_errors import ComputeTooLarge
from pts.transformers.surfaceome import cost, staging, storage
from pts.transformers.surfaceome.schemas import KNOWLEDGE_PURPOSE, load_prompt, ruleset_sha256
from pts.transformers.surfaceome.surfaceome_literature import (
    SurfaceomeLiteratureSettings,
    stage_surfaceome_literature,
)
from tests.surfaceome.test_surfaceome_literature import _answer, _symbol
from tests.surfaceome.test_triage import _inputs, _is_triage

if TYPE_CHECKING:
    from pathlib import Path

TAG = staging.surfaceome_output('claude-haiku-5-5', 'medium').tag()


class Batches:
    """Message Batches stand-in for every request kind of the step.

    Triage and knowledge requests get ``verdicts[symbol]``; extraction requests get ``_answer(request)`` with the
    confidence ``confidence[(symbol, model)]`` (``moderate`` when unset). A ``(symbol, model)`` in ``refuse``
    ends in a refusal.
    """

    def __init__(
        self,
        verdicts: dict[str, tuple[str, str]] | None = None,
        confidence: dict[tuple[str, str], str] | None = None,
        refuse: set[tuple[str, str]] | None = None,
    ) -> None:
        self.verdicts = verdicts or {}
        self.confidence = confidence or {}
        self.refuse = refuse or set()
        self.created: list[list[dict]] = []

    def create(self, *, requests: list[dict]) -> SimpleNamespace:
        self.created.append(requests)
        return SimpleNamespace(id=f'batch_{len(self.created)}', processing_status='ended')

    def retrieve(self, batch_id: str) -> SimpleNamespace:
        return SimpleNamespace(id=batch_id, processing_status='ended', request_counts=SimpleNamespace(processing=0))

    def results(self, batch_id: str):
        for request in self.created[int(batch_id.split('_')[1]) - 1]:
            symbol, model = _symbol(request), request['params']['model']
            usage = SimpleNamespace(
                input_tokens=1000, output_tokens=500, cache_read_input_tokens=0, cache_creation_input_tokens=0
            )
            if (symbol, model) in self.refuse:
                message = SimpleNamespace(stop_reason='refusal', content=[], usage=usage)
            else:
                if _is_triage(request):
                    verdict, reason = self.verdicts[symbol]
                    answer: dict[str, Any] = {
                        'verdictAndReason': {'verdict': verdict, 'reason': reason},
                        'confidence': 'moderate',
                    }
                else:
                    answer = {**_answer(request), 'confidence': self.confidence.get((symbol, model), 'moderate')}
                text = json.dumps(answer)
                message = SimpleNamespace(
                    stop_reason='end_turn', content=[SimpleNamespace(type='text', text=text)], usage=usage
                )
            yield SimpleNamespace(
                custom_id=request['custom_id'], result=SimpleNamespace(type='succeeded', message=message)
            )

    def sent(self, kind: str, model: str | None = None) -> list[str]:
        """The symbols sent as ``kind`` (``triage``, ``knowledge`` or ``extraction``), on ``model`` if given."""
        return sorted(
            _symbol(r)
            for requests in self.created
            for r in requests
            if _kind(r) == kind and model in (None, r['params']['model'])
        )


def _kind(request: dict) -> str:
    if not _is_triage(request):
        return 'extraction'
    return 'knowledge' if KNOWLEDGE_PURPOSE in request['params']['system'][0]['text'] else 'triage'


def _stage(
    tmp_path: Path, batches: Batches, work: str = 'work', drop: tuple[str, ...] = (), **settings: Any
) -> dict[str, Any]:
    match, target, slterms = _inputs(tmp_path / 'inputs')
    part = tmp_path / 'inputs' / 'match' / 'part-0000.parquet'
    pl.read_parquet(part).filter(~pl.col('mappedId').is_in(drop)).write_parquet(part)
    return stage_surfaceome_literature(
        match,
        target,
        slterms,
        str(tmp_path / 'out'),
        SurfaceomeLiteratureSettings(
            store_uri=str(tmp_path / 'store'), input_release='26.12', workers=1, triage=True, **settings
        ),
        Config(step='test', steps=['test'], work_path=tmp_path / work),
        client=SimpleNamespace(messages=SimpleNamespace(batches=batches)),
    )


def _snapshot(tmp_path: Path) -> Path:
    (snapshot,) = (tmp_path / 'out' / '26.12' / 'surfaceome_literature').iterdir()
    return snapshot


PASS = {'CCC': ('contextual', 'cell_state_induced')}


def test_the_dollars_of_a_usage_are_batch_list_prices() -> None:
    usage = {
        'input_tokens': 4_000_000,
        'output_tokens': 4_000_000,
        'cache_read_input_tokens': 4_000_000,
        'cache_creation_input_tokens': 4_000_000,
    }

    assert cost.dollars(usage, 'claude-haiku-5-5') == 1.47
    assert cost.dollars(usage, 'claude-sonnet-5-5') == 29.2


def test_the_usage_since_a_mark_counts_only_later_lines(tmp_path: Path) -> None:
    path = tmp_path / 'cache.jsonl'
    path.write_text(
        '\n'.join(json.dumps({'key': str(n), 'usage': {'input_tokens': 10 * (n + 1)}}) for n in range(3)) + '\n'
    )

    assert cost.lines(path) == 3
    assert cost.usage_since(path, 1)['input_tokens'] == 50


def test_a_stored_cache_is_added_to_the_local_one(tmp_path: Path) -> None:
    config = Config(step='test', steps=['test'], work_path=tmp_path)
    stored, local = tmp_path / 'store' / 'cache.jsonl', tmp_path / 'work' / 'cache.jsonl'
    stored.parent.mkdir()
    stored.write_text('{"key": "a"}\n')
    local.parent.mkdir()
    local.write_text('{"key": "b"}\n')

    storage.pull_cache(str(stored), local, config)
    storage.push_cache(local, str(stored), config)

    assert stored.read_text().splitlines() == ['{"key": "a"}', '{"key": "b"}']


def test_triage_answers_are_kept_in_the_store_for_a_new_work_directory(tmp_path: Path) -> None:
    first = Batches(PASS)
    stats = _stage(tmp_path, first, work='work1')
    (run,) = (tmp_path / 'store' / 'surfaceome_literature' / 'costs').iterdir()
    first_costs = json.loads(run.read_text())
    again = Batches(PASS)

    _stage(tmp_path, again, work='work2')

    assert first.sent('triage') == ['CCC']
    assert again.created == []
    assert (tmp_path / 'store' / 'surfaceome_literature' / 'caches' / 'triage_cache.jsonl').exists()
    assert stats['cost_usd']['total'] == stats['cost_usd']['triage'] + stats['cost_usd']['extraction']
    assert first_costs == stats['cost_usd']


def test_a_gene_the_extraction_model_refuses_is_answered_by_the_fallback_model(tmp_path: Path) -> None:
    batches = Batches(PASS, refuse={('BBB', 'claude-haiku-5-5')})

    stats = _stage(tmp_path, batches, fallback_model='claude-opus-4-8')

    assert batches.sent('extraction', 'claude-opus-4-8') == ['BBB']
    genes = pl.read_parquet(_snapshot(tmp_path) / 'genes.parquet')
    assert dict(zip(genes['approvedSymbol'], genes['model'], strict=True)) == {
        'AAA': 'claude-haiku-5-5',
        'BBB': 'claude-opus-4-8',
        'CCC': 'claude-haiku-5-5',
    }
    assert genes.filter(pl.col('approvedSymbol') == 'BBB')['status'].to_list() == ['extracted']
    assert stats['models'] == {'claude-haiku-5-5': 2, 'claude-opus-4-8': 1}


def test_a_low_confidence_answer_is_replaced_by_the_recheck_model(tmp_path: Path) -> None:
    batches = Batches(
        PASS,
        confidence={('AAA', 'claude-haiku-5-5'): 'low', ('AAA', 'claude-sonnet-5-5'): 'high'},
    )

    _stage(tmp_path, batches, recheck_model='claude-sonnet-5-5')

    assert batches.sent('extraction', 'claude-sonnet-5-5') == ['AAA']
    snapshot = _snapshot(tmp_path)
    data = pl.read_parquet(snapshot / 'data.parquet')
    assert data.filter(pl.col('targetId') == 'ENSG01')['confidence'].to_list() == ['high']
    genes = pl.read_parquet(snapshot / 'genes.parquet')
    assert genes.filter(pl.col('targetId') == 'ENSG01')['model'].to_list() == ['claude-sonnet-5-5']


def test_a_recheck_of_a_gene_already_rechecked_sends_nothing(tmp_path: Path) -> None:
    confidence = {('AAA', 'claude-haiku-5-5'): 'low'}
    _stage(tmp_path, Batches(PASS, confidence=confidence), recheck_model='claude-sonnet-5-5')
    again = Batches(PASS, confidence=confidence)

    _stage(tmp_path, again, work='work2', recheck_model='claude-sonnet-5-5')

    assert again.created == []


def test_max_recheck_aborts_before_the_recheck_batch(tmp_path: Path) -> None:
    batches = Batches(PASS, confidence={('AAA', 'claude-haiku-5-5'): 'low', ('BBB', 'claude-haiku-5-5'): 'low'})

    with pytest.raises(ComputeTooLarge, match='re-ask'):
        _stage(tmp_path, batches, recheck_model='claude-sonnet-5-5', max_recheck=1)
    assert batches.sent('extraction', 'claude-sonnet-5-5') == []


def test_genes_with_no_sentence_get_an_answer_from_their_record(tmp_path: Path) -> None:
    batches = Batches({**PASS, 'BBB': ('yes', 'classical_surface_receptor')})

    stats = _stage(tmp_path, batches, drop=('ENSG02', 'ENSG03'), knowledge=True)

    assert batches.sent('knowledge') == ['BBB']
    knowledge = pl.read_parquet(_snapshot(tmp_path) / 'knowledge.parquet')
    assert knowledge.select('targetId', 'verdict', 'source').rows() == [
        ('ENSG02', 'yes', 'knowledge'),
        ('ENSG03', 'contextual', 'triage'),
    ]
    data = pl.read_parquet(_snapshot(tmp_path) / 'data.parquet')
    assert data.filter(pl.col('targetId') == 'ENSG02')['verdict'].to_list() == ['insufficient_evidence']
    assert stats['knowledge'] == 2


def test_the_knowledge_prompt_is_the_triage_prompt_with_its_own_purpose() -> None:
    triage, knowledge = load_prompt('triage'), load_prompt('knowledge')

    assert KNOWLEDGE_PURPOSE in knowledge
    assert KNOWLEDGE_PURPOSE not in triage
    assert knowledge.split('THE INPUT', 1)[1] == triage.split('THE INPUT', 1)[1]
    assert knowledge.split('WHAT THIS ANSWER IS FOR', 1)[0] == triage.split('WHAT THIS ANSWER IS FOR', 1)[0]
    assert ruleset_sha256('knowledge') != ruleset_sha256('triage')


def test_the_snapshot_path_has_a_variant_suffix_only_with_fallback_recheck_or_knowledge(tmp_path: Path) -> None:
    _stage(tmp_path / 'plain', Batches(PASS))
    _stage(tmp_path / 'fallback', Batches(PASS), fallback_model='claude-opus-4-8')
    _stage(tmp_path / 'recheck', Batches(PASS), recheck_model='claude-sonnet-5-5')

    plain, fallback, recheck = (_snapshot(tmp_path / k).name for k in ('plain', 'fallback', 'recheck'))
    assert plain == TAG
    assert fallback.startswith(f'{TAG}-x')
    assert recheck.startswith(f'{TAG}-x')
    assert fallback != recheck
