"""The surfaceome_literature transformer end to end, with a stand-in for the Message Batches API."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest
from otter.config.model import Config

from pts.transformers.clinical_mira.record_store import ComputeAborted
from pts.transformers.clinical_mira.staging_errors import ComputeTooLarge
from pts.transformers.surfaceome import staging
from pts.transformers.surfaceome.surfaceome_literature import (
    SurfaceomeLiteratureSettings,
    stage_surfaceome_literature,
)
from tests.surfaceome.test_candidates import SLTERMS, _targets

FLOW = 'AAA was detected by flow cytometry on the surface of intact cells.'
IHC = 'BBB showed membranous staining by immunohistochemistry in the tumour.'
TAG = staging.surfaceome_output('claude-haiku-5-5', 'medium').tag()


def _number(text: str, sentence: str) -> int:
    """The number the request shows before ``sentence``."""
    found = re.search(rf'^S(\d+) \[[^]]*\] {re.escape(sentence)}$', text, flags=re.MULTILINE)
    assert found is not None
    return int(found.group(1))


def _answer(request: dict) -> dict:
    """AAA cites its flow cytometry sentence; any other gene cites a number it was not shown."""
    text = request['params']['messages'][0]['content']
    if _symbol(request) == 'AAA':
        claims = [
            {
                'sentence': _number(text, FLOW),
                'claimType': 'surface_expression',
                'direction': 'supports',
                'evidenceType': 'flow_cytometry',
            }
        ]
        verdict, reason = 'yes', 'classical_surface_receptor'
    else:
        claims = [
            {
                'sentence': 99,
                'claimType': 'surface_expression',
                'direction': 'supports',
                'evidenceType': 'immunohistochemistry',
            }
        ]
        verdict, reason = 'contextual', 'tissue_restricted_surface'
    return {
        'verdict': verdict,
        'reason': reason,
        'topology': 'unknown',
        'restrictions': [],
        'risks': [],
        'confidence': 'moderate',
        'claims': claims,
    }


class FakeBatches:
    """Message Batches stand-in answering each gene by its symbol."""

    def __init__(self) -> None:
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
                content=[SimpleNamespace(type='text', text=json.dumps(_answer(request)))],
                usage=SimpleNamespace(
                    input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0
                ),
            )
            yield SimpleNamespace(
                custom_id=request['custom_id'], result=SimpleNamespace(type='succeeded', message=message)
            )

    @property
    def symbols(self) -> list[str]:
        return [_symbol(r) for requests in self.created for r in requests]


def _symbol(request: dict) -> str:
    return request['params']['messages'][0]['content'].split('\n', 1)[0].removeprefix('Gene: ').split(' ')[0]


def _inputs(root: Path) -> tuple[str, str, str]:
    match = root / 'match'
    match.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            'pmid': ['1', '2'],
            'pmcid': [None, None],
            'section': ['results', 'abstract'],
            'year': [2020, 2021],
            'type': ['GP', 'GP'],
            'mappedId': ['ENSG01', 'ENSG02'],
            'label': ['AAA', 'BBB'],
            'text': [FLOW, IHC],
            'isValid': [True, True],
        },
        schema_overrides={'pmcid': pl.String, 'year': pl.Int32},
    ).write_parquet(match / 'part-0000.parquet')
    target = root / 'target'
    target.mkdir(exist_ok=True)
    _targets().write_parquet(target / 'part-0000.parquet')
    slterms = root / 'uniprot_locations.tsv'
    SLTERMS.write_csv(slterms, separator='\t')
    return str(match), str(target), str(slterms)


def _stage(tmp_path: Path, batches: FakeBatches | None, **settings: Any) -> dict[str, Any]:
    match, target, slterms = _inputs(tmp_path / 'inputs')
    return stage_surfaceome_literature(
        match,
        target,
        slterms,
        str(tmp_path / 'out'),
        SurfaceomeLiteratureSettings(store_uri=str(tmp_path / 'store'), input_release='26.12', workers=1, **settings),
        Config(step='test', steps=['test'], work_path=tmp_path / 'work'),
        client=None if batches is None else SimpleNamespace(messages=SimpleNamespace(batches=batches)),
    )


def test_a_run_publishes_grounded_answers(tmp_path: Path) -> None:
    batches = FakeBatches()

    stats = _stage(tmp_path, batches)

    snapshot = tmp_path / 'out' / '26.12' / 'surfaceome_literature' / TAG
    data = pl.read_parquet(snapshot / 'data.parquet')
    assert sorted(batches.symbols) == ['AAA', 'BBB']
    assert dict(zip(data['targetId'], data['verdict'], strict=True)) == {
        'ENSG01': 'yes',
        'ENSG02': 'insufficient_evidence',
    }
    claims = pl.read_parquet(snapshot / 'claims.parquet')
    assert claims.filter(pl.col('valid'))['pmid'].to_list() == ['1']
    assert pl.read_parquet(snapshot / 'genes.parquet')['status'].to_list() == ['extracted', 'extracted']
    assert json.loads((snapshot / 'metadata.json').read_text())['tag'] == TAG
    assert (stats['computed'], stats['demoted'], stats['published']) == (2, 1, True)


def test_a_gene_without_sentences_is_published_unasked(tmp_path: Path) -> None:
    match, target, slterms = _inputs(tmp_path / 'inputs')
    part = Path(match) / 'part-0000.parquet'
    pl.read_parquet(part).filter(pl.col('mappedId') == 'ENSG01').write_parquet(part)
    batches = FakeBatches()

    stats = stage_surfaceome_literature(
        match,
        target,
        slterms,
        str(tmp_path / 'out'),
        SurfaceomeLiteratureSettings(store_uri=str(tmp_path / 'store'), input_release='26.12', workers=1),
        Config(step='test', steps=['test'], work_path=tmp_path / 'work'),
        client=SimpleNamespace(messages=SimpleNamespace(batches=batches)),
    )

    snapshot = tmp_path / 'out' / '26.12' / 'surfaceome_literature' / TAG
    data = pl.read_parquet(snapshot / 'data.parquet')
    assert batches.symbols == ['AAA']
    unasked = data.filter(pl.col('targetId') == 'ENSG02').row(0, named=True)
    assert (unasked['verdict'], unasked['reason'], unasked['modelVerdict']) == ('insufficient_evidence', 'other', None)
    assert (unasked['claims'], unasked['sentences'], unasked['confidence']) == ([], 0, 'low')
    status = pl.read_parquet(snapshot / 'genes.parquet')
    assert dict(zip(status['targetId'], status['status'], strict=True)) == {
        'ENSG01': 'extracted',
        'ENSG02': 'no_sentences',
    }
    assert (stats['requests'], stats['no_sentences'], stats['published_genes']) == (1, 1, 2)


def test_a_second_run_sends_nothing(tmp_path: Path) -> None:
    _stage(tmp_path, FakeBatches())
    again = FakeBatches()

    stats = _stage(tmp_path, again)

    assert again.symbols == []
    assert stats['computed'] == 0


def test_a_scoped_run_has_its_own_snapshot(tmp_path: Path) -> None:
    batches = FakeBatches()

    _stage(tmp_path, batches, target_ids=['ENSG01'])

    assert batches.symbols == ['AAA']
    (scoped,) = (tmp_path / 'out' / '26.12' / 'surfaceome_literature').iterdir()
    assert scoped.name.startswith(f'{TAG}-n1-')


def test_max_compute_aborts_before_any_batch(tmp_path: Path) -> None:
    batches = FakeBatches()

    with pytest.raises(ComputeTooLarge):
        _stage(tmp_path, batches, max_compute=1)
    assert batches.created == []


def test_without_a_workspace_id_nothing_is_sent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('ANTHROPIC_GOOGLE_CLOUD_WORKSPACE_ID', raising=False)

    with pytest.raises(ComputeAborted):
        _stage(tmp_path, None)
