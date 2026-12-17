"""The triage gate: which genes no database places at the surface are triaged, what they are sent, and the run."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest
from otter.config.model import Config

from pts.transformers.clinical_mira.record_store import ComputeAborted
from pts.transformers.clinical_mira.staging_errors import ComputeTooLarge
from pts.transformers.surfaceome import candidates as cand
from pts.transformers.surfaceome import staging
from pts.transformers.surfaceome import triage as tr
from pts.transformers.surfaceome.schemas import TriageAnswer
from pts.transformers.surfaceome.surfaceome_literature import (
    SurfaceomeLiteratureSettings,
    stage_surfaceome_literature,
)
from tests.surfaceome.test_candidates import SLTERMS, _targets
from tests.surfaceome.test_surfaceome_literature import FLOW, IHC, _answer, _symbol

TAG = staging.surfaceome_output('claude-haiku-5-5', 'medium').tag()
SNAPSHOT = ('26.12', 'surfaceome_literature', TAG)
CCC = 'CCC was detected on the surface of activated T cells by flow cytometry.'


def _coding_targets() -> pl.DataFrame:
    """The test targets with the triage columns: AAA and BBB are candidates, CCC is protein-coding and not."""
    return _targets().with_columns(
        biotype=pl.Series(['protein_coding', 'protein_coding', 'protein_coding']),
        approvedName=pl.Series(['A receptor', 'B protein', 'C protein']),
        nameSynonyms=pl.Series(
            [[], [], [{'label': 'C antigen', 'source': 'uniprot'}]],
            dtype=pl.List(pl.Struct({'label': pl.String, 'source': pl.String})),
        ),
    )


class TriageBatches:
    """Message Batches stand-in: triage requests get ``verdicts[symbol]``, extraction requests ``_answer``."""

    def __init__(self, verdicts: dict[str, tuple[str, str]]) -> None:
        self.verdicts = verdicts
        self.created: list[list[dict]] = []

    def create(self, *, requests: list[dict]) -> SimpleNamespace:
        self.created.append(requests)
        return SimpleNamespace(id=f'batch_{len(self.created)}', processing_status='ended')

    def retrieve(self, batch_id: str) -> SimpleNamespace:
        return SimpleNamespace(id=batch_id, processing_status='ended', request_counts=SimpleNamespace(processing=0))

    def results(self, batch_id: str):
        for request in self.created[int(batch_id.split('_')[1]) - 1]:
            symbol = _symbol(request)
            if _is_triage(request):
                verdict, reason = self.verdicts[symbol]
                answer: dict[str, Any] = {
                    'verdictAndReason': {'verdict': verdict, 'reason': reason},
                    'confidence': 'moderate',
                }
            else:
                answer = _answer(request)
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

    def sent(self, *, triage: bool) -> list[str]:
        return sorted(_symbol(r) for requests in self.created for r in requests if _is_triage(r) == triage)


def _is_triage(request: dict) -> bool:
    return 'claims' not in request['params']['output_config']['format']['schema']['properties']


def _inputs(root: Path) -> tuple[str, str, str]:
    match = root / 'match'
    match.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            'pmid': ['1', '2', '3'],
            'pmcid': [None, None, None],
            'section': ['results', 'abstract', 'results'],
            'year': [2020, 2021, 2022],
            'type': ['GP', 'GP', 'GP'],
            'mappedId': ['ENSG01', 'ENSG02', 'ENSG03'],
            'label': ['AAA', 'BBB', 'CCC'],
            'text': [FLOW, IHC, CCC],
            'isValid': [True, True, True],
        },
        schema_overrides={'pmcid': pl.String, 'year': pl.Int32},
    ).write_parquet(match / 'part-0000.parquet')
    target = root / 'target'
    target.mkdir(exist_ok=True)
    _coding_targets().write_parquet(target / 'part-0000.parquet')
    slterms = root / 'uniprot_locations.tsv'
    SLTERMS.write_csv(slterms, separator='\t')
    return str(match), str(target), str(slterms)


def _stage(tmp_path: Path, batches: TriageBatches | None, **settings: Any) -> dict[str, Any]:
    match, target, slterms = _inputs(tmp_path / 'inputs')
    return stage_surfaceome_literature(
        match,
        target,
        slterms,
        str(tmp_path / 'out'),
        SurfaceomeLiteratureSettings(
            store_uri=str(tmp_path / 'store'), input_release='26.12', workers=1, triage=True, **settings
        ),
        Config(step='test', steps=['test'], work_path=tmp_path / 'work'),
        client=None if batches is None else SimpleNamespace(messages=SimpleNamespace(batches=batches)),
    )


def test_the_pool_is_protein_coding_genes_no_database_places_at_the_surface() -> None:
    targets = _coding_targets().with_columns(biotype=pl.Series(['protein_coding', 'protein_coding', 'lncRNA']))
    universe = cand.candidates(targets, SLTERMS, all_targets=True)

    assert tr.pool(universe, targets)['targetId'].to_list() == []
    assert tr.pool(universe, _coding_targets())['targetId'].to_list() == ['ENSG03']


def test_a_request_names_the_gene_and_says_none_for_what_is_missing() -> None:
    universe = cand.candidates(_coding_targets(), SLTERMS, all_targets=True)
    (gene,) = tr.pool(universe, _coding_targets()).to_dicts()

    assert tr.request(gene) == (
        'Gene: CCC (ENSG03)\n'
        'Name: C protein\n'
        'Other symbols: none\n'
        'Other names: C antigen\n'
        'UniProt: none\n'
        'UniProt function:\n'
        '- none\n'
    )


def test_the_triage_schema_allows_each_verdict_only_its_reasons_and_no_insufficient() -> None:
    schema = TriageAnswer.model_json_schema(by_alias=True)
    branches = [
        schema['$defs'][ref['$ref'].split('/')[-1]] for ref in schema['properties']['verdictAndReason']['anyOf']
    ]

    assert sorted(b['properties']['verdict']['const'] for b in branches) == ['contextual', 'no', 'yes']
    assert 'oneOf' not in json.dumps(schema)


def test_genes_triaged_yes_or_contextual_are_read_and_no_is_not(tmp_path: Path) -> None:
    batches = TriageBatches({'CCC': ('contextual', 'cell_state_induced')})

    stats = _stage(tmp_path, batches)

    assert batches.sent(triage=True) == ['CCC']
    assert batches.sent(triage=False) == ['AAA', 'BBB', 'CCC']
    snapshot = tmp_path.joinpath('out', *SNAPSHOT)
    assert pl.read_parquet(snapshot / 'data.parquet')['targetId'].to_list() == ['ENSG01', 'ENSG02', 'ENSG03']
    triaged = pl.read_parquet(snapshot / 'triage.parquet')
    assert triaged.select('targetId', 'verdict', 'reason').rows() == [('ENSG03', 'contextual', 'cell_state_induced')]
    metadata = json.loads((snapshot / 'metadata.json').read_text())
    assert metadata['triage']['model'] == 'claude-haiku-5-5'
    assert (stats['triaged'], stats['added_by_triage'], stats['in_scope']) == (1, 1, 3)


def test_a_gene_triaged_no_is_not_read_or_published(tmp_path: Path) -> None:
    batches = TriageBatches({'CCC': ('no', 'cytoplasmic')})

    stats = _stage(tmp_path, batches)

    assert batches.sent(triage=False) == ['AAA', 'BBB']
    snapshot = tmp_path.joinpath('out', *SNAPSHOT)
    assert pl.read_parquet(snapshot / 'data.parquet')['targetId'].to_list() == ['ENSG01', 'ENSG02']
    assert (stats['triaged'], stats['added_by_triage']) == (1, 0)


def test_max_triage_aborts_before_any_batch(tmp_path: Path) -> None:
    batches = TriageBatches({})

    with pytest.raises(ComputeTooLarge):
        _stage(tmp_path, batches, max_triage=0)
    assert batches.created == []


def test_without_a_workspace_id_nothing_is_triaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('ANTHROPIC_GOOGLE_CLOUD_WORKSPACE_ID', raising=False)

    with pytest.raises(ComputeAborted, match='triaged'):
        _stage(tmp_path, None)
