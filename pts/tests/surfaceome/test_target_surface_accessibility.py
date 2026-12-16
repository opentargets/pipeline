"""The release dataset: its model agrees with the extraction schema, and the transformer reads the pinned snapshot."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import get_args

import pandera.polars as pa
import polars as pl
import pytest
import yaml
from ot_datamodels import vocabularies as v
from ot_datamodels.outputs import target_surface_accessibility as m

from pts.schemas.dataset.conform import conform
from pts.schemas.dataset.converter import to_pandera
from pts.transformers.surfaceome import grounding, staging
from pts.transformers.surfaceome import schemas as s
from pts.transformers.surfaceome.target_surface_accessibility import (
    RELEASE_COLUMNS,
    release_rows,
    target_surface_accessibility,
)
from pts.transformers.utils.dataset import scan_dataset

ROOT = Path(__file__).parents[3]


@pytest.mark.parametrize(
    ('released', 'extracted'),
    [
        (v.SurfaceVerdict, s.Verdict),
        (v.SurfaceTopology, s.Topology),
        (v.SurfaceConfidence, s.Confidence),
        (m.SurfaceReason, s.TriageReason),
        (m.SurfaceRisk, s.HeadlineRisk),
        (m.RestrictionKind, s.RestrictionKind),
        (m.CellStateTrigger, s.CellStateTrigger),
        (m.ClaimType, s.ClaimType),
        (m.ClaimDirection, s.Direction),
        (m.ClaimEvidenceType, s.EvidenceType),
    ],
)
def test_the_release_allows_exactly_what_the_model_may_answer(released: object, extracted: object) -> None:
    assert get_args(released) == get_args(extracted)


def test_the_release_and_the_qc_share_the_reasons_by_verdict() -> None:
    assert m.REASONS_BY_VERDICT == s.REASONS_BY_VERDICT


def _snapshot() -> pl.DataFrame:
    extraction = s.SurfaceExtraction.model_validate({
        'verdict': 'no',
        'reason': 'cytoplasmic',
        'topology': 'unknown',
        'restrictions': [{'kind': 'cell_state', 'context': 'stressed cells', 'trigger': 'ER_stress'}],
        'risks': [],
        'confidence': 'low',
        'claims': [
            {
                'doc': 'pmid1',
                'claimType': 'surface_expression',
                'direction': 'refutes',
                'evidenceType': 'immunofluorescence',
                'quote': 'is cytosolic',
            }
        ],
    })
    sentence = {'doc': 'pmid1', 'pmid': '1', 'pmcid': None, 'section': 'results', 'year': 2020}
    sentences = [{**sentence, 'text': 'X is cytosolic.'}]
    rows = []
    for target_id in ('ENSG00000000001', 'ENSG00000000002'):
        claims = grounding.check_claims(target_id, extraction, sentences)
        rows.append(grounding.gene_row({'targetId': target_id, 'approvedSymbol': 'X'}, extraction, claims, 1, False))
    return grounding.gene_frame(rows)


def test_release_rows_keep_the_release_targets_and_columns() -> None:
    out = release_rows(_snapshot(), pl.DataFrame({'id': ['ENSG00000000002']}))

    assert out.columns == RELEASE_COLUMNS
    assert out['targetId'].to_list() == ['ENSG00000000002']
    assert out.schema['sentences'] == pl.Int32
    assert out['sentences'].to_list() == [1]


def test_a_target_without_sentences_is_published_with_zero() -> None:
    gene = {'targetId': 'ENSG00000000003', 'approvedSymbol': 'Y'}
    snapshot = pl.concat([_snapshot(), grounding.gene_frame([grounding.no_sentence_row(gene)])])

    out = release_rows(snapshot, pl.DataFrame({'id': ['ENSG00000000003']}))

    assert out.select('verdict', 'sentences').to_dicts() == [{'verdict': 'insufficient_evidence', 'sentences': 0}]
    assert out['claims'].to_list() == [[]]
    to_pandera(m.TargetSurfaceAccessibility).validate(conform(out, m.TargetSurfaceAccessibility))


def test_an_answer_without_sentences_fails_the_row_check() -> None:
    out = release_rows(_snapshot(), pl.DataFrame({'id': ['ENSG00000000001']}))
    broken = conform(out.with_columns(sentences=pl.lit(0, pl.Int32)), m.TargetSurfaceAccessibility)

    with pytest.raises(pa.errors.SchemaError, match='no_sentences_no_answer'):
        to_pandera(m.TargetSurfaceAccessibility).validate(broken)


def _write(root: Path, tag: str) -> tuple[Path, Path]:
    snapshot = root / 'surfaceome'
    snapshot.mkdir(parents=True)
    _snapshot().write_parquet(snapshot / 'data.parquet')
    metadata = {'kind': staging.NAME, 'model': 'claude-opus-5-5', 'tag': tag, 'model_revisions': {}}
    (snapshot / 'metadata.json').write_text(json.dumps(metadata))
    target = root / 'target'
    target.mkdir()
    pl.DataFrame({'id': ['ENSG00000000001', 'ENSG00000000002']}).write_parquet(target / 'part-0000.parquet')
    return snapshot, target


def test_the_transformer_writes_the_dataset(tmp_path: Path) -> None:
    tag = staging.surfaceome_output('claude-opus-5-5', 'medium').tag()
    snapshot, target = _write(tmp_path, tag)
    out = tmp_path / 'out'

    target_surface_accessibility(
        {'surfaceome': str(snapshot), 'target': str(target)},
        str(out),
        {'model': 'claude-opus-5-5', 'effort': 'medium'},
        None,
    )

    written = scan_dataset(str(out)).collect()
    assert written['targetId'].to_list() == ['ENSG00000000001', 'ENSG00000000002']
    assert written['claims'][0].to_list()[0]['pmid'] == '1'
    assert written['sentences'].to_list() == [1, 1]


def test_a_snapshot_of_another_tag_is_refused(tmp_path: Path) -> None:
    snapshot, target = _write(tmp_path, 'claude-haiku-5-5-p00000000')

    with pytest.raises(ValueError, match='tag'):
        target_surface_accessibility(
            {'surfaceome': str(snapshot), 'target': str(target)},
            str(tmp_path / 'out'),
            {'model': 'claude-opus-5-5', 'effort': 'medium'},
            None,
        )


def test_the_pinned_tag_is_the_one_the_release_step_expects() -> None:
    pinned = yaml.safe_load((ROOT / 'pis' / 'config.yaml').read_text())['scratchpad']['surfaceome_tag']
    if pinned.startswith('<'):
        pytest.skip('surfaceome_tag is not pinned yet')
    (task,) = yaml.safe_load((ROOT / 'pts' / 'config.yaml').read_text())['steps']['target_surface_accessibility']

    if pinned == 'claude-haiku-5-5-pa3ca4ded':
        pytest.xfail('the pinned snapshot predates keyword file v7; repin after the next full run')
    tag = staging.surfaceome_output(task['settings']['model'], task['settings']['effort']).tag()
    # a run with fallback, recheck or knowledge on publishes under the tag plus -x and 8 hex
    assert re.fullmatch(rf'{re.escape(tag)}(-x[0-9a-f]{{8}})?', pinned)
