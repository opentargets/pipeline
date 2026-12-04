"""The extraction and judge schemas."""

from __future__ import annotations

from typing import get_args

import pytest
from pydantic import BaseModel, ValidationError

from pts.transformers.clinical_mira.moa.claude import patch_schema
from pts.transformers.surfaceome import schemas as s

EXTRACTION = {
    'verdict': 'yes',
    'reason': 'classical_surface_receptor',
    'topology': 'single_pass_T1',
    'restrictions': [{'kind': 'cell_state', 'context': 'activated T cells', 'trigger': 'immune_activation'}],
    'risks': ['shed_form'],
    'confidence': 'high',
    'claims': [
        {
            'doc': 'pmid1',
            'claimType': 'surface_expression',
            'direction': 'supports',
            'evidenceType': 'flow_cytometry',
            'quote': 'GENE1 was detected on intact cells',
        }
    ],
}


def test_an_extraction_validates_by_alias() -> None:
    parsed = s.SurfaceExtraction.model_validate(EXTRACTION)

    assert parsed.claims[0].evidence_type == 'flow_cytometry'
    assert parsed.model_dump(mode='json', by_alias=True) == EXTRACTION


def test_unknown_values_are_refused() -> None:
    with pytest.raises(ValidationError):
        s.SurfaceExtraction.model_validate({**EXTRACTION, 'verdict': 'maybe'})
    with pytest.raises(ValidationError):
        s.SurfaceExtraction.model_validate({**EXTRACTION, 'extra': 1})


def test_every_reason_belongs_to_one_verdict_or_is_other() -> None:
    listed = [reason for reasons in s.REASONS_BY_VERDICT.values() for reason in reasons if reason != 'other']

    assert sorted(listed) == sorted(r for r in get_args(s.TriageReason) if r != 'other')
    assert set(s.REASONS_BY_VERDICT) == set(get_args(s.Verdict))


def test_reason_fits_verdict() -> None:
    parsed = s.SurfaceExtraction.model_validate(EXTRACTION)

    assert s.reason_fits_verdict(parsed)
    assert not s.reason_fits_verdict(parsed.model_copy(update={'verdict': 'no'}))


@pytest.mark.parametrize('model', [s.SurfaceExtraction, s.JudgeVerdict])
def test_the_schemas_patch_for_structured_output(model: type[BaseModel]) -> None:
    schema = patch_schema(model.model_json_schema(by_alias=True))

    assert schema['additionalProperties'] is False
    assert set(schema['required']) == set(schema['properties'])


@pytest.mark.parametrize('name', ['extract', 'judge'])
def test_prompts_are_packaged_without_their_header(name: str) -> None:
    prompt = s.load_prompt(name)

    assert prompt.strip()
    assert not any(line.startswith('# ') for line in prompt.splitlines())
    assert len(s.ruleset_sha256(name)) == 64


def test_the_extract_prompt_names_every_fixed_value() -> None:
    prompt = s.load_prompt('extract')
    values = [
        *get_args(s.Verdict),
        *get_args(s.TriageReason),
        *get_args(s.Topology),
        *get_args(s.HeadlineRisk),
        *get_args(s.ClaimType),
        *get_args(s.Direction),
        *get_args(s.EvidenceType),
        *get_args(s.RestrictionKind),
        *get_args(s.CellStateTrigger),
        *get_args(s.Confidence),
    ]

    assert [v for v in values if v not in prompt] == []
