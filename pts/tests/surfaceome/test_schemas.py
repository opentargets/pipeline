"""The extraction and judge schemas."""

from __future__ import annotations

from typing import get_args

import pytest
from pydantic import BaseModel, ValidationError

from pts.transformers.clinical_mira.moa.claude import patch_schema
from pts.transformers.surfaceome import schemas as s

EXTRACTION = {
    'verdictAndReason': {'verdict': 'yes', 'reason': 'classical_surface_receptor'},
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
        s.SurfaceExtraction.model_validate({**EXTRACTION, 'verdictAndReason': {'verdict': 'maybe', 'reason': 'other'}})
    with pytest.raises(ValidationError):
        s.SurfaceExtraction.model_validate({**EXTRACTION, 'extra': 1})


def test_every_reason_belongs_to_one_verdict_or_is_other() -> None:
    listed = [reason for reasons in s.REASONS_BY_VERDICT.values() for reason in reasons if reason != 'other']

    assert sorted(listed) == sorted(r for r in get_args(s.TriageReason) if r != 'other')
    assert set(s.REASONS_BY_VERDICT) == set(get_args(s.Verdict))


def _flat(verdict: str, reason: str) -> dict:
    rest = {k: v for k, v in EXTRACTION.items() if k != 'verdictAndReason'}
    return {'verdict': verdict, 'reason': reason, **rest}


def test_reason_fits_verdict() -> None:
    parsed = s.SurfaceExtraction.model_validate(EXTRACTION)

    assert (parsed.verdict, parsed.reason) == ('yes', 'classical_surface_receptor')
    assert s.reason_fits_verdict(parsed)
    assert not s.reason_fits_verdict(s.SurfaceExtraction.model_validate(_flat('no', 'lysosomal_exocytosis')))


def test_a_stored_flat_answer_loads_and_keeps_its_pair() -> None:
    fitting = s.SurfaceExtraction.model_validate(_flat('yes', 'classical_surface_receptor'))
    unfit = s.SurfaceExtraction.model_validate(_flat('no', 'lysosomal_exocytosis'))

    assert isinstance(fitting.verdict_and_reason, s.YesAnswer)
    assert isinstance(unfit.verdict_and_reason, s.UncheckedAnswer)
    dumped = unfit.model_dump(mode='json', by_alias=True)
    assert dumped['verdictAndReason'] == {'verdict': 'no', 'reason': 'lysosomal_exocytosis'}
    assert s.SurfaceExtraction.model_validate(dumped).reason == 'lysosomal_exocytosis'


def test_the_schema_allows_each_verdict_only_its_reasons() -> None:
    schema = patch_schema(s.SurfaceExtraction.model_json_schema(by_alias=True))
    branches = [
        schema['$defs'][ref['$ref'].split('/')[-1]] for ref in schema['properties']['verdictAndReason']['anyOf']
    ]
    allowed = {
        b['properties']['verdict']['const']: tuple(
            b['properties']['reason'].get('enum') or [b['properties']['reason']['const']]
        )
        for b in branches
    }

    assert schema['type'] == 'object'
    assert 'oneOf' not in str(schema)
    assert allowed == s.REASONS_BY_VERDICT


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
