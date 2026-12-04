"""Response schemas of the surface extraction and its judge, and their prompts.

The fixed values are copied from accessible-surfaceome e7a1497 (MIT, see ``SURFACEOME_LICENSE``):
``TriageReason`` from ``tools/_shared/models/_triage.py``; ``ClaimType``, ``Direction`` and
``EvidenceType`` from ``_evidence.py``; ``Topology`` (their ``Subcategory``), ``Confidence``,
``HeadlineRisk`` and ``CellStateTrigger`` from ``_enums.py``. Ours: the ``insufficient_evidence``
verdict and the topology values ``peripheral_outer``, ``secreted_form`` and ``unknown``.
"""

from __future__ import annotations

import hashlib
import json
from importlib import resources
from typing import Literal

from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel

PROMPTS_PACKAGE = 'pts.transformers.surfaceome.prompts'

Verdict = Literal['yes', 'contextual', 'no', 'insufficient_evidence']

YES_REASONS = (
    'classical_surface_receptor',
    'gpi_anchored',
    'multipass_with_exposed_loops',
    'extracellular_face_protein',
    'stable_complex_partner',
)
CONTEXTUAL_REASONS = (
    'cell_state_induced',
    'tissue_restricted_surface',
    'lysosomal_exocytosis',
    'dual_localization',
    'stable_surface_attachment',
)
NO_REASONS = (
    'cytoplasmic',
    'nuclear',
    'mitochondrial_internal',
    'endomembrane_resident',
    'nuclear_envelope',
    'inner_leaflet_anchored',
    'secreted_only',
    'pmhc_only_intracellular',
)
REASONS_BY_VERDICT: dict[str, tuple[str, ...]] = {
    'yes': (*YES_REASONS, 'other'),
    'contextual': (*CONTEXTUAL_REASONS, 'other'),
    'no': (*NO_REASONS, 'other'),
    'insufficient_evidence': ('other',),
}
"""The reasons that fit each verdict; checked by the QC, not by the schema, so a mismatch costs no retry."""

TriageReason = Literal[
    'classical_surface_receptor',
    'gpi_anchored',
    'multipass_with_exposed_loops',
    'extracellular_face_protein',
    'stable_complex_partner',
    'cell_state_induced',
    'tissue_restricted_surface',
    'lysosomal_exocytosis',
    'dual_localization',
    'stable_surface_attachment',
    'cytoplasmic',
    'nuclear',
    'mitochondrial_internal',
    'endomembrane_resident',
    'nuclear_envelope',
    'inner_leaflet_anchored',
    'secreted_only',
    'pmhc_only_intracellular',
    'other',
]

Topology = Literal[
    'single_pass_T1',
    'single_pass_T2',
    'multi_pass',
    'GPCR',
    'GPI_anchored',
    'tetraspanin',
    'peripheral_outer',
    'secreted_form',
    'other',
    'unknown',
]

Confidence = Literal['high', 'moderate', 'low']

HeadlineRisk = Literal['shed_form', 'secreted_form', 'co_receptor', 'epitope_masked', 'isoform_decoy']

ClaimType = Literal['surface_expression', 'topology', 'tissue_expression', 'methodological', 'contradictory']

Direction = Literal['supports', 'refutes', 'ambiguous']

EvidenceType = Literal[
    'flow_cytometry',
    'surface_biotinylation',
    'mass_spec_surfaceome',
    'immunohistochemistry',
    'immunofluorescence',
    'western_blot',
    'crystal_structure',
    'cryo_em',
    'computational_prediction',
    'orthology',
    'rt_qpcr',
    'rna_seq',
    'single_cell_rna_seq',
    'in_situ_hybridization',
    'northern_blot',
    'microarray',
    'functional_assay',
    'genetic_association',
    'loss_of_function_phenotype',
    'review_assertion',
    'db_annotation',
]

RestrictionKind = Literal['cell_type', 'tissue', 'cell_state']

CellStateTrigger = Literal[
    'ER_stress',
    'heat_shock',
    'oxidative_stress',
    'DNA_damage_response',
    'apoptosis',
    'necroptosis',
    'oncogenic_transformation',
    'infection_viral',
    'infection_bacterial',
    'immune_activation',
    'antigen_stimulation',
    'cytokine_stimulation',
    'hypoxia',
    'nutrient_deprivation',
    'hyperthermia',
    'mechanical_stress',
    'other',
    'unknown',
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', alias_generator=to_camel, validate_by_name=True, validate_by_alias=True)


class Claim(_Strict):
    """One sentence's evidence about the gene's surface location."""

    doc: str
    claim_type: ClaimType
    direction: Direction
    evidence_type: EvidenceType
    quote: str


class Restriction(_Strict):
    """A cell type, tissue or cell state the surface form is limited to."""

    kind: RestrictionKind
    context: str
    trigger: CellStateTrigger | None


class SurfaceExtraction(_Strict):
    """Whether the sentences place one gene's protein at the cell surface, and how."""

    verdict: Verdict
    reason: TriageReason
    topology: Topology
    restrictions: list[Restriction]
    risks: list[HeadlineRisk]
    confidence: Confidence
    claims: list[Claim]


class JudgeVerdict(_Strict):
    """A cell biologist's verdict on one extraction, against the sentences it was given."""

    verdict_supported: Literal['yes', 'no', 'unclear']
    topology_supported: Literal['yes', 'no', 'unclear']
    restrictions_supported: Literal['yes', 'no', 'unclear']
    claims_faithful: Literal['yes', 'no', 'unclear']
    missed_evidence: bool
    rationale: str


RESPONSE_MODELS: dict[str, type[BaseModel]] = {'extract': SurfaceExtraction, 'judge': JudgeVerdict}


def load_prompt(name: Literal['extract', 'judge']) -> str:
    """Return the packaged system prompt of the extractor or the judge, without its ``# `` header lines."""
    text = (resources.files(PROMPTS_PACKAGE) / f'{name}.txt').read_text(encoding='utf-8')
    return ''.join(line for line in text.splitlines(keepends=True) if not line.startswith('# '))


def ruleset_sha256(name: Literal['extract', 'judge']) -> str:
    """Return the sha256 of a stage's system prompt and response schema."""
    schema = json.dumps(RESPONSE_MODELS[name].model_json_schema(by_alias=True), sort_keys=True)
    return hashlib.sha256(f'{load_prompt(name)}\x1f{schema}'.encode()).hexdigest()


def reason_fits_verdict(extraction: SurfaceExtraction) -> bool:
    """Whether the extraction's reason is one its verdict allows."""
    return extraction.reason in REASONS_BY_VERDICT[extraction.verdict]
