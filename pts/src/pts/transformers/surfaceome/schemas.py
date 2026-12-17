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
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    PlainSerializer,
    ValidationError,
    ValidatorFunctionWrapHandler,
    WrapValidator,
    model_validator,
)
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
"""The reasons that fit each verdict. The extraction schema enforces them (``VerdictAndReason``), so constrained
decoding cannot produce a reason its verdict does not allow; grounding still checks answers stored before that."""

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
    """One sentence's evidence about the gene's surface location.

    ``sentence`` is the number the request shows before the sentence (``S<n>``): its 1-based position in the
    gene's sentence list. The document and the text come from that sentence, so the model copies neither.
    """

    sentence: int
    claim_type: ClaimType
    direction: Direction
    evidence_type: EvidenceType


class Restriction(_Strict):
    """A cell type, tissue or cell state the surface form is limited to."""

    kind: RestrictionKind
    context: str
    trigger: CellStateTrigger | None


class YesAnswer(_Strict):
    """A ``yes`` verdict and a reason it allows."""

    verdict: Literal['yes']
    reason: Literal[REASONS_BY_VERDICT['yes']]  # ty: ignore[invalid-type-form]


class ContextualAnswer(_Strict):
    """A ``contextual`` verdict and a reason it allows."""

    verdict: Literal['contextual']
    reason: Literal[REASONS_BY_VERDICT['contextual']]  # ty: ignore[invalid-type-form]


class NoAnswer(_Strict):
    """A ``no`` verdict and a reason it allows."""

    verdict: Literal['no']
    reason: Literal[REASONS_BY_VERDICT['no']]  # ty: ignore[invalid-type-form]


class InsufficientAnswer(_Strict):
    """An ``insufficient_evidence`` verdict, whose only reason is ``other``."""

    verdict: Literal['insufficient_evidence']
    reason: Literal['other']


class UncheckedAnswer(_Strict):
    """A verdict and a reason that need not fit: an answer stored before the pair was enforced."""

    verdict: Verdict
    reason: TriageReason


def _keep_unfit(value: Any, handler: ValidatorFunctionWrapHandler) -> Any:
    """Validate against the branches; a pair no branch allows is kept as an ``UncheckedAnswer``."""
    try:
        return handler(value)
    except ValidationError:
        return UncheckedAnswer.model_validate(value)


VerdictAndReason = Annotated[
    YesAnswer | ContextualAnswer | NoAnswer | InsufficientAnswer,
    WrapValidator(_keep_unfit),
    PlainSerializer(lambda answer: {'verdict': answer.verdict, 'reason': answer.reason}),
]
"""One branch per verdict, each with only the reasons that verdict allows. Pydantic writes the union as
``anyOf``, which structured outputs accept (``oneOf`` they do not), so the model cannot produce a reason its
verdict does not allow. Validation is lenient: an unfit pair, stored before this schema, loads unchecked and
grounding reports it, as before."""


class SurfaceExtraction(_Strict):
    """Whether the sentences place one gene's protein at the cell surface, and how.

    ``verdict`` and ``reason`` are read from ``verdict_and_reason``. An answer stored before the pair was
    enforced has top-level ``verdict`` and ``reason``; it is read into ``verdict_and_reason``.
    """

    verdict_and_reason: VerdictAndReason
    topology: Topology
    restrictions: list[Restriction]
    risks: list[HeadlineRisk]
    confidence: Confidence
    claims: list[Claim]

    @model_validator(mode='before')
    @classmethod
    def _flat_pair(cls, data: Any) -> Any:
        """Read a stored answer with top-level ``verdict`` and ``reason`` into ``verdict_and_reason``."""
        if isinstance(data, dict) and 'verdict' in data:
            data = dict(data)
            data['verdictAndReason'] = {'verdict': data.pop('verdict'), 'reason': data.pop('reason')}
        return data

    @property
    def verdict(self) -> str:
        """The verdict."""
        return self.verdict_and_reason.verdict

    @property
    def reason(self) -> str:
        """The reason given for the verdict."""
        return self.verdict_and_reason.reason


class TriageAnswer(_Strict):
    """A triage verdict, from the model's own knowledge of the gene and no sentences.

    It only decides whether a gene no database places at the surface is read at all. Never published.
    """

    verdict_and_reason: YesAnswer | ContextualAnswer | NoAnswer
    confidence: Confidence

    @property
    def verdict(self) -> str:
        """The verdict."""
        return self.verdict_and_reason.verdict

    @property
    def reason(self) -> str:
        """The reason given for the verdict."""
        return self.verdict_and_reason.reason


class JudgeVerdict(_Strict):
    """A cell biologist's verdict on one extraction, against the sentences it was given."""

    verdict_supported: Literal['yes', 'no', 'unclear']
    topology_supported: Literal['yes', 'no', 'unclear']
    restrictions_supported: Literal['yes', 'no', 'unclear']
    claims_faithful: Literal['yes', 'no', 'unclear']
    missed_evidence: bool
    rationale: str


class OutwardJudgement(_Strict):
    """The staging judge's answer on one ``contextual`` answer with reason ``dual_localization``."""

    outward_pool: Literal['shown', 'not_shown', 'unclear']
    rationale: str


RESPONSE_MODELS: dict[str, type[BaseModel]] = {
    'extract': SurfaceExtraction,
    'judge': JudgeVerdict,
    'triage': TriageAnswer,
    'knowledge': TriageAnswer,
    'outward': OutwardJudgement,
}


KNOWLEDGE_PURPOSE = (
    'WHAT THIS ANSWER IS FOR\n'
    'No published sentence about this gene was found, so this answer stands in for one read from the literature. '
    'It is kept beside the published answers, marked as given from your knowledge and not from quotes. Answer what '
    'is known about this protein.'
)
"""The purpose paragraph of the ``knowledge`` prompt, which is the triage prompt with this paragraph in place of
the triage's own."""


def load_prompt(name: Literal['extract', 'judge', 'triage', 'outward', 'knowledge']) -> str:
    """Return the packaged system prompt of a stage, without its ``# `` header lines.

    ``knowledge`` is the triage prompt with :py:data:`KNOWLEDGE_PURPOSE` as its purpose paragraph: the same
    question, input and answer, asked of a gene whose literature gave no sentence.
    """
    stage = 'triage' if name == 'knowledge' else name
    text = (resources.files(PROMPTS_PACKAGE) / f'{stage}.txt').read_text(encoding='utf-8')
    prompt = ''.join(line for line in text.splitlines(keepends=True) if not line.startswith('# '))
    if name != 'knowledge':
        return prompt
    head, rest = prompt.split('WHAT THIS ANSWER IS FOR\n', 1)
    _, tail = rest.split('\n\nTHE INPUT', 1)
    return f'{head}{KNOWLEDGE_PURPOSE}\n\nTHE INPUT{tail}'


def ruleset_sha256(name: Literal['extract', 'judge', 'triage', 'outward', 'knowledge']) -> str:
    """Return the sha256 of a stage's system prompt and response schema."""
    schema = json.dumps(RESPONSE_MODELS[name].model_json_schema(by_alias=True), sort_keys=True)
    return hashlib.sha256(f'{load_prompt(name)}\x1f{schema}'.encode()).hexdigest()


def reason_fits_verdict(extraction: SurfaceExtraction) -> bool:
    """Whether the extraction's reason is one its verdict allows."""
    return extraction.reason in REASONS_BY_VERDICT[extraction.verdict]
