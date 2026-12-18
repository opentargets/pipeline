"""Target - surface accessibility: the `target_surface_accessibility` output, one row per target and source.

Written by pts's `surfaceome.target_surface_accessibility` with `target_surface_accessibility_evidence`, which
holds the evidence behind each row, as `interaction` and `interaction_evidence` are. The sources are the UniProt,
HPA and GO localisation annotations of the target dataset; from the Deliverome accessible surfaceome release, the
SURFY and CSPA lists it carries, its triage and its deep dive; and the evidence extraction the `surfaceome_staging`
DAG publishes. The fixed values of reasons, risks and claims are those
pts's `surfaceome/schemas.py` lets the model answer, adapted from accessible-surfaceome e7a1497; pts tests that the
two agree, and Deliverome uses the same reasons.
"""

from typing import Annotated, ClassVar, Literal

import polars as pl
from pydantic import Field

from ot_datamodels import Bioregistry, DatasetModel, PolarsDtype, PrimaryKey, Reference, RowCheck, StructModel
from ot_datamodels.outputs.patterns import ENSEMBL_GENE_ID
from ot_datamodels.vocabularies import (
    DeliveromeEvidenceGrade,
    DeliveromeTier,
    SurfaceCall,
    SurfaceConfidence,
    SurfaceSource,
    SurfaceTopology,
)

SurfaceReason = Literal[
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
REASONS_BY_VERDICT: dict[str, tuple[str, ...]] = {
    'yes': (
        'classical_surface_receptor',
        'gpi_anchored',
        'multipass_with_exposed_loops',
        'extracellular_face_protein',
        'stable_complex_partner',
        'other',
    ),
    'contextual': (
        'cell_state_induced',
        'tissue_restricted_surface',
        'lysosomal_exocytosis',
        'dual_localization',
        'stable_surface_attachment',
        'other',
    ),
    'no': (
        'cytoplasmic',
        'nuclear',
        'mitochondrial_internal',
        'endomembrane_resident',
        'nuclear_envelope',
        'inner_leaflet_anchored',
        'secreted_only',
        'pmhc_only_intracellular',
        'other',
    ),
    'insufficient_evidence': ('other',),
}
"""The reasons each verdict of the extraction schema allows."""
REASONS_BY_CALL: dict[str, tuple[str, ...]] = {
    'surface': REASONS_BY_VERDICT['yes'],
    'contextual': REASONS_BY_VERDICT['contextual'],
    'not_surface': REASONS_BY_VERDICT['no'],
    'unclear': REASONS_BY_VERDICT['insufficient_evidence'],
}
"""The reasons each call allows: the verdict a call is made from (yes, contextual, no, insufficient_evidence)."""
SurfaceRisk = Literal['shed_form', 'secreted_form', 'co_receptor', 'epitope_masked', 'isoform_decoy']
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
ClaimType = Literal['surface_expression', 'topology', 'tissue_expression', 'methodological', 'contradictory']
ClaimDirection = Literal['supports', 'refutes', 'ambiguous']
ClaimEvidenceType = Literal[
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


class Restriction(StructModel):
    """`restrictions[]`."""

    kind: RestrictionKind = Field(description='What the surface form is limited to: a cell type, tissue or cell state')
    context: str = Field(min_length=1, description='The cell type, tissue or cell state, as the literature names it')
    trigger: CellStateTrigger | None = Field(
        description=(
            'What induces the surface form, for a cell state restriction; null for a cell type or tissue, '
            'and for a cell state the literature gives no trigger for'
        )
    )


ANNOTATIONS = ('uniprot', 'hpa', 'go')
"""The sources that are localisation annotations of the target dataset."""
SURFACEOME_LISTS = ('surfy', 'cspa')
"""The sources that only list surface proteins: a protein they do not list has no row."""


class TargetSurfaceAccessibility(DatasetModel):
    """Target - surface accessibility."""

    dataset_name: ClassVar[str] = 'target_surface_accessibility'
    dataset_title: ClassVar[str] = 'Target - surface accessibility'
    dataset_description: ClassVar[str] = (
        'Whether each source places a target protein at the cell surface, where a binder can reach it from '
        'outside the cell, one row per target and source with data. The sources are the UniProt, HPA and GO '
        'localisation annotations of the target; four from the Deliverome accessible surfaceome release: the '
        'SURFY (sequence-based prediction) and CSPA (cell surface capture mass spectrometry) surfaceome lists '
        'it compares with, its triage (a language model call per protein-coding gene) and its deep dive (a '
        'literature review of part of them); and an evidence extraction in which a language model reads Europe '
        'PMC sentences that name a candidate target and its UniProt annotation. '
        'The evidence behind each row is in target_surface_accessibility_evidence'
    )
    dataset_tags: ClassVar[tuple[str, ...]] = ('Target',)
    example: ClassVar[dict] = {
        'targetId': 'ENSG00000000001',
        'datasourceId': 'evidence_extraction',
        'call': 'contextual',
        'reason': 'cell_state_induced',
        'confidence': 'moderate',
        'topology': 'single_pass_T1',
        'restrictions': [{'kind': 'cell_state', 'context': 'activated T cells', 'trigger': 'immune_activation'}],
        'risks': ['shed_form'],
        'sentences': 12,
        'tier': None,
        'evidenceGrade': None,
        'evidenceCount': 3,
    }
    row_checks: ClassVar[tuple[RowCheck, ...]] = (
        RowCheck(
            'reason_fits_call',
            'A reason is one the call allows; unclear takes only other.',
            pl.col('reason').is_null()
            | pl
            .when(pl.col('call') == 'surface')
            .then(pl.col('reason').is_in(REASONS_BY_CALL['surface']))
            .when(pl.col('call') == 'contextual')
            .then(pl.col('reason').is_in(REASONS_BY_CALL['contextual']))
            .when(pl.col('call') == 'not_surface')
            .then(pl.col('reason').is_in(REASONS_BY_CALL['not_surface']))
            .otherwise(pl.col('reason') == 'other'),
        ),
        RowCheck(
            'annotations_say_where_only',
            'A UniProt, HPA or GO row has no reason or confidence and is never contextual; only UniProt, HPA and '
            'the evidence extraction are unclear.',
            ~pl.col('datasourceId').is_in(ANNOTATIONS)
            | (
                pl.col('reason').is_null()
                & pl.col('confidence').is_null()
                & (pl.col('call') != 'contextual')
                & ((pl.col('call') != 'unclear') | pl.col('datasourceId').is_in(['uniprot', 'hpa']))
            ),
        ),
        RowCheck(
            'lists_say_surface_only',
            'A SURFY or CSPA row is a surface call with no reason or confidence: they list surface proteins only.',
            ~pl.col('datasourceId').is_in(SURFACEOME_LISTS)
            | ((pl.col('call') == 'surface') & pl.col('reason').is_null() & pl.col('confidence').is_null()),
        ),
        RowCheck(
            'extraction_fields_only_on_extraction',
            'topology and sentences are set on evidence_extraction rows only, and restrictions and risks are empty '
            'on every other row.',
            (
                (pl.col('datasourceId') == 'evidence_extraction')
                == (pl.col('topology').is_not_null() & pl.col('sentences').is_not_null())
            )
            & (
                (pl.col('datasourceId') == 'evidence_extraction')
                | ((pl.col('restrictions').list.len() == 0) & (pl.col('risks').list.len() == 0))
            ),
        ),
        RowCheck(
            'tier_only_on_the_deep_dive',
            'tier and evidenceGrade are set on deliverome_deep_dive rows, and on no other.',
            (pl.col('datasourceId') == 'deliverome_deep_dive')
            == (pl.col('tier').is_not_null() & pl.col('evidenceGrade').is_not_null()),
        ),
        RowCheck(
            'extraction_read_sentences',
            'An evidence_extraction row read at least one sentence: a target with none has no row.',
            (pl.col('datasourceId') != 'evidence_extraction') | (pl.col('sentences') > 0),
        ),
    )

    targetId: Annotated[str, Bioregistry('ensembl'), Reference('target', 'id'), PrimaryKey()] = Field(
        pattern=ENSEMBL_GENE_ID, description='Ensembl gene identifier of the target'
    )
    datasourceId: Annotated[SurfaceSource, PolarsDtype(pl.Enum), PrimaryKey()] = Field(
        description=(
            'The source: uniprot, hpa or go (the localisation annotations of the target dataset); surfy, cspa, '
            'deliverome_triage or deliverome_deep_dive (from the Deliverome release); or evidence_extraction'
        )
    )
    call: Annotated[SurfaceCall, PolarsDtype(pl.Enum)] = Field(
        description=(
            'What the source says: surface; contextual (only in some cells or states); not_surface, when the '
            'source locates the protein but not at the surface; or unclear, when UniProt gives only a membrane '
            'with no compartment, HPA sees the protein at the surface only as an additional location, the '
            'Deliverome deep dive tier is low or uncertain, or the extracted sentences do not settle it. SURFY '
            'and CSPA rows are always surface. A deep dive tier of canonical or likely is surface, or contextual '
            'when its reason is a contextual one; no is not_surface'
        )
    )
    reason: SurfaceReason | None = Field(
        description=(
            'The mechanism behind the call (e.g. gpi_anchored, secreted_only), from the Deliverome triage or deep '
            'dive or the evidence extraction; null when the source gives none or it does not fit the call'
        )
    )
    confidence: Annotated[SurfaceConfidence, PolarsDtype(pl.Enum)] | None = Field(
        description=(
            'How directly the evidence supports the call, from the Deliverome triage (its medium read as moderate) '
            'or deep dive, or the evidence extraction; null for the other sources'
        )
    )
    topology: Annotated[SurfaceTopology, PolarsDtype(pl.Enum)] | None = Field(
        description=(
            'How the protein sits in the membrane, as the literature states it, unknown when it does not; '
            'evidence_extraction only'
        )
    )
    restrictions: list[Restriction] = Field(
        description='Cell types, tissues or cell states the surface form is limited to; evidence_extraction only'
    )
    risks: list[SurfaceRisk] = Field(
        description=(
            'Accessibility risks the literature shows, such as a shed or secreted form; evidence_extraction only'
        )
    )
    sentences: Annotated[int, PolarsDtype(pl.Int32)] | None = Field(
        ge=1,
        description=(
            'Number of publication sentences the language model read for the target; evidence_extraction only. '
            'A target for which no sentence about its location was found has no evidence_extraction row'
        ),
    )
    tier: Annotated[DeliveromeTier, PolarsDtype(pl.Enum)] | None = Field(
        description=(
            'The Deliverome deep dive tier (canonical, likely, low, no or uncertain) the call is made from; '
            'deliverome_deep_dive only. A gene Deliverome did not review in depth has no deliverome_deep_dive row'
        )
    )
    evidenceGrade: Annotated[DeliveromeEvidenceGrade, PolarsDtype(pl.Enum)] | None = Field(
        description='The Deliverome deep dive evidence grade; deliverome_deep_dive only'
    )
    evidenceCount: Annotated[int, PolarsDtype(pl.Int32)] = Field(
        ge=0,
        description=(
            'Number of rows of target_surface_accessibility_evidence behind this row; 0 for SURFY, CSPA and the '
            'Deliverome deep dive, whose release gives list membership and a tier but no text'
        ),
    )
