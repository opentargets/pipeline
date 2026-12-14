"""Target - surface accessibility: the `target_surface_accessibility` output.

Written by pts's `surfaceome.target_surface_accessibility` from the snapshot the `surfaceome_staging` DAG
publishes. The fixed values are those pts's `surfaceome/schemas.py` lets the model answer, adapted from
accessible-surfaceome e7a1497; pts tests that the two agree.
"""

from typing import Annotated, ClassVar, Literal

import polars as pl
from pydantic import Field

from ot_datamodels import Bioregistry, DatasetModel, PolarsDtype, PrimaryKey, Reference, RowCheck, StructModel
from ot_datamodels.outputs.patterns import DIGITS, ENSEMBL_GENE_ID
from ot_datamodels.vocabularies import SurfaceConfidence, SurfaceTopology, SurfaceVerdict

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


class Claim(StructModel):
    """`claims[]`."""

    pmid: Annotated[str, Bioregistry('pubmed')] | None = Field(
        pattern=DIGITS, description='PubMed identifier of the publication the claim was read in; null if it has none'
    )
    pmcid: str | None = Field(
        min_length=1, description='PubMed Central identifier of the publication; null if it has none'
    )
    section: str | None = Field(
        min_length=1,
        description=(
            'Europe PMC section label of the sentence, e.g. results, or several comma-separated (results,discuss); '
            'uniprot_location or uniprot_function for a line of the UniProt annotation, which has no pmid, pmcid '
            'or year'
        ),
    )
    year: Annotated[int, PolarsDtype(pl.Int32)] | None = Field(ge=0, description='Publication year')
    claimType: ClaimType = Field(description='What the sentence says about the protein (e.g. surface_expression)')
    direction: ClaimDirection = Field(description='Whether the sentence supports or refutes surface accessibility')
    evidenceType: ClaimEvidenceType = Field(description='The technique the sentence names (e.g. flow_cytometry)')


class TargetSurfaceAccessibility(DatasetModel):
    """Target - surface accessibility."""

    dataset_name: ClassVar[str] = 'target_surface_accessibility'
    dataset_title: ClassVar[str] = 'Target - surface accessibility'
    dataset_description: ClassVar[str] = (
        'Whether the literature places each candidate target protein at the cell surface, where a binder can '
        'reach it from outside the cell, read by a language model from Europe PMC sentences that name the '
        'target and from its UniProt annotation. Candidates are targets UniProt, HPA or GO already locate at '
        'the cell surface, and protein-coding targets a language model, reading only their gene and UniProt '
        'summary, judges could be there'
    )
    dataset_tags: ClassVar[tuple[str, ...]] = ('Target',)
    example: ClassVar[dict] = {
        'targetId': 'ENSG00000000001',
        'verdict': 'contextual',
        'reason': 'cell_state_induced',
        'topology': 'single_pass_T1',
        'restrictions': [{'kind': 'cell_state', 'context': 'activated T cells', 'trigger': 'immune_activation'}],
        'risks': ['shed_form'],
        'confidence': 'moderate',
        'claims': [
            {
                'pmid': '12345678',
                'pmcid': 'PMC1234567',
                'section': 'results',
                'year': 2020,
                'claimType': 'surface_expression',
                'direction': 'supports',
                'evidenceType': 'flow_cytometry',
            }
        ],
        'sentences': 12,
    }
    row_checks: ClassVar[tuple[RowCheck, ...]] = (
        RowCheck(
            'reason_fits_verdict',
            'The reason is one the verdict allows; insufficient_evidence takes only other.',
            pl
            .when(pl.col('verdict') == 'yes')
            .then(pl.col('reason').is_in(REASONS_BY_VERDICT['yes']))
            .when(pl.col('verdict') == 'contextual')
            .then(pl.col('reason').is_in(REASONS_BY_VERDICT['contextual']))
            .when(pl.col('verdict') == 'no')
            .then(pl.col('reason').is_in(REASONS_BY_VERDICT['no']))
            .otherwise(pl.col('reason') == 'other'),
        ),
        RowCheck(
            'no_sentences_no_answer',
            'A target with no sentence read has the verdict insufficient_evidence and no claims.',
            (pl.col('sentences') > 0)
            | ((pl.col('verdict') == 'insufficient_evidence') & (pl.col('claims').list.len() == 0)),
        ),
    )

    targetId: Annotated[str, Bioregistry('ensembl'), Reference('target', 'id'), PrimaryKey()] = Field(
        pattern=ENSEMBL_GENE_ID, description='Ensembl gene identifier of the assessed target'
    )
    verdict: Annotated[SurfaceVerdict, PolarsDtype(pl.Enum)] = Field(
        description=(
            'Whether the protein is reachable from outside the cell: yes, contextual (only in some cells or '
            'states), no, or insufficient_evidence when the sentences do not settle it, no claim was found in them, '
            'or no sentence about its location was found (then claims is empty)'
        )
    )
    reason: SurfaceReason = Field(description='The mechanism behind the verdict (e.g. gpi_anchored, secreted_only)')
    topology: Annotated[SurfaceTopology, PolarsDtype(pl.Enum)] = Field(
        description='How the protein sits in the membrane, as the literature states it; unknown when it does not'
    )
    restrictions: list[Restriction] = Field(
        description='Cell types, tissues or cell states the surface form is limited to'
    )
    risks: list[SurfaceRisk] = Field(
        description='Accessibility risks the literature shows, such as a shed or secreted form'
    )
    confidence: Annotated[SurfaceConfidence, PolarsDtype(pl.Enum)] = Field(
        description='How directly the sentences support the verdict'
    )
    claims: list[Claim] = Field(description='The sentences behind the verdict, each checked to be quoted verbatim')
    sentences: Annotated[int, PolarsDtype(pl.Int32)] = Field(
        ge=0,
        description=(
            'Number of publication sentences the language model read for the target; 0 when none about its '
            'location was found and the target was not sent (no literature found). A target with sentences, '
            'verdict insufficient_evidence and no claims had literature that did not settle the question'
        ),
    )
