"""Target - surface accessibility evidence: the `target_surface_accessibility_evidence` output.

Written by pts's `surfaceome.target_surface_accessibility` with `target_surface_accessibility`, one row per piece
of evidence behind a row of it: a UniProt or HPA location, a GO cellular component annotation, the Deliverome
triage reasoning, or a sentence the evidence extraction quotes. SURFY, CSPA and the Deliverome deep dive have
none. Source text is kept as the source gives it.
"""

from typing import Annotated, ClassVar

import polars as pl
from pydantic import Field

from ot_datamodels import Bioregistry, DatasetModel, PolarsDtype, Reference, RowCheck
from ot_datamodels.outputs.patterns import DIGITS, ENSEMBL_GENE_ID
from ot_datamodels.outputs.target_surface_accessibility import (
    ANNOTATIONS,
    ClaimDirection,
    ClaimEvidenceType,
    ClaimType,
)
from ot_datamodels.vocabularies import DeliveromeTriagePass, HpaReliability, SurfaceSource

CLAIM_FIELDS = ('claimType', 'direction', 'evidenceType')
"""The fields only a sentence of the evidence extraction has."""


class TargetSurfaceAccessibilityEvidence(DatasetModel):
    """Target - surface accessibility evidence."""

    dataset_name: ClassVar[str] = 'target_surface_accessibility_evidence'
    dataset_title: ClassVar[str] = 'Target - surface accessibility evidence'
    dataset_description: ClassVar[str] = (
        'The evidence behind each row of target_surface_accessibility: every UniProt and HPA location and GO '
        'cellular component annotation of the target, surface or not, with its reference; the reasoning '
        'the Deliverome triage gives for its call; and each sentence the evidence extraction quotes, with its '
        'publication and what it says about the protein'
    )
    dataset_tags: ClassVar[tuple[str, ...]] = ('Target',)
    example: ClassVar[dict] = {
        'targetId': 'ENSG00000000001',
        'datasourceId': 'go',
        'atSurface': True,
        'location': 'plasma membrane',
        'locationId': 'GO:0005886',
        'locationSource': None,
        'isoform': None,
        'evidenceCode': 'IDA',
        'reference': 'PMID:12345678',
        'reliability': None,
        'text': None,
        'triagePass': None,
        'pmid': None,
        'pmcid': None,
        'section': None,
        'year': None,
        'claimType': None,
        'direction': None,
        'evidenceType': None,
    }
    row_checks: ClassVar[tuple[RowCheck, ...]] = (
        RowCheck(
            'annotations_have_a_location',
            'A UniProt, HPA or GO row has a location and atSurface; other rows have neither, nor a term.',
            pl
            .when(pl.col('datasourceId').is_in(ANNOTATIONS))
            .then(pl.col('location').is_not_null() & pl.col('atSurface').is_not_null())
            .otherwise(pl.col('location').is_null() & pl.col('locationId').is_null() & pl.col('atSurface').is_null()),
        ),
        RowCheck(
            'text_rows_have_text',
            'A deliverome_triage or evidence_extraction row has text; deliverome_triage rows name their pass.',
            pl.col('datasourceId').is_in(ANNOTATIONS)
            | (
                pl.col('text').is_not_null()
                & ((pl.col('datasourceId') == 'deliverome_triage') == pl.col('triagePass').is_not_null())
            ),
        ),
        RowCheck(
            'claims_only_from_the_extraction',
            'claimType, direction and evidenceType are set on evidence_extraction rows only, and on all of them.',
            (pl.col('datasourceId') == 'evidence_extraction')
            == pl.all_horizontal(pl.col(c).is_not_null() for c in CLAIM_FIELDS),
        ),
    )

    targetId: Annotated[str, Bioregistry('ensembl'), Reference('target_surface_accessibility', 'targetId')] = Field(
        pattern=ENSEMBL_GENE_ID, description='Ensembl gene identifier of the target'
    )
    datasourceId: Annotated[
        SurfaceSource, PolarsDtype(pl.Enum), Reference('target_surface_accessibility', 'datasourceId')
    ] = Field(description='The source, as in target_surface_accessibility')
    atSurface: bool | None = Field(
        description=(
            'Whether the location is one the pipeline counts as the cell surface (UniProt Cell membrane or Cell '
            'surface and the terms below them; HPA main or additional locations in those terms; GO plasma '
            'membrane, cell surface or external side of plasma membrane); null on deliverome_triage and '
            'evidence_extraction rows'
        )
    )
    location: str | None = Field(
        min_length=1,
        description='The location as the source writes it (for GO, the term name); UniProt, HPA and GO only',
    )
    locationId: str | None = Field(
        min_length=1,
        description=(
            'The UniProt subcellular location term (SL-) or GO term of the location; null for an HPA location '
            'with no UniProt term'
        ),
    )
    locationSource: str | None = Field(
        min_length=1,
        description=(
            'Which annotation set the location is from (uniprot, HPA_main, HPA_additional, ...); UniProt and HPA only'
        ),
    )
    isoform: str | None = Field(
        min_length=1, description='The UniProt isoform the location is given for; null when it is for the protein'
    )
    evidenceCode: str | None = Field(
        min_length=1,
        description=(
            'The evidence code of a GO annotation (e.g. IDA) or of a UniProt location (an ECO code, e.g. '
            'ECO:0000269, experimental); a UniProt location with several has one row per evidence'
        ),
    )
    reference: str | None = Field(
        min_length=1,
        description=(
            'The reference of a GO annotation or of a UniProt location evidence, as the source gives it (e.g. '
            'PMID:12345678 or GO_REF:0000033 from GO; PubMed:12345678 or UniProtKB:P12345 from UniProt)'
        ),
    )
    reliability: Annotated[HpaReliability, PolarsDtype(pl.Enum)] | None = Field(
        description=(
            'The HPA reliability of a main or additional location: Enhanced (antibody validated, no contradicting '
            'data), Supported (reported in external literature), Approved (partly agrees with external data, or '
            'not described before) or Uncertain (contradicts experimental data, or no RNA expression)'
        )
    )
    text: str | None = Field(
        min_length=1,
        description=(
            'For deliverome_triage, the reasoning of the triage call that decided the verdict; for '
            'evidence_extraction, the quoted sentence, verbatim'
        ),
    )
    triagePass: Annotated[DeliveromeTriagePass, PolarsDtype(pl.Enum)] | None = Field(
        description=(
            'The Deliverome triage pass that decided the verdict: ncbi (from the NCBI gene summary) or pubmed '
            '(re-read with PubMed context, which can turn a no into yes or contextual)'
        )
    )
    pmid: Annotated[str, Bioregistry('pubmed')] | None = Field(
        pattern=DIGITS, description='PubMed identifier of the publication the sentence is from'
    )
    pmcid: str | None = Field(min_length=1, description='PubMed Central identifier of the publication')
    section: str | None = Field(
        min_length=1,
        description=(
            'Europe PMC section label of the sentence, e.g. results, or several comma-separated (results,discuss); '
            'uniprot_location or uniprot_function for a line of the UniProt annotation, which has no pmid, pmcid '
            'or year'
        ),
    )
    year: Annotated[int, PolarsDtype(pl.Int32)] | None = Field(ge=0, description='Publication year')
    claimType: ClaimType | None = Field(
        description='What the sentence says about the protein (e.g. surface_expression)'
    )
    direction: ClaimDirection | None = Field(
        description='Whether the sentence supports or refutes surface accessibility, or is ambiguous'
    )
    evidenceType: ClaimEvidenceType | None = Field(description='The technique the sentence names (e.g. flow_cytometry)')
