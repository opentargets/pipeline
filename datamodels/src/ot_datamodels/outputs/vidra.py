"""VIDRA dose-response: the `vidra` output.

Written by hand from `pts.pyspark.vidra_bayes`.
"""

from typing import Annotated, ClassVar

import polars as pl
from pydantic import Field

from ot_datamodels import Bioregistry, DatasetModel, Note, PolarsDtype, PrimaryKey, Reference
from ot_datamodels.outputs.patterns import ENSEMBL_GENE_ID, ONTOLOGY_ID
from ot_datamodels.vocabularies import VidraModel, VidraParameter

_PERCENTILE = 'Percentile of the posterior; null when the pair has no posterior'


class Vidra(DatasetModel):
    """VIDRA dose-response."""

    dataset_name: ClassVar[str] = 'vidra'
    dataset_title: ClassVar[str] = 'VIDRA dose-response'
    dataset_description: ClassVar[str] = (
        'Variant-informed dose-response analysis (VIDRA): for every gene-disease pair, the posterior of '
        "the slope of disease risk on protein function across the pair's common, rare, ClinVar and coding "
        'variants, from a Bayesian hierarchical model. One row per gene, disease and model parameter'
    )
    dataset_tags: ClassVar[tuple[str, ...]] = ('Target-Disease',)
    example: ClassVar[dict] = {
        'targetId': 'ENSG00000169174',
        'diseaseId': 'EFO_0004611',
        'parameter': 'slope',
        'model': 'multiple_variant_fullrank',
        'variantCount': 12,
        'sources': [0, 1, 2],
        'qtlTypes': [0, 2],
        'hasBurden': True,
        'error': None,
        'mean': 0.41,
        'median': 0.4,
        'percentile1': 0.05,
        'percentile2_5': 0.09,
        'percentile5': 0.13,
        'percentile10': 0.19,
        'percentile25': 0.29,
        'percentile40': 0.36,
        'percentile50': 0.4,
        'percentile60': 0.44,
        'percentile75': 0.52,
        'percentile90': 0.63,
        'percentile95': 0.7,
        'percentile97_5': 0.75,
        'percentile99': 0.82,
        'probabilityPositive': 0.995,
        'probabilityNegative': 0.005,
    }

    targetId: Annotated[str, Bioregistry('ensembl'), Reference('target', 'id'), PrimaryKey()] = Field(
        pattern=ENSEMBL_GENE_ID, description='Gene whose protein function is the dose'
    )
    diseaseId: Annotated[str, Reference('disease', 'id'), PrimaryKey()] = Field(
        pattern=ONTOLOGY_ID, description='Disease whose risk is the response'
    )
    parameter: Annotated[
        VidraParameter,
        PolarsDtype(pl.Enum),
        PrimaryKey(),
        Note('slope_<source> are the per-source slopes pooled into slope; meta_slope pools their draws equally'),
    ] = Field(
        description=(
            'Model parameter: slope (the dose-response slope), intercept, a per-source slope '
            '(slope_eqtl, slope_pqtl, slope_coding_gwas, slope_az_rare, slope_clinvar) or meta_slope'
        )
    )
    model: Annotated[VidraModel, PolarsDtype(pl.Enum)] = Field(
        description=(
            'Fit of the pair: multiple_variant_fullrank or multiple_variant_meanfield (several variants, by '
            'ADVI algorithm), single_variant, single_variant_unidentified (one variant that cannot identify a '
            'slope; no posterior) or error_report (the fit failed; see error)'
        )
    )
    variantCount: Annotated[int, PolarsDtype(pl.Int32)] = Field(
        ge=1, description='Number of distinct variants of the pair'
    )
    sources: list[Annotated[int, PolarsDtype(pl.Int32), Field(ge=0, le=3)]] = Field(
        description='Evidence sources of the pair: 0 colocalising QTL, 1 AstraZeneca rare, 2 ClinVar, 3 coding GWAS'
    )
    qtlTypes: list[Annotated[int, PolarsDtype(pl.Int32), Field(ge=0, le=2)]] = Field(
        description='QTL branches of the pair: 0 eQTL, 1 pQTL, 2 none'
    )
    hasBurden: bool = Field(description='Whether an AstraZeneca gene burden test informs the pair')
    error: str | None = Field(min_length=1, description='Why the fit failed, for an error_report row')
    mean: float | None = Field(description='Posterior mean; null when the pair has no posterior')
    median: float | None = Field(description='Posterior median; null when the pair has no posterior')
    percentile1: float | None = Field(description=_PERCENTILE)
    percentile2_5: float | None = Field(description=_PERCENTILE)
    percentile5: float | None = Field(description=_PERCENTILE)
    percentile10: float | None = Field(description=_PERCENTILE)
    percentile25: float | None = Field(description=_PERCENTILE)
    percentile40: float | None = Field(description=_PERCENTILE)
    percentile50: float | None = Field(description=_PERCENTILE)
    percentile60: float | None = Field(description=_PERCENTILE)
    percentile75: float | None = Field(description=_PERCENTILE)
    percentile90: float | None = Field(description=_PERCENTILE)
    percentile95: float | None = Field(description=_PERCENTILE)
    percentile97_5: float | None = Field(description=_PERCENTILE)
    percentile99: float | None = Field(description=_PERCENTILE)
    probabilityPositive: float | None = Field(
        ge=0.0, le=1.0, description='Posterior probability that the parameter is above zero'
    )
    probabilityNegative: float | None = Field(
        ge=0.0, le=1.0, description='Posterior probability that the parameter is below zero'
    )
