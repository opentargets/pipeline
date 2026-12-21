"""UniProt variants evidence."""

from __future__ import annotations

from typing import Any

import polars as pl
from ot_datamodels.outputs.evidence_uniprot_variants import EvidenceUniprotVariants
from otter.config.model import Config

from pts.task_outputs import writes
from pts.transformers.evidence.utils.datasource import EvidenceDatasource
from pts.transformers.evidence.utils.evidence import Evidence
from pts.transformers.evidence.utils.expressions import confidence_score
from pts.transformers.evidence.utils.luts import build_luts
from pts.transformers.evidence.utils.run import write_evidence
from pts.transformers.utils.dataset import scan_dataset

CONFIDENCE_SCORES = {'high': 1.0, 'medium': 0.5}

UNIPROT_VARIANTS = EvidenceDatasource(
    datasource_id='uniprot_variants',
    # order feeds the id, as in the spark config
    unique_fields=[
        'targetId',
        'targetFromSourceId',
        'diseaseId',
        'datasourceId',
        'diseaseFromSource',
        'variantRsId',
        'variantId',
        'literature',
    ],
    score=confidence_score(CONFIDENCE_SCORES),
)


def amino_acid_changes(variant: pl.LazyFrame) -> pl.LazyFrame:
    """`variantId`, `targetId` and `variantAminoAcidChange`: each variant's first consequence on each target."""
    return (
        variant.select('variantId', 'transcriptConsequences')
        .explode('transcriptConsequences')
        .select(
            'variantId',
            pl.col('transcriptConsequences').struct.field('targetId'),
            pl.col('transcriptConsequences').struct.field('aminoAcidChange').alias('variantAminoAcidChange'),
        )
        .drop_nulls('targetId')
        .unique(['variantId', 'targetId'], keep='first', maintain_order=True)
    )


def with_amino_acid_change(evidence: Evidence, variant: pl.LazyFrame) -> Evidence:
    """`evidence` with the amino acid change of its variant on its target, null when the variant has none."""
    variant = variant.join(evidence.lf.select('variantId').unique(), on='variantId', how='semi')
    changes = amino_acid_changes(variant)
    return Evidence(evidence.lf.join(changes, on=['variantId', 'targetId'], how='left', maintain_order='left'))


@writes(evidence=EvidenceUniprotVariants)
def uniprot_variants(
    source: dict[str, str],
    destination: dict[str, str],
    settings: dict[str, Any],
    config: Config,
) -> None:
    """Generate and post-process UniProt variants evidence.

    Args:
        source: `evidence`, `disease`, `target`, `literature` and `variant` locations.
        destination: `evidence` and `failed_evidence` output directories.
        settings: unused.
        config: unused.
    """
    raw = scan_dataset(source['evidence'], format='ndjson', infer_schema_length=None)
    luts = build_luts(raw, disease=source['disease'], target=source['target'], literature=source['literature'])
    evidence = UNIPROT_VARIANTS.postprocess(raw, luts).hash_long_variant_identifiers()
    write_evidence(
        with_amino_acid_change(evidence, scan_dataset(source['variant'])),
        destination,
        model=EvidenceUniprotVariants,
    )
