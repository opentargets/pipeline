"""COSMIC Cancer Gene Census evidence."""

from __future__ import annotations

from typing import Any

import polars as pl
from ot_datamodels.outputs.evidence_cancer_gene_census import EvidenceCancerGeneCensus
from ot_datamodels.vocabularies import Datasource, Datatype, DirectionOnTarget, DirectionOnTrait
from otter.config.model import Config

from pts.task_outputs import writes
from pts.transformers.evidence.utils.datasource import EvidenceDatasource
from pts.transformers.evidence.utils.expressions import direction_when_disease_present
from pts.transformers.evidence.utils.luts import build_luts
from pts.transformers.evidence.utils.run import write_evidence
from pts.transformers.utils.dataset import scan_dataset

CANCER_GENE_CENSUS = EvidenceDatasource(
    datasource_id=Datasource.CANCER_GENE_CENSUS,
    datatype_id=Datatype.SOMATIC_MUTATION,
    unique_fields=['targetId', 'targetFromSourceId', 'diseaseId', 'datasourceId'],
    score=pl.col('resourceScore'),
)
DIRECTION_ON_TRAIT = direction_when_disease_present(DirectionOnTrait.RISK)
DIRECTION_ON_TARGET = pl.col('TSorOncogene').replace_strict(
    {'oncogene': DirectionOnTarget.GOF, 'tsg': DirectionOnTarget.LOF}, default=None, return_dtype=pl.String
)


@writes(evidence=EvidenceCancerGeneCensus)
def cosmic(
    source: dict[str, str],
    destination: dict[str, str],
    settings: dict[str, Any],
    config: Config,
) -> None:
    """Generate and post-process Cancer Gene Census evidence.

    Args:
        source: `evidence`, `disease`, `target` and `literature` locations.
        destination: `evidence` and `failed_evidence` output directories.
        settings: `invalid_qc_reasons`, the flags that exclude evidence.
        config: unused.
    """
    raw = scan_dataset(source['evidence'], format='ndjson', infer_schema_length=None)
    luts = build_luts(raw, disease=source['disease'], target=source['target'], literature=source['literature'])
    evidence = (
        CANCER_GENE_CENSUS
        .postprocess(raw, luts)
        .assign_direction_on_trait(DIRECTION_ON_TRAIT)
        .assign_direction_on_target(DIRECTION_ON_TARGET, luts.target)
        .hash_long_variant_identifiers()
    )
    # COSMIC gives a disease id only to evidence it could not map to a disease, which all fails validation,
    # so the column is null throughout the valid evidence; the failed evidence keeps it.
    write_evidence(
        evidence, destination, settings=settings, model=EvidenceCancerGeneCensus, drop=['diseaseFromSourceId']
    )
