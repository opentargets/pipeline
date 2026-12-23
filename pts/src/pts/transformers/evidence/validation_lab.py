"""Validation Lab (ot_crispr_validation) evidence."""

from __future__ import annotations

from typing import Any

import polars as pl
from ot_datamodels.outputs.evidence_ot_crispr_validation import EvidenceOtCrisprValidation
from ot_datamodels.vocabularies import Datasource, Datatype
from otter.config.model import Config

from pts.task_outputs import writes
from pts.transformers.evidence.utils.datasource import EvidenceDatasource
from pts.transformers.evidence.utils.run import run_evidence
from pts.transformers.utils.dataset import scan_dataset

OT_CRISPR_VALIDATION = EvidenceDatasource(
    datasource_id=Datasource.OT_CRISPR_VALIDATION,
    datatype_id=Datatype.OT_VALIDATION_LAB,
    # order and repetition feed the id, as in the spark config
    unique_fields=[
        'targetId',
        'targetFromSourceId',
        'diseaseId',
        'datasourceId',
        'targetFromSourceId',
        'diseaseFromSourceMappedId',
        'resourceScore',
        'diseaseCellLines',
        'primaryProjectId',
    ],
    score=pl.col('resourceScore'),
)


@writes(evidence=EvidenceOtCrisprValidation)
def validation_lab(
    source: dict[str, str],
    destination: dict[str, str],
    settings: dict[str, Any],
    config: Config,
) -> None:
    """Generate and post-process Validation Lab evidence.

    Args:
        source: `evidence`, `disease` and `target` locations.
        destination: `evidence` and `failed_evidence` output directories.
        settings: `invalid_qc_reasons`, the flags that exclude evidence.
        config: unused.
    """
    run_evidence(
        scan_dataset(source['evidence'], format='ndjson', infer_schema_length=None),
        OT_CRISPR_VALIDATION,
        disease=source['disease'],
        target=source['target'],
        destination=destination,
        settings=settings,
        model=EvidenceOtCrisprValidation,
    )
