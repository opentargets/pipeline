"""ENCORE genetic interaction evidence."""

from __future__ import annotations

from typing import Any

import polars as pl
from ot_datamodels.outputs.evidence_encore import EvidenceEncore
from ot_datamodels.vocabularies import Datasource, Datatype
from otter.config.model import Config

from pts.task_outputs import writes
from pts.transformers.evidence.utils.datasource import EvidenceDatasource
from pts.transformers.evidence.utils.run import run_evidence
from pts.transformers.utils.dataset import scan_dataset
from pts.transformers.utils.spark_math import divide

ENCORE = EvidenceDatasource(
    datasource_id=Datasource.ENCORE,
    datatype_id=Datatype.OT_PARTNER,
    # order and repetition feed the id, as in the spark config
    unique_fields=[
        'targetId',
        'targetFromSourceId',
        'diseaseId',
        'datasourceId',
        'targetFromSourceId',
        'interactingTargetFromSourceId',
        'diseaseFromSourceMappedId',
        'diseaseCellLines',
    ],
    score=divide(pl.col('geneticInteractionScore').cast(pl.Float64).abs(), 16.0),
)


@writes(evidence=EvidenceEncore)
def encore(
    source: dict[str, str],
    destination: dict[str, str],
    settings: dict[str, Any],
    config: Config,
) -> None:
    """Generate and post-process ENCORE evidence.

    Args:
        source: `evidence`, `disease` and `target` locations.
        destination: `evidence` and `failed_evidence` output directories.
        settings: `invalid_qc_reasons`, the flags that exclude evidence.
        config: unused.
    """
    run_evidence(
        scan_dataset(source['evidence']),
        ENCORE,
        disease=source['disease'],
        target=source['target'],
        destination=destination,
        settings=settings,
        model=EvidenceEncore,
    )
