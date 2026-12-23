"""Reactome evidence."""

from __future__ import annotations

from typing import Any

import polars as pl
from ot_datamodels.outputs.evidence_reactome import EvidenceReactome
from ot_datamodels.vocabularies import Datasource, Datatype
from otter.config.model import Config

from pts.task_outputs import writes
from pts.transformers.evidence.utils.datasource import EvidenceDatasource
from pts.transformers.evidence.utils.run import run_evidence
from pts.transformers.utils.dataset import scan_dataset

REACTOME = EvidenceDatasource(
    datasource_id=Datasource.REACTOME,
    datatype_id=Datatype.AFFECTED_PATHWAY,
    # order feeds the id, as in the spark config
    unique_fields=[
        'targetId',
        'targetFromSourceId',
        'diseaseId',
        'datasourceId',
        'variantAminoacidDescriptions',
        'targetModulation',
        'reactionId',
    ],
    score=pl.lit(1.0),
)


@writes(evidence=EvidenceReactome)
def reactome(
    source: dict[str, str],
    destination: dict[str, str],
    settings: dict[str, Any],
    config: Config,
) -> None:
    """Generate and post-process Reactome evidence.

    Args:
        source: `evidence`, `disease`, `target` and `literature` locations.
        destination: `evidence` and `failed_evidence` output directories.
        settings: `invalid_qc_reasons`, the flags that exclude evidence.
        config: unused.
    """
    run_evidence(
        scan_dataset(source['evidence'], format='ndjson', infer_schema_length=None),
        REACTOME,
        disease=source['disease'],
        target=source['target'],
        literature=source['literature'],
        destination=destination,
        settings=settings,
        model=EvidenceReactome,
    )
