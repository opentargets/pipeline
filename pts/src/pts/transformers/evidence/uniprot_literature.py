"""UniProt literature evidence."""

from __future__ import annotations

from typing import Any

from ot_datamodels.outputs.evidence_uniprot_literature import EvidenceUniprotLiterature
from ot_datamodels.vocabularies import Datasource, Datatype
from otter.config.model import Config

from pts.task_outputs import writes
from pts.transformers.evidence.uniprot_variants import CONFIDENCE_SCORES
from pts.transformers.evidence.utils.datasource import EvidenceDatasource
from pts.transformers.evidence.utils.expressions import confidence_score
from pts.transformers.evidence.utils.run import run_evidence
from pts.transformers.utils.dataset import scan_dataset

UNIPROT_LITERATURE = EvidenceDatasource(
    datasource_id=Datasource.UNIPROT_LITERATURE,
    datatype_id=Datatype.GENETIC_LITERATURE,
    # order feeds the id, as in the spark config
    unique_fields=['targetId', 'targetFromSourceId', 'diseaseId', 'datasourceId', 'diseaseFromSource'],
    score=confidence_score(CONFIDENCE_SCORES),
)


@writes(evidence=EvidenceUniprotLiterature)
def uniprot_literature(
    source: dict[str, str],
    destination: dict[str, str],
    settings: dict[str, Any],
    config: Config,
) -> None:
    """Generate and post-process UniProt literature evidence.

    Args:
        source: `evidence`, `disease`, `target` and `literature` locations.
        destination: `evidence` and `failed_evidence` output directories.
        settings: `invalid_qc_reasons`, the flags that exclude evidence.
        config: unused.
    """
    run_evidence(
        scan_dataset(source['evidence'], format='ndjson', infer_schema_length=None),
        UNIPROT_LITERATURE,
        disease=source['disease'],
        target=source['target'],
        literature=source['literature'],
        destination=destination,
        settings=settings,
        model=EvidenceUniprotLiterature,
    )
