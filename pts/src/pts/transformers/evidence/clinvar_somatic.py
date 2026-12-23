"""ClinVar somatic evidence, from EVA."""

from __future__ import annotations

from typing import Any

from ot_datamodels.outputs.evidence_eva_somatic import EvidenceEvaSomatic
from ot_datamodels.vocabularies import Datasource, Datatype
from otter.config.model import Config

from pts.task_outputs import writes
from pts.transformers.evidence.clinvar import EVA, run_eva
from pts.transformers.evidence.utils.datasource import EvidenceDatasource

EVA_SOMATIC = EvidenceDatasource(
    datasource_id=Datasource.EVA_SOMATIC,
    datatype_id=Datatype.SOMATIC_MUTATION,
    unique_fields=EVA.unique_fields,
    score=EVA.score,
)


@writes(evidence=EvidenceEvaSomatic)
def clinvar_somatic(
    source: dict[str, str],
    destination: dict[str, str],
    settings: dict[str, Any],
    config: Config,
) -> None:
    """Generate and post-process ClinVar somatic evidence.

    Args:
        source: `evidence`, `disease`, `target`, `literature` and `variant` locations.
        destination: `evidence` and `failed_evidence` output directories.
        settings: `invalid_qc_reasons`, the flags that exclude evidence.
        config: unused.
    """
    run_eva(source, destination, settings, EVA_SOMATIC, EvidenceEvaSomatic)
