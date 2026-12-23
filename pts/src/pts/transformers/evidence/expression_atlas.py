"""Expression Atlas evidence."""

from __future__ import annotations

from typing import Any

import polars as pl
from ot_datamodels.outputs.evidence_expression_atlas import EvidenceExpressionAtlas
from ot_datamodels.vocabularies import Datasource, Datatype
from otter.config.model import Config

from pts.task_outputs import writes
from pts.transformers.evidence.utils.datasource import EvidenceDatasource
from pts.transformers.evidence.utils.expressions import log10_rescaled_score
from pts.transformers.evidence.utils.run import run_evidence
from pts.transformers.utils.dataset import scan_dataset
from pts.transformers.utils.spark_math import divide

EXCLUDED_BIOTYPES = [
    'IG_C_pseudogene',
    'IG_J_pseudogene',
    'IG_pseudogene',
    'IG_V_pseudogene',
    'polymorphic_pseudogene',
    'processed_pseudogene',
    'pseudogene',
    'rRNA',
    'rRNA_pseudogene',
    'snoRNA',
    'snRNA',
    'transcribed_processed_pseudogene',
    'transcribed_unitary_pseudogene',
    'transcribed_unprocessed_pseudogene',
    'TR_J_pseudogene',
    'TR_V_pseudogene',
    'unitary_pseudogene',
    'unprocessed_pseudogene',
]


def _score() -> pl.Expr:
    """Expression Atlas score: log10-rescaled p-value scaled by fold-change magnitude and rank.

    ```
    array_min(array(1.0,
      (CASE ... log10 rescale of resourceScore ... END)
      * (abs(log2FoldChangeValue) / 10) * (log2FoldChangePercentileRank / 100)
    ))
    ```

    A null or NaN `resourceScore` makes the product null, which `min_horizontal` skips like spark's
    `array_min`, so the row scores 1.0.
    """
    base = log10_rescaled_score(pl.col('resourceScore'), 0.0, 1.0, 1e-10)
    magnitude = (
        base
        * divide(pl.col('log2FoldChangeValue').abs(), 10)
        * divide(pl.col('log2FoldChangePercentileRank'), 100)
    )
    return pl.min_horizontal(pl.lit(1.0), magnitude)


SCORE = _score()

EXPRESSION_ATLAS = EvidenceDatasource(
    datasource_id=Datasource.EXPRESSION_ATLAS,
    datatype_id=Datatype.RNA_EXPRESSION,
    # order feeds the id, as in the spark config
    unique_fields=['targetId', 'targetFromSourceId', 'diseaseId', 'datasourceId', 'contrast', 'studyId'],
    score=SCORE,
    excluded_biotypes=EXCLUDED_BIOTYPES,
)


def add_biosample(evidence: pl.LazyFrame, biosample: pl.LazyFrame) -> pl.LazyFrame:
    """Replace the `biosamplesFromSource` list with its one value and the biosample it is.

    `biosampleFromSource` is the source's id, `biosampleId` the same id when the biosample index has it, else null.

    Raises:
        ValueError: if any evidence has more than one biosample.
    """
    count = pl.col('biosamplesFromSource').list.len()
    several = evidence.filter(count > 1).select(pl.len()).collect().item()
    if several:
        raise ValueError(f'{several} evidence have more than one value in biosamplesFromSource, expected at most one')
    index = biosample.select(biosampleFromSource=pl.col('biosampleId'), biosampleId=pl.col('biosampleId')).unique()
    return (
        evidence
        .with_columns(biosampleFromSource=pl.col('biosamplesFromSource').list.first())
        .drop('biosamplesFromSource')
        .join(index, on='biosampleFromSource', how='left', maintain_order='left')
    )


@writes(evidence=EvidenceExpressionAtlas)
def expression_atlas(
    source: dict[str, str],
    destination: dict[str, str],
    settings: dict[str, Any],
    config: Config,
) -> None:
    """Generate and post-process Expression Atlas evidence.

    Args:
        source: `evidence`, `biosample`, `disease`, `target` and `literature` locations.
        destination: `evidence` and `failed_evidence` output directories.
        settings: `invalid_qc_reasons`, the flags that exclude evidence.
        config: unused.
    """
    run_evidence(
        add_biosample(scan_dataset(source['evidence']), scan_dataset(source['biosample'])),
        EXPRESSION_ATLAS,
        disease=source['disease'],
        target=source['target'],
        literature=source['literature'],
        destination=destination,
        settings=settings,
        model=EvidenceExpressionAtlas,
    )
