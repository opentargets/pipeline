"""The L2G effector gene list: trusted disease-target pairs that label the training set.

Ported from gentropy `EffectorGeneListStep` (v4.0.0-rc.3). The list is the distinct
`(diseaseId, targetId)` pairs of three sources, each optional:

1. rare-variant evidence with `score` at least `rare_variant_score_threshold`;
2. clinical precedence evidence at a stage in `approved_clinical_phases`;
3. the legacy OTG gold standard curation at a confidence in `gold_standard_confidence`, without
   the records of a set in `gold_standard_excluded_sets`.

Some ChEMBL drugs are mapped to every subunit or family member of their target (metformin to
the mitochondrial complex I genes). With `max_targets_per_drug` set, a pair that comes only from
drugs with more targets is flagged `isPlausible`: the training set does not use it as a positive
and drops it from the negatives. Adapted from opentargets/gentropy#1364.
"""

from collections.abc import Sequence
from typing import Any

import polars as pl
from loguru import logger
from otter.config.model import Config

from pts.schemas.dataset.conform import without_enums
from pts.schemas.l2g import effector_gene_list_schema, otg_gold_standard_schema
from pts.transformers.utils.dataset import scan_dataset, write_dataset
from pts.transformers.utils.lists import explode

RARE_VARIANT_SCORE_THRESHOLD = 0.75
"""Default minimum rare-variant evidence score, as in gentropy."""

APPROVED_CLINICAL_PHASES = ('PHASE_4', 'APPROVAL', 'PHASE_3', 'PREAPPROVAL')
"""Default clinical stages kept from the clinical precedence evidence, as in gentropy."""

GOLD_STANDARD_CONFIDENCE = ('High', 'Medium')
"""Default confidence levels kept from the legacy OTG gold standard curation, as in gentropy."""


def _names(value: str | Sequence[str]) -> list[str]:
    """A list of names; a single name is a list of one, not a list of characters."""
    return [value] if isinstance(value, str) else list(value)


def _trusted(pairs: pl.LazyFrame) -> pl.LazyFrame:
    """`pairs` flagged as not plausible."""
    return pairs.select('diseaseId', 'targetId', pl.lit(value=False).alias('isPlausible'))


def rare_variant_pairs(evidence: pl.LazyFrame, threshold: float) -> pl.LazyFrame:
    """The pairs of one rare-variant evidence dataset with `score` at least `threshold`."""
    return _trusted(evidence.filter(pl.col('score') >= threshold))


def clinical_pairs(evidence: pl.DataFrame, phases: str | Sequence[str], max_targets: int | None) -> pl.LazyFrame:
    """The pairs of the clinical precedence evidence at one of the `phases`.

    A row is plausible when its drug has more than `max_targets` targets, counted per `drugId`
    over all rows, every stage and disease. Without `max_targets` no row is plausible.
    """
    approved = evidence.lazy().filter(pl.col('clinicalStage').is_in(_names(phases)))
    if max_targets is None:
        return _trusted(approved)
    targets_per_drug = evidence.group_by('drugId').agg(pl.col('targetId').n_unique().alias('nTargets'))
    n_drugs = targets_per_drug.filter(pl.col('nTargets') > max_targets).height
    logger.info(f'drugs with more than {max_targets} targets: {n_drugs}')
    return approved.join(targets_per_drug.lazy(), on='drugId', how='left').select(
        'diseaseId', 'targetId', (pl.col('nTargets') > max_targets).alias('isPlausible')
    )


def gold_standard_pairs(
    curation: pl.LazyFrame, confidence: str | Sequence[str], excluded_sets: str | Sequence[str]
) -> pl.LazyFrame:
    """The pairs of the legacy gold standard at one of the `confidence` levels, one per curated disease.

    Records of a set in `excluded_sets` are left out.
    """
    pairs = curation.filter(
        pl.col('gold_standard_info').struct.field('highest_confidence').is_in(_names(confidence))
        & ~pl.col('metadata').struct.field('set_label').is_in(_names(excluded_sets)).fill_null(value=False)
    ).select(
        pl.col('trait_info').struct.field('ontology').alias('diseaseId'),
        pl.col('gold_standard_info').struct.field('gene_id').alias('targetId'),
    )
    return _trusted(explode(pairs, 'diseaseId'))


def build(sources: Sequence[pl.LazyFrame]) -> pl.LazyFrame:
    """One row per distinct pair of all `sources`, sorted; plausible only when every source row is.

    Raises:
        ValueError: if there is no source.
    """
    if not sources:
        msg = 'the effector gene list needs at least one of rare_variant_evidence, clinical_precedence, gold_standard'
        raise ValueError(msg)
    return (
        pl
        .concat(sources)
        .group_by('diseaseId', 'targetId')
        .agg(pl.col('isPlausible').all())
        .sort('diseaseId', 'targetId')
        .cast(effector_gene_list_schema)
    )


def effector_gene_list(
    source: dict[str, Any],
    destination: str,
    settings: dict[str, Any],
    config: Config,
) -> None:
    """Build the effector gene list from the sources given and write it.

    Args:
        source: any of `rare_variant_evidence` (a list of evidence datasets), `clinical_precedence`
            and `gold_standard` (the OTG curation, JSON lines).
        destination: the effector gene list.
        settings: all optional: `rare_variant_score_threshold` (default `RARE_VARIANT_SCORE_THRESHOLD`),
            `approved_clinical_phases` (default `APPROVED_CLINICAL_PHASES`), `gold_standard_confidence`
            (default `GOLD_STANDARD_CONFIDENCE`), `gold_standard_excluded_sets` (default none) and
            `max_targets_per_drug` (default none: no pair is plausible).
        config: otter config; unused, accepted for interface compatibility.
    """
    max_targets = settings.get('max_targets_per_drug')
    sources: list[pl.LazyFrame] = []
    if paths := source.get('rare_variant_evidence'):
        threshold = float(settings.get('rare_variant_score_threshold', RARE_VARIANT_SCORE_THRESHOLD))
        sources += [rare_variant_pairs(scan_dataset(path), threshold) for path in paths]
    if path := source.get('clinical_precedence'):
        # read once: the drug target counts and the approved pairs both come from it
        columns = ('diseaseId', 'targetId', 'drugId', 'clinicalStage')
        evidence = without_enums(scan_dataset(path).select(columns)).collect()
        phases = settings.get('approved_clinical_phases', APPROVED_CLINICAL_PHASES)
        sources.append(clinical_pairs(evidence, phases, None if max_targets is None else int(max_targets)))
    if path := source.get('gold_standard'):
        curation = scan_dataset(path, format='ndjson', schema=otg_gold_standard_schema)
        sources.append(
            gold_standard_pairs(
                curation,
                settings.get('gold_standard_confidence', GOLD_STANDARD_CONFIDENCE),
                settings.get('gold_standard_excluded_sets', ()),
            )
        )

    pairs = build(sources).collect()
    logger.info(f'effector gene list: {pairs.height} pairs, {pairs["isPlausible"].sum()} plausible')
    write_dataset(pairs, destination)
