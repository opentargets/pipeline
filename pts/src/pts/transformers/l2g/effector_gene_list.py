"""The L2G effector gene list: trusted disease-target pairs that label the training set.

Ported from gentropy `EffectorGeneListStep` (v4.0.0-rc.3). The list is the distinct
`(diseaseId, targetId)` pairs of three sources, each optional:

1. rare-variant evidence with `score` at least `rare_variant_score_threshold`;
2. clinical precedence evidence at a stage in `approved_clinical_phases`;
3. the legacy OTG gold standard curation at a confidence in `gold_standard_confidence`.

Some ChEMBL drugs are mapped to every subunit or family member of their target (metformin to
the mitochondrial complex I genes). With `max_targets_per_drug` set, clinical pairs that come
only from drugs with more targets go to a separate plausible effector gene list (PEGL), and so
do gold standard records of the drug-derived `ot_platform` set on a gene whose every drug is
above the limit. A pair the effector gene list holds is never in the PEGL. The training set
drops PEGL pairs from its negatives. Ported from opentargets/gentropy#1364.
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

GOLD_STANDARD_DRUG_SET = 'ot_platform'
"""The gold standard set of drug-derived records, checked against `max_targets_per_drug`."""


def _names(value: str | Sequence[str]) -> list[str]:
    """A list of names; a single name is a list of one, not a list of characters."""
    return [value] if isinstance(value, str) else list(value)


def rare_variant_pairs(evidence: pl.LazyFrame, threshold: float) -> pl.LazyFrame:
    """The pairs of one rare-variant evidence dataset with `score` at least `threshold`."""
    return evidence.filter(pl.col('score') >= threshold).select('diseaseId', 'targetId')


def clinical_pairs(evidence: pl.LazyFrame, phases: str | Sequence[str]) -> pl.LazyFrame:
    """The pairs of the clinical precedence evidence at one of the `phases`, with their `drugId`."""
    return (
        without_enums(evidence.select('diseaseId', 'targetId', 'drugId', 'clinicalStage'))
        .filter(pl.col('clinicalStage').is_in(_names(phases)))
        .select('diseaseId', 'targetId', 'drugId')
    )


def multi_target_drugs(evidence: pl.LazyFrame, max_targets: int) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    """The drugs with more than `max_targets` targets, and the targets reached only by such drugs.

    Targets are counted per `drugId` over all clinical precedence rows, every stage and disease.

    Returns:
        The `drugId` of the drugs above the limit, and the `targetId` of the targets whose every
        drug is above the limit.
    """
    drug_targets = evidence.select('drugId', 'targetId').unique()
    targets_per_drug = drug_targets.group_by('drugId').agg(pl.len().alias('nTargets'))
    drugs = targets_per_drug.filter(pl.col('nTargets') > max_targets).select('drugId')
    targets = (
        drug_targets
        .join(targets_per_drug, on='drugId', how='inner')
        .group_by('targetId')
        .agg(pl.col('nTargets').min())
        .filter(pl.col('nTargets') > max_targets)
        .select('targetId')
    )
    return drugs, targets


def gold_standard_pairs(curation: pl.LazyFrame, confidence: str | Sequence[str]) -> pl.LazyFrame:
    """The pairs of the legacy gold standard at one of the `confidence` levels, one per curated disease.

    Returns:
        LazyFrame of `diseaseId`, `targetId` and the record's `setLabel`.
    """
    pairs = curation.filter(
        pl.col('gold_standard_info').struct.field('highest_confidence').is_in(_names(confidence))
    ).select(
        pl.col('trait_info').struct.field('ontology').alias('diseaseId'),
        pl.col('gold_standard_info').struct.field('gene_id').alias('targetId'),
        pl.col('metadata').struct.field('set_label').alias('setLabel'),
    )
    return explode(pairs, 'diseaseId').select('diseaseId', 'targetId', 'setLabel')


def split_gold_standard(pairs: pl.LazyFrame, multi_target_only: pl.LazyFrame) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    """Split gold standard pairs into effector and plausible pairs.

    `ot_platform` records carry no `drugId`, so they are matched on the gene: a record is
    plausible when every drug of its gene is above the limit.

    Returns:
        The effector pairs and the plausible pairs, as `diseaseId`, `targetId`.
    """
    flagged = pairs.join(
        multi_target_only.with_columns(pl.lit(value=True).alias('isMultiTargetOnly')), on='targetId', how='left'
    ).with_columns(
        isPlausible=pl.col('setLabel').eq_missing(GOLD_STANDARD_DRUG_SET) & pl.col('isMultiTargetOnly').is_not_null()
    )
    effector = flagged.filter(~pl.col('isPlausible')).select('diseaseId', 'targetId')
    plausible = flagged.filter(pl.col('isPlausible')).select('diseaseId', 'targetId')
    return effector, plausible


def build(sources: Sequence[pl.LazyFrame]) -> pl.LazyFrame:
    """The distinct pairs of all `sources`, sorted.

    Raises:
        ValueError: if there is no source.
    """
    if not sources:
        msg = 'the effector gene list needs at least one of rare_variant_evidence, clinical_precedence, gold_standard'
        raise ValueError(msg)
    return pl.concat(sources).unique().sort('diseaseId', 'targetId').cast(effector_gene_list_schema)


def build_plausible(plausible: Sequence[pl.LazyFrame], effector: pl.LazyFrame) -> pl.LazyFrame:
    """The distinct `plausible` pairs not in the `effector` list, sorted; empty without a plausible source."""
    pairs = pl.concat(plausible) if plausible else pl.LazyFrame(schema=effector_gene_list_schema)
    return (
        pairs
        .join(effector, on=['diseaseId', 'targetId'], how='anti')
        .unique()
        .sort('diseaseId', 'targetId')
        .cast(effector_gene_list_schema)
    )


def effector_gene_list(
    source: dict[str, Any],
    destination: str | dict[str, str],
    settings: dict[str, Any],
    config: Config,
) -> None:
    """Build the effector gene list from the sources given and write it.

    Args:
        source: any of `rare_variant_evidence` (a list of evidence datasets), `clinical_precedence`
            and `gold_standard` (the OTG curation, JSON lines).
        destination: the effector gene list, or keys `effector_gene_list` and
            `plausible_effector_gene_list`; the PEGL is required with `max_targets_per_drug`.
        settings: all optional: `rare_variant_score_threshold` (default `RARE_VARIANT_SCORE_THRESHOLD`),
            `approved_clinical_phases` (default `APPROVED_CLINICAL_PHASES`), `gold_standard_confidence`
            (default `GOLD_STANDARD_CONFIDENCE`) and `max_targets_per_drug` (default none: no limit,
            no PEGL). Without a clinical source the PEGL is written empty.
        config: otter config; unused, accepted for interface compatibility.

    Raises:
        ValueError: if `max_targets_per_drug` is set without a PEGL destination.
    """
    destinations = destination if isinstance(destination, dict) else {'effector_gene_list': destination}
    max_targets = settings.get('max_targets_per_drug')
    if max_targets is not None and 'plausible_effector_gene_list' not in destinations:
        msg = 'max_targets_per_drug needs a plausible_effector_gene_list destination'
        raise ValueError(msg)

    sources: list[pl.LazyFrame] = []
    plausible: list[pl.LazyFrame] = []
    multi_target_only: pl.LazyFrame | None = None
    if paths := source.get('rare_variant_evidence'):
        threshold = float(settings.get('rare_variant_score_threshold', RARE_VARIANT_SCORE_THRESHOLD))
        sources += [rare_variant_pairs(scan_dataset(path), threshold) for path in paths]
    if path := source.get('clinical_precedence'):
        evidence = scan_dataset(path)
        approved = clinical_pairs(evidence, settings.get('approved_clinical_phases', APPROVED_CLINICAL_PHASES))
        if max_targets is None:
            sources.append(approved.select('diseaseId', 'targetId'))
        else:
            drugs, multi_target_only = multi_target_drugs(evidence, int(max_targets))
            logger.info(f'drugs with more than {max_targets} targets: {drugs.select(pl.len()).collect().item()}')
            sources.append(approved.join(drugs, on='drugId', how='anti').select('diseaseId', 'targetId'))
            plausible.append(approved.join(drugs, on='drugId', how='semi').select('diseaseId', 'targetId'))
    if path := source.get('gold_standard'):
        confidence = settings.get('gold_standard_confidence', GOLD_STANDARD_CONFIDENCE)
        curation = scan_dataset(path, format='ndjson', schema=otg_gold_standard_schema)
        pairs = gold_standard_pairs(curation, confidence)
        if multi_target_only is None:
            sources.append(pairs.select('diseaseId', 'targetId'))
        else:
            effector, plausible_gold_standard = split_gold_standard(pairs, multi_target_only)
            sources.append(effector)
            plausible.append(plausible_gold_standard)

    pairs = build(sources).collect()
    logger.info(f'effector gene list: {pairs.height} pairs')
    write_dataset(pairs, destinations['effector_gene_list'])
    if max_targets is not None:
        plausible_pairs = build_plausible(plausible, pairs.lazy()).collect()
        logger.info(f'plausible effector gene list: {plausible_pairs.height} pairs')
        write_dataset(plausible_pairs, destinations['plausible_effector_gene_list'])
