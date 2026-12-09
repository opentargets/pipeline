"""The L2G training set: feature-matrix rows labelled from the effector gene list.

Ported from gentropy `TrainingSetStep` (v4.0.0-rc.3). A `(credibleSetId, geneId)` row is a positive
when the gene is an effector gene list target for a disease of the credible set's study. Every
other gene of a credible set with a positive is a negative; credible sets without a positive are
left out. The labels are then cleaned, each step optional:

* plausible effectors: drop a negative when its gene is a plausible effector gene list pair for
  a disease of the study;
* replication: keep only the credible sets flagged REPLICATED;
* positives per locus: drop credible sets with more than `max_gsp_per_locus` positives;
* interactions: drop a negative when a positive of its credible set is `targetA` and the negative
  `targetB` of a high-confidence interaction;
* distance: drop positives at footprint distance zero from the sentinel;
* protein coding: keep only protein-coding genes;
* deduplication: keep one credible set per identical positive profile.

The output is the gold standard `l2g_train` reads.
"""

from typing import Any

import polars as pl
from loguru import logger
from otter.config.model import Config

from pts.schemas.dataset.conform import without_enums
from pts.schemas.l2g import training_set_schema
from pts.transformers.credible_set.flags import CredibleSetFlag
from pts.transformers.l2g.split import NEGATIVE, POSITIVE
from pts.transformers.utils.dataset import scan_dataset, write_dataset
from pts.transformers.utils.lists import explode
from pts.transformers.utils.spark_math import round_half_up

GSP = 'GSP'
"""1 for a positive, 0 for a negative."""

DEDUP_FEATURES = ('vepMaximum', 'vepMean')
"""Positive features compared as they are when deduplicating."""

DEDUP_ROUNDED_FEATURES = (
    'eQtlColocClppMaximum',
    'pQtlColocClppMaximum',
    'sQtlColocClppMaximum',
    'eQtlColocH4Maximum',
    'pQtlColocH4Maximum',
    'sQtlColocH4Maximum',
)
"""Positive features compared rounded to 2 decimals when deduplicating."""


def _flag(settings: dict[str, Any], name: str) -> bool:
    """The boolean setting `name`, true when unset.

    Raises:
        TypeError: if the setting is not a boolean, such as the string 'false'.
    """
    value = settings.get(name, True)
    if not isinstance(value, bool):
        msg = f'setting {name} must be true or false, got {value!r}'
        raise TypeError(msg)
    return value


def loci(credible_set: pl.LazyFrame, study: pl.LazyFrame, *, replicated_only: bool) -> pl.LazyFrame:
    """Each credible set's study, lead variant and study diseases.

    Args:
        credible_set: credible sets with `id`, `studyId`, `leadVariantId`, `qualityControls`.
        study: studies with `studyId`, `diseaseIds`.
        replicated_only: keep only the credible sets flagged REPLICATED.

    Returns:
        LazyFrame of `credibleSetId`, `studyId`, `variantId`, `diseaseIds`.
    """
    sets = without_enums(credible_set.select('id', 'studyId', 'leadVariantId', 'qualityControls'))
    if replicated_only:
        sets = sets.filter(pl.col('qualityControls').list.contains(CredibleSetFlag.REPLICATED.value))
    return sets.select(
        pl.col('id').alias('credibleSetId'),
        'studyId',
        pl.col('leadVariantId').alias('variantId'),
    ).join(study.select('studyId', 'diseaseIds'), on='studyId', how='inner')


def label(feature_matrix: pl.LazyFrame, effector_gene_list: pl.LazyFrame) -> pl.LazyFrame:
    """Keep the credible sets holding an effector gene and flag those genes with `GSP`.

    Args:
        feature_matrix: feature-matrix rows with the credible set's `diseaseIds`.
        effector_gene_list: `diseaseId`, `targetId` pairs.

    Returns:
        The rows of credible sets with a positive, with `GSP` 1 or 0.
    """
    positives = (
        explode(feature_matrix.select('credibleSetId', 'geneId', pl.col('diseaseIds').alias('diseaseId')), 'diseaseId')
        .join(
            effector_gene_list.select('diseaseId', pl.col('targetId').alias('geneId')),
            on=['diseaseId', 'geneId'],
            how='semi',
        )
        .select('credibleSetId', 'geneId', pl.lit(1, pl.Int32).alias(GSP))
        .unique()
    )
    return (
        feature_matrix
        .join(positives.select('credibleSetId'), on='credibleSetId', how='semi')
        .join(positives, on=['credibleSetId', 'geneId'], how='left')
        .with_columns(pl.col(GSP).fill_null(0))
    )


def drop_plausible_negatives(labelled: pl.LazyFrame, plausible_effector_gene_list: pl.LazyFrame) -> pl.LazyFrame:
    """Drop a negative whose gene is a plausible effector for a disease of its credible set's study.

    Matched on the exact `diseaseId`, as in `label`. Positives are never dropped.
    """
    negatives = labelled.filter(pl.col(GSP) == 0).select(
        'credibleSetId', 'geneId', pl.col('diseaseIds').alias('diseaseId')
    )
    plausible_negatives = (
        explode(negatives, 'diseaseId')
        .join(
            plausible_effector_gene_list.select('diseaseId', pl.col('targetId').alias('geneId')),
            on=['diseaseId', 'geneId'],
            how='semi',
        )
        .select('credibleSetId', 'geneId', pl.lit(0, pl.Int32).alias(GSP))
        .unique()
    )
    return labelled.join(plausible_negatives, on=['credibleSetId', 'geneId', GSP], how='anti')


def cap_positives_per_locus(labelled: pl.LazyFrame, max_gsp_per_locus: int) -> pl.LazyFrame:
    """Keep only the credible sets with between one and `max_gsp_per_locus` positives."""
    return labelled.filter(pl.col(GSP).sum().over('credibleSetId').is_between(1, max_gsp_per_locus))


def high_confidence_interactions(interaction: pl.LazyFrame, source_database: str, min_score: float) -> pl.LazyFrame:
    """The `targetA`, `targetB` pairs of one source scoring at least `min_score`."""
    return (
        without_enums(interaction.select('sourceDatabase', 'targetA', 'targetB', 'scoring'))
        .filter((pl.col('sourceDatabase') == source_database) & (pl.col('scoring') >= min_score))
        .select('targetA', 'targetB')
    )


def drop_interacting_negatives(labelled: pl.LazyFrame, interactions: pl.LazyFrame) -> pl.LazyFrame:
    """Drop a negative when a positive of its credible set is `targetA` and the negative `targetB`.

    Pairs are used as stored, in one direction, as in gentropy.
    """
    partners = (
        labelled
        .filter(pl.col(GSP) == 1)
        .select('credibleSetId', 'geneId')
        .join(interactions, left_on='geneId', right_on='targetA', how='inner')
        .select('credibleSetId', pl.col('targetB').alias('geneId'), pl.lit(0, pl.Int32).alias(GSP))
    )
    return labelled.join(partners, on=['credibleSetId', 'geneId', GSP], how='anti')


def _profile_field(name: str, *, rounded: bool) -> pl.Expr:
    """One field of a positive's profile; `-0.0` and `0.0` compare equal, as in spark's grouping."""
    value = pl.col(name).cast(pl.Float64)
    if rounded:
        # spark rounds a float through its double value; two-decimal doubles stay distinct as floats
        value = round_half_up(value, 2)
    return (value + 0.0).alias(name)


def deduplicate(labelled: pl.LazyFrame) -> pl.LazyFrame:
    """Keep one credible set per identical positive profile.

    A profile is the credible set's sorted diseases and the multiset of its positives' gene,
    sentinel variant and features, colocalisation rounded to 2 decimals. Of the credible sets
    sharing a profile, the smallest `credibleSetId` is kept.
    """
    fields = ['geneId', 'variantId', *DEDUP_FEATURES, *DEDUP_ROUNDED_FEATURES]
    positives = (
        labelled
        .filter(pl.col(GSP) == 1)
        .select(
            'credibleSetId',
            'diseaseIds',
            'geneId',
            'variantId',
            *[_profile_field(name, rounded=False) for name in DEDUP_FEATURES],
            *[_profile_field(name, rounded=True) for name in DEDUP_ROUNDED_FEATURES],
        )
        # a canonical order of the positives within each credible set, so equal multisets give equal lists
        .sort(['credibleSetId', *fields], nulls_last=True)
    )
    kept = (
        positives
        .group_by('credibleSetId', maintain_order=True)
        .agg(
            pl.col('diseaseIds').first().list.sort(nulls_last=True),
            pl.struct(fields).alias('profile'),
        )
        .group_by('diseaseIds', 'profile')
        .agg(pl.col('credibleSetId').min())
    )
    return labelled.join(kept.select('credibleSetId'), on='credibleSetId', how='semi')


def build(
    feature_matrix: pl.LazyFrame,
    credible_set: pl.LazyFrame,
    study: pl.LazyFrame,
    effector_gene_list: pl.LazyFrame,
    interaction: pl.LazyFrame | None,
    settings: dict[str, Any],
    plausible_effector_gene_list: pl.LazyFrame | None = None,
) -> pl.LazyFrame:
    """Label the feature matrix from the effector gene list and clean the labels.

    Args:
        feature_matrix: the L2G feature matrix.
        credible_set: credible sets, carrying the REPLICATED flag.
        study: studies.
        effector_gene_list: the output of `effector_gene_list`.
        interaction: the interaction dataset, or None to skip the interaction filter.
        settings: see `training_set`.
        plausible_effector_gene_list: the plausible effector gene list, or None to skip its filter.

    Returns:
        LazyFrame of `training_set_schema`, sorted on `credibleSetId`, `geneId`.
    """
    max_gsp = int(settings.get('max_gsp_per_locus', 2))
    keyed = feature_matrix.join(
        loci(credible_set, study, replicated_only=_flag(settings, 'apply_replication_filter')),
        on='credibleSetId',
        how='inner',
    )

    labelled = label(keyed, effector_gene_list)
    if plausible_effector_gene_list is not None:
        labelled = drop_plausible_negatives(labelled, plausible_effector_gene_list)
    # counted on the raw labels, before the filters below remove any positive
    labelled = cap_positives_per_locus(labelled, max_gsp)
    if interaction is not None:
        interactions = high_confidence_interactions(
            interaction,
            settings.get('interaction_source', 'string'),
            float(settings.get('interaction_score_threshold', 0.75)),
        )
        labelled = drop_interacting_negatives(labelled, interactions)
    if _flag(settings, 'apply_distance_filter'):
        labelled = labelled.filter(~((pl.col(GSP) == 1) & (pl.col('distanceSentinelFootprint') == 0)))
    if _flag(settings, 'protein_coding_only'):
        labelled = labelled.filter(pl.col('isProteinCoding') == 1)
    # the filters above can leave a credible set without a positive
    labelled = cap_positives_per_locus(labelled, max_gsp)
    if _flag(settings, 'apply_deduplication'):
        labelled = deduplicate(labelled)

    return (
        labelled
        .select(
            'credibleSetId',
            'variantId',
            'studyId',
            'geneId',
            pl.when(pl.col(GSP) == 1).then(pl.lit(POSITIVE)).otherwise(pl.lit(NEGATIVE)).alias('goldStandardSet'),
        )
        .cast(training_set_schema)
        .sort('credibleSetId', 'geneId')
    )


def training_set(
    source: dict[str, str],
    destination: str,
    settings: dict[str, Any],
    config: Config,
) -> None:
    """Build the L2G training set and write it.

    Args:
        source: keys `feature_matrix`, `credible_set`, `study`, `effector_gene_list`, and optionally
            `interaction` and `plausible_effector_gene_list` (without one, its filter is skipped).
        destination: the training set.
        settings: all optional, with gentropy's defaults: `apply_replication_filter` (true),
            `max_gsp_per_locus` (2), `interaction_source` ('string'), `interaction_score_threshold`
            (0.75), `apply_distance_filter` (true), `protein_coding_only` (true),
            `apply_deduplication` (true).
        config: otter config; unused, accepted for interface compatibility.
    """
    interaction = scan_dataset(source['interaction']) if source.get('interaction') else None
    plausible = source.get('plausible_effector_gene_list')
    rows = build(
        scan_dataset(source['feature_matrix']),
        scan_dataset(source['credible_set']),
        scan_dataset(source['study']),
        scan_dataset(source['effector_gene_list']),
        interaction,
        settings,
        scan_dataset(plausible) if plausible else None,
    ).collect()
    counts = rows['goldStandardSet'].value_counts().rows()
    logger.info(f'training set: {rows.height} rows, {rows["credibleSetId"].n_unique()} credible sets, {counts}')
    write_dataset(rows, destination)
