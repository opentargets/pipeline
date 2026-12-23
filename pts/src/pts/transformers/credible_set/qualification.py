"""The QUALIFIED rules: GWAS sets fit for analysis, after the manuscript's qualified studies and CSs.

A GWAS set is QUALIFIED_QUANTITATIVE_TRAIT or QUALIFIED_CASE_CONTROL, after its study design,
when every condition is known and holds:

- its study is qualified: a QUANTITATIVE_TRAIT_STUDY_DESIGN, with N its `nSamples`, or a
  CASE_CONTROL_STUDY_DESIGN without LOW_PREVALENCE, with N its `nCases`;
- its lead variant has an expected minor allele count `2 * MAF * N` of at least
  `MIN_EXPECTED_MAC`, with the MAF from the lead's `effectAlleleFrequency`;
- its lead variant has a rescaled effect size `rescaledAbsBeta` of at most `MAX_RESCALED_ABS_BETA`.

A set whose lead lacks a frequency or a rescaled effect is not qualified.
"""

from __future__ import annotations

import polars as pl

from pts.transformers.credible_set.flags import CredibleSetFlag
from pts.transformers.study import QualityFlag as StudyQualityFlag
from pts.transformers.utils.quality_flags import flag_matching_ids

MIN_EXPECTED_MAC = 20
"""The smallest expected minor allele count of the lead variant of a qualified set."""


MAX_RESCALED_ABS_BETA = 3
"""The largest rescaled effect size of the lead variant of a qualified set."""


def flag_qualified_sets(
    credible_set: pl.LazyFrame, credible_set_variant: pl.LazyFrame, study: pl.LazyFrame
) -> pl.LazyFrame:
    """Flag the qualified GWAS sets after their study design, keeping the rows and their order.

    Examples:
        >>> credible_set = pl.LazyFrame({
        ...     'id': ['a', 'b', 'c', 'd', 'e', 'f'],
        ...     'studyId': ['disease', 'disease', 'disease', 'measurement', 'low fraction', 'qtl'],
        ...     'studyType': ['gwas', 'gwas', 'gwas', 'gwas', 'gwas', 'eqtl'],
        ...     'leadVariantId': ['v', 'rare', 'large', 'rare', 'v', 'v'],
        ...     'qualityControls': [[]] * 6,
        ... })
        >>> credible_set_variant = pl.LazyFrame({
        ...     'credibleSetId': ['a', 'b', 'c', 'd', 'e', 'f'],
        ...     'variantId': ['v', 'rare', 'large', 'rare', 'v', 'v'],
        ...     'effectAlleleFrequency': [0.6, 0.001, 0.2, 0.001, 0.6, 0.6],
        ...     'rescaledAbsBeta': [0.1, 0.1, 3.5, 0.1, 0.1, 0.1],
        ... })
        >>> case_control = StudyQualityFlag.CASE_CONTROL_STUDY_DESIGN.value
        >>> quantitative = StudyQualityFlag.QUANTITATIVE_TRAIT_STUDY_DESIGN.value
        >>> low_fraction = StudyQualityFlag.LOW_PREVALENCE.value
        >>> study = pl.LazyFrame({
        ...     'studyId': ['disease', 'measurement', 'low fraction', 'qtl'],
        ...     'nCases': [5_000, None, 100, None],
        ...     'nSamples': [50_000, 50_000, 200_000, 100],
        ...     'qualityControls': [[case_control], [quantitative], [case_control, low_fraction], [quantitative]],
        ... })
        >>> flagged = flag_qualified_sets(credible_set, credible_set_variant, study).collect()
        >>> for set_id, flags in flagged.select('id', 'qualityControls').rows():
        ...     print(set_id, [CredibleSetFlag(flag).name for flag in flags])
        a ['QUALIFIED_CASE_CONTROL']
        b []
        c []
        d ['QUALIFIED_QUANTITATIVE_TRAIT']
        e []
        f []
    """
    design = pl.col('qualityControls')
    quantitative = design.list.contains(StudyQualityFlag.QUANTITATIVE_TRAIT_STUDY_DESIGN.value)
    case_control = design.list.contains(StudyQualityFlag.CASE_CONTROL_STUDY_DESIGN.value) & ~design.list.contains(
        StudyQualityFlag.LOW_PREVALENCE.value
    )
    qualified_study = study.select(
        'studyId',
        quantitative.alias('_quantitative'),
        pl
        .when(quantitative)
        .then(pl.col('nSamples'))
        .when(case_control)
        .then(pl.col('nCases'))
        .cast(pl.Float64)
        .alias('_n'),
    )
    lead = credible_set_variant.select(
        pl.col('credibleSetId').alias('id'),
        pl.col('variantId').alias('leadVariantId'),
        pl.col('effectAlleleFrequency').cast(pl.Float64).alias('_eaf'),
        pl.col('rescaledAbsBeta').cast(pl.Float64).alias('_beta'),
    )
    maf = pl.min_horizontal(pl.col('_eaf'), 1 - pl.col('_eaf'))
    qualified = (
        credible_set
        .filter(pl.col('studyType') == 'gwas')
        .select('id', 'studyId', 'leadVariantId')
        .join(lead, on=['id', 'leadVariantId'])
        .join(qualified_study, on='studyId')
        .filter(
            ((2 * maf * pl.col('_n') >= MIN_EXPECTED_MAC) & (pl.col('_beta') <= MAX_RESCALED_ABS_BETA)).fill_null(False)
        )
        .select('id', '_quantitative')
        .unique()
        .cache()
    )
    return credible_set.pipe(
        flag_matching_ids,
        'id',
        qualified.filter(pl.col('_quantitative')).select('id'),
        CredibleSetFlag.QUALIFIED_QUANTITATIVE_TRAIT,
    ).pipe(
        flag_matching_ids,
        'id',
        qualified.filter(~pl.col('_quantitative')).select('id'),
        CredibleSetFlag.QUALIFIED_CASE_CONTROL,
    )
