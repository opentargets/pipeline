"""Study validation and annotation."""

from enum import StrEnum
from typing import Any, get_args

import polars as pl
from loguru import logger
from ot_datamodels.outputs.study import Study
from ot_datamodels.vocabularies import StudyType
from otter.config.model import Config
from pydantic import BaseModel, ConfigDict, Field, field_validator

from pts.schemas.dataset.conform import conform
from pts.schemas.study import study_schema, superseded_studies_schema
from pts.task_outputs import writes
from pts.transformers.disease.coalescing import MEASUREMENT
from pts.transformers.evidence.utils.luts import build_disease_lut
from pts.transformers.utils.dataset import scan_dataset, sink_dataset
from pts.transformers.utils.quality_flags import flag_rows, resolve_flag_names, valid_rows


class QualityFlag(StrEnum):
    """Quality control flags recorded on studies."""

    UNRESOLVED_TARGET = 'Target/gene identifier could not match to reference'
    UNRESOLVED_DISEASE = 'No valid disease identifier found'
    UNKNOWN_STUDY_TYPE = 'This type of study is not supported'
    UNKNOWN_BIOSAMPLE = 'Biosample identifier was not found in the reference'
    DUPLICATED_STUDY = 'The identifier of this study is not unique'
    SUMSTATS_NOT_AVAILABLE = 'Harmonized summary statistics are not available or empty'
    NO_OT_CURATION = 'GWAS Catalog study has not been curated by Open Targets'
    FAILED_MEAN_BETA_CHECK = 'The mean beta QC check value is not within the expected range'
    FAILED_PZ_CHECK = 'The PZ QC check values are not within the expected range'
    FAILED_GC_LAMBDA_CHECK = 'The GC lambda value is not within the expected range'
    SMALL_NUMBER_OF_SNPS = 'The number of SNPs in the study is below the expected threshold'
    CASE_CASE_STUDY_DESIGN = 'Case-case study design'
    DEPRECATED_PROJECT = 'Deprecated project'
    INVALID_SAMPLE_SIZE = 'Sample size is null or equal to zero'
    CASE_CONTROL_STUDY_DESIGN = 'Disease study has positive nCases and nControls that sum to nSamples'
    CASE_CONTROL_SUM_NEQ_SAMPLE_SIZE = 'Study has non empty or zero nCases, nControls & nSamples with non matching sum'
    ONE_ONLY_CASE_OR_CONTROL = 'Study has only cases or only controls'
    QUANTITATIVE_TRAIT_STUDY_DESIGN = 'Quantitative trait study has a positive nSamples'
    LOW_PREVALENCE = 'Study has min(nCases / nSamples, 1 - nCases / nSamples) of at most 0.001'
    SUPERSEDED_STUDY = 'Study superseded by another study'


MAX_LOW_PREVALENCE = 0.001
"""The largest `min(prevalence, 1 - prevalence)` of a study with LOW_PREVALENCE, the prevalence `nCases / nSamples`."""


QUANTITATIVE_AREAS = (MEASUREMENT, 'EFO_0000651', 'GO_0008150', 'EFO_0002571')
"""Measurement, phenotype, biological process and medical procedure: the therapeutic areas of quantitative traits."""


class StudySource(BaseModel):
    """Input dataset paths for study validation."""

    model_config = ConfigDict(extra='forbid')

    study: list[str]
    target: str
    disease: str
    biosample: str
    heritability: str
    superseded_studies: str | None = None


class StudyDestination(BaseModel):
    """Output dataset paths for accepted and excluded studies."""

    model_config = ConfigDict(extra='forbid')

    output: str
    excluded: str


class StudySettings(BaseModel):
    """Settings for study validation."""

    model_config = ConfigDict(extra='forbid')

    invalid_qc_reasons: list[QualityFlag] = Field(default_factory=list)
    """QC reason names that cause a study to be excluded."""
    deprecated_project_ids: list[str] = Field(default_factory=list)
    """Project IDs that should be flagged as deprecated."""

    @field_validator('invalid_qc_reasons', mode='before')
    @classmethod
    def resolve_qc_names(cls, value: Any) -> Any:
        """Resolve configured enum names before validating the QC flags."""
        return resolve_flag_names(QualityFlag, value)


def sort_study_collections(studies: pl.LazyFrame) -> pl.LazyFrame:
    """Canonicalize list order without changing nulls, values, or multiplicities."""
    return studies.with_columns(
        pl.col(name).list.sort() for name, dtype in studies.collect_schema().items() if isinstance(dtype, pl.List)
    )


def strip_pubmed_ids(studies: pl.LazyFrame) -> pl.LazyFrame:
    """Strip whitespace from `pubmedId`; an empty ID becomes null."""
    pubmed_id = pl.col('pubmedId').str.strip_chars()
    return studies.with_columns(pl.when(pubmed_id != '').then(pubmed_id).alias('pubmedId'))


def record_key(columns: list[str]) -> pl.Expr:
    """The canonical content of a study record: `columns` in name order, encoded as JSON.

    Ranking records by it makes a choice between them independent of file and row order.
    """
    return pl.struct(sorted(columns)).struct.json_encode()


def validate_duplicated_studies(studies: pl.LazyFrame, invalid_qc_reasons: list[QualityFlag]) -> pl.LazyFrame:
    """Keep one record of each study ID that several records hold, and flag the others.

    The kept record is the first valid one by `record_key`, or the first by `record_key` when none is
    valid. List columns are put in canonical order first, and `qualityControls` is left out of the key.
    """
    logger.info('Validating study ID uniqueness')
    studies = studies.pipe(sort_study_collections)
    invalid = (
        pl
        .col('qualityControls')
        .list.eval(pl.element().is_in([reason.value for reason in invalid_qc_reasons]))
        .list.any()
        .fill_null(False)
    )
    content = record_key([name for name in studies.collect_schema().names() if name != 'qualityControls'])
    later = pl.struct(invalid, content).rank('ordinal').over('studyId') > 1
    return flag_rows(studies, later, QualityFlag.DUPLICATED_STUDY)


def validate_study_type(studies: pl.LazyFrame) -> pl.LazyFrame:
    """Flag study types that are not one of `StudyType`, the gentropy study types."""
    logger.info('Validating study types')
    supported = pl.col('studyType').is_in(get_args(StudyType))
    return flag_rows(studies, ~supported.fill_null(False), QualityFlag.UNKNOWN_STUDY_TYPE)


def validate_project_id(studies: pl.LazyFrame, deprecated_project_ids: list[str]) -> pl.LazyFrame:
    """Flag studies from deprecated projects."""
    logger.info('Validating deprecated project IDs')
    if not deprecated_project_ids:
        return studies
    return flag_rows(studies, pl.col('projectId').is_in(deprecated_project_ids), QualityFlag.DEPRECATED_PROJECT)


def validate_target(studies: pl.LazyFrame, target: pl.LazyFrame) -> pl.LazyFrame:
    """Flag non-GWAS studies whose gene identifier is absent from the target index."""
    logger.info('Validating study targets')
    lookup = target.select(pl.col('id').alias('geneId'), pl.lit(True).alias('_target_found'))
    return flag_rows(
        studies.join(lookup, on='geneId', how='left'),
        (pl.col('studyType') != 'gwas') & pl.col('_target_found').is_null(),
        QualityFlag.UNRESOLVED_TARGET,
    ).drop('_target_found')


def validate_disease(studies: pl.LazyFrame, disease_map: pl.LazyFrame) -> pl.LazyFrame:
    """Resolve foreground and background diseases and flag unresolved GWAS studies."""
    logger.info('Normalizing and validating study diseases')
    # Some sources (gentropy v4 study index) already carry these columns; replace them, or the
    # joins below would add `*_right` columns and leave the source values in place.
    studies = studies.drop('diseaseIds', 'backgroundDiseaseIds', strict=False)
    result = studies
    for source, destination in [
        ('traitFromSourceMappedIds', 'diseaseIds'),
        ('backgroundTraitFromSourceMappedIds', 'backgroundDiseaseIds'),
    ]:
        mapped = (
            studies
            .filter(pl.col(source).list.len() > 0)
            .select('studyId', pl.col(source).alias('efo'))
            .explode('efo')
            .join(disease_map, on='efo', how='left')
            .group_by('studyId')
            .agg(pl.col('diseaseId').drop_nulls().unique().sort().alias(destination))
        )
        result = result.join(mapped, on='studyId', how='left').with_columns(pl.col(destination).fill_null([]))
    return flag_rows(
        result,
        (pl.col('studyType') == 'gwas') & (pl.col('diseaseIds').list.len() == 0),
        QualityFlag.UNRESOLVED_DISEASE,
    )


def validate_biosample(studies: pl.LazyFrame, biosample: pl.LazyFrame) -> pl.LazyFrame:
    """Resolve source biosample IDs and flag unmatched non-GWAS studies."""
    logger.info('Validating study biosamples')
    # Replace a source `biosampleId` (gentropy v4 study index) with the resolved one.
    studies = studies.drop('biosampleId', strict=False)
    lookup = biosample.select(
        pl.col('biosampleId').alias('biosampleFromSourceId'),
        'biosampleId',
        pl.lit(True).alias('_biosample_found'),
    )
    return flag_rows(
        studies.join(lookup, on='biosampleFromSourceId', how='left'),
        (pl.col('studyType') != 'gwas') & pl.col('_biosample_found').is_null(),
        QualityFlag.UNKNOWN_BIOSAMPLE,
    ).drop('_biosample_found')


def validate_analysis_flags(studies: pl.LazyFrame) -> pl.LazyFrame:
    """Flag studies curated as case-case designs; a missing list of analysis flags becomes empty."""
    logger.info('Validating study analysis flags')
    return flag_rows(
        studies.with_columns(pl.col('analysisFlags').fill_null([])),
        pl.col('analysisFlags').list.contains('Case-case study'),
        QualityFlag.CASE_CASE_STUDY_DESIGN,
    )


def validate_ccs(studies: pl.LazyFrame, disease: pl.LazyFrame) -> pl.LazyFrame:
    """Annotate sample validity, case-control or quantitative study designs, and the balance of cases.

    The design flags follow the trait as well as the counts. A `diseaseIds` term is quantitative
    when all its therapeutic areas are in `QUANTITATIVE_AREAS`, and a disease term when any is not;
    a term without areas, or absent from the disease index, is neither.

    - QUANTITATIVE_TRAIT_STUDY_DESIGN, with a positive `nSamples`: a QTL study, or a GWAS with only
      quantitative terms, whatever its case and control counts, as a trait can be measured in a
      case-control cohort; or a GWAS with both kinds of terms and no cases or no controls, such as
      a survival or age at onset measured in cases.
    - CASE_CONTROL_STUDY_DESIGN: a GWAS with a disease term, and positive cases and controls that
      sum to `nSamples`.

    The other flags describe the counts alone. LOW_PREVALENCE needs positive cases, controls and
    samples, and no more cases than samples.

    Examples:
        >>> disease = pl.LazyFrame({
        ...     'id': ['ibd', 'bmi', 't2d', 'survival'],
        ...     'therapeuticAreas': [['EFO_0000540'], [MEASUREMENT], ['EFO_0000651', 'MONDO_0005151'], [MEASUREMENT]],
        ... })
        >>> studies = pl.LazyFrame({
        ...     'studyId': ['ibd', 'ibd without counts', 'bmi', 'bmi in a cohort', 't2d', 'survival in cases', 'qtl'],
        ...     'studyType': ['gwas'] * 6 + ['eqtl'],
        ...     'diseaseIds': [['ibd'], ['ibd'], ['bmi'], ['bmi'], ['t2d'], ['ibd', 'survival'], []],
        ...     'nCases': [100, None, None, 100, 100, 100, None],
        ...     'nControls': [900, None, None, 900, 900, None, None],
        ...     'nSamples': [1_000, 1_000, 1_000, 1_000, 1_000, 100, 500],
        ...     'qualityControls': [[]] * 7,
        ... })
        >>> for study_id, flags in validate_ccs(studies, disease).select('studyId', 'qualityControls').collect().rows():
        ...     print(f'{study_id}: {[QualityFlag(flag).name for flag in flags if flag.endswith("nSamples")]}')
        ibd: ['CASE_CONTROL_STUDY_DESIGN']
        ibd without counts: []
        bmi: ['QUANTITATIVE_TRAIT_STUDY_DESIGN']
        bmi in a cohort: ['QUANTITATIVE_TRAIT_STUDY_DESIGN']
        t2d: ['CASE_CONTROL_STUDY_DESIGN']
        survival in cases: ['QUANTITATIVE_TRAIT_STUDY_DESIGN']
        qtl: ['QUANTITATIVE_TRAIT_STUDY_DESIGN']
    """
    logger.info('Validating case, control and sample counts')
    term_kind = disease.select(
        'id',
        pl.col('therapeuticAreas').list.eval(~pl.element().is_in(QUANTITATIVE_AREAS)).list.any().alias('_disease'),
        pl.col('therapeuticAreas').list.len().gt(0).alias('_any_area'),
    ).select('id', '_disease', (pl.col('_any_area') & ~pl.col('_disease')).alias('_quantitative'))
    gwas_kind = (
        studies
        .filter(pl.col('studyType') == 'gwas')
        .select('studyId', pl.col('diseaseIds').alias('id'))
        .explode('id')
        .join(term_kind, on='id')
        .group_by('studyId')
        .agg(pl.col('_quantitative').any(), pl.col('_disease').any())
    )
    studies = studies.join(gwas_kind, on='studyId', how='left', maintain_order='left')
    cases, controls, samples = pl.col('nCases'), pl.col('nControls'), pl.col('nSamples')
    positive_cases = cases > 0
    positive_controls = controls > 0
    positive_samples = samples > 0
    empty_cases = cases.is_null() | (cases == 0)
    empty_controls = controls.is_null() | (controls == 0)
    both = positive_cases & positive_controls & positive_samples
    matching = cases + controls == samples
    # min(prevalence, 1 - prevalence), with no rounding error in 1 - prevalence
    low_prevalence = pl.min_horizontal(cases, samples - cases) / samples <= MAX_LOW_PREVALENCE
    quantitative_term, disease_term = pl.col('_quantitative').fill_null(False), pl.col('_disease').fill_null(False)
    quantitative = (
        (pl.col('studyType') != 'gwas').fill_null(False)
        | (quantitative_term & ~disease_term)
        | (quantitative_term & disease_term & (empty_cases | empty_controls))
    )
    for condition, flag in [
        (disease_term & both & matching, QualityFlag.CASE_CONTROL_STUDY_DESIGN),
        (quantitative & positive_samples, QualityFlag.QUANTITATIVE_TRAIT_STUDY_DESIGN),
        (samples.is_null() | (samples == 0), QualityFlag.INVALID_SAMPLE_SIZE),
        (both & ~matching, QualityFlag.CASE_CONTROL_SUM_NEQ_SAMPLE_SIZE),
        (
            ((positive_cases & empty_controls) | (empty_cases & positive_controls)) & positive_samples,
            QualityFlag.ONE_ONLY_CASE_OR_CONTROL,
        ),
        (both & (cases <= samples) & low_prevalence, QualityFlag.LOW_PREVALENCE),
    ]:
        studies = flag_rows(studies, condition, flag)
    return studies.drop('_quantitative', '_disease')


def collect_heritability(studies: pl.LazyFrame, heritability: pl.LazyFrame) -> pl.LazyFrame:
    """Append successful LDSC estimates to existing summary-statistic QC values."""
    logger.info('Annotating studies with successful LDSC estimates')
    fields = {
        'h2': 'LDSC_SNP-h2',
        'h2_se': 'LDSC_SNP-h2_se',
        'intercept': 'LDSC_intercept',
        'intercept_se': 'LDSC_intercept_se',
        'mean_chisq': 'LDSC_mean_chisq',
        'lambda_gc': 'LDSC_gc_lambda',
    }
    # One estimate per study: several successful LDSC runs for a study would otherwise
    # duplicate the study in the join (Gentropy joins them all). Keep one, deterministically.
    successful = (
        heritability
        .filter(pl.col('runStatus') == 'success')
        .sort(['studyId', *fields], nulls_last=True)
        .unique('studyId', keep='first', maintain_order=True)
    )
    annotations = successful.select(
        'studyId',
        pl.concat_list([
            pl.struct(
                pl.lit(label).alias('QCCheckName'),
                pl.col(field).cast(pl.Float32, strict=False).alias('QCCheckValue'),
            )
            for field, label in fields.items()
        ]).alias('_ldsc_qc'),
    )
    return (
        studies
        .join(annotations, on='studyId', how='left')
        .with_columns(
            pl
            .when(pl.col('_ldsc_qc').is_not_null())
            .then(pl.concat_list(pl.col('sumstatQCValues').fill_null([]), pl.col('_ldsc_qc')))
            .otherwise(pl.col('sumstatQCValues'))
            .alias('sumstatQCValues')
        )
        .drop('_ldsc_qc')
    )


def read_superseded_studies(path: str) -> dict[str, str]:
    """Read the curation file of superseded studies into a map from each study to the study superseding it.

    Raises:
        ValueError: when a row lacks either study, or a study is listed more than once.
    """
    rows = scan_dataset(path, format='tsv', schema=superseded_studies_schema, has_header=True).collect()
    if rows.select(pl.any_horizontal(pl.all().is_null() | (pl.all().str.strip_chars() == '')).any()).item():
        msg = f'superseded studies in {path} must name both studies on every row'
        raise ValueError(msg)
    if repeated := rows.filter(pl.col('studyId').is_duplicated())['studyId'].unique().sort().to_list():
        msg = f'superseded studies in {path} list these studies more than once: {repeated}'
        raise ValueError(msg)
    return dict(rows.iter_rows())


def validate_superseded_studies(
    studies: pl.DataFrame,
    superseded_studies: dict[str, str],
    invalid_qc_reasons: list[QualityFlag],
) -> pl.DataFrame:
    """Flag each superseded study whose replacement is present and valid.

    A superseded study absent from `studies` is skipped, and an info message names it. One whose
    replacement is absent or carries an invalidating flag is kept, and a warning names it. Only the
    kept record of each study, the one without `DUPLICATED_STUDY`, is read.

    Raises:
        ValueError: when a study ID has several records without `DUPLICATED_STUDY`.
    """
    logger.info('Validating superseded studies')
    invalidating = {reason.value for reason in invalid_qc_reasons}
    qc = pl.col('qualityControls').fill_null([])
    records = studies.filter(~qc.list.contains(QualityFlag.DUPLICATED_STUDY.value))
    if repeated := records.filter(pl.col('studyId').is_duplicated())['studyId'].unique().sort().to_list():
        msg = f'these studies have several records without {QualityFlag.DUPLICATED_STUDY.name}: {repeated}'
        raise ValueError(msg)
    # {'pgc_adhd_2010_eur': ['CASE_CONTROL_SUM_NEQ_SAMPLE_SIZE', 'SMALL_NUMBER_OF_SNPS'], 'GCST006803': []}
    study_qc = dict(zip(records['studyId'], records.select(qc)['qualityControls'].to_list(), strict=True))
    superseded, kept, absent = [], [], []
    for study_id, replacement in superseded_studies.items():
        if study_id not in study_qc:
            absent.append(study_id)
        elif replacement not in study_qc:
            kept.append(f'{study_id} -> {replacement} (absent)')
        elif failing := sorted(QualityFlag(flag).name for flag in invalidating.intersection(study_qc[replacement])):
            kept.append(f'{study_id} -> {replacement} ({", ".join(failing)})')
        else:
            superseded.append(study_id)
    if absent:
        logger.info('Skipping {} superseded studies absent from the run: {}', len(absent), ', '.join(absent))
    if kept:
        logger.warning('Keeping {} studies without a valid replacement: {}', len(kept), '; '.join(kept))
    return flag_rows(studies, pl.col('studyId').is_in(superseded), QualityFlag.SUPERSEDED_STUDY)


@writes(output=Study)
def study(
    source: dict[str, str | list[str]],
    destination: dict[str, str],
    settings: dict[str, Any],
    config: Config,
) -> None:
    """Validate and annotate studies, separating accepted and excluded records.

    Args:
        source: Study input paths under `study`, plus `target`, `disease`, and
            `biosample` lookup paths, the `heritability` path and, optionally, the
            curation file of `superseded_studies`.
        destination: Dataset paths under `output` and `excluded`.
        settings: QC reason names under `invalid_qc_reasons` and project IDs
            under `deprecated_project_ids`.
        config: Pipeline configuration.
    """
    sources = StudySource.model_validate(source)
    destinations = StudyDestination.model_validate(destination)
    options = StudySettings.model_validate(settings)
    target = scan_dataset(sources.target)
    biosample = scan_dataset(sources.biosample)
    disease = build_disease_lut(sources.disease).lazy().rename({'diseaseFromSourceMappedId': 'efo'})
    therapeutic_area = scan_dataset(sources.disease).select('id', 'therapeuticAreas')
    heritability = scan_dataset(sources.heritability)
    superseded = read_superseded_studies(sources.superseded_studies) if sources.superseded_studies else {}
    validated = (
        pl
        .concat([scan_dataset(path) for path in sources.study], how='diagonal_relaxed')
        .pipe(strip_pubmed_ids)
        .pipe(validate_study_type)
        .pipe(validate_project_id, options.deprecated_project_ids)
        .pipe(validate_target, target)
        .pipe(validate_disease, disease)
        .pipe(validate_biosample, biosample)
        .pipe(validate_analysis_flags)
        .pipe(validate_ccs, therapeutic_area)
        .pipe(collect_heritability, heritability)
        # Last, so a valid record is kept over an invalid one; it also sorts list columns.
        .pipe(validate_duplicated_studies, options.invalid_qc_reasons)
        .select(study_schema.names())
        # Sources carry different subsets of columns; check the result against the schema,
        # which also restores its struct field order.
        .match_to_schema(study_schema)
        .collect()
        .pipe(validate_superseded_studies, superseded, options.invalid_qc_reasons)
    )
    # Validate once, then write both outputs from the same frame.
    result = valid_rows(validated.lazy(), options.invalid_qc_reasons)
    logger.info('Writing accepted studies to {} and excluded studies to {}', destinations.output, destinations.excluded)
    pl.collect_all([
        sink_dataset(conform(result.valid, Study), destinations.output),
        sink_dataset(result.invalid, destinations.excluded),
    ])
