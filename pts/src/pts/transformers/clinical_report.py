"""Clinical report dataset generation."""

import datetime as dt
from enum import StrEnum
from typing import Any

import polars as pl
from loguru import logger
from ot_datamodels.outputs.clinical_report import ClinicalReport as ClinicalReportOutput
from otter.config.model import Config

from pts.postgres import read_dump_tables
from pts.schemas.dataset.conform import conform
from pts.task_outputs import writes
from pts.transformers.clinical_mira import (
    ClinicalProvider,
    ClinicalReport,
    ClinicalReportType,
    ClinicalSource,
    ClinicalStageCategory,
    extract_aact_clinical_report,
    extract_chembl_clinical_report,
    extract_drug_warning_clinical_report,
    filter_df,
    map_entities,
    union_dfs,
)
from pts.transformers.clinical_mira.indication_corrections import (
    apply_indication_corrections,
    read_indication_corrections,
)
from pts.transformers.clinical_mira.mapping import require_staged
from pts.transformers.clinical_mira.mining import mining_reports, read_mining_inputs, staged_lookup
from pts.transformers.clinical_mira.providers.aact import read_aact_tables
from pts.transformers.clinical_mira.providers.drugs_at_fda import extract_clinical_report as extract_fda_clinical_report
from pts.transformers.clinical_mira.providers.drugs_at_fda import read_applications as read_fda_applications
from pts.transformers.clinical_mira.staged_outputs import DISEASE_ENTITIES, DRUG_ENTITIES, EXTRACTION_V2, STOP_REASONS
from pts.transformers.clinical_mira.trial_links import report_entities_frame
from pts.transformers.clinical_mira.ttd_curation import apply_ttd_curation, known_disease_ids, read_ttd_curation
from pts.transformers.ontoma_lut.build import DISEASE_COLUMNS, DRUG_COLUMNS
from pts.transformers.utils import OBSOLETE_ID_COLUMNS, obsolete_id_map, resolve_obsolete_ids
from pts.transformers.utils.dataset import scan_dataset, write_dataset
from pts.transformers.utils.disease_mapping import read_entity_lut, resolve_disease_id
from pts.transformers.utils.quality_flags import flag_rows

CHEMBL_SCHEMA_NAME = 'public'

MIN_LINK_CONFIDENCE = 0.8
"""Default lowest confidence of an extracted drug-indication link a trial report takes."""

MAX_YEARS_TO_START = 2
"""A trial starting more calendar years than this after the current one has a placeholder start date."""

CHEMBL_TABLES = {
    'drug_indication': ['drugind_id', 'molregno', 'max_phase_for_ind', 'efo_id', 'efo_term'],
    'indication_refs': ['drugind_id', 'ref_type', 'ref_id', 'ref_url'],
    'molecule_dictionary': ['molregno', 'chembl_id', 'pref_name'],
    'drug_warning': [
        'warning_id',
        'molregno',
        'warning_type',
        'warning_year',
        'warning_country',
        'warning_class',
        'efo_id',
        'efo_term',
        'efo_id_for_warning_class',
    ],
    'warning_refs': ['warning_id', 'ref_type', 'ref_id', 'ref_url'],
}

CHEMBL_ORDER_BY = {
    'indication_refs': ['drugind_id', 'ref_type', 'ref_id', 'ref_url'],
    'warning_refs': ['warning_id', 'ref_type', 'ref_id', 'ref_url'],
}
"""Reads collected into published arrays, ordered by their whole projection."""

OUTPUT_COLUMNS = (
    'id',
    'clinicalStage',
    'origin',
    'type',
    'source',
    'provider',
    'drugs',
    'countries',
    'trialDescription',
    'phaseFromSource',
    'trialOfficialTitle',
    'trialSponsor',
    'diseases',
    'trialLiterature',
    'sideEffects',
    'trialPhase',
    'trialWhyStopped',
    'trialStudyType',
    'qualityControls',
    'trialPrimaryPurpose',
    'title',
    'trialNumberOfArms',
    'trialOverallStatus',
    'year',
    'trialStopReasonCategories',
    'url',
    'trialStartDate',
)
"""The columns of `output/clinical_report`, in their published order."""


class ClinicalReportFlags(StrEnum):
    PHASE_IV_NOT_APPROVED = 'PHASE_IV_NOT_APPROVED'
    UNVALIDATED_INDICATION = 'UNVALIDATED_INDICATION'
    INDIRECT_PRIMARY_PURPOSE = 'INDIRECT_PRIMARY_PURPOSE'
    OBSERVATIONAL_STUDY = 'OBSERVATIONAL_STUDY'
    NO_DISEASE = 'NO_DISEASE'
    NO_DRUGS = 'NO_DRUGS'
    SAFETY_REPORT = 'SAFETY_REPORT'


@writes(output=ClinicalReportOutput)
def clinical_report(
    source: dict[str, str],
    destination: dict[str, str],
    settings: dict[str, Any],
    config: Config,
) -> None:
    """Generate clinical report dataset from ChEMBL molecules and disease data.

    Args:
        source: Dictionary containing paths to input data
        destination: Dictionary containing paths to output data:
            - output: Path to write clinical reports (output/clinical_report)
        settings: Dictionary containing step variables:
            - min_link_confidence: lowest confidence of an extracted trial link taken (default 0.8)
        config: Config object, for the scratch space of the dump restores
    """
    logger.info(f'source paths: {source}')
    llm_extractions = EXTRACTION_V2.read(source['trial_extraction'])
    trial_entities = report_entities_frame(
        llm_extractions, float(settings.get('min_link_confidence', MIN_LINK_CONFIDENCE))
    )
    stop_reasons = STOP_REASONS.read({'aact_stop_reasons': source['aact_stop_reasons']})
    drug_entities = DRUG_ENTITIES.read(
        {
            'aact_drug_entities': source['aact_drug_entities'],
            'mining_drug_entities': source['mining_drug_entities'],
        },
        expect={'aact_drug_entities': {'extraction_tag': EXTRACTION_V2.release_tag()}},
    )
    disease_entities = DISEASE_ENTITIES.read({'mining_disease_entities': source['mining_disease_entities']})
    chembl_curation = scan_dataset(source['chembl_curation']).collect() if 'chembl_curation' in source else None
    ttd_downgrades, ttd_corrections = read_ttd_curation(source['ttd_stage_downgrades'], source['ttd_link_corrections'])
    chembl_corrections = read_indication_corrections(source['chembl_indication_corrections'])
    ema_corrections = read_indication_corrections(source['ema_indication_corrections'])
    fda_applications = read_fda_applications(source['drugs_at_fda'])

    logger.info(f'restoring chembl tables from {source["chembl"]}')
    chembl_tables = read_dump_tables(
        str(source['chembl']),
        CHEMBL_TABLES,
        schema_name=CHEMBL_SCHEMA_NAME,
        order_by=CHEMBL_ORDER_BY,
        scratch_root=config.work_path,
    )
    chembl_indication = chembl_tables['drug_indication']
    chembl_indication_references = chembl_tables['indication_refs']
    chembl_molecule_dictionary = chembl_tables['molecule_dictionary']
    chembl_drug_warning = chembl_tables['drug_warning']
    chembl_drug_warning_references = chembl_tables['warning_refs']

    logger.info(f'restoring aact tables from {source["aact"]}')
    aact_tables = read_aact_tables(
        str(source['aact']),
        ['studies', 'interventions', 'conditions', 'study_references', 'designs', 'brief_summaries', 'sponsors'],
        config.work_path,
    )
    aact_studies = aact_tables['studies']
    aact_interventions = aact_tables['interventions']
    aact_conditions = aact_tables['conditions']
    aact_study_references = aact_tables['study_references']
    aact_designs = aact_tables['designs']
    aact_summaries = aact_tables['brief_summaries']
    aact_lead_sponsors = aact_tables['sponsors'].filter(pl.col('lead_or_collaborator') == 'lead')

    molecule_index = scan_dataset(source['chembl_molecule']).select(DRUG_COLUMNS).collect()
    obsolete = obsolete_id_map(scan_dataset(source['chembl_molecule']).select(OBSOLETE_ID_COLUMNS))
    disease_index = scan_dataset(source['disease']).select(DISEASE_COLUMNS).collect()

    logger.info('extract clinical report')
    mining = staged_mining_reports(source, disease_entities)
    aact = extract_aact_clinical_report(
        studies=aact_studies,
        interventions=aact_interventions,
        conditions=aact_conditions,
        additional_metadata=[
            aact_study_references,
            aact_designs,
            aact_summaries,
            aact_lead_sponsors,
        ],
        aggregation_specs={
            'study_references': {
                'group_by': 'nct_id',
                'alias': 'literature',
                'struct': {'id': 'pmid', 'type': 'reference_type'},
                'agg': 'unique',
            },
            'sponsor': {
                'group_by': 'nct_id',
                'alias': 'sponsor',
                'struct': {
                    'agencyClass': 'agency_class',
                    'name': 'name',
                },
                'agg': 'first',
            },
        },
        trial_entities=trial_entities,
    )
    logger.info(f'attach stop reasons staged at {source["aact_stop_reasons"]}')
    aact = ClinicalReport(df=attach_stop_reasons(aact.df, stop_reasons))
    chembl_indication_report = extract_chembl_clinical_report(
        drug_indication=chembl_indication,
        molecule_dictionary=chembl_molecule_dictionary,
        indication_refs=chembl_indication_references,
    )
    chembl_indication_report = apply_indication_corrections(
        chembl_indication_report,
        chembl_corrections,
        disease_index=disease_index.select('id', 'obsoleteTerms'),
        provider=ClinicalProvider.CHEMBL.value,
    )
    chembl_drug_warning_report = extract_drug_warning_clinical_report(
        drug_warning=chembl_drug_warning,
        molecule_dictionary=chembl_molecule_dictionary,
        warning_refs=chembl_drug_warning_references,
    )

    reports = union_dfs([
        mining['pmda'].df,
        aact.df,
        # Remove ClinicalTrials reports from ChEMBL indications as they are already included in AACT
        chembl_indication_report.pipe(lambda self: ClinicalReport(filter_df(self.df, "source != 'ClinicalTrials'"))).df,
        chembl_drug_warning_report.df,
        mining['ttd'].df,
        mining['ema'].df,
        extract_fda_clinical_report(fda_applications, molecule_index).df,
    ])
    logger.info('reports generated. map entities...')
    mapping = {
        'disease_index': disease_index,
        'drug_index': molecule_index,
        'chembl_curation': chembl_curation,
        'drug_entities': drug_entities,
    }
    output = (
        map_report_entities(reports=reports, **mapping)
        .pipe(map_broader_diseases, trial_broader_terms(trial_entities), **mapping)
        .pipe(resolve_report_drugs, obsolete)
        .pipe(
            apply_ttd_curation,
            ttd_downgrades,
            resolve_obsolete_ids(ttd_corrections, ['drugId'], obsolete),
            drug_ids=molecule_index['id'],
            disease_ids=known_disease_ids(disease_index),
        )
        .pipe(
            apply_indication_corrections,
            ema_corrections,
            disease_index=disease_index.select('id', 'obsoleteTerms'),
            provider=ClinicalProvider.EMA.value,
        )
        .pipe(validate_disease, disease_index=disease_index.select('id', 'obsoleteTerms'))
        .pipe(
            resolve_side_effects,
            id_lut=read_entity_lut(str(source['ontoma_disease_id_lut'])),
            label_lut=read_entity_lut(str(source['ontoma_disease_label_lut'])),
        )
        .pipe(clear_placeholder_start_dates, this_year=dt.datetime.now(tz=dt.UTC).year)
        .pipe(create_title)
        .pipe(flag_null_diseases)
        .pipe(flag_null_drugs)
        .pipe(flag_safety_reports)
        .pipe(flag_phase_iv_not_approved)
        .pipe(
            flag_indirect_primary_purpose,
            llm_drug_intent=trial_drug_intents(llm_extractions),
        )
        .pipe(flag_observational_studies)
        .pipe(flag_unvalidated_indication, chembl_indication_report=chembl_indication_report)
    )

    logger.info(f'destination paths: {destination}')
    write_dataset(conform(order_output_columns(output.df), ClinicalReportOutput), destination['output'])


def resolve_report_drugs(reports: ClinicalReport, obsolete: pl.DataFrame) -> ClinicalReport:
    """The reports with each retired drug id replaced by the id it was merged into.

    Args:
        reports: the reports with mapped drugs.
        obsolete: retired molecule ids and the ids they were merged into, from
            :func:`pts.transformers.utils.obsolete_id_map`.

    Returns:
        ClinicalReport with the drug ids resolved, see :func:`resolve_drug_ids`.
    """
    return reports if obsolete.is_empty() else ClinicalReport(df=resolve_drug_ids(reports.df, obsolete))


def resolve_drug_ids(reports: pl.DataFrame, obsolete: pl.DataFrame) -> pl.DataFrame:
    """`reports` with the retired `drugId`s in `drugs` resolved.

    A drug that becomes another of the report's drugs is kept once.

    Args:
        reports: reports with a `drugs` list of `{drugFromSource, drugId}`.
        obsolete: retired molecule ids and the ids they were merged into.

    Returns:
        `reports` with `drugs` resolved.
    """
    old, new = obsolete['obsoleteId'], obsolete['id']
    return reports.with_columns(
        pl
        .col('drugs')
        .list.eval(
            pl.struct(
                pl.element().struct.field('drugFromSource'),
                pl.element().struct.field('drugId').replace(old, new),
            )
        )
        .list.unique(maintain_order=True)
    )


def staged_mining_reports(source: dict[str, str], staged: pl.DataFrame) -> dict[str, ClinicalReport]:
    """The TTD, EMA and PMDA reports, with the EMA and PMDA diseases staged in `staged`.

    Args:
        source: the paths of the TTD, EMA and PMDA inputs.
        staged: the staged disease entities, with `text` and `extracted_diseases`.

    Raises:
        ValueError: if an EMA or PMDA indication text is not staged.
    """
    return mining_reports(
        read_mining_inputs(source['ttd'], source['ema'], source['pmda']),
        staged_lookup(staged, 'text', 'extracted_diseases', 'disease texts'),
    )


def attach_stop_reasons(aact: pl.DataFrame, staged: pl.DataFrame) -> pl.DataFrame:
    """The AACT reports with `trialStopReasonCategories`, the staged categories of their `trialWhyStopped`.

    Args:
        aact: AACT reports.
        staged: the staged stop reasons, with `text` and `categories`.

    Returns:
        `aact` with `trialStopReasonCategories`, null where `trialWhyStopped` is null.

    Raises:
        ValueError: if a `trialWhyStopped` is not staged.
    """
    require_staged(aact['trialWhyStopped'], staged['text'], 'stop reasons')
    return aact.join(
        staged.select(pl.col('text').alias('trialWhyStopped'), pl.col('categories').alias('trialStopReasonCategories')),
        on='trialWhyStopped',
        how='left',
        maintain_order='left',
    )


def map_report_entities(
    reports: pl.DataFrame,
    disease_index: pl.DataFrame,
    drug_index: pl.DataFrame,
    chembl_curation: pl.DataFrame | None,
    drug_entities: pl.DataFrame,
) -> ClinicalReport:
    """Map the drugs and diseases of each report to ids.

    Args:
        reports: the reports of every provider.
        disease_index: disease index, with `DISEASE_COLUMNS`.
        drug_index: drug molecules, with `DRUG_COLUMNS`.
        chembl_curation: ChEMBL's clinical trial curation.
        drug_entities: the staged drug NER, used in place of NER.

    Returns:
        ClinicalReport with the ids found.

    Raises:
        ValueError: if a drug label reaching NER is not staged.
    """
    exploded_reports = (
        reports
        .explode('drugs', empty_as_null=True)
        .explode('diseases', empty_as_null=True)
        .unnest(['drugs', 'diseases'])
    )
    mapped_exploded_reports = map_entities(exploded_reports, disease_index, drug_index, chembl_curation, drug_entities)

    mapped_reports = (
        mapped_exploded_reports
        .with_columns(
            disease=pl.when(
                pl.any_horizontal(pl.col('diseaseFromSource').is_not_null(), pl.col('diseaseId').is_not_null())
            ).then(pl.struct(pl.col('diseaseFromSource'), pl.col('diseaseId'))),
            drug=pl.when(
                pl.any_horizontal(pl.col('drugFromSource').is_not_null(), pl.col('drugId').is_not_null())
            ).then(pl.struct(pl.col('drugFromSource'), pl.col('drugId'))),
        )
        .drop(['diseaseFromSource', 'drugFromSource', 'diseaseId', 'drugId'])
        .unique()
    )

    return ClinicalReport(
        df=(
            mapped_reports
            .group_by([c for c in mapped_reports.columns if c not in ['disease', 'drug']])
            .agg(
                pl.col('disease').drop_nulls().unique().alias('diseases'),
                pl.col('drug').drop_nulls().unique().alias('drugs'),
            )
            .with_columns(pl.when(pl.col(c).list.len() > 0).then(pl.col(c)) for c in ['diseases', 'drugs'])
        )
    )


def trial_drug_intents(extractions: pl.DataFrame) -> pl.DataFrame:
    """The drug intent of each extracted trial, as `id` (lowercase, as the reports') and `drug_intent`."""
    return extractions.select(pl.col('id').str.to_lowercase(), 'drug_intent')


def trial_broader_terms(entities: pl.DataFrame) -> pl.DataFrame:
    """The broader term of each extracted trial indication, as `id` (lowercase), `diseaseFromSource` and `broader`.

    Indications without a broader term, or whose broader term is the indication itself, are left out.
    """
    return (
        entities
        .select(pl.col('nct_id').str.to_lowercase().alias('id'), 'diseaseBroader')
        .explode('diseaseBroader', empty_as_null=True)
        .drop_nulls('diseaseBroader')
        .unnest('diseaseBroader')
        .rename({'indication': 'diseaseFromSource'})
        .filter(pl.col('broader').is_not_null() & (pl.col('broader') != pl.col('diseaseFromSource')))
        .unique()
    )


def map_broader_diseases(
    reports: ClinicalReport,
    broader: pl.DataFrame,
    disease_index: pl.DataFrame,
    drug_index: pl.DataFrame,
    chembl_curation: pl.DataFrame | None,
    drug_entities: pl.DataFrame,
) -> ClinicalReport:
    """Map the unmapped diseases of ClinicalTrials.gov reports by their broader term.

    A hit sets `diseaseId`; `diseaseFromSource` stays the extracted indication.

    Args:
        reports: the mapped reports.
        broader: the broader term of each trial indication, as `trial_broader_terms` returns.
        disease_index: disease index, with `DISEASE_COLUMNS`.
        drug_index: drug molecules, with `DRUG_COLUMNS`.
        chembl_curation: ChEMBL's clinical trial curation.
        drug_entities: the staged drug NER.

    Returns:
        ClinicalReport with the ids found.
    """
    df = reports.df.with_row_index('__row')
    entries = (
        df
        .filter(pl.col('source') == ClinicalSource.CLINICAL_TRIALS_GOV.value)
        .select('__row', 'id', 'diseases')
        .explode('diseases')
        .drop_nulls('diseases')
        .unnest('diseases')
    )
    queries = entries.filter(pl.col('diseaseId').is_null()).join(broader, on=['id', 'diseaseFromSource'])
    if queries.is_empty():
        return reports
    hits = (
        map_entities(
            queries.select(
                'id',
                pl.col('diseaseFromSource').alias('indication'),
                pl.col('broader').alias('diseaseFromSource'),
                pl.lit(None, dtype=pl.String).alias('drugFromSource'),
            ),
            disease_index,
            drug_index,
            chembl_curation,
            drug_entities,
        )
        .filter(pl.col('diseaseId').is_not_null())
        .select('id', pl.col('indication').alias('diseaseFromSource'), pl.col('diseaseId').alias('__broaderId'))
        .unique()
    )
    remapped = (
        entries
        .filter(pl.col('__row').is_in(entries.join(hits, on=['id', 'diseaseFromSource'])['__row'].implode()))
        .join(hits, on=['id', 'diseaseFromSource'], how='left', maintain_order='left')
        .select(
            '__row',
            pl.struct('diseaseFromSource', pl.coalesce('diseaseId', '__broaderId').alias('diseaseId')).alias(
                '__disease'
            ),
        )
        .group_by('__row', maintain_order=True)
        .agg(pl.col('__disease').unique(maintain_order=True).alias('__diseases'))
    )
    logger.info(f'broader terms mapped diseases of {remapped.height} trial reports')
    return ClinicalReport(
        df=(
            df
            .join(remapped, on='__row', how='left', maintain_order='left')
            .with_columns(pl.coalesce('__diseases', 'diseases').alias('diseases'))
            .select(reports.df.columns)
        )
    )


def order_output_columns(reports: pl.DataFrame) -> pl.DataFrame:
    """The reports' columns in the published order of `output/clinical_report`.

    Raises:
        ValueError: if the reports have a column `output/clinical_report` does not.
    """
    extra = [c for c in reports.columns if c not in OUTPUT_COLUMNS]
    if extra:
        raise ValueError(f'columns not in output/clinical_report: {extra}')
    return reports.select(OUTPUT_COLUMNS)


def resolve_side_effects(reports: ClinicalReport, id_lut: pl.LazyFrame, label_lut: pl.LazyFrame) -> ClinicalReport:
    """Add to each side effect its `diseaseId`, a disease of the disease index.

    ChEMBL's drug warnings give the side effects obsolete and non-EFO ids. Each `diseaseFromSourceId` is
    resolved with its `diseaseFromSource` by :func:`resolve_disease_id`; one that does not resolve to exactly
    one disease is kept with a null `diseaseId`.

    Args:
        reports: the reports, their side effects with `diseaseFromSource` and `diseaseFromSourceId`.
        id_lut: OnToma disease id lookup table.
        label_lut: OnToma disease label lookup table.

    Returns:
        ClinicalReport with the side effects resolved.
    """
    if reports.df['sideEffects'].null_count() == reports.df.height:
        return reports
    df = reports.df.with_row_index('__row')
    entries = (
        df
        .select('__row', 'sideEffects')
        .explode('sideEffects')
        .drop_nulls('sideEffects')
        .unnest('sideEffects')
        .select('__row', 'diseaseFromSource', 'diseaseFromSourceId')
    )
    resolved = resolve_disease_id(
        entries.lazy(), id_lut, label_lut, 'diseaseId', 'diseaseFromSourceId', 'diseaseFromSource'
    ).collect()
    # source ids with no resolved id: a null source id can resolve by its label
    unresolved = resolved.filter(pl.col('diseaseFromSourceId').is_not_null() & pl.col('diseaseId').is_null()).height
    logger.info(f'side effects: {unresolved} source disease ids did not resolve to one disease')
    side_effects = resolved.group_by('__row').agg(
        pl.struct('diseaseFromSource', 'diseaseFromSourceId', 'diseaseId').unique(maintain_order=True).alias('__se')
    )
    return ClinicalReport(
        df=(
            df
            .join(side_effects, on='__row', how='left', maintain_order='left')
            .with_columns(pl.col('__se').alias('sideEffects'))
            .select(reports.df.columns)
        )
    )


def clear_placeholder_start_dates(reports: ClinicalReport, this_year: int) -> ClinicalReport:
    """The reports with each `trialStartDate` over `MAX_YEARS_TO_START` years after `this_year` null, none dropped."""
    last_year = this_year + MAX_YEARS_TO_START
    late = pl.col('trialStartDate').dt.year() > last_year
    logger.info(f'{reports.df.select(late.sum()).item()} trial start dates after {last_year} set to null')
    return ClinicalReport(
        df=reports.df.with_columns(pl.when(late.not_() | late.is_null()).then(pl.col('trialStartDate')))
    )


def validate_disease(reports: ClinicalReport, disease_index: pl.DataFrame) -> ClinicalReport:
    """Validate disease entities in the reports.

    Args:
        reports: ClinicalReport object with mapped entities
        disease_index: disease index, projected to the only columns used here: `id` and
            `obsoleteTerms`. The caller pushes that projection into the read.

    Returns:
        ClinicalReport object with validated disease entities
    """
    exploded = reports.df.explode('diseases', empty_as_null=True).unnest('diseases')
    diseases = disease_index.select(pl.col('id').alias('diseaseId'), 'obsoleteTerms').explode(
        'obsoleteTerms', empty_as_null=True
    )

    # Find valid IDs (those that exist in diseases dataframe or are null in the first place)
    null_ids = exploded.filter(pl.col('diseaseId').is_null())
    non_null = exploded.filter(pl.col('diseaseId').is_not_null())
    valid_ids = non_null.join(diseases.select('diseaseId'), on='diseaseId', how='semi')

    obsolete_ids = non_null.join(
        diseases.select('diseaseId'),
        on='diseaseId',
        how='anti',  # Keep only rows where diseaseId doesn't exist in diseases
    )
    logger.info(f'obsolete disease id count: {obsolete_ids.height}')
    updated_ids = (
        obsolete_ids
        .join(diseases.select('diseaseId', 'obsoleteTerms'), left_on='diseaseId', right_on='obsoleteTerms', how='left')
        .with_columns([
            # Replace obsolete ID with current term, or null if not found
            pl
            .when(pl.col('diseaseId_right').is_not_null())
            .then(pl.col('diseaseId_right'))
            .otherwise(None)
            .alias('diseaseId'),
        ])
        .drop('diseaseId_right')
    )

    return ClinicalReport(
        df=(
            pl
            # combine all report dfs
            .concat([null_ids, valid_ids, updated_ids])
            # flag rows where disease info is null to avoid lists of empty elements
            .with_columns(noDiseaseInfo=pl.col('diseaseFromSource').is_null())
            .group_by(reports.df.drop('diseases').columns, maintain_order=True)
            .agg(
                pl.struct(['diseaseFromSource', 'diseaseId']).unique().alias('diseases'),
                pl.col('noDiseaseInfo').any().alias('noDiseaseInfo'),
            )
            .with_columns(diseases=pl.when(pl.col('noDiseaseInfo')).then(pl.lit(None)).otherwise(pl.col('diseases')))
            .drop('noDiseaseInfo')
        )
    )


def create_title(reports: ClinicalReport) -> ClinicalReport:
    """Create a title for the report based on the information on drugs and diseases."""
    return ClinicalReport(
        df=(
            reports.df
            .with_columns(
                drugs_count=pl.col('drugs').list.len(),
                # when diseases list is null, it is replaced with empty list
                diseases_count=pl.col('diseases').fill_null([]).list.len(),
            )
            .with_columns(
                # Building blocks for the report description
                _stage=pl.col('clinicalStage').str.to_titlecase().str.replace_all('_', ' '),
                _drug=pl.col('drugs').list.first().struct.field('drugFromSource').str.to_titlecase(),
                _disease=pl.col('diseases').list.first().struct.field('diseaseFromSource').str.to_titlecase(),
                _drug_part=pl
                .when(pl.col('drugs_count') == 1)
                .then(pl.col('drugs').list.first().struct.field('drugFromSource').str.to_titlecase())
                .otherwise(pl.concat_str(pl.col('drugs_count').cast(pl.String), pl.lit(' molecules'))),
                _disease_part=pl
                .when(pl.col('diseases_count') == 0)
                .then(pl.lit(None, dtype=pl.String))
                .when(pl.col('diseases_count') == 1)
                .then(pl.col('diseases').list.first().struct.field('diseaseFromSource').str.to_titlecase())
                .otherwise(pl.concat_str(pl.col('diseases_count').cast(pl.String), pl.lit(' diseases'))),
            )
            .with_columns(
                title=pl
                .when(pl.col('trialOfficialTitle').is_not_null())
                .then(pl.col('trialOfficialTitle'))
                .when(pl.col('diseases_count') == 0)
                .then(
                    pl.concat_str(
                        pl.lit('Report in '),
                        pl.col('_stage'),
                        pl.lit(' stage for '),
                        pl.col('_drug_part'),
                    )
                )
                .otherwise(
                    pl.concat_str(
                        pl.lit('Report in '),
                        pl.col('_stage'),
                        pl.lit(' stage for '),
                        pl.col('_drug_part'),
                        pl.lit(' and '),
                        pl.col('_disease_part'),
                    )
                )
            )
            .drop(
                'drugs_count',
                'diseases_count',
                '_stage',
                '_drug',
                '_disease',
                '_drug_part',
                '_disease_part',
            )
        )
    )


# Flagging functions


def flag_phase_iv_not_approved(reports: ClinicalReport) -> ClinicalReport:
    """Flag Phase IV trials that are not approved.

    Args:
        reports: ClinicalReport object with clinical reports

    Returns:
        ClinicalReport object with qualityFlag column updated
    """
    exploded = (
        reports.df
        .explode('drugs', empty_as_null=True)
        .explode('diseases', empty_as_null=True)
        .with_columns([
            pl.col('drugs').struct.field('drugId'),
            pl.col('diseases').struct.field('diseaseId'),
        ])
    )

    approved_pairs = (
        exploded
        .filter(
            pl.col('clinicalStage').is_in([
                ClinicalStageCategory.APPROVAL.value,
                ClinicalStageCategory.PREAPPROVAL.value,
            ])
        )
        .filter(pl.col('drugId').is_not_null() & pl.col('diseaseId').is_not_null())
        .select(['drugId', 'diseaseId'])
        .unique()
    )

    phase_iv_flagged_ids = (
        exploded
        .filter(pl.col('clinicalStage') == ClinicalStageCategory.PHASE_4)
        .filter(pl.col('drugId').is_not_null() & pl.col('diseaseId').is_not_null())
        .select(['id', 'drugId', 'diseaseId'])
        .unique()
        .join(approved_pairs, on=['drugId', 'diseaseId'], how='anti')
        .select('id')
        .unique()
    )

    return ClinicalReport(
        df=flag_rows(
            reports.df,
            # Flag consists of Phase IV trials that are not approved
            pl.col('clinicalStage').eq(ClinicalStageCategory.PHASE_4)
            & pl.col('id').is_in(phase_iv_flagged_ids['id'].to_list()),
            ClinicalReportFlags.PHASE_IV_NOT_APPROVED,
        )
    )


def flag_unvalidated_indication(
    reports: ClinicalReport,
    chembl_indication_report: ClinicalReport | None = None,
) -> ClinicalReport:
    """Adds flag to reports where any of the indications hasn't been seen in a simple study.

    Simple study: report with a single reported condition and drug
    """
    high_confidence_indications = pl.concat([
        # INDICATIONS FROM TRIALS REPORTING A SINGLE DISEASE AND DRUG
        (
            reports.df
            .explode('diseases', empty_as_null=True)
            .explode('drugs', empty_as_null=True)
            .unnest('drugs')
            .unnest('diseases')
            .group_by('id')
            .agg(
                pl.col('diseaseId').unique().alias('diseaseIds'),
                pl.col('drugId').unique().alias('drugIds'),
                pl.col('diseaseFromSource').unique().alias('diseaseFromSources'),
                pl.col('drugFromSource').unique().alias('drugFromSources'),
            )
            .filter((pl.col('diseaseFromSources').list.len() == 1) & (pl.col('drugFromSources').list.len() == 1))
            .select('diseaseIds', 'drugIds')
            .explode('diseaseIds', empty_as_null=True)
            .explode('drugIds', empty_as_null=True)
            .rename({'diseaseIds': 'diseaseId', 'drugIds': 'drugId'})
            .filter((pl.col('drugId').is_not_null()) & (pl.col('diseaseId').is_not_null()))
        ),
        # INDICATIONS FROM APPROVED/PREAPPROVED REPORTS
        (
            reports.df
            .filter(pl.col('clinicalStage').is_in([ClinicalStageCategory.APPROVAL, ClinicalStageCategory.PREAPPROVAL]))
            .explode('diseases', empty_as_null=True)
            .explode('drugs', empty_as_null=True)
            .select(pl.col('diseases').struct.field('diseaseId'), pl.col('drugs').struct.field('drugId'))
            .filter((pl.col('drugId').is_not_null()) & (pl.col('diseaseId').is_not_null()))
        ),
        # INDICATIONS FROM OFFICIAL CHEMBL RECORDS
        (
            chembl_indication_report.df
            .explode('diseases', empty_as_null=True)
            .explode('drugs', empty_as_null=True)
            .select(
                pl.col('diseases').struct.field('diseaseId'),
                pl.col('drugs').struct.field('drugId'),
            )
            .drop_nulls()
            .unique()
            if chembl_indication_report is not None
            else pl.DataFrame(schema={'diseaseId': pl.String, 'drugId': pl.String})
        ),
    ]).unique()

    # Flag reports where the drug/disease pair is NOT part of the high confidence set
    flagged_ids = (
        reports.df
        .explode('diseases', empty_as_null=True)
        .explode('drugs', empty_as_null=True)
        .select(pl.col('id'), pl.col('diseases').struct.field('diseaseId'), pl.col('drugs').struct.field('drugId'))
        .filter((pl.col('drugId').is_not_null()) & (pl.col('diseaseId').is_not_null()))
        .join(high_confidence_indications, on=['diseaseId', 'drugId'], how='anti')
        .select('id')
        .unique()
    )

    return ClinicalReport(
        df=flag_rows(
            reports.df,
            # Flag consists of reports where any of the indications has not been validated
            pl.col('id').is_in(flagged_ids['id'].to_list()),
            ClinicalReportFlags.UNVALIDATED_INDICATION,
        )
    )


PREVENTION_EVIDENCE_PURPOSES = ('PREVENTION', 'TREATMENT')
"""Registered primary purposes under which a prevention trial counts as evidence."""

DISEASE_RECURRENCE = 'EFO_0004952'
"""A prevention trial linked to "disease recurrence" names no disease, so it stays flagged."""


def _prevention_trial_as_evidence() -> pl.Expr:
    """A prevention trial of one drug, with a phase and a registered prevention or treatment purpose.

    Unmapped drugs count towards the one drug, so a second unmapped intervention keeps the flag.
    """
    drug = pl.element().struct.field('drugId')
    mapped = pl.col('drugs').list.eval(drug.drop_nulls().unique()).list.len()
    unmapped_names = pl.element().filter(drug.is_null()).struct.field('drugFromSource').unique()
    unmapped = pl.col('drugs').list.eval(unmapped_names).list.len()
    disease_ids = pl.col('diseases').list.eval(pl.element().struct.field('diseaseId'))
    return (
        (pl.col('drug_intent') == 'prevention')
        & (mapped + unmapped == 1)
        & (pl.col('clinicalStage').fill_null('UNKNOWN') != 'UNKNOWN')
        & pl.col('trialPrimaryPurpose').is_in(PREVENTION_EVIDENCE_PURPOSES)
        & ~disease_ids.list.contains(DISEASE_RECURRENCE)
    ).fill_null(False)


def flag_indirect_primary_purpose(
    reports: ClinicalReport, llm_drug_intent: pl.DataFrame | None = None
) -> ClinicalReport:
    """Flag reports where the primary purpose is not a therapeutic direct purpose.

    Args:
        reports: ClinicalReport to flag
        llm_drug_intent: DataFrame with drug_intent extracted from LLM

    Returns:
        ClinicalReport with indirect primary purpose flag
    """
    if llm_drug_intent is not None:
        reports_df = reports.df.join(llm_drug_intent, on='id', how='left')
        llm_drug_intent_condition = (
            # Flagging should only act on AACT reports
            (pl.col('source') == ClinicalSource.CLINICAL_TRIALS_GOV.value)
            &
            # Non-therapeutic intents (supportive_care, prevention, diagnostic, other)
            # or when LLM was not able to infer the intent (null), except prevention trials that count as evidence
            ((pl.col('drug_intent') != 'therapeutic') | pl.col('drug_intent').is_null())
            & ~_prevention_trial_as_evidence()
        )
    else:
        reports_df = reports.df
        llm_drug_intent_condition = pl.lit(False)
    return ClinicalReport(
        df=flag_rows(
            reports_df,
            # Flag consists of reports where the primary purpose is indirect
            pl.col('trialPrimaryPurpose').is_in(['DEVICE_FEASIBILITY', 'DIAGNOSTIC'])
            # or the extracted drug_intent is missing or non-therapeutic
            | llm_drug_intent_condition,
            ClinicalReportFlags.INDIRECT_PRIMARY_PURPOSE,
        ).select(pl.all().exclude('drug_intent'))
    )


def flag_observational_studies(reports: ClinicalReport) -> ClinicalReport:
    """Flag ClinicalTrials.gov observational studies, which do not test the drug."""
    return ClinicalReport(
        df=flag_rows(
            reports.df,
            (pl.col('source') == ClinicalSource.CLINICAL_TRIALS_GOV.value)
            & (pl.col('trialStudyType') == 'OBSERVATIONAL'),
            ClinicalReportFlags.OBSERVATIONAL_STUDY,
        )
    )


def flag_null_diseases(reports: ClinicalReport) -> ClinicalReport:
    """Flag reports where the diseases column is null."""
    return ClinicalReport(df=flag_rows(reports.df, pl.col('diseases').is_null(), ClinicalReportFlags.NO_DISEASE))


def flag_null_drugs(reports: ClinicalReport) -> ClinicalReport:
    """Flag reports where the drugs column is null."""
    return ClinicalReport(df=flag_rows(reports.df, pl.col('drugs').is_null(), ClinicalReportFlags.NO_DRUGS))


def flag_safety_reports(reports: ClinicalReport) -> ClinicalReport:
    """Flag SAFETY-type reports (mira#57, informational, not a failure)."""
    return ClinicalReport(
        df=flag_rows(reports.df, pl.col('type').eq(ClinicalReportType.SAFETY.value), ClinicalReportFlags.SAFETY_REPORT)
    )
