use std::{collections::HashMap, sync::LazyLock};

use async_graphql::{
    ComplexObject, Context, Enum, Object, SimpleObject,
    dataloader::{DataLoader, Loader},
};
use clickhouse::Row;
use derive_more::From;
use moka::future::Cache;
use serde::Deserialize;
use serde_repr::Deserialize_repr;

use crate::{
    datasource::clickhouse::ClickHouse,
    entity::{
        date::Date,
        disease::{Disease, load_disease},
        drug::{Drug, load_drug},
        label::Label,
    },
    query::{
        cache::{CachedLoader, entity_cache},
        load_ordered,
    },
};

// ---- models ----

/// Kind of clinical evidence the report describes.
#[derive(
    Debug, Clone, Copy, Deserialize_repr, Eq, PartialEq, Enum, strum::EnumIter, strum::IntoStaticStr,
)]
#[repr(i8)]
#[graphql(rename_items = "SCREAMING_SNAKE_CASE")]
#[strum(serialize_all = "SCREAMING_SNAKE_CASE")]
pub enum ClinicalReportType {
    /// Clinical evidence informing about a drug/disease claim.
    Indication = 1,
    /// Clinical evidence informing about a drug's safety event.
    Safety = 2,
}

/// Nature of the record the report originates from.
#[derive(
    Debug, Clone, Copy, Deserialize_repr, Eq, PartialEq, Enum, strum::EnumIter, strum::IntoStaticStr,
)]
#[repr(i8)]
#[graphql(rename_items = "SCREAMING_SNAKE_CASE")]
#[strum(serialize_all = "SCREAMING_SNAKE_CASE")]
pub enum Origin {
    /// A clinical trial registration (e.g. AACT/ClinicalTrials.gov).
    ClinicalTrial = 1,
    /// A drug's label or prescribing information (e.g. DailyMed).
    DrugLabel = 2,
    /// A regulatory agency's approval or assessment (e.g. Drugs@FDA, EMA, PMDA).
    RegulatoryAgency = 3,
    /// A manually curated database (e.g. TTD).
    CuratedResource = 4,
}

// Numbered as pos's `Enum8`, in the datamodels vocabulary's stage order, so `Ord` sorts by stage.
/// Clinical stage of the report.
#[derive(
    Debug,
    Clone,
    Copy,
    Deserialize_repr,
    Eq,
    PartialEq,
    Ord,
    PartialOrd,
    Enum,
    strum::EnumIter,
    strum::IntoStaticStr,
)]
#[repr(i8)]
#[graphql(rename_items = "SCREAMING_SNAKE_CASE")]
#[strum(serialize_all = "SCREAMING_SNAKE_CASE")]
pub enum ClinicalStage {
    /// The stage is unknown or the source records none.
    Unknown = 1,
    /// Studied in laboratory or animal models, not yet in humans.
    Preclinical = 2,
    /// An Investigational New Drug (IND) application has been filed to start human trials.
    Ind = 3,
    /// Exploratory first-in-human trial at very low doses (phase 0).
    #[graphql(name = "EARLY_PHASE_1")]
    #[strum(serialize = "EARLY_PHASE_1")]
    EarlyPhase1 = 4,
    /// First trials in humans, testing safety and dosage in a small group.
    #[graphql(name = "PHASE_1")]
    #[strum(serialize = "PHASE_1")]
    Phase1 = 5,
    /// Combined phase 1 and phase 2 trial.
    #[graphql(name = "PHASE_1_2")]
    #[strum(serialize = "PHASE_1_2")]
    Phase12 = 6,
    /// Trial testing efficacy and side effects in people with the condition.
    #[graphql(name = "PHASE_2")]
    #[strum(serialize = "PHASE_2")]
    Phase2 = 7,
    /// Combined phase 2 and phase 3 trial.
    #[graphql(name = "PHASE_2_3")]
    #[strum(serialize = "PHASE_2_3")]
    Phase23 = 8,
    /// Large trial confirming efficacy and monitoring adverse reactions.
    #[graphql(name = "PHASE_3")]
    #[strum(serialize = "PHASE_3")]
    Phase3 = 9,
    /// A marketing application has been submitted for regulatory review.
    Preapproval = 10,
    /// Approved by a regulatory agency.
    Approval = 11,
    /// Post-marketing trial of an approved drug.
    #[graphql(name = "PHASE_4")]
    #[strum(serialize = "PHASE_4")]
    Phase4 = 12,
    /// Withdrawn from the market after approval.
    Withdrawal = 13,
}

/// Type of clinical study.
#[derive(
    Debug, Clone, Copy, Deserialize_repr, Eq, PartialEq, Enum, strum::EnumIter, strum::IntoStaticStr,
)]
#[repr(i8)]
#[graphql(rename_items = "SCREAMING_SNAKE_CASE")]
#[strum(serialize_all = "SCREAMING_SNAKE_CASE")]
pub enum TrialStudyType {
    /// Interventional.
    Interventional = 1,
    /// Observational.
    Observational = 2,
    /// Expanded access.
    ExpandedAccess = 3,
}

/// Source that provided the clinical report.
#[derive(
    Debug, Clone, Copy, Deserialize_repr, Eq, PartialEq, Enum, strum::EnumIter, strum::IntoStaticStr,
)]
#[repr(i8)]
pub enum Provider {
    /// ChEMBL.
    #[graphql(name = "ChEMBL")]
    #[strum(serialize = "ChEMBL")]
    Chembl = 1,
    /// Therapeutic Target Database.
    #[graphql(name = "TTD")]
    #[strum(serialize = "TTD")]
    Ttd = 2,
    /// Aggregate Analysis of ClinicalTrials.gov.
    #[graphql(name = "AACT")]
    #[strum(serialize = "AACT")]
    Aact = 3,
    /// European Medicines Agency.
    #[graphql(name = "EMA")]
    #[strum(serialize = "EMA")]
    Ema = 4,
    /// Pharmaceuticals and Medical Devices Agency (Japan).
    #[graphql(name = "PMDA")]
    #[strum(serialize = "PMDA")]
    Pmda = 5,
    /// US Food and Drug Administration.
    #[graphql(name = "FDA")]
    #[strum(serialize = "FDA")]
    Fda = 6,
}

/// Database or registry a clinical report was obtained from. Served as its name: some names
/// (`ClinicalTrials.gov`, `Drugs@FDA`) are not GraphQL names.
#[derive(
    Debug, Clone, Copy, Deserialize_repr, Eq, PartialEq, strum::EnumIter, strum::IntoStaticStr,
)]
#[repr(i8)]
pub enum ClinicalSource {
    #[strum(serialize = "ATC")]
    Atc = 1,
    #[strum(serialize = "ClinicalTrials.gov")]
    ClinicalTrialsGov = 2,
    #[strum(serialize = "DOI")]
    Doi = 3,
    #[strum(serialize = "DailyMed")]
    DailyMed = 4,
    #[strum(serialize = "Drugs@FDA")]
    DrugsAtFda = 5,
    #[strum(serialize = "EMA")]
    Ema = 6,
    #[strum(serialize = "EMA Human Drugs")]
    EmaHumanDrugs = 7,
    #[strum(serialize = "FDA")]
    Fda = 8,
    #[strum(serialize = "HIS")]
    His = 9,
    #[strum(serialize = "HPRA")]
    Hpra = 10,
    #[strum(serialize = "Health Canada")]
    HealthCanada = 11,
    #[strum(serialize = "INN")]
    Inn = 12,
    #[strum(serialize = "MEDSAFE")]
    Medsafe = 13,
    #[strum(serialize = "MHRA")]
    Mhra = 14,
    #[strum(serialize = "NICE")]
    Nice = 15,
    #[strum(serialize = "NTP")]
    Ntp = 16,
    #[strum(serialize = "Other")]
    Other = 17,
    #[strum(serialize = "PMDA")]
    Pmda = 18,
    #[strum(serialize = "PubMed")]
    PubMed = 19,
    #[strum(serialize = "TGA")]
    Tga = 20,
    #[strum(serialize = "TTD")]
    Ttd = 21,
    #[strum(serialize = "USAN")]
    Usan = 22,
    #[strum(serialize = "USGPO")]
    Usgpo = 23,
    #[strum(serialize = "WHO")]
    Who = 24,
}

/// Overall recruitment status of a clinical trial.
#[derive(
    Debug, Clone, Copy, Deserialize_repr, Eq, PartialEq, Enum, strum::EnumIter, strum::IntoStaticStr,
)]
#[repr(i8)]
#[graphql(rename_items = "SCREAMING_SNAKE_CASE")]
#[strum(serialize_all = "SCREAMING_SNAKE_CASE")]
pub enum TrialOverallStatus {
    ActiveNotRecruiting = 1,
    Completed = 2,
    EnrollingByInvitation = 3,
    NotYetRecruiting = 4,
    Recruiting = 5,
    Suspended = 6,
    Terminated = 7,
    Withdrawn = 8,
    Available = 9,
    NoLongerAvailable = 10,
    TemporarilyNotAvailable = 11,
    ApprovedForMarketing = 12,
    Withheld = 13,
    Unknown = 14,
}

/// Phase of a clinical trial, as ClinicalTrials.gov spells it. Served as its name: `PHASE1/PHASE2`
/// is not a GraphQL name.
#[derive(
    Debug, Clone, Copy, Deserialize_repr, Eq, PartialEq, strum::EnumIter, strum::IntoStaticStr,
)]
#[repr(i8)]
pub enum TrialPhase {
    #[strum(serialize = "EARLY_PHASE1")]
    EarlyPhase1 = 1,
    #[strum(serialize = "PHASE1")]
    Phase1 = 2,
    #[strum(serialize = "PHASE1/PHASE2")]
    Phase1Phase2 = 3,
    #[strum(serialize = "PHASE2")]
    Phase2 = 4,
    #[strum(serialize = "PHASE2/PHASE3")]
    Phase2Phase3 = 5,
    #[strum(serialize = "PHASE3")]
    Phase3 = 6,
    #[strum(serialize = "PHASE4")]
    Phase4 = 7,
}

/// Primary purpose of a clinical trial.
#[derive(
    Debug, Clone, Copy, Deserialize_repr, Eq, PartialEq, Enum, strum::EnumIter, strum::IntoStaticStr,
)]
#[repr(i8)]
#[graphql(rename_items = "SCREAMING_SNAKE_CASE")]
#[strum(serialize_all = "SCREAMING_SNAKE_CASE")]
pub enum TrialPrimaryPurpose {
    Treatment = 1,
    Prevention = 2,
    Diagnostic = 3,
    Ect = 4,
    SupportiveCare = 5,
    Screening = 6,
    HealthServicesResearch = 7,
    BasicScience = 8,
    DeviceFeasibility = 9,
    Other = 10,
}

/// Class of the agency sponsoring a clinical trial.
#[derive(
    Debug, Clone, Copy, Deserialize_repr, Eq, PartialEq, Enum, strum::EnumIter, strum::IntoStaticStr,
)]
#[repr(i8)]
#[graphql(rename_items = "SCREAMING_SNAKE_CASE")]
#[strum(serialize_all = "SCREAMING_SNAKE_CASE")]
pub enum TrialAgencyClass {
    Nih = 1,
    Fed = 2,
    OtherGov = 3,
    Indiv = 4,
    Industry = 5,
    Network = 6,
    Ambig = 7,
    Other = 8,
    Unknown = 9,
}

/// Category of the reason a clinical trial stopped, from the stop-reason classifier.
#[derive(
    Debug, Clone, Copy, Deserialize_repr, Eq, PartialEq, Enum, strum::EnumIter, strum::IntoStaticStr,
)]
#[repr(i8)]
pub enum TrialStopReasonCategory {
    #[graphql(name = "Another_Study")]
    #[strum(serialize = "Another_Study")]
    AnotherStudy = 1,
    #[graphql(name = "Business_Administrative")]
    #[strum(serialize = "Business_Administrative")]
    BusinessAdministrative = 2,
    #[graphql(name = "Covid19")]
    #[strum(serialize = "Covid19")]
    Covid19 = 3,
    #[graphql(name = "Endpoint_Met")]
    #[strum(serialize = "Endpoint_Met")]
    EndpointMet = 4,
    #[graphql(name = "Ethical_Reason")]
    #[strum(serialize = "Ethical_Reason")]
    EthicalReason = 5,
    #[graphql(name = "Insufficient_Data")]
    #[strum(serialize = "Insufficient_Data")]
    InsufficientData = 6,
    #[graphql(name = "Insufficient_Enrollment")]
    #[strum(serialize = "Insufficient_Enrollment")]
    InsufficientEnrollment = 7,
    #[graphql(name = "Interim_Analysis")]
    #[strum(serialize = "Interim_Analysis")]
    InterimAnalysis = 8,
    #[graphql(name = "Invalid_Reason")]
    #[strum(serialize = "Invalid_Reason")]
    InvalidReason = 9,
    #[graphql(name = "Logistics_Resources")]
    #[strum(serialize = "Logistics_Resources")]
    LogisticsResources = 10,
    #[graphql(name = "Negative")]
    #[strum(serialize = "Negative")]
    Negative = 11,
    #[graphql(name = "No_Context")]
    #[strum(serialize = "No_Context")]
    NoContext = 12,
    #[graphql(name = "Regulatory")]
    #[strum(serialize = "Regulatory")]
    Regulatory = 13,
    #[graphql(name = "Safety_Sideeffects")]
    #[strum(serialize = "Safety_Sideeffects")]
    SafetySideeffects = 14,
    #[graphql(name = "Study_Design")]
    #[strum(serialize = "Study_Design")]
    StudyDesign = 15,
    #[graphql(name = "Study_Staff_Moved")]
    #[strum(serialize = "Study_Staff_Moved")]
    StudyStaffMoved = 16,
    #[graphql(name = "Success")]
    #[strum(serialize = "Success")]
    Success = 17,
    #[graphql(name = "Uncategorised")]
    #[strum(serialize = "Uncategorised")]
    Uncategorised = 18,
}

/// Kind of literature reference attached to a clinical trial.
#[derive(
    Debug, Clone, Copy, Deserialize_repr, Eq, PartialEq, Enum, strum::EnumIter, strum::IntoStaticStr,
)]
#[repr(i8)]
#[graphql(rename_items = "SCREAMING_SNAKE_CASE")]
#[strum(serialize_all = "SCREAMING_SNAKE_CASE")]
pub enum TrialLiteratureType {
    /// Background reading.
    Background = 1,
    /// Results of the trial.
    Result = 2,
    /// Derived from the trial.
    Derived = 3,
}

#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
#[graphql(complex)]
pub struct ClinicalReportDrugListItem {
    /// Drug name as reported in the source.
    drug_from_source: String,
    /// Open Targets molecule identifier.
    #[graphql(skip)]
    drug_id: Option<String>,
}

#[ComplexObject]
impl ClinicalReportDrugListItem {
    /// Drug in the clinical report.
    async fn drug(&self, ctx: &Context<'_>) -> async_graphql::Result<Option<Drug>> {
        match &self.drug_id {
            Some(drug_id) => load_drug(ctx, drug_id.clone()).await,
            None => Ok(None),
        }
    }
}

/// Lead sponsor associated with the clinical trial.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct TrialSponsor {
    /// Classification of the lead trial sponsor (e.g. INDUSTRY, NIH, OTHER).
    agency_class: Option<TrialAgencyClass>,
    /// Name of the lead sponsor associated with the clinical trial.
    name: Option<String>,
}

/// Literature references associated with the clinical trial.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct TrialLiterature {
    /// PubMed identifier of the reference, when the source records one.
    id: Option<String>,
    /// How the reference relates to the trial: RESULT and DERIVED report its outcome, BACKGROUND
    /// is literature its authors cited.
    #[graphql(name = "referenceType")]
    r#type: TrialLiteratureType,
}

/// Diseases associated with the clinical report.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
#[graphql(complex)]
pub struct ClinicalDiseaseListItem {
    /// Disease name as reported in the source.
    disease_from_source: String,
    /// Open Targets disease identifier.
    #[graphql(skip)]
    disease_id: Option<String>,
}

#[ComplexObject]
impl ClinicalDiseaseListItem {
    /// Disease in the clinical report.
    async fn disease(&self, ctx: &Context<'_>) -> async_graphql::Result<Option<Disease>> {
        match &self.disease_id {
            Some(disease_id) => load_disease(ctx, disease_id.clone()).await,
            None => Ok(None),
        }
    }
}

/// Side effects or adverse events associated with the clinical report.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
#[graphql(complex)]
#[allow(clippy::struct_field_names, reason = "the names are the served column names")]
pub struct ClinicalSideEffectListItem {
    /// Side effect disease name as reported in the source.
    disease_from_source: String,
    /// Side effect disease identifier as reported in the source.
    disease_from_source_id: Option<String>,
    /// Open Targets disease identifier for the side effect; null when the source identifier maps
    /// to no single disease.
    #[graphql(skip)]
    disease_id: Option<String>,
}

#[ComplexObject]
impl ClinicalSideEffectListItem {
    /// Disease for the reported side effect.
    async fn disease(&self, ctx: &Context<'_>) -> async_graphql::Result<Option<Disease>> {
        match &self.disease_id {
            Some(disease_id) => load_disease(ctx, disease_id.clone()).await,
            None => Ok(None),
        }
    }
}

/// A clinical record (e.g. trial, drug label) reporting on drugs and diseases.
#[derive(Debug, Clone, Deserialize, Row, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct ClinicalReport {
    /// Unique identifier for the clinical report.
    id: String,
    /// Source database or registry from which the clinical report was obtained.
    source: Label<ClinicalSource>,
    /// Clinical stage of the report.
    clinical_stage: ClinicalStage,
    /// Clinical phase as reported in the source.
    phase_from_source: Option<String>,
    /// Kind of evidence the report describes: INDICATION for a drug/disease claim, SAFETY for a
    /// drug warning.
    #[graphql(name = "evidenceType")]
    r#type: ClinicalReportType,
    /// Title of the clinical report.
    title: String,
    /// Type of clinical study (e.g. Interventional, Observational).
    trial_study_type: Option<TrialStudyType>,
    /// Brief description of the clinical trial.
    trial_description: Option<String>,
    /// Number of arms in the clinical trial.
    trial_number_of_arms: Option<u32>,
    /// Start date of the clinical trial.
    trial_start_date: Option<Date>,
    /// Literature references associated with the clinical trial.
    trial_literature: Vec<TrialLiterature>,
    /// Overall status of the clinical trial (e.g. Completed, Terminated).
    trial_overall_status: Option<TrialOverallStatus>,
    /// Reason provided for stopping the clinical trial.
    trial_why_stopped: Option<String>,
    /// Primary purpose of the clinical trial (e.g. Treatment, Prevention).
    trial_primary_purpose: Option<TrialPrimaryPurpose>,
    /// Phase of the clinical trial.
    trial_phase: Option<Label<TrialPhase>>,
    /// Categories describing reasons why the trial was stopped.
    trial_stop_reason_categories: Vec<TrialStopReasonCategory>,
    /// Lead sponsor associated with the clinical trial.
    trial_sponsor: TrialSponsor,
    /// Quality control flags or notes for the clinical report.
    quality_controls: Vec<String>,
    /// Diseases associated with the clinical report.
    diseases: Vec<ClinicalDiseaseListItem>,
    /// Drugs associated with the clinical report.
    drugs: Vec<ClinicalReportDrugListItem>,
    /// Countries associated with the clinical report.
    countries: Vec<String>,
    /// Year the report was registered or published.
    year: Option<u32>,
    /// Side effects or adverse events associated with the clinical report.
    side_effects: Vec<ClinicalSideEffectListItem>,
    /// Official title of the clinical trial as registered.
    trial_official_title: Option<String>,
    /// URL linking to the source record.
    url: String,
    /// Nature of the record the report originates from.
    origin: Origin,
    /// Resource or organisation that distributes the data fetched from the primary source.
    provider: Provider,
}

// ---- loaders ----

pub type ClinicalReportCache = Cache<String, Option<ClinicalReport>>;
static CLINICAL_REPORT_CACHE: LazyLock<ClinicalReportCache> = LazyLock::new(entity_cache);

#[derive(From)]
pub struct ClinicalReportLoader {
    ch: ClickHouse,
}

impl CachedLoader for ClinicalReportLoader {
    type Key = String;
    type Value = ClinicalReport;

    fn cache(&self) -> &ClinicalReportCache { &CLINICAL_REPORT_CACHE }
    fn key_of(v: &Self::Value) -> Self::Key { v.id.clone() }

    #[tracing::instrument(skip_all, level = "debug", fields(n = misses.len()))]
    async fn fetch(&self, misses: &[Self::Key]) -> Result<Vec<Self::Value>, async_graphql::Error> {
        self.ch
            .query("SELECT ?fields FROM clinical_report_view WHERE id IN ?")
            .bind(misses)
            .fetch_all::<ClinicalReport>()
            .await
            .map_err(Into::into)
    }
}

impl Loader<String> for ClinicalReportLoader {
    type Value = ClinicalReport;
    type Error = async_graphql::Error;

    async fn load(
        &self,
        keys: &[String],
    ) -> Result<HashMap<String, ClinicalReport>, async_graphql::Error> {
        self.load_cached(keys).await
    }
}

#[allow(clippy::missing_errors_doc)]
pub async fn load_clinical_reports(
    ctx: &Context<'_>,
    ids: &[String],
) -> async_graphql::Result<Vec<ClinicalReport>> {
    load_ordered(
        ctx.data_unchecked::<DataLoader<ClinicalReportLoader>>(),
        ids,
    )
    .await
}

#[allow(clippy::missing_errors_doc)]
pub async fn load_clinical_report(
    ctx: &Context<'_>,
    id: &str,
) -> async_graphql::Result<Option<ClinicalReport>> {
    ctx.data_unchecked::<DataLoader<ClinicalReportLoader>>()
        .load_one(id.to_string())
        .await
}

// ---- resolvers ----

#[derive(Default)]
pub struct ClinicalReportQuery;

#[Object]
impl ClinicalReportQuery {
    /// Retrieve a clinical report by an identifier.
    async fn clinical_report(
        &self,
        ctx: &Context<'_>,
        #[graphql(desc = "Clinical Report ID.")] clinical_report_id: String,
    ) -> async_graphql::Result<Option<ClinicalReport>> {
        load_clinical_report(ctx, &clinical_report_id).await
    }

    /// Retrieve a list of clinical reports by identifiers.
    async fn clinical_reports(
        &self,
        ctx: &Context<'_>,
        #[graphql(desc = "List of Clinical Report IDs.")] clinical_reports_ids: Vec<String>,
    ) -> async_graphql::Result<Vec<ClinicalReport>> {
        load_clinical_reports(ctx, &clinical_reports_ids).await
    }
}
