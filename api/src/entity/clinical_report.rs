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
    datasource::clickhouse::{ClickHouse, from_nullable_string_opt, from_string},
    entity::{
        date::Date,
        disease::{Disease, load_disease},
        drug::{Drug, load_drug},
    },
    query::{
        cache::{CachedLoader, entity_cache},
        load_ordered,
    },
};

// ---- models ----

/// Kind of clinical evidence the report describes.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Enum)]
pub enum ClinicalReportType {
    /// Clinical evidence informing about a drug/disease claim.
    Indication,
    /// Clinical evidence informing about a drug's safety event.
    Safety,
}

/// Nature of the record the report originates from.
#[derive(Debug, Clone, Copy, Deserialize, Eq, PartialEq, Enum)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
#[graphql(rename_items = "SCREAMING_SNAKE_CASE")]
pub enum Origin {
    /// TODO DESCRIPTION: Clinical trial record.
    ClinicalTrial,
    /// TODO DESCRIPTION: Drug label record.
    DrugLabel,
    /// TODO DESCRIPTION: Regulatory agency record.
    RegulatoryAgency,
    /// TODO DESCRIPTION: Curated resource record.
    CuratedResource,
}

// TODO: more descriptive descriptions.
// Numbered as pos's `Enum8`, not in stage order: sort with `rank`.
/// Clinical stage of the report.
#[derive(
    Debug, Clone, Copy, Deserialize_repr, Eq, PartialEq, Enum, strum::EnumIter, strum::IntoStaticStr,
)]
#[repr(i8)]
#[graphql(rename_items = "SCREAMING_SNAKE_CASE")]
#[strum(serialize_all = "SCREAMING_SNAKE_CASE")]
pub enum ClinicalStage {
    /// Unknown phase.
    Unknown = 1,
    /// Preclinical stage.
    Preclinical = 2,
    /// Ind.
    Ind = 3,
    /// Early phase 1.
    #[graphql(name = "EARLY_PHASE_1")]
    #[strum(serialize = "EARLY_PHASE_1")]
    EarlyPhase1 = 4,
    /// Phase 1.
    #[graphql(name = "PHASE_1")]
    #[strum(serialize = "PHASE_1")]
    Phase1 = 5,
    /// Phase 1/2.
    #[graphql(name = "PHASE_1_2")]
    #[strum(serialize = "PHASE_1_2")]
    Phase12 = 6,
    /// Phase 2.
    #[graphql(name = "PHASE_2")]
    #[strum(serialize = "PHASE_2")]
    Phase2 = 7,
    /// Phase 2/3.
    #[graphql(name = "PHASE_2_3")]
    #[strum(serialize = "PHASE_2_3")]
    Phase23 = 8,
    /// Phase 3.
    #[graphql(name = "PHASE_3")]
    #[strum(serialize = "PHASE_3")]
    Phase3 = 9,
    /// Preapproval.
    Preapproval = 10,
    /// The drog is approved for general use.
    Approval = 11,
    /// Phase 4.
    #[graphql(name = "PHASE_4")]
    #[strum(serialize = "PHASE_4")]
    Phase4 = 12,
    /// The drug has been Withdrawn.
    Withdrawal = 13,
}

impl ClinicalStage {
    /// Rank for sorting by stage, as in the clinical SQL: withdrawal sits just above unknown.
    #[must_use]
    pub const fn rank(self) -> u8 {
        match self {
            Self::Unknown => 0,
            Self::Withdrawal => 1,
            stage => stage as u8,
        }
    }
}

/// Type of clinical study.
#[derive(Debug, Clone, Copy, Deserialize, Eq, PartialEq, Enum)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
#[graphql(rename_items = "SCREAMING_SNAKE_CASE")]
pub enum TrialStudyType {
    /// Interventional.
    Interventional,
    /// Observational.
    Observational,
    /// Expanded access.
    ExpandedAccess,
}

/// Source that provided the clinical report.
#[derive(Debug, Clone, Copy, Deserialize, Eq, PartialEq, Enum)]
pub enum Provider {
    /// ChEMBL.
    #[serde(rename = "ChEMBL")]
    #[graphql(name = "ChEMBL")]
    Chembl,
    /// Therapeutic Target Database.
    #[serde(rename = "TTD")]
    Ttd,
    /// Aggregate Analysis of ClinicalTrials.gov.
    #[serde(rename = "AACT")]
    Aact,
    /// European Medicines Agency.
    #[serde(rename = "EMA")]
    Ema,
    /// Pharmaceuticals and Medical Devices Agency.
    #[serde(rename = "PMDA")]
    Pmda,
    /// Food and Drug Administration.
    #[serde(rename = "FDA")]
    Fda,
}

#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
#[graphql(complex)]
pub struct ClinicalReportDrugListItem {
    /// Drug name as reported in the source.
    drug_from_source: String,
    /// Open Targets molecule identifier.
    #[graphql(skip)]
    drug_id: String,
}

#[ComplexObject]
impl ClinicalReportDrugListItem {
    /// Drug in the clinical report.
    async fn drug(&self, ctx: &Context<'_>) -> async_graphql::Result<Drug> {
        load_drug(ctx, self.drug_id.clone())
            .await?
            .ok_or_else(|| async_graphql::Error::new("drug not found"))
    }
}

/// Lead sponsor associated with the clinical trial.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct TrialSponsor {
    /// Classification of the lead trial sponsor (e.g. INDUSTRY, NIH, OTHER).
    agency_class: Option<String>,
    /// Name of the lead sponsor associated with the clinical trial.
    name: Option<String>,
}

/// Literature references associated with the clinical trial.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct TrialLiterature {
    /// PubMed identifier of the reference, when the source records one.
    id: String,
    /// How the reference relates to the trial: RESULT and DERIVED report its outcome, BACKGROUND
    /// is literature its authors cited.
    #[graphql(name = "referenceType")]
    r#type: String,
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
    disease_id: String,
}

#[ComplexObject]
impl ClinicalDiseaseListItem {
    /// Disease in the clinical report.
    async fn disease(&self, ctx: &Context<'_>) -> async_graphql::Result<Option<Disease>> {
        match load_disease(ctx, self.disease_id.clone()).await? {
            Some(disease) => Ok(Some(disease)),
            None => Ok(None),
        }
    }
}

/// Side effects or adverse events associated with the clinical report.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
#[graphql(complex)]
pub struct ClinicalSideEffectListItem {
    /// Open Targets disease identifier for the side effect.
    #[graphql(skip)]
    disease_id: Option<String>,
    /// Side effect disease name as reported in the source.
    disease_from_source: Option<String>,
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
    source: String,
    /// Clinical stage of the report.
    clinical_stage: ClinicalStage,
    /// Clinical phase as reported in the source.
    phase_from_source: Option<String>,
    /// Kind of evidence the report describes: INDICATION for a drug/disease claim, SAFETY for a
    /// drug warning.
    #[graphql(name = "evidenceType")]
    #[serde(deserialize_with = "from_nullable_string_opt")]
    r#type: Option<String>,
    /// Title of the clinical report.
    title: Option<String>,
    /// Type of clinical study (e.g. Interventional, Observational).
    #[serde(deserialize_with = "from_nullable_string_opt")]
    trial_study_type: Option<TrialStudyType>,
    /// Brief description of the clinical trial.
    trial_description: Option<String>,
    /// Number of arms in the clinical trial.
    trial_number_of_arms: Option<i32>,
    /// Start date of the clinical trial.
    trial_start_date: Option<Date>,
    /// Literature references associated with the clinical trial.
    trial_literature: Vec<TrialLiterature>,
    /// Overall status of the clinical trial (e.g. Completed, Terminated).
    trial_overall_status: Option<String>,
    /// Reason provided for stopping the clinical trial.
    trial_why_stopped: Option<String>,
    /// Primary purpose of the clinical trial (e.g. Treatment, Prevention).
    trial_primary_purpose: Option<String>,
    /// Phase of the clinical trial.
    trial_phase: Option<String>,
    /// Categories describing reasons why the trial was stopped.
    trial_stop_reason_categories: Vec<String>,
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
    year: Option<i32>,
    /// Side effects or adverse events associated with the clinical report.
    side_effects: Vec<ClinicalSideEffectListItem>,
    /// Official title of the clinical trial as registered.
    trial_official_title: Option<String>,
    /// URL linking to the source record.
    url: Option<String>,
    /// Nature of the record the report originates from.
    #[serde(deserialize_with = "from_string")]
    origin: Origin,
    /// Resource or organisation that distributes the data fetched from the primary source.
    #[serde(deserialize_with = "from_string")]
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
            .query("SELECT ?fields FROM clinical_report WHERE id IN ?")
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

#[cfg(test)]
mod tests {
    use strum::IntoEnumIterator;

    use super::ClinicalStage;

    #[test]
    fn stage_rank_matches_the_clinical_sql_order() {
        let mut stages: Vec<_> = ClinicalStage::iter().collect();
        stages.sort_by_key(|s| s.rank());
        let names: Vec<&str> = stages.into_iter().map(Into::into).collect();
        assert_eq!(
            names,
            [
                "UNKNOWN",
                "WITHDRAWAL",
                "PRECLINICAL",
                "IND",
                "EARLY_PHASE_1",
                "PHASE_1",
                "PHASE_1_2",
                "PHASE_2",
                "PHASE_2_3",
                "PHASE_3",
                "PREAPPROVAL",
                "APPROVAL",
                "PHASE_4",
            ]
        );
    }
}
