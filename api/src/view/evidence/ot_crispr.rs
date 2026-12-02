//! OT CRISPR evidence (PPP only): pre-publication target-disease evidence from Open Targets
//! CRISPR screens.

use std::collections::HashMap;

use async_graphql::{
    Context, Enum, Error, Result, SimpleObject,
    dataloader::{DataLoader, Loader},
};
use clickhouse::Row;
use derive_more::From;
use serde::Deserialize;
use strum::EnumIter;

use super::EvidenceScope;
use crate::{
    datasource::clickhouse::ClickHouse,
    query::{
        paginate::Paged,
        sort::{Sort, SortDirection},
        sql::{Column, OrderBy, PageSpec, Table, ValueKind, build, column_subset, columns},
    },
};

const DATASOURCE: &str = "ot_crispr";

// ---- model ----

/// An OT CRISPR evidence, as shown in the evidence page's OT CRISPR table.
///
/// Rows are decoded by position, so field order must match the column order of
/// `src/sql/evidence/ot_crispr.sql`. Update both together.
#[derive(Debug, Clone, Row, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct EvidenceOtCrispr {
    /// Identifier of the disease/target evidence.
    id: String,
    /// Score of the evidence reflecting the strength of the disease/target relationship.
    score: f64,
    /// Identifier of the disease for which the target is associated in this evidence.
    disease_id: String,
    /// Name of the disease. Empty if the disease isn't found.
    disease_name: String,
    /// Identifier of the target for which the disease is associated in this evidence.
    target_id: String,
    /// Approved symbol of the target. Empty if the target isn't found.
    target_approved_symbol: String,
    /// OTAR project code, e.g. `OTAR2061`.
    project_id: Option<String>,
    /// Description of the OTAR project.
    project_description: Option<String>,
    /// Identifier of the screen.
    study_id: Option<String>,
    /// Description of the screen.
    study_overview: Option<String>,
    /// Phenotype the screen compares.
    contrast: Option<String>,
    /// Cell type screened.
    cell_type: Option<String>,
    /// Background of the cell line screened.
    cell_line_background: Option<String>,
    /// CRISPR library used in the screen.
    crispr_screen_library: Option<String>,
    /// Log2 fold change of the target perturbation in the screen.
    log2_fold_change_value: Option<f64>,
    /// Significance: the screen's p-value or FDR for the target.
    resource_score: Option<f64>,
    /// Tail of the statistical test, e.g. `upper tail`.
    statistical_test_tail: Option<String>,
    /// Release version of the OTAR project data.
    release_version: Option<String>,
}

impl Table for EvidenceOtCrispr {
    type Col = EvidenceOtCrisprCol;
    const NAME: &'static str = include_str!("../../sql/evidence/ot_crispr.sql");
    const TIE_BREAKER: &'static str = "id";
}

columns!(EvidenceOtCrisprCol {
    Id                  => "id"                  : Str,
    ResourceScore       => "resourceScore"       : F64,
    DiseaseName         => "diseaseName"         : Str,
    ProjectId           => "projectId"           : Str,
    Contrast            => "contrast"            : Str,
    StudyOverview       => "studyOverview"       : Str,
    CellType            => "cellType"            : Str,
    CellLineBackground  => "cellLineBackground"  : Str,
    StatisticalTestTail => "statisticalTestTail" : Str,
    ReleaseVersion      => "releaseVersion"      : Str,
});

// ---- query params ----

#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub struct QueryParams {
    scope: EvidenceScope,
    sort: Vec<Sort<SortField>>,
    search: Option<Search>,
    index: u32,
    size: u32,
}

impl QueryParams {
    #[must_use]
    pub fn new(
        scope: EvidenceScope,
        sort: Vec<Sort<SortField>>,
        search: Option<Search>,
        index: u32,
        size: u32,
    ) -> Self {
        Self {
            scope,
            sort,
            search: search.and_then(Search::normalise),
            index,
            size,
        }
    }

    fn to_spec(&self) -> Result<PageSpec<EvidenceOtCrispr>> {
        let mut filters = vec![
            self.scope
                .candidate_filter(EvidenceOtCrisprCol::Id, DATASOURCE)?,
        ];
        filters.extend(self.search.as_ref().map(Search::to_filter).transpose()?);
        Ok(PageSpec {
            filters,
            order_by: self
                .sort
                .iter()
                .flat_map(|s| s.key.as_order_by(s.direction))
                .collect(),
            offset: u64::from(self.index) * u64::from(self.size),
            limit: u64::from(self.size),
        })
    }
}

// ---- sort ----

/// Fields available for sorting: the PPP OT CRISPR table's default sort. It has no sortable
/// columns.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Enum, Hash)]
#[graphql(name = "EvidenceOtCrisprSortField")]
pub enum SortField {
    /// Significance (p-value or FDR).
    Significance,
}

/// The PPP OT CRISPR table's default: most significant first.
const DEFAULT_SORT: [Sort<SortField>; 1] = [Sort {
    key: SortField::Significance,
    direction: SortDirection::Ascending,
}];

impl SortField {
    pub(crate) fn default_sort() -> Vec<Sort<Self>> { DEFAULT_SORT.to_vec() }

    fn as_order_by(self, dir: SortDirection) -> Vec<OrderBy<EvidenceOtCrisprCol>> {
        use EvidenceOtCrisprCol as C;
        let cols: &[C] = match self {
            Self::Significance => &[C::ResourceScore],
        };
        OrderBy::each(cols, dir)
    }
}

// ---- search ----

column_subset! {
    /// Text fields that `search` can match against: the text shown in the table.
    #[derive(Debug, Clone, Copy, Eq, PartialEq, Ord, PartialOrd, Hash, Enum, EnumIter)]
    #[graphql(name = "EvidenceOtCrisprSearchField")]
    pub enum SearchField => EvidenceOtCrisprCol {
        DiseaseName,
        ProjectId,
        Contrast,
        StudyOverview,
        CellType,
        CellLineBackground,
        StatisticalTestTail,
        ReleaseVersion,
    }
}

/// Case-insensitive text search over the `SearchField`s.
pub type Search = crate::query::search::Search<SearchField>;

// ---- loader ----

/// One row of the batched query: the page of results for `keys[key]`.
#[derive(Debug, Clone, Row, Deserialize)]
#[serde(rename_all = "camelCase")]
struct BatchRow {
    key: usize,
    evidences: Paged<EvidenceOtCrispr>,
}

#[derive(From)]
pub struct EvidenceOtCrisprLoader {
    ch: ClickHouse,
}

impl Loader<QueryParams> for EvidenceOtCrisprLoader {
    type Value = Paged<EvidenceOtCrispr>;
    type Error = Error;

    async fn load(&self, keys: &[QueryParams]) -> Result<HashMap<QueryParams, Self::Value>> {
        let rendered = keys
            .iter()
            .map(|k| k.to_spec().map(|spec| spec.render()))
            .collect::<Result<Vec<_>>>()?;

        let rows = build(self.ch.client(), &rendered)
            .fetch_all::<BatchRow>()
            .await?;

        Ok(rows
            .into_iter()
            .map(|row| (keys[row.key].clone(), row.evidences))
            .collect())
    }
}

/// # Errors
/// If the `ClickHouse` query fails.
pub async fn load_evidence_ot_crispr(
    ctx: &Context<'_>,
    key: QueryParams,
) -> Result<Paged<EvidenceOtCrispr>> {
    if key.scope.is_empty() {
        return Ok(Paged::default());
    }
    Ok(ctx
        .data_unchecked::<DataLoader<EvidenceOtCrisprLoader>>()
        .load_one(key)
        .await?
        .unwrap_or_default())
}
