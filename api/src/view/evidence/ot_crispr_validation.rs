//! OT CRISPR validation evidence (PPP only): targets from OTAR primary projects validated by the
//! Open Targets validation lab in cancer cell lines.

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
    entity::evidence::{Assay, DiseaseCellLine, NameDescription},
    query::{
        paginate::Paged,
        sort::{Sort, SortDirection},
        sql::{Column, OrderBy, PageSpec, Table, ValueKind, build, column_subset, columns},
    },
};

const DATASOURCE: &str = "ot_crispr_validation";

// ---- model ----

/// An OT CRISPR validation evidence, as shown in the evidence page's OT validation table.
///
/// Rows are decoded by position, so field order must match the column order of
/// `src/sql/evidence/ot_crispr_validation.sql`. Update both together.
#[derive(Debug, Clone, Row, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct EvidenceOtCrisprValidation {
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
    /// OTAR project code of the validation project, e.g. `OTAR2059`.
    project_id: Option<String>,
    /// OTAR project code of the primary project the target comes from.
    primary_project_id: Option<String>,
    /// Whether the target was a hit in the primary project's screen.
    primary_project_hit: Option<bool>,
    /// Description of the validation experiment.
    study_overview: Option<String>,
    /// Cancer cell lines the target was validated in.
    disease_cell_lines: Vec<DiseaseCellLine>,
    /// Biomarkers of the cell lines.
    biomarker_list: Vec<NameDescription>,
    /// Validation lab assays and whether the target was a hit in each.
    assays: Vec<Assay>,
    /// Validation lab assessments, e.g. `No evidence of toxicity`.
    assessments: Vec<String>,
    /// Effect size of the target perturbation.
    resource_score: Option<f64>,
    /// Release version of the validation data.
    release_version: Option<String>,
}

impl Table for EvidenceOtCrisprValidation {
    type Col = EvidenceOtCrisprValidationCol;
    const NAME: &'static str = include_str!("../../sql/evidence/ot_crispr_validation.sql");
    const TIE_BREAKER: &'static str = "id";
}

columns!(EvidenceOtCrisprValidationCol {
    Id                => "id"                                              : Str,
    Score             => "score"                                           : F64,
    // Hits first when descending; unknown sorts as not a hit.
    PrimaryProjectHit => "toUInt64(ifNull(primaryProjectHit, false))"      : U64,
    DiseaseName       => "diseaseName"                                     : Str,
    PrimaryProjectId  => "primaryProjectId"                                : Str,
    CellLines         => "arrayMap(c -> ifNull(c.name, ''), diseaseCellLines)" : StrArray,
    Biomarkers        => "arrayFlatten(arrayMap(b -> [b.name, b.description], biomarkerList))" : StrArray,
    Assays            => "arrayMap(a -> ifNull(a.shortName, ''), assays)"  : StrArray,
    Assessments       => "assessments"                                     : StrArray,
    ReleaseVersion    => "releaseVersion"                                  : Str,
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

    fn to_spec(&self) -> Result<PageSpec<EvidenceOtCrisprValidation>> {
        let mut filters = vec![
            self.scope
                .candidate_filter(EvidenceOtCrisprValidationCol::Id, DATASOURCE)?,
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

/// Fields available for sorting: the sortable columns of the PPP OT validation table, plus the
/// score it is ordered by by default.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Enum, Hash)]
#[graphql(name = "EvidenceOtCrisprValidationSortField")]
pub enum SortField {
    /// Evidence score.
    Score,
    /// Disease name.
    Disease,
    /// Whether the target was a hit in the primary project.
    PrimaryProjectHit,
}

/// The PPP OT validation table's default: the order the evidence comes in, highest score first.
const DEFAULT_SORT: [Sort<SortField>; 1] = [Sort {
    key: SortField::Score,
    direction: SortDirection::Descending,
}];

impl SortField {
    pub(crate) fn default_sort() -> Vec<Sort<Self>> { DEFAULT_SORT.to_vec() }

    fn as_order_by(self, dir: SortDirection) -> Vec<OrderBy<EvidenceOtCrisprValidationCol>> {
        use EvidenceOtCrisprValidationCol as C;
        let cols: &[C] = match self {
            Self::Score => &[C::Score],
            Self::Disease => &[C::DiseaseName],
            Self::PrimaryProjectHit => &[C::PrimaryProjectHit],
        };
        OrderBy::each(cols, dir)
    }
}

// ---- search ----

column_subset! {
    /// Text fields that `search` can match against: the text shown in the table.
    #[derive(Debug, Clone, Copy, Eq, PartialEq, Ord, PartialOrd, Hash, Enum, EnumIter)]
    #[graphql(name = "EvidenceOtCrisprValidationSearchField")]
    pub enum SearchField => EvidenceOtCrisprValidationCol {
        DiseaseName,
        PrimaryProjectId,
        CellLines,
        Biomarkers,
        Assays,
        Assessments,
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
    evidences: Paged<EvidenceOtCrisprValidation>,
}

#[derive(From)]
pub struct EvidenceOtCrisprValidationLoader {
    ch: ClickHouse,
}

impl Loader<QueryParams> for EvidenceOtCrisprValidationLoader {
    type Value = Paged<EvidenceOtCrisprValidation>;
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
pub async fn load_evidence_ot_crispr_validation(
    ctx: &Context<'_>,
    key: QueryParams,
) -> Result<Paged<EvidenceOtCrisprValidation>> {
    if key.scope.is_empty() {
        return Ok(Paged::default());
    }
    Ok(ctx
        .data_unchecked::<DataLoader<EvidenceOtCrisprValidationLoader>>()
        .load_one(key)
        .await?
        .unwrap_or_default())
}
