//! ENCORE evidence (PPP only): genetic interactions between gene pairs from dual CRISPR screens
//! in cancer cell lines.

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
    entity::evidence::{DiseaseCellLine, NameDescription},
    query::{
        paginate::Paged,
        sort::{Sort, SortDirection},
        sql::{Column, OrderBy, PageSpec, Table, ValueKind, build, column_subset, columns},
    },
};

const DATASOURCE: &str = "encore";

// ---- model ----

/// An ENCORE evidence, as shown in the evidence page's ENCORE table.
///
/// Rows are decoded by position, so field order must match the column order of
/// `src/sql/evidence/encore.sql`. Update both together.
#[derive(Debug, Clone, Row, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct EvidenceEncore {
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
    /// Role of the target in the screen: `Library`, `Anchor`, `Paralog` or `GIControl`.
    target_role: Option<String>,
    /// Symbol of the target's interaction partner in the gene pair, as reported by the source.
    interacting_target_from_source_id: Option<String>,
    /// Role of the interacting target in the screen: `Library`, `Anchor`, `Paralog` or
    /// `GIControl`.
    interacting_target_role: Option<String>,
    /// OTAR project code, e.g. `OTAR2062`.
    project_id: Option<String>,
    /// Cancer cell lines screened.
    disease_cell_lines: Vec<DiseaseCellLine>,
    /// Biomarkers of the cell lines.
    biomarker_list: Vec<NameDescription>,
    /// Log fold change of the cell count. Negative means an excess of cell death.
    phenotypic_consequence_log_fold_change: Option<f64>,
    /// P-value of the cell count log fold change.
    phenotypic_consequence_p_value: Option<f64>,
    /// Z-normalised HSA score of the synergy between the gene pair.
    genetic_interaction_score: Option<f64>,
    /// Type of the genetic interaction, e.g. `antagonistic`.
    genetic_interaction_type: Option<String>,
    /// Statistical method of the genetic interaction score, e.g. `HSA_Z`.
    statistical_method: Option<String>,
    /// Validation lab readouts of the gene pair. Empty if it wasn't screened.
    validation_readouts: Vec<EvidenceValidationReadout>,
    #[allow(dead_code, reason = "read only to keep the column order")]
    #[graphql(skip)]
    validation_lab_assessment_rank: f64,
    /// Release version of the ENCORE data.
    release_version: Option<String>,
}

/// A validation lab readout of an ENCORE gene pair.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct EvidenceValidationReadout {
    /// HSA value measured by the readout.
    hsa_value: Option<f64>,
    /// Whether the readout validated the interaction.
    is_validated: Option<bool>,
    /// Readout method, e.g. `CTG`, `CellTox` or `Confluence`.
    readout_method_name: Option<String>,
    /// Validation screen, e.g. `V2`.
    screen: Option<String>,
}

impl Table for EvidenceEncore {
    type Col = EvidenceEncoreCol;
    const NAME: &'static str = include_str!("../../sql/evidence/encore.sql");
    const TIE_BREAKER: &'static str = "id";
}

columns!(EvidenceEncoreCol {
    Id                      => "id"                                 : Str,
    ValidationLabAssessment => "validationLabAssessmentRank"        : F64,
    DiseaseName             => "diseaseName"                        : Str,
    TargetApprovedSymbol    => "targetApprovedSymbol"               : Str,
    InteractingTarget       => "interactingTargetFromSourceId"      : Str,
    CellLines               => "arrayMap(c -> ifNull(c.name, ''), diseaseCellLines)" : StrArray,
    Biomarkers              => "arrayFlatten(arrayMap(b -> [b.name, b.description], biomarkerList))" : StrArray,
    GeneticInteractionType  => "geneticInteractionType"             : Str,
    ValidationReadouts      => "arrayMap(r -> ifNull(r.readoutMethodName, ''), validationReadouts)" : StrArray,
    ReleaseVersion          => "releaseVersion"                     : Str,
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

    fn to_spec(&self) -> Result<PageSpec<EvidenceEncore>> {
        let mut filters = vec![
            self.scope
                .candidate_filter(EvidenceEncoreCol::Id, DATASOURCE)?,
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

/// Fields available for sorting: the sortable columns of the PPP ENCORE table.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Enum, Hash)]
#[graphql(name = "EvidenceEncoreSortField")]
pub enum SortField {
    /// Symbol of the interacting target.
    InteractingTarget,
    /// Validation lab assessment: 1 per validated readout plus 0.1 per other readout.
    ValidationLabAssessment,
}

/// The PPP ENCORE table's default: most validated first.
const DEFAULT_SORT: [Sort<SortField>; 1] = [Sort {
    key: SortField::ValidationLabAssessment,
    direction: SortDirection::Descending,
}];

impl SortField {
    pub(crate) fn default_sort() -> Vec<Sort<Self>> { DEFAULT_SORT.to_vec() }

    fn as_order_by(self, dir: SortDirection) -> Vec<OrderBy<EvidenceEncoreCol>> {
        use EvidenceEncoreCol as C;
        let cols: &[C] = match self {
            Self::InteractingTarget => &[C::InteractingTarget],
            Self::ValidationLabAssessment => &[C::ValidationLabAssessment],
        };
        OrderBy::each(cols, dir)
    }
}

// ---- search ----

column_subset! {
    /// Text fields that `search` can match against: the text shown in the table.
    #[derive(Debug, Clone, Copy, Eq, PartialEq, Ord, PartialOrd, Hash, Enum, EnumIter)]
    #[graphql(name = "EvidenceEncoreSearchField")]
    pub enum SearchField => EvidenceEncoreCol {
        DiseaseName,
        TargetApprovedSymbol,
        InteractingTarget,
        CellLines,
        Biomarkers,
        GeneticInteractionType,
        ValidationReadouts,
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
    evidences: Paged<EvidenceEncore>,
}

#[derive(From)]
pub struct EvidenceEncoreLoader {
    ch: ClickHouse,
}

impl Loader<QueryParams> for EvidenceEncoreLoader {
    type Value = Paged<EvidenceEncore>;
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
pub async fn load_evidence_encore(
    ctx: &Context<'_>,
    key: QueryParams,
) -> Result<Paged<EvidenceEncore>> {
    if key.scope.is_empty() {
        return Ok(Paged::default());
    }
    Ok(ctx
        .data_unchecked::<DataLoader<EvidenceEncoreLoader>>()
        .load_one(key)
        .await?
        .unwrap_or_default())
}
