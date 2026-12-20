//! Cancer Gene Census evidence: somatic mutations in cancer genes curated by COSMIC.

use std::collections::HashMap;

use async_graphql::{
    ComplexObject, Context, Enum, Error, Result, SimpleObject,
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

// ---- model ----

/// One mutation type observed for a disease/target pair, with its sample counts.
// Fields in the order of the view's `mutatedSamples` elements.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct EvidenceCancerGeneCensusMutation {
    /// Sequence Ontology identifier of the functional consequence.
    functional_consequence_id: String,
    /// Number of samples with a mutation in the target.
    number_mutated_samples: u32,
    /// Number of samples tested.
    number_samples_tested: u32,
    /// Number of mutated samples with this mutation type.
    number_samples_with_mutation_type: u32,
    /// Label of the functional consequence, the mutation type.
    functional_consequence_label: Option<String>,
}

/// A Cancer Gene Census evidence, as shown in the evidence page's Cancer Gene Census table.
// A page selects these fields' columns from `evidence_cancer_gene_census_view`, in this order.
#[derive(Debug, Clone, Row, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
#[graphql(complex)]
pub struct EvidenceCancerGeneCensus {
    /// Identifier of the disease/target evidence.
    id: String,
    /// Score of the evidence reflecting the strength of the disease/target relationship.
    score: f64,
    /// Identifier of the disease for which the target is associated in this evidence.
    disease_id: String,
    /// Name of the disease. Null if the disease isn't found.
    disease_name: Option<String>,
    /// Identifier of the target for which the disease is associated in this evidence.
    target_id: String,
    /// Approved symbol of the target. Null if the target isn't found.
    target_approved_symbol: Option<String>,
    /// Mutation types with their sample counts.
    mutated_samples: Vec<EvidenceCancerGeneCensusMutation>,
    /// List of PubMed or preprint reference identifiers.
    literature: Vec<String>,
}

#[ComplexObject]
impl EvidenceCancerGeneCensus {
    /// Fraction of tested samples that are mutated, 0 to 1. 0 if the totals are unknown.
    async fn mutated_samples_ratio(&self) -> f64 {
        // Every mutation type of an evidence carries the same two totals.
        self.mutated_samples.first().map_or(0., |m| {
            f64::from(m.number_mutated_samples) / f64::from(m.number_samples_tested.max(1))
        })
    }
}

impl Table for EvidenceCancerGeneCensus {
    type Col = EvidenceCancerGeneCensusCol;
    const NAME: &'static str = "evidence_cancer_gene_census_view";
    const COLUMNS: &'static [&'static str] = <Self as Row>::COLUMN_NAMES;
    const TIE_BREAKER: &'static str = "id";
}

columns!(EvidenceCancerGeneCensusCol {
    Id                  => "id"                                 : Str,
    DiseaseId => "diseaseId" : Str,
    TargetId => "targetId" : Str,
    DiseaseName         => "diseaseName"                        : Str,
    MutationTypes       => "arrayMap(m -> m.functionalConsequenceLabel, mutatedSamples)" : StrArray,
    MutatedSamplesRatio => "mutatedSamples[1].numberMutatedSamples / greatest(mutatedSamples[1].numberSamplesTested, 1)" : F64,
    Literature          => "literature"                         : StrArray,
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

    fn to_spec(&self) -> Result<PageSpec<EvidenceCancerGeneCensus>> {
        let mut filters = self.scope.index_filters(
            EvidenceCancerGeneCensusCol::DiseaseId,
            EvidenceCancerGeneCensusCol::TargetId,
        )?;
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

/// Fields available for sorting. The table only sorts by the mutated over total samples.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Enum, Hash)]
#[graphql(name = "EvidenceCancerGeneCensusSortField")]
pub enum SortField {
    /// Mutated over total samples.
    MutatedSamples,
}

const DEFAULT_SORT: [Sort<SortField>; 1] = [Sort {
    key: SortField::MutatedSamples,
    direction: SortDirection::Descending,
}];

impl SortField {
    pub(crate) fn default_sort() -> Vec<Sort<Self>> { DEFAULT_SORT.to_vec() }

    fn as_order_by(self, dir: SortDirection) -> Vec<OrderBy<EvidenceCancerGeneCensusCol>> {
        use EvidenceCancerGeneCensusCol as C;
        let cols: &[C] = match self {
            Self::MutatedSamples => &[C::MutatedSamplesRatio],
        };
        OrderBy::each(cols, dir)
    }
}

// ---- search ----

column_subset! {
    /// Text fields that `search` can match against: the disease/phenotype, mutation type and
    /// literature columns of the table.
    #[derive(Debug, Clone, Copy, Eq, PartialEq, Ord, PartialOrd, Hash, Enum, EnumIter)]
    #[graphql(name = "EvidenceCancerGeneCensusSearchField")]
    pub enum SearchField => EvidenceCancerGeneCensusCol {
        DiseaseName,
        MutationTypes,
        Literature,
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
    evidences: Paged<EvidenceCancerGeneCensus>,
}

#[derive(From)]
pub struct EvidenceCancerGeneCensusLoader {
    ch: ClickHouse,
}

impl Loader<QueryParams> for EvidenceCancerGeneCensusLoader {
    type Value = Paged<EvidenceCancerGeneCensus>;
    type Error = Error;

    async fn load(&self, keys: &[QueryParams]) -> Result<HashMap<QueryParams, Self::Value>> {
        let rendered = keys
            .iter()
            .map(|k| k.to_spec().map(|spec| spec.render()))
            .collect::<Result<Vec<_>>>()?;

        let rows = build(&self.ch, &rendered).fetch_all::<BatchRow>().await?;

        Ok(rows
            .into_iter()
            .map(|row| (keys[row.key].clone(), row.evidences))
            .collect())
    }
}

/// # Errors
/// If the `ClickHouse` query fails.
pub async fn load_evidence_cancer_gene_census(
    ctx: &Context<'_>,
    key: QueryParams,
) -> Result<Paged<EvidenceCancerGeneCensus>> {
    if key.scope.is_empty() {
        return Ok(Paged::default());
    }
    Ok(ctx
        .data_unchecked::<DataLoader<EvidenceCancerGeneCensusLoader>>()
        .load_one(key)
        .await?
        .unwrap_or_default())
}
