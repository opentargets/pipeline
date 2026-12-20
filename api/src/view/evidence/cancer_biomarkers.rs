//! Cancer biomarkers evidence: genomic biomarkers of drug response in cancer, from the Cancer
//! Genome Interpreter.
//!
//! The table has no sort, so rows always come by score, highest first. It has a search on
//! joined text, so it isn't index-paged.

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
    entity::evidence::LabelledUri,
    query::{
        paginate::Paged,
        sort::SortDirection,
        sql::{Column, OrderBy, PageSpec, Table, ValueKind, build, column_subset, columns},
    },
};

// ---- model ----

/// A genetic variation biomarker.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
#[graphql(name = "EvidenceCancerBiomarkersGeneticVariation")]
// Fields in the order of the view's `biomarkers.geneticVariation` elements.
pub struct GeneticVariation {
    /// Sequence Ontology identifier of the functional consequence.
    functional_consequence_id: Option<String>,
    /// Variant identifier.
    id: Option<String>,
    /// Name of the variant biomarker, e.g. `NF1:D1644A`.
    name: String,
    /// Sequence Ontology label of the functional consequence, e.g. `somatic_variant`.
    functional_consequence_label: Option<String>,
}

/// A gene expression biomarker.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
#[graphql(name = "EvidenceCancerBiomarkersGeneExpression")]
// Fields in the order of the view's `biomarkers.geneExpression` elements.
pub struct GeneExpression {
    /// Gene Ontology identifier of the expression process.
    id: String,
    /// Raw gene expression annotation from the source, e.g. `ESR1:over`.
    name: String,
    /// Gene Ontology label of the expression process.
    label: Option<String>,
}

// The view's `biomarkers`, in its field order.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Biomarkers {
    gene_expression: Vec<GeneExpression>,
    genetic_variation: Vec<GeneticVariation>,
}

/// A cancer biomarkers evidence, as shown in the evidence page's cancer biomarkers table.
// A page selects these fields' columns from `evidence_cancer_biomarkers_view`, in this order.
#[derive(Debug, Clone, Row, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
#[graphql(complex)]
pub struct EvidenceCancerBiomarkers {
    /// Identifier of the disease/target evidence.
    id: String,
    /// Score of the evidence reflecting the strength of the disease/target relationship.
    score: f64,
    /// Identifier of the disease for which the target is associated in this evidence.
    disease_id: String,
    /// Name of the disease. Null if the disease isn't found.
    disease_name: Option<String>,
    /// Disease label from the original source.
    disease_from_source: String,
    /// Identifier of the target for which the disease is associated in this evidence.
    target_id: String,
    /// Approved symbol of the target. Null if the target isn't found.
    target_approved_symbol: Option<String>,
    /// Name of the biomarker, e.g. `BRCA1 oncogenic mutation`.
    biomarker_name: String,
    #[graphql(skip)]
    biomarkers: Biomarkers,
    /// Identifier of the drug. Null if the source's drug isn't mapped.
    drug_id: Option<String>,
    /// Name of the drug. Null if the drug isn't found.
    drug_name: Option<String>,
    /// Reported drug: the drug label from the original source.
    drug_from_source: String,
    /// Identifier of the drug response term (a disease or Gene Ontology term).
    #[graphql(name = "drugResponseId")]
    drug_response: String,
    #[graphql(skip)]
    drug_response_disease_name: Option<String>,
    #[graphql(skip)]
    drug_response_go_label: Option<String>,
    /// Source: the level of evidence, e.g. `FDA guidelines` or `Early trials`.
    confidence: String,
    /// List of PubMed or preprint reference identifiers.
    literature: Vec<String>,
    /// Links to external resources, e.g. conference abstracts.
    urls: Vec<LabelledUri>,
}

#[ComplexObject]
impl EvidenceCancerBiomarkers {
    /// Genetic variation biomarkers.
    async fn biomarker_genetic_variations(&self) -> &Vec<GeneticVariation> {
        &self.biomarkers.genetic_variation
    }

    /// Gene expression biomarkers.
    async fn biomarker_gene_expressions(&self) -> &Vec<GeneExpression> {
        &self.biomarkers.gene_expression
    }

    /// Name of the drug response, e.g. `drug resistance`. Null if the term isn't found.
    async fn drug_response_name(&self) -> Option<&String> {
        // A drug response is a disease term (e.g. drug resistance) or a GO term.
        self.drug_response_disease_name
            .as_ref()
            .or(self.drug_response_go_label.as_ref())
    }
}

impl Table for EvidenceCancerBiomarkers {
    type Col = EvidenceCancerBiomarkersCol;
    const NAME: &'static str = "evidence_cancer_biomarkers_view";
    const COLUMNS: &'static [&'static str] = <Self as Row>::COLUMN_NAMES;
    const TIE_BREAKER: &'static str = "id";
}

columns!(EvidenceCancerBiomarkersCol {
    Id               => "id"               : Str,
    DiseaseId => "diseaseId" : Str,
    TargetId => "targetId" : Str,
    Score            => "score"            : F64,
    DiseaseName      => "diseaseName"      : Str,
    BiomarkerName    => "biomarkerName"    : Str,
    DrugName         => "drugName"         : Str,
    DrugFromSource   => "drugFromSource"   : Str,
    DrugResponseName => "coalesce(drugResponseDiseaseName, drugResponseGoLabel)" : Str,
    Confidence       => "confidence"       : Str,
});

// ---- query params ----

#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub struct QueryParams {
    scope: EvidenceScope,
    search: Option<Search>,
    index: u32,
    size: u32,
}

impl QueryParams {
    #[must_use]
    pub fn new(scope: EvidenceScope, search: Option<Search>, index: u32, size: u32) -> Self {
        Self {
            scope,
            search: search.and_then(Search::normalise),
            index,
            size,
        }
    }

    fn to_spec(&self) -> Result<PageSpec<EvidenceCancerBiomarkers>> {
        use EvidenceCancerBiomarkersCol as C;
        let mut filters = self.scope.index_filters(C::DiseaseId, C::TargetId)?;
        filters.extend(self.search.as_ref().map(Search::to_filter).transpose()?);
        Ok(PageSpec {
            filters,
            // Not exposed: always by score, highest first. `TIE_BREAKER` follows.
            order_by: OrderBy::each(&[C::Score], SortDirection::Descending),
            offset: u64::from(self.index) * u64::from(self.size),
            limit: u64::from(self.size),
        })
    }
}

// ---- search ----

column_subset! {
    /// Text fields that `search` can match against: the text shown in the table.
    #[derive(Debug, Clone, Copy, Eq, PartialEq, Ord, PartialOrd, Hash, Enum, EnumIter)]
    #[graphql(name = "EvidenceCancerBiomarkersSearchField")]
    pub enum SearchField => EvidenceCancerBiomarkersCol {
        DiseaseName,
        BiomarkerName,
        DrugName,
        DrugFromSource,
        DrugResponseName,
        Confidence,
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
    evidences: Paged<EvidenceCancerBiomarkers>,
}

#[derive(From)]
pub struct EvidenceCancerBiomarkersLoader {
    ch: ClickHouse,
}

impl Loader<QueryParams> for EvidenceCancerBiomarkersLoader {
    type Value = Paged<EvidenceCancerBiomarkers>;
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
pub async fn load_evidence_cancer_biomarkers(
    ctx: &Context<'_>,
    key: QueryParams,
) -> Result<Paged<EvidenceCancerBiomarkers>> {
    if key.scope.is_empty() {
        return Ok(Paged::default());
    }
    Ok(ctx
        .data_unchecked::<DataLoader<EvidenceCancerBiomarkersLoader>>()
        .load_one(key)
        .await?
        .unwrap_or_default())
}
