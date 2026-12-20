//! GWAS credible sets evidence: fine-mapped GWAS signals whose locus-to-gene (L2G) model
//! prioritises the target, for the disease the study's trait is mapped to.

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
    entity::{credible_set::FineMappingMethod, variant::Chromosome},
    query::{
        paginate::Paged,
        sort::{Sort, SortDirection},
        sql::{Column, OrderBy, PageSpec, Table, ValueKind, build, column_subset, columns},
    },
};

// ---- model ----

/// A GWAS credible sets evidence, as shown in the evidence page's GWAS associations table.
// A page selects these fields' columns from `evidence_gwas_credible_sets_view`, in this order. The
// credible set's and its study's fields are null when the credible set or study isn't found.
#[derive(Debug, Clone, Row, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
#[graphql(complex)]
pub struct EvidenceGwasCredibleSets {
    /// Identifier of the disease/target evidence.
    id: String,
    /// Locus-to-gene (L2G) score of the target for the credible set.
    score: f64,
    /// Identifier of the disease the study's trait is mapped to.
    disease_id: String,
    /// Name of the disease. Null if the disease isn't found.
    disease_name: Option<String>,
    /// Identifier of the target prioritised by L2G.
    target_id: String,
    /// Identifier of the credible set supporting this evidence.
    #[graphql(name = "credibleSetId")]
    study_locus_id: String,
    /// Identifier of the credible set's lead variant.
    lead_variant_id: Option<String>,
    /// Chromosome of the lead variant.
    lead_chromosome: Option<Chromosome>,
    /// Position of the lead variant (`GRCh38`).
    lead_position: Option<u32>,
    /// Mantissa of the lead variant's p-value.
    #[graphql(name = "pValueMantissa")]
    lead_p_value_mantissa: Option<f32>,
    /// Exponent of the lead variant's p-value.
    #[graphql(name = "pValueExponent")]
    lead_p_value_exponent: Option<i32>,
    /// Effect size of the lead variant.
    #[graphql(name = "beta")]
    lead_beta: Option<f64>,
    /// Fine-mapping method used to derive the credible set.
    fine_mapping_method: Option<FineMappingMethod>,
    /// Confidence level of the credible set, from 1 (PICS on a reported top hit) to 4 (`SuSiE`
    /// with in-sample LD); 0 means unknown.
    #[graphql(name = "confidence")]
    credible_set_confidence: Option<u8>,
    /// Identifier of the GWAS study.
    study_id: Option<String>,
    /// Identifier of the project the study comes from.
    #[graphql(name = "projectId")]
    study_project_id: Option<String>,
    /// Trait, derived from source, analysed in the study.
    #[graphql(name = "traitFromSource")]
    study_trait_from_source: Option<String>,
    /// First author of the publication that references the study.
    #[graphql(name = "publicationFirstAuthor")]
    study_publication_first_author: Option<String>,
    /// Date of the publication that references the study.
    #[graphql(name = "publicationDate")]
    study_publication_date: Option<String>,
    /// PubMed identifier of the publication that references the study [bioregistry:pubmed].
    #[graphql(name = "pubmedId")]
    study_pubmed_id: Option<String>,
    /// Number of samples tested in the study.
    #[graphql(name = "nSamples")]
    study_n_samples: Option<u32>,
}

#[ComplexObject]
impl EvidenceGwasCredibleSets {
    /// Reference allele of the lead variant.
    async fn lead_reference_allele(&self) -> Option<&str> { self.lead_allele(2) }

    /// Alternate allele of the lead variant.
    async fn lead_alternate_allele(&self) -> Option<&str> { self.lead_allele(3) }
}

impl EvidenceGwasCredibleSets {
    // Variant ids are `chromosome_position_reference_alternate`.
    fn lead_allele(&self, part: usize) -> Option<&str> {
        self.lead_variant_id.as_deref()?.split('_').nth(part)
    }
}

impl Table for EvidenceGwasCredibleSets {
    type Col = EvidenceGwasCredibleSetsCol;
    const NAME: &'static str = "evidence_gwas_credible_sets_view";
    const COLUMNS: &'static [&'static str] = <Self as Row>::COLUMN_NAMES;
    const TIE_BREAKER: &'static str = "id";
}

columns!(EvidenceGwasCredibleSetsCol {
    Id                     => "id"                     : Str,
    DiseaseId => "diseaseId" : Str,
    TargetId => "targetId" : Str,
    Score                  => "score"                  : F64,
    DiseaseName            => "diseaseName"            : Str,
    CredibleSetId          => "studyLocusId"          : Str,
    LeadVariantId          => "leadVariantId"          : Str,
    // Enum8 in ClickHouse, ordered by its numeric value.
    LeadChromosome         => "leadChromosome"         : I64,
    LeadPosition           => "leadPosition"           : I64,
    PValueMantissa         => "leadPValueMantissa"         : F64,
    PValueExponent         => "leadPValueExponent"         : I64,
    Beta                   => "leadBeta"                   : F64,
    // Nullable Enum8: searched by name; `ifNull` on the enum itself fails for a null.
    FineMappingMethod      => "toString(fineMappingMethod)" : Str,
    // Level from 0 (unknown) to 4 (best).
    Confidence             => "credibleSetConfidence"             : I64,
    StudyId                => "studyId"                : Str,
    TraitFromSource        => "studyTraitFromSource"        : Str,
    PublicationFirstAuthor => "studyPublicationFirstAuthor" : Str,
    PublicationDate        => "studyPublicationDate"        : Str,
    NSamples               => "studyNSamples"               : U64,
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

    fn to_spec(&self) -> Result<PageSpec<EvidenceGwasCredibleSets>> {
        let mut filters = self.scope.index_filters(
            EvidenceGwasCredibleSetsCol::DiseaseId,
            EvidenceGwasCredibleSetsCol::TargetId,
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

/// Fields available for sorting.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Enum, Hash)]
#[graphql(name = "EvidenceGwasCredibleSetsSortField")]
pub enum SortField {
    /// Evidence score, which is the target's locus-to-gene (L2G) score.
    Score,
    /// Lead variant, by genomic position.
    LeadVariant,
    /// Number of samples in the study.
    SampleSize,
    /// P-value of the lead variant.
    PValue,
    /// Effect size of the lead variant.
    Beta,
    /// By confidence level, from PICS on a reported top hit up to `SuSiE` with in-sample LD.
    Confidence,
}

const DEFAULT_SORT: [Sort<SortField>; 1] = [Sort {
    key: SortField::Score,
    direction: SortDirection::Descending,
}];

impl SortField {
    pub(crate) fn default_sort() -> Vec<Sort<Self>> { DEFAULT_SORT.to_vec() }

    fn as_order_by(self, dir: SortDirection) -> Vec<OrderBy<EvidenceGwasCredibleSetsCol>> {
        use EvidenceGwasCredibleSetsCol as C;
        let cols: &[C] = match self {
            Self::Score => &[C::Score],
            Self::LeadVariant => &[C::LeadChromosome, C::LeadPosition, C::LeadVariantId],
            Self::SampleSize => &[C::NSamples],
            Self::PValue => &[C::PValueExponent, C::PValueMantissa],
            Self::Beta => &[C::Beta],
            Self::Confidence => &[C::Confidence],
        };
        OrderBy::each(cols, dir)
    }
}

// ---- search ----

column_subset! {
    /// Text fields that `search` can match against: the text shown in the table.
    #[derive(Debug, Clone, Copy, Eq, PartialEq, Ord, PartialOrd, Hash, Enum, EnumIter)]
    #[graphql(name = "EvidenceGwasCredibleSetsSearchField")]
    pub enum SearchField => EvidenceGwasCredibleSetsCol {
        LeadVariantId,
        TraitFromSource,
        DiseaseName,
        StudyId,
        FineMappingMethod,
        PublicationFirstAuthor,
        PublicationDate,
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
    evidences: Paged<EvidenceGwasCredibleSets>,
}

#[derive(From)]
pub struct EvidenceGwasCredibleSetsLoader {
    ch: ClickHouse,
}

impl Loader<QueryParams> for EvidenceGwasCredibleSetsLoader {
    type Value = Paged<EvidenceGwasCredibleSets>;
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
pub async fn load_evidence_gwas_credible_sets(
    ctx: &Context<'_>,
    key: QueryParams,
) -> Result<Paged<EvidenceGwasCredibleSets>> {
    if key.scope.is_empty() {
        return Ok(Paged::default());
    }
    Ok(ctx
        .data_unchecked::<DataLoader<EvidenceGwasCredibleSetsLoader>>()
        .load_one(key)
        .await?
        .unwrap_or_default())
}
