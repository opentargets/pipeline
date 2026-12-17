use std::{collections::HashMap, sync::LazyLock};

use async_graphql::{
    ComplexObject, Context, Enum, InputObject, Object, SimpleObject,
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
        colocalisation, l2g_predictions, label::Label, locus, study, study::StudyType, variant,
    },
    query::{
        QueryExt,
        cache::{CachedLoader, entity_cache},
        filter::Filter,
        load_ordered,
        paginate::{Page, Paged, capped_page_complexity, page_complexity},
        sort::{Sort, UniqueSortKeys},
    },
    view::{credible_set_colocalisations as csc, credible_set_variants as csv},
};

// --- models ---

/// Fine-mapping method used to derive a credible set.
#[derive(
    Debug,
    Clone,
    Copy,
    Hash,
    Eq,
    PartialEq,
    Enum,
    Deserialize_repr,
    strum::EnumIter,
    strum::IntoStaticStr,
)]
#[repr(i8)]
pub enum FineMappingMethod {
    /// Probabilistic Identification of Causal SNPs, from summary statistics or a reported top hit.
    #[graphql(name = "PICS")]
    #[strum(serialize = "PICS")]
    Pics = 1,
    /// Sum of Single Effects regression (`SuSiE`).
    #[graphql(name = "SuSiE")]
    #[strum(serialize = "SuSiE")]
    Susie = 2,
    /// `SuSiE` with an infinitesimal effects component.
    #[graphql(name = "SuSiE_inf")]
    #[strum(serialize = "SuSiE-inf")]
    SusieInf = 3,
}

/// Quality control flag of a credible set. Served as its text, which is not a GraphQL name.
#[derive(
    Debug, Clone, Copy, Eq, PartialEq, Deserialize_repr, strum::EnumIter, strum::IntoStaticStr,
)]
#[repr(i8)]
pub enum CredibleSetQualityControl {
    #[strum(serialize = "Explained by a more significant variant in the same window")]
    ExplainedInWindow = 1,
    #[strum(serialize = "Explained by a more significant variant in high LD")]
    ExplainedInLd = 2,
    #[strum(serialize = "Study does not have population annotation to resolve LD")]
    NoPopulationForLd = 3,
    #[strum(serialize = "Variant not found in LD reference")]
    VariantNotInLdReference = 4,
    #[strum(serialize = "Study locus finemapped without in-sample LD reference")]
    NoInSampleLd = 5,
    #[strum(serialize = "Subsignificant p-value")]
    SubsignificantPValue = 6,
    #[strum(serialize = "Composite association")]
    CompositeAssociation = 7,
    #[strum(serialize = "Variant inconsistency")]
    VariantInconsistency = 8,
    #[strum(serialize = "Palindrome alleles - cannot harmonize")]
    PalindromeAlleles = 9,
    #[strum(serialize = "Study locus from curated top hit")]
    CuratedTopHit = 10,
    #[strum(serialize = "Trans QTL")]
    TransQtl = 11,
    #[strum(serialize = "Lead variant is replicated in an independent study")]
    Replicated = 12,
    #[strum(serialize = "Study not found in the study index")]
    StudyNotInIndex = 13,
    #[strum(
        serialize = "Curated top hit is flagged because summary statistics are available for study"
    )]
    TopHitWithSumstats = 14,
    #[strum(serialize = "MHC region")]
    MhcRegion = 15,
    #[strum(serialize = "Chromosome not in 1:22, X, Y or MT")]
    InvalidChromosome = 16,
    #[strum(serialize = "PICS results from summary statistics available for this same study")]
    PicsWithSumstats = 17,
    #[strum(serialize = "Study locus in region explained by a SuSiE credible set")]
    ExplainedBySusie = 18,
    #[strum(serialize = "Credible set identifier repeated within its source")]
    DuplicateInSource = 19,
    #[strum(serialize = "Credible set identifier also in another source, whose copy is kept")]
    DuplicateAcrossSources = 20,
    #[strum(serialize = "Credible set has a variant with an excluding quality flag")]
    ExcludedVariant = 21,
    #[strum(serialize = "Credible set identifier is not a 32-character hexadecimal md5")]
    InvalidIdentifier = 22,
    #[strum(serialize = "Chromosome of the lead variant differs from the credible set chromosome")]
    LeadChromosomeMismatch = 23,
    #[strum(serialize = "Fine-mapping method is not supported")]
    UnsupportedMethod = 24,
    #[strum(serialize = "Study type of the source is not a supported study type")]
    UnsupportedStudyType = 25,
    #[strum(serialize = "Study type of the credible set differs from the study index")]
    StudyTypeMismatch = 26,
    #[strum(serialize = "Lead variant of the credible set has no row among its variants")]
    LeadVariantMissing = 27,
    #[strum(serialize = "Credible set variants lie on more than one chromosome")]
    MultipleChromosomes = 28,
    #[strum(serialize = "Credible set variants span more than the maximum length")]
    LocusTooLong = 29,
    #[strum(serialize = "Unresolved risk allele - cannot harmonize")]
    UnresolvedRiskAllele = 30,
}

/// 95% credible sets for GWAS and molQTL studies. Credible sets include all variants in the
/// credible set (locus) as well as the fine-mapping method and derived statistics.
#[allow(clippy::struct_field_names)]
#[derive(Debug, Clone, Row, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
#[graphql(complex)]
pub struct CredibleSet {
    /// Identifier of the credible set.
    credible_set_id: String,
    /// Identifier of the GWAS or molQTL study in which the credible set was identified.
    study_id: String,
    /// Descriptor for whether the credible set is derived from GWAS or molecular QTL.
    study_type: study::StudyType,
    /// Chromosome which the credible set is located.
    chromosome: variant::Chromosome,
    /// Identifier of the lead variant of the credible set.
    lead_variant_id: String,
    /// Position of the lead variant for the credible set (`GRCh38`).
    lead_position: u32,
    /// Mantissa value of the lead variant P-value.
    lead_p_value_mantissa: Option<f32>,
    /// Exponent value of the lead variant P-value.
    lead_p_value_exponent: Option<i32>,
    /// Beta coefficient of the lead variant, as reported by the source.
    lead_beta: Option<f64>,
    /// Standard error of the lead variant, as reported by the source.
    lead_standard_error: Option<f64>,
    /// Effect allele frequency of the lead variant.
    lead_effect_allele_frequency: Option<f32>,
    /// Sample size for the lead variant.
    lead_sample_size: Option<u32>,
    /// Start position of the region that was fine-mapped for this credible set.
    locus_start: u32,
    /// End position of the region that was fine-mapped for this credible set.
    locus_end: u32,
    /// Number of variants in the credible set.
    locus_size: u32,
    /// Method used for fine-mapping of credible set.
    fine_mapping_method: FineMappingMethod,
    /// Natural log Bayes factor for the entire credible set.
    log_bayes_factor: Option<f64>,
    /// Confidence level of the credible set, from 1 (PICS on a reported top hit) to 4 (`SuSiE`
    /// with in-sample LD); 0 means unknown.
    confidence: u8,
    /// Mean R-squared linkage disequilibrium for variants in the credible set.
    purity_mean_r2: Option<f64>,
    /// Minimum R-squared linkage disequilibrium for variants in the credible set.
    purity_min_r2: Option<f64>,
    /// Quality control flags for this credible set.
    quality_controls: Vec<Label<CredibleSetQualityControl>>,
    /// Whether this credible set is a trans-QTL.
    #[serde(deserialize_with = "crate::datasource::clickhouse::flag")]
    is_trans_qtl: bool,
}

// ---- filters ---

/// Filter for credible sets.
#[derive(Debug, InputObject)]
pub struct CredibleSetFilter {
    /// Keep credible sets whose study type is one of these.
    pub study_types: Option<Vec<study::StudyType>>,
}

impl Filter<CredibleSet> for CredibleSetFilter {
    fn matches(&self, item: &CredibleSet) -> bool {
        self.study_types
            .as_ref()
            .is_none_or(|t| t.contains(&item.study_type))
    }
}

// --- loaders ---

pub type CredibleSetCache = Cache<String, Option<CredibleSet>>;
static CREDIBLE_SET_CACHE: LazyLock<CredibleSetCache> = LazyLock::new(entity_cache);

#[derive(From)]
pub struct CredibleSetLoader {
    ch: ClickHouse,
}

impl CachedLoader for CredibleSetLoader {
    type Key = String;
    type Value = CredibleSet;

    fn cache(&self) -> &CredibleSetCache { &CREDIBLE_SET_CACHE }
    fn key_of(v: &Self::Value) -> Self::Key { v.credible_set_id.clone() }

    #[tracing::instrument(skip_all, level = "debug", fields(n = misses.len()))]
    async fn fetch(&self, misses: &[Self::Key]) -> Result<Vec<Self::Value>, async_graphql::Error> {
        self.ch
            .query("SELECT ?fields FROM credible_set_view WHERE credibleSetId IN ?")
            .bind(misses)
            .fetch_all::<CredibleSet>()
            .await
            .map_err(Into::into)
    }
}

impl Loader<String> for CredibleSetLoader {
    type Value = CredibleSet;
    type Error = async_graphql::Error;

    async fn load(
        &self,
        keys: &[String],
    ) -> Result<HashMap<String, CredibleSet>, async_graphql::Error> {
        self.load_cached(keys).await
    }
}

/// Loads credible sets by their IDs.
///
/// # Returns
/// Returns a vector of [`CredibleSet`] objects.
/// # Errors
/// Returns an error if the credible sets could not be loaded.
pub async fn load_credible_sets(
    ctx: &Context<'_>,
    ids: &[String],
) -> async_graphql::Result<Vec<CredibleSet>> {
    load_ordered(ctx.data_unchecked::<DataLoader<CredibleSetLoader>>(), ids).await
}

/// Loads a single credible set by its ID.
///
/// # Returns
/// Returns an [`Option<CredibleSet>`] object.
/// # Errors
/// Returns an error if the credible set could not be loaded.
pub async fn load_credible_set(
    ctx: &Context<'_>,
    id: String,
) -> async_graphql::Result<Option<CredibleSet>> {
    ctx.data_unchecked::<DataLoader<CredibleSetLoader>>()
        .load_one(id)
        .await
}

// ---- resolvers ----
#[derive(Default)]
pub struct CredibleSetQuery;

#[Object]
impl CredibleSetQuery {
    /// Retrieve a list of credible sets by their identifier.
    #[graphql(
        complexity = "capped_page_complexity(page, credible_set_ids.len(), child_complexity)"
    )]
    async fn credible_sets(
        &self,
        ctx: &Context<'_>,
        #[graphql(desc = "List of credible set IDs to fetch.")] credible_set_ids: Vec<String>,
        #[graphql(default, desc = "Pagination for the credible sets.")] page: Page,
    ) -> async_graphql::Result<Paged<CredibleSet>> {
        let results = load_credible_sets(ctx, &credible_set_ids).await?;
        Ok(results.query().paginate(page))
    }

    /// Retrieve a credible set by its identifier.
    async fn credible_set(
        &self,
        ctx: &Context<'_>,
        #[graphql(desc = "Credible set ID to fetch.")] credible_set_id: String,
    ) -> async_graphql::Result<Option<CredibleSet>> {
        load_credible_set(ctx, credible_set_id).await
    }
}

#[ComplexObject]
impl CredibleSet {
    /// The lead variant for the credible set.
    async fn lead_variant(
        &self,
        ctx: &Context<'_>,
    ) -> async_graphql::Result<Option<variant::Variant>> {
        variant::load_variant(ctx, self.lead_variant_id.clone()).await
    }
    /// GWAS or molQTL study in which the credible set was identified.
    async fn study(&self, ctx: &Context<'_>) -> async_graphql::Result<Option<study::Study>> {
        study::load_study(ctx, self.study_id.clone()).await
    }
    /// Predictions from Locus2gene gene assignment model.
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn l2g_predictions(
        &self,
        ctx: &Context<'_>,
        #[graphql(default, desc = "Pagination for the Locus2gene predictions.")] page: Page,
    ) -> async_graphql::Result<Paged<l2g_predictions::L2GPrediction>> {
        let l2g = l2g_predictions::load_l2g_predictions(ctx, self.credible_set_id.clone()).await?;
        Ok(l2g.unwrap_or_default().query().paginate(page))
    }
    /// Variants in the credible set, with their fine-mapping statistics.
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn locus(
        &self,
        ctx: &Context<'_>,
        #[graphql(desc = "Filter criteria to apply.")] filter: Option<locus::LocusFilter>,
        #[graphql(default, desc = "Pagination for the locus information.")] page: Page,
    ) -> async_graphql::Result<Paged<locus::Locus>> {
        let locus = locus::load_locus(ctx, self.credible_set_id.clone()).await?;
        Ok(locus
            .unwrap_or_default()
            .query()
            .filter(filter.as_ref())
            .paginate(page))
    }
    /// Flat, sortable and searchable list of the credible set's variants, for tables. Use `locus`
    /// for the full variants or to filter by variant IDs.
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn locus_view(
        &self,
        ctx: &Context<'_>,
        #[graphql(
            default_with = "csv::SortField::default_sort()",
            validator(custom = "UniqueSortKeys"),
            desc = "List of sort statements. Each field can be used at most once."
        )]
        sort: Vec<Sort<csv::SortField>>,
        #[graphql(desc = "Case-insensitive text search across the variants' text fields. \
                          Searches all fields unless `fields` is given.")]
        search: Option<csv::Search>,
        #[graphql(default, desc = "Pagination for the variants.")] page: Page,
    ) -> async_graphql::Result<Paged<csv::CredibleSetVariant>> {
        let query_params = csv::QueryParams::new(
            self.credible_set_id.clone(),
            sort,
            search,
            page.index,
            page.size,
        );
        csv::load_credible_set_variants(ctx, query_params).await
    }
    /// Flat, sortable and searchable list of this credible set's colocalisations with other
    /// credible sets, for the GWAS and molQTL colocalisation tables. Use `colocalisation` for the
    /// full colocalisations with the other credible set.
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn colocalisation_view(
        &self,
        ctx: &Context<'_>,
        #[graphql(
            validator(min_items = 1),
            desc = "Study types of the other credible set to include, e.g. `[gwas]` or \
                    `[eqtl, pqtl, ...]`."
        )]
        study_types: Vec<StudyType>,
        #[graphql(
            default_with = "csc::SortField::default_sort()",
            validator(custom = "UniqueSortKeys"),
            desc = "List of sort statements. Each field can be used at most once."
        )]
        sort: Vec<Sort<csc::SortField>>,
        #[graphql(desc = "Case-insensitive text search across the colocalisations' text \
                          fields. Searches all fields unless `fields` is given.")]
        search: Option<csc::Search>,
        #[graphql(default, desc = "Pagination for the colocalisations.")] page: Page,
    ) -> async_graphql::Result<Paged<csc::CredibleSetColocalisation>> {
        let query_params = csc::QueryParams::new(
            self.credible_set_id.clone(),
            study_types,
            sort,
            search,
            page.index,
            page.size,
        );
        csc::load_credible_set_colocalisations(ctx, query_params).await
    }
    /// GWAS-GWAS and GWAS-molQTL credible set colocalisation results. Dataset includes colocalising
    /// pairs as well as the method and statistics used to estimate the colocalisation.
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn colocalisation(
        &self,
        ctx: &Context<'_>,
        #[graphql(default, desc = "Filter criteria to apply.")]
        filter: colocalisation::ColocalisationFilter,
        #[graphql(default, desc = "Pagination for the colocalisation results.")] page: Page,
    ) -> async_graphql::Result<Paged<colocalisation::Colocalisation>> {
        let colocalisation =
            colocalisation::load_colocalisation(ctx, self.credible_set_id.clone()).await?;
        Ok(colocalisation
            .unwrap_or_default()
            .query()
            .filter(Some(&filter))
            .paginate(page))
    }
}
