use std::{cmp::Ordering, collections::HashMap, sync::LazyLock};

use async_graphql::{
    ComplexObject, Context, Enum, Object, SimpleObject,
    dataloader::{DataLoader, Loader},
};
use clickhouse::Row;
use derive_more::From;
use moka::future::Cache;
use serde::Deserialize;
use serde_repr::{Deserialize_repr, Serialize_repr};

use crate::{
    datasource::clickhouse::ClickHouse,
    entity::{
        credible_set, enhancer_to_gene,
        label::Label,
        pharmacogenomics::{
            Pharmacogenomics, Search as PharmacogenomicsSearch,
            SortField as PharmacogenomicsSortField, load_pharmacogenomics,
        },
        protein_coding_coordinates::{
            ProteinCodingCoordinateVariantLoader, ProteinCodingCoordinates,
        },
        sequence_ontology::{
            SequenceOntologyTerm, load_sequence_ontology_many, load_sequence_ontology_one,
        },
        target::{Target, TargetLoader, load_target},
    },
    query::{
        Entity, QueryExt,
        cache::{CachedLoader, entity_cache},
        load_ordered,
        paginate::{Page, Paged, capped_page_complexity, page_complexity},
        sort::{Nulls, Sort, SortDirection, SortKey, Term, UniqueSortKeys},
    },
    view::{
        evidence::by_variant::VariantEvidenceViews, variant_credible_sets as vcs,
        variant_transcript_consequences as vtc,
    },
};

// ---- models ----
/// Chromosome type.
#[derive(
    Debug,
    Clone,
    Copy,
    Hash,
    Eq,
    PartialEq,
    Ord,
    PartialOrd,
    Enum,
    Deserialize_repr,
    Serialize_repr,
    strum::EnumIter,
)]
#[repr(i8)]
#[graphql(rename_items = "lowercase")]
pub enum Chromosome {
    Chr1 = 1,
    Chr2 = 2,
    Chr3 = 3,
    Chr4 = 4,
    Chr5 = 5,
    Chr6 = 6,
    Chr7 = 7,
    Chr8 = 8,
    Chr9 = 9,
    Chr10 = 10,
    Chr11 = 11,
    Chr12 = 12,
    Chr13 = 13,
    Chr14 = 14,
    Chr15 = 15,
    Chr16 = 16,
    Chr17 = 17,
    Chr18 = 18,
    Chr19 = 19,
    Chr20 = 20,
    Chr21 = 21,
    Chr22 = 22,
    ChrX = 23,
    ChrY = 24,
    ChrMT = 25,
}

/// Method that predicted or measured a variant effect. Served as its name: `GPN-Star` is not a
/// GraphQL name.
#[derive(
    Debug, Clone, Copy, Eq, PartialEq, Deserialize_repr, strum::EnumIter, strum::IntoStaticStr,
)]
#[repr(i8)]
pub enum VariantEffectMethod {
    #[strum(serialize = "AlphaMissense")]
    AlphaMissense = 1,
    #[strum(serialize = "FoldX")]
    FoldX = 2,
    #[strum(serialize = "GERP")]
    Gerp = 3,
    #[strum(serialize = "GPN-Star")]
    GpnStar = 4,
    #[strum(serialize = "LOFTEE")]
    Loftee = 5,
    #[strum(serialize = "LossOfFunctionCuration")]
    LossOfFunctionCuration = 6,
    #[strum(serialize = "SIFT")]
    Sift = 7,
    #[strum(serialize = "VEP")]
    Vep = 8,
}

/// gnomAD population an allele frequency was measured in.
#[derive(
    Debug, Clone, Copy, Eq, PartialEq, Deserialize_repr, strum::EnumIter, strum::IntoStaticStr, Enum,
)]
#[repr(i8)]
#[graphql(rename_items = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub enum AlleleFrequencyPopulation {
    /// African/African American.
    AfrAdj = 1,
    /// Admixed American.
    AmrAdj = 2,
    /// Amish.
    AmiAdj = 3,
    /// Ashkenazi Jewish.
    AsjAdj = 4,
    /// East Asian.
    EasAdj = 5,
    /// Finnish.
    FinAdj = 6,
    /// Non-Finnish European.
    NfeAdj = 7,
    /// Middle Eastern.
    MidAdj = 8,
    /// South Asian.
    SasAdj = 9,
    /// Remaining individuals.
    RemainingAdj = 10,
}

/// Loss-of-function confidence predicted by LOFTEE.
#[derive(
    Debug, Clone, Copy, Eq, PartialEq, Deserialize_repr, strum::EnumIter, strum::IntoStaticStr, Enum,
)]
#[repr(i8)]
#[graphql(rename_items = "UPPERCASE")]
#[strum(serialize_all = "UPPERCASE")]
pub enum LofteePrediction {
    /// High confidence.
    Hc = 1,
    /// Low confidence.
    Lc = 2,
}

/// APPRIS principal or alternative isoform annotation of a transcript.
#[derive(
    Debug, Clone, Copy, Eq, PartialEq, Deserialize_repr, strum::EnumIter, strum::IntoStaticStr,
)]
#[repr(i8)]
#[strum(serialize_all = "UPPERCASE")]
pub enum Appris {
    P1 = 1,
    P2 = 2,
    P3 = 3,
    P4 = 4,
    P5 = 5,
    Pm = 6,
    A1 = 7,
    A2 = 8,
    Am = 9,
}

/// Predicted or measured effect of the variant based on various methods.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
#[graphql(complex)]
pub struct VariantEffect {
    /// Method name used to predict the effect of the variant.
    method: Label<VariantEffectMethod>,
    /// Textual assessment of the variant effect.
    assessment: Option<String>,
    /// Score of the variant effect.
    score: Option<f32>,
    /// Flagging if the variant effect is considered pathogenic.
    assessment_flag: Option<String>,
    /// Target identifier on which the variant effect is interpreted [bioregistry:ensembl].
    #[graphql(skip)]
    target_id: Option<String>,
    /// Variant effect normalised between -1 and 1.
    normalised_score: f64,
}

#[ComplexObject]
impl VariantEffect {
    /// The target (gene/protein) on which the variant effect is interpreted.
    async fn target(&self, ctx: &Context<'_>) -> async_graphql::Result<Option<Target>> {
        match &self.target_id {
            Some(target_id) => load_target(ctx, target_id.clone()).await,
            None => Ok(None),
        }
    }
}

/// Predicted consequences on transcript context.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
#[graphql(complex)]
pub struct TranscriptConsequence {
    /// The sequence ontology identifier of the consequence of the variant based on Ensembl VEP in
    /// the context of the transcript [bioregistry:so].
    #[graphql(skip)]
    variant_functional_consequence_ids: Vec<String>,
    /// Amino acid change caused by this variant on this gene.
    amino_acid_change: Option<String>,
    /// Uniprot identifiers of the gene product [bioregistry:uniprot].
    uniprot_accessions: Vec<String>,
    /// Flagging if the transcript is the canonical transcript for the gene.
    is_ensembl_canonical: bool,
    /// Affected codon in the transcript.
    codons: Option<String>,
    /// Distance of the variant from the transcript.
    distance_from_footprint: u32,
    /// Distance of the variant from the transcription start site.
    distance_from_tss: i32,
    #[allow(dead_code, reason = "read only to keep the column order")]
    #[graphql(skip)]
    appris: Option<Appris>,
    #[allow(dead_code, reason = "read only to keep the column order")]
    #[graphql(skip)]
    mane_select: Option<String>,
    /// Open Target target identifier of the transcript [bioregistry:ensembl].
    #[graphql(skip)]
    target_id: String,
    /// Ensembl VEP predicted impact of the variant on the transcript.
    impact: String,
    /// Loss-of-function prediction based on LOFTEE.
    loftee_prediction: Option<LofteePrediction>,
    /// Score assigned to transcript based on Ensembl VEP consequence.
    consequence_score: f32,
    /// Index of the transcript in the list of transcripts around the gene.
    transcript_index: u32,
    #[allow(dead_code, reason = "read only to keep the column order")]
    #[graphql(skip)]
    approved_symbol: Option<String>,
    #[allow(dead_code, reason = "read only to keep the column order")]
    #[graphql(skip)]
    biotype: String,
    /// Ensembl transcript identifier [bioregistry:ensembl].
    transcript_id: String,
    #[allow(dead_code, reason = "read only to keep the column order")]
    #[graphql(skip)]
    variant_functional_consequence_labels: Vec<Option<String>>,
    #[allow(dead_code, reason = "read only to keep the column order")]
    #[graphql(skip)]
    target_approved_symbol: Option<String>,

    // sort fields
    #[graphql(skip)]
    #[serde(skip)]
    target: Option<Target>,
}

#[ComplexObject]
impl TranscriptConsequence {
    /// The target (gene/protein) associated with the transcript.
    async fn target(&self, ctx: &Context<'_>) -> async_graphql::Result<Option<Target>> {
        load_target(ctx, self.target_id.clone()).await
    }

    /// The sequence ontology term of the consequence of the variant based on Ensembl VEP in the
    /// context of the transcript.
    async fn variant_consequences(
        &self,
        ctx: &Context<'_>,
    ) -> async_graphql::Result<Vec<SequenceOntologyTerm>> {
        load_sequence_ontology_many(ctx, &self.variant_functional_consequence_ids).await
    }
}

impl TranscriptConsequence {
    fn target_approved_symbol(&self) -> Option<&str> {
        self.target.as_ref().map(|t| t.approved_symbol.as_str())
    }

    /// Sets `target` on each `TranscriptConsequence`, for sorting by target fields.
    async fn fetch_targets(
        ctx: &Context<'_>,
        rows: &mut [TranscriptConsequence],
    ) -> async_graphql::Result<()> {
        let loader = ctx.data_unchecked::<DataLoader<TargetLoader>>();
        let ids = rows.iter().map(|tc| tc.target_id.clone());
        let targets = loader.load_many(ids).await?;

        for tc in rows {
            tc.target = targets.get(&tc.target_id).cloned();
        }
        Ok(())
    }
}

/// Cross-references for the variant in different databases.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct DbXref {
    /// Identifier of the variant in the given database.
    id: String,
    /// Name of the database the variant is referenced in.
    source: String,
}

/// Allele frequencies of the variant in different populations.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct AlleleFrequency {
    /// Name of the population where the allele frequency was measured.
    population_name: AlleleFrequencyPopulation,
    /// Frequency of the alternate allele in the population (ranging from 0 to 1).
    allele_frequency: Option<f64>,
}

/// Core variant information for all variants in the Platform.
/// Variants are included if any phenotypic information is available for the variant,
/// including GWAS or molQTL credible sets, ClinVar, Uniprot or ClinPGx.
/// The dataset includes variant metadata as well as variant effects derived from Ensembl VEP.
#[allow(clippy::struct_field_names)]
#[derive(Debug, Clone, Row, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
#[graphql(complex)]
pub struct Variant {
    /// Unique identifier for the variant following schema:
    /// {chromosome}-{position}-{referenceAllele}-{alternateAllele}.
    variant_id: String,
    /// Chromosome on which the variant is located.
    chromosome: Chromosome,
    /// Variant's position on the chromosome.
    position: u32,
    /// Reference allele for the variant.
    reference_allele: String,
    /// Alternate allele for the variant.
    alternate_allele: String,
    /// List of predicted or measured effects of the variant based on various methods.
    variant_effect: Vec<VariantEffect>,
    /// Predicted consequences on transcript context.
    #[graphql(skip)]
    transcript_consequences: Vec<TranscriptConsequence>,
    /// `RsIds` for the variant.
    rs_ids: Vec<String>,
    /// Cross-references for the variant in different databases.
    db_xrefs: Vec<DbXref>,
    /// Allele frequencies of the variant in different populations.
    allele_frequencies: Vec<AlleleFrequency>,
    /// HGVS identifier of the variant.
    hgvs_id: Option<String>,
    /// Short summary of the variant effect.
    variant_description: String,
    // embedded fields
    /// Sequence ontology identifier of the most severe consequence of the variant based on Ensembl
    /// VEP [bioregistry:so].
    #[graphql(skip)]
    most_severe_consequence_id: String,
    #[graphql(skip)]
    credible_set_ids: Vec<String>,
    #[graphql(skip)]
    pharmacogenomics_ids: Vec<u64>,
}

// ---- query utilities ----

impl Entity for TranscriptConsequence {
    fn id(&self) -> &str { &self.transcript_id }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Enum)]
pub enum TranscriptConsequenceSortField {
    /// Approved gene symbol of the target (gene/protein) associated with the transcript.
    TargetApprovedSymbol,
    #[default]
    /// Distance of the variant from the transcript.
    DistanceFromFootprint,
    /// Distance of the variant from the transcription start site.
    DistanceFromTss,
}

impl TranscriptConsequenceSortField {
    fn needs_target(self) -> bool { matches!(self, Self::TargetApprovedSymbol) }
}

impl SortKey<TranscriptConsequence> for TranscriptConsequenceSortField {
    fn compare(
        &self,
        a: &TranscriptConsequence,
        b: &TranscriptConsequence,
        direction: SortDirection,
    ) -> Ordering {
        let primary = Term::new(direction, Nulls::Last);
        match self {
            Self::TargetApprovedSymbol => {
                primary.cmp(&a.target_approved_symbol(), &b.target_approved_symbol())
            }
            Self::DistanceFromFootprint => {
                primary.cmp(&a.distance_from_footprint, &b.distance_from_footprint)
            }
            Self::DistanceFromTss => primary.cmp(&a.distance_from_tss, &b.distance_from_tss),
        }
    }
}

// ---- loaders ----

pub type VariantCache = Cache<String, Option<Variant>>;
static VARIANT_CACHE: LazyLock<VariantCache> = LazyLock::new(entity_cache);

#[derive(From)]
pub struct VariantLoader {
    ch: ClickHouse,
}

impl CachedLoader for VariantLoader {
    type Key = String;
    type Value = Variant;

    fn cache(&self) -> &VariantCache { &VARIANT_CACHE }
    fn key_of(v: &Self::Value) -> Self::Key { v.variant_id.clone() }

    #[tracing::instrument(skip_all, level = "debug", fields(n = misses.len()))]
    async fn fetch(&self, misses: &[Self::Key]) -> Result<Vec<Self::Value>, async_graphql::Error> {
        self.ch
            .query("SELECT ?fields FROM variant_view WHERE variantId IN ?")
            .bind(misses)
            .fetch_all::<Variant>()
            .await
            .map_err(Into::into)
    }
}

impl Loader<String> for VariantLoader {
    type Value = Variant;
    type Error = async_graphql::Error;

    async fn load(
        &self,
        keys: &[String],
    ) -> Result<HashMap<String, Variant>, async_graphql::Error> {
        self.load_cached(keys).await
    }
}

/// Loads variants by their IDs.
///
/// # Returns
/// Returns a vector of [`Variant`] objects.
/// # Errors
/// Returns an error if the variants could not be loaded.
pub async fn load_variants(
    ctx: &Context<'_>,
    ids: &[String],
) -> async_graphql::Result<Vec<Variant>> {
    load_ordered(ctx.data_unchecked::<DataLoader<VariantLoader>>(), ids).await
}

/// Loads a single variant by its ID.
///
/// # Returns
/// Returns an [`Option<Variant>`] object.
/// # Errors
/// Returns an error if the variant could not be loaded.
pub async fn load_variant(ctx: &Context<'_>, id: String) -> async_graphql::Result<Option<Variant>> {
    ctx.data_unchecked::<DataLoader<VariantLoader>>()
        .load_one(id)
        .await
}

// ---- resolvers ----
#[derive(Default)]
pub struct VariantQuery;

#[Object]
impl VariantQuery {
    /// Retrieve a list of variants by their identifier in the format of CHROM_POS_REF_ALT for SNPs
    /// and short indels (e.g. 19_44908684_T_C).
    #[graphql(complexity = "capped_page_complexity(page, variant_ids.len(), child_complexity)")]
    async fn variants(
        &self,
        ctx: &Context<'_>,
        #[graphql(desc = "List of variant IDs to fetch.")] variant_ids: Vec<String>,
        #[graphql(default, desc = "Pagination for the variants.")] page: Page,
    ) -> async_graphql::Result<Paged<Variant>> {
        let items = load_variants(ctx, &variant_ids).await?;
        Ok(items.query().paginate(page))
    }

    /// Retrieve a variant by identifier in the format of CHROM_POS_REF_ALT for SNPs and short
    /// indels (e.g. 19_44908684_T_C).
    async fn variant(
        &self,
        ctx: &Context<'_>,
        #[graphql(desc = "Variant ID to fetch.")] variant_id: String,
    ) -> async_graphql::Result<Option<Variant>> {
        load_variant(ctx, variant_id.clone()).await
    }
}

#[ComplexObject]
impl Variant {
    /// 95% credible sets for GWAS and molQTL studies that contain this variant. Credible sets
    /// include all variants in the credible set (locus) as well as the fine-mapping method and
    /// derived statistics.
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn credible_sets(
        &self,
        ctx: &Context<'_>,
        #[graphql(desc = "Filter criteria to apply.")] filter: Option<
            credible_set::CredibleSetFilter,
        >,
        #[graphql(default, desc = "Pagination for credible sets.")] page: Page,
    ) -> async_graphql::Result<Paged<credible_set::CredibleSet>> {
        Ok(
            credible_set::load_credible_sets(ctx, &self.credible_set_ids)
                .await?
                .query()
                .filter(filter.as_ref())
                .paginate(page),
        )
    }

    /// Flat, sortable and searchable summary of the credible sets containing this variant, for
    /// tables. Use `credibleSets` for the full credible sets with locus, L2G, colocalisation, etc.
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn credible_sets_view(
        &self,
        ctx: &Context<'_>,
        #[graphql(
            validator(min_items = 1),
            desc = "Study types to include, e.g. `[gwas]` or the QTL types."
        )]
        study_types: Vec<crate::entity::study::StudyType>,
        #[graphql(
            default_with = "vcs::SortField::default_sort()",
            validator(custom = "UniqueSortKeys"),
            desc = "List of sort statements. Each field can be used at most once."
        )]
        sort: Vec<Sort<vcs::SortField>>,
        #[graphql(desc = "Case-insensitive text search across the credible sets' text \
                          fields. Searches all fields unless `fields` is given.")]
        search: Option<vcs::Search>,
        #[graphql(default, desc = "Pagination for the credible sets.")] page: Page,
    ) -> async_graphql::Result<Paged<vcs::VariantCredibleSet>> {
        let query_params = vcs::QueryParams::new(
            self.variant_id.clone(),
            study_types,
            sort,
            search,
            page.index,
            page.size,
        );
        vcs::load_variant_credible_sets(ctx, query_params).await
    }

    /// Predicted consequences on transcript context.
    async fn transcript_consequences(
        &self,
        ctx: &Context<'_>,
        #[graphql(default, desc = "List of sort statements.")] sort: Vec<
            Sort<TranscriptConsequenceSortField>,
        >,
    ) -> async_graphql::Result<Vec<TranscriptConsequence>> {
        // If any of the sort keys is by `target.approved_symbol`, we need to fetch the targets.
        let mut rows = self.transcript_consequences.clone();
        if sort.iter().any(|s| s.key.needs_target()) {
            TranscriptConsequence::fetch_targets(ctx, &mut rows).await?;
        }
        Ok(rows.query().sort(&sort).into_vec())
    }

    /// Paginated, sortable and searchable predicted consequences on transcript context, for
    /// tables. Use `transcriptConsequences` for the full list as stored on the variant.
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn transcript_consequences_view(
        &self,
        ctx: &Context<'_>,
        #[graphql(
            default_with = "vtc::SortField::default_sort()",
            validator(custom = "UniqueSortKeys"),
            desc = "List of sort statements. Each field can be used at most once."
        )]
        sort: Vec<Sort<vtc::SortField>>,
        #[graphql(desc = "Case-insensitive text search across the gene symbol, consequence \
                          and impact. Searches all of them unless `fields` is given.")]
        search: Option<vtc::Search>,
        #[graphql(default, desc = "Pagination for the transcript consequences.")] page: Page,
    ) -> async_graphql::Result<Paged<vtc::VariantTranscriptConsequence>> {
        let query_params =
            vtc::QueryParams::new(self.variant_id.clone(), sort, search, page.index, page.size);
        vtc::load_variant_transcript_consequences(ctx, query_params).await
    }

    /// The sequence ontology term of the most severe consequence of the variant based on Ensembl
    /// VEP.
    async fn most_severe_consequence(
        &self,
        ctx: &Context<'_>,
    ) -> async_graphql::Result<Option<SequenceOntologyTerm>> {
        load_sequence_ontology_one(ctx, self.most_severe_consequence_id.clone()).await
    }
    /// Protein coding coordinates linking this variant to its amino acid-level consequences in
    /// protein products. Describes variant consequences at the protein level including amino acid
    /// changes and their positions.
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn protein_coding_coordinates(
        &self,
        ctx: &Context<'_>,
        #[graphql(default, desc = "Pagination for the protein coding coordinates.")] page: Page,
    ) -> async_graphql::Result<Paged<ProteinCodingCoordinates>> {
        let items = ctx
            .data_unchecked::<DataLoader<ProteinCodingCoordinateVariantLoader>>()
            .load_one(self.variant_id.clone())
            .await?
            .unwrap_or_default();
        Ok(items.query().paginate(page))
    }
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn enhancer_to_gene(
        &self,
        ctx: &Context<'_>,
        #[graphql(
            default_with = "enhancer_to_gene::SortField::default_sort()",
            validator(custom = "UniqueSortKeys"),
            desc = "List of sort statements. Each field can be used at most once."
        )]
        sort: Vec<Sort<enhancer_to_gene::SortField>>,
        #[graphql(desc = "Case-insensitive text search across the gene symbol, tissue/cell, \
                          interval type and study. Searches all of them unless `fields` is \
                          given.")]
        search: Option<enhancer_to_gene::Search>,
        #[graphql(default, desc = "Pagination for the enhancer-to-gene relationships.")] page: Page,
    ) -> async_graphql::Result<Paged<enhancer_to_gene::EnhancerToGene>> {
        enhancer_to_gene::load_enhancer_to_genes(
            ctx,
            self.chromosome,
            self.position,
            sort,
            search,
            page,
        )
        .await
    }

    ///Pharmacogenomics data linking this genetic variant to drug responses. Data is integrated
    /// from sources including ClinPGx and describes how genetic variants influence individual drug
    /// responses.
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn pharmacogenomics(
        &self,
        ctx: &Context<'_>,
        #[graphql(
            default_with = "PharmacogenomicsSortField::default_sort()",
            validator(custom = "UniqueSortKeys"),
            desc = "List of sort statements. Each field can be used at most once."
        )]
        sort: Vec<Sort<PharmacogenomicsSortField>>,
        #[graphql(desc = "Case-insensitive text search across the records' text fields. \
                          Searches all fields unless `fields` is given.")]
        search: Option<PharmacogenomicsSearch>,
        #[graphql(default, desc = "Pagination for the pharmacogenomics.")] page: Page,
    ) -> async_graphql::Result<Paged<Pharmacogenomics>> {
        load_pharmacogenomics(ctx, &self.pharmacogenomics_ids, sort, search, page).await
    }

    /// Target-disease evidence supported by this variant, one paged field per datasource that
    /// has variant evidence.
    async fn evidence_views(&self) -> VariantEvidenceViews {
        VariantEvidenceViews::new(self.variant_id.clone())
    }
}
