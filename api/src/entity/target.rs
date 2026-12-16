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

#[cfg(feature = "product-ppp")]
use crate::entity::association_timeseries_ppp::{
    AggregationType, AssociationTimeseries, AssociationTimeseriesArguments, TimeseriesKey,
    load_association_timeseries,
};
use crate::{
    datasource::clickhouse::ClickHouse,
    entity::{
        association::{
            AssociationArguments, AssociationSort, Datasource, DatasourcePolicyOverride,
            DiseaseAssociation, EntityWithAssociations, TARGET_INDIRECT_WEIGHT_DEFAULT,
            load_associations,
        },
        baseline_expression::{BaselineExpression, load_baseline_expression_by_target},
        clinical_target::{self, ClinicalTarget, load_clinical_targets_from_target},
        credible_set,
        disease::Disease,
        evidence::{Evidence, EvidenceKey, load_evidences},
        gene_ontology::{GeneOntology, load_gene_ontology_one},
        interaction::{self as ti, InteractionSourceDatabase},
        mouse_phenotype::{MousePhenotype, load_mouse_phenotype_by_target},
        pharmacogenomics::{
            Pharmacogenomics, Search as PharmacogenomicsSearch,
            SortField as PharmacogenomicsSortField, load_pharmacogenomics,
        },
        publication::{Publication, PublicationArguments, load_publications},
        search_facet::FacetEntity,
        similar_entity::{SimilarEntityArguments, Similarity, load_similar_entities},
        target_essentiality::{DepMapEssentiality, load_target_essentiality_by_target},
        target_prioritisation::{TargetPrioritisations, load_target_prioritisations},
        transcript::{Transcript, chromosome_label, load_transcripts},
        variant::Chromosome,
    },
    query::{
        Entity, QueryExt,
        cache::{CachedLoader, entity_cache},
        load_ordered,
        paginate::{Page, Paged, PagedWithStats, capped_page_complexity, page_complexity},
        sort::{Sort, UniqueSortKeys},
    },
    view::{
        evidence::{EvidenceScope, EvidenceViews},
        target_credible_sets as tcs,
    },
};

// ---- models ----

/// Strand orientation of a genomic feature.
#[derive(Debug, Clone, Deserialize, Copy, Eq, PartialEq, Enum)]
pub enum Strand {
    /// Positive strand orientation.
    Positive,
    /// Negative strand orientation.
    Negative,
    /// Unknown strand orientation.
    Unknown,
}

impl From<i8> for Strand {
    fn from(strand: i8) -> Self {
        match strand {
            1 => Self::Positive,
            -1 => Self::Negative,
            _ => Self::Unknown,
        }
    }
}

/// Gene Ontology evidence code.
#[derive(
    Debug, Clone, Copy, Eq, PartialEq, Enum, Deserialize_repr, strum::EnumIter, strum::IntoStaticStr,
)]
#[repr(i8)]
#[strum(serialize_all = "UPPERCASE")]
#[graphql(rename_items = "UPPERCASE")]
pub enum GoEvidenceCode {
    /// Inferred from Experiment.
    Exp = 1,
    /// Inferred from Direct Assay.
    Ida = 2,
    /// Inferred from Physical Interaction.
    Ipi = 3,
    /// Inferred from Mutant Phenotype.
    Imp = 4,
    /// Inferred from Genetic Interaction.
    Igi = 5,
    /// Inferred from Expression Pattern.
    Iep = 6,
    /// Inferred from High Throughput Experiment.
    Htp = 7,
    /// Inferred from High Throughput Direct Assay.
    Hda = 8,
    /// Inferred from High Throughput Mutant Phenotype.
    Hmp = 9,
    /// Inferred from High Throughput Genetic Interaction.
    Hgi = 10,
    /// Inferred from High Throughput Expression Pattern.
    Hep = 11,
    /// Inferred from Biological aspect of Ancestor.
    Iba = 12,
    /// Inferred from Biological aspect of Descendant.
    Ibd = 13,
    /// Inferred from Key Residues.
    Ikr = 14,
    /// Inferred from Rapid Divergence.
    Ird = 15,
    /// Inferred from Sequence or structural Similarity.
    Iss = 16,
    /// Inferred from Sequence Orthology.
    Iso = 17,
    /// Inferred from Sequence Alignment.
    Isa = 18,
    /// Inferred from Sequence Model.
    Ism = 19,
    /// Inferred from Genomic Context.
    Igc = 20,
    /// Inferred from Reviewed Computational Analysis.
    Rca = 21,
    /// Traceable Author Statement.
    Tas = 22,
    /// Non-traceable Author Statement.
    Nas = 23,
    /// Inferred by Curator.
    Ic = 24,
    /// No biological Data available.
    Nd = 25,
    /// Inferred from Electronic Annotation.
    Iea = 26,
}

/// Gene Ontology aspect.
#[derive(
    Debug, Clone, Copy, Eq, PartialEq, Enum, Deserialize_repr, strum::EnumIter, strum::IntoStaticStr,
)]
#[repr(i8)]
#[graphql(rename_items = "UPPERCASE")]
pub enum GoAspect {
    /// Biological process.
    P = 1,
    /// Molecular function.
    F = 2,
    /// Cellular component.
    C = 3,
}

/// Type of GnomAD constraint.
#[derive(
    Debug, Clone, Copy, Eq, PartialEq, Enum, Deserialize_repr, strum::EnumIter, strum::IntoStaticStr,
)]
#[repr(i8)]
#[strum(serialize_all = "lowercase")]
#[graphql(rename_items = "lowercase")]
pub enum ConstraintType {
    /// Loss-of-function variants.
    Lof = 1,
    /// Missense variants.
    Mis = 2,
    /// Synonymous variants.
    Syn = 3,
}

/// Ensembl Compara homology type.
#[derive(
    Debug, Clone, Copy, Eq, PartialEq, Enum, Deserialize_repr, strum::EnumIter, strum::IntoStaticStr,
)]
#[repr(i8)]
#[allow(non_camel_case_types)]
pub enum HomologyType {
    /// One-to-one ortholog.
    #[graphql(name = "ortholog_one2one")]
    ortholog_one2one = 1,
    /// One-to-many ortholog.
    #[graphql(name = "ortholog_one2many")]
    ortholog_one2many = 2,
    /// Many-to-many ortholog.
    #[graphql(name = "ortholog_many2many")]
    ortholog_many2many = 3,
    /// Paralog within the same species.
    #[graphql(name = "within_species_paralog")]
    within_species_paralog = 4,
    /// Other paralog.
    #[graphql(name = "other_paralog")]
    other_paralog = 5,
    /// Gene split.
    #[graphql(name = "gene_split")]
    gene_split = 6,
    /// Paralog between species.
    #[graphql(name = "between_species_paralog")]
    between_species_paralog = 7,
    /// Alternative allele.
    #[graphql(name = "alt_allele")]
    alt_allele = 8,
    /// One-to-one homoeolog.
    #[graphql(name = "homoeolog_one2one")]
    homoeolog_one2one = 9,
    /// One-to-many homoeolog.
    #[graphql(name = "homoeolog_one2many")]
    homoeolog_one2many = 10,
    /// Many-to-many homoeolog.
    #[graphql(name = "homoeolog_many2many")]
    homoeolog_many2many = 11,
}

/// Therapeutic modality of a tractability assessment.
#[derive(
    Debug, Clone, Copy, Eq, PartialEq, Enum, Deserialize_repr, strum::EnumIter, strum::IntoStaticStr,
)]
#[repr(i8)]
#[strum(serialize_all = "UPPERCASE")]
#[graphql(rename_items = "UPPERCASE")]
pub enum TractabilityModality {
    /// Small molecule.
    Sm = 1,
    /// Antibody.
    Ab = 2,
    /// PROTAC.
    Pr = 3,
    /// Other clinical modality.
    Oc = 4,
}

/// Type of safety study. Served as its data value: `cell-based` is not a GraphQL enum name.
#[derive(
    Debug, Clone, Copy, Eq, PartialEq, Deserialize_repr, strum::EnumIter, strum::IntoStaticStr,
)]
#[repr(i8)]
#[strum(serialize_all = "kebab-case")]
pub enum SafetyStudyType {
    Biochemical = 1,
    CellBased = 2,
    Clinical = 3,
    Preclinical = 4,
}

/// The Ensembl canonical transcript of the target gene.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
#[graphql(complex)]
pub struct CanonicalTranscript {
    /// The Ensembl transcript identifier for the canonical transcript.
    id: String,
    #[graphql(skip)]
    chromosome: Chromosome,
    /// Genomic start position of the canonical transcript.
    start: u32,
    /// Genomic end position of the canonical transcript.
    end: u32,
    /// Strand orientation of the canonical transcript.
    #[graphql(skip)]
    strand: i8,
}

#[ComplexObject]
impl CanonicalTranscript {
    /// Chromosome location of the canonical transcript.
    async fn chromosome(&self) -> String { chromosome_label(self.chromosome) }

    /// Strand orientation of the canonical transcript.
    async fn strand(&self) -> Strand { Strand::from(self.strand) }
}

/// External resource link with an optional display name.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct URL {
    /// Optional human-readable label for the URL.
    nice_name: String,
    /// URL to the external resource.
    url: Option<String>,
}

/// Chemical probes related to the target. High-quality chemical probes are small molecules that can
/// be used to modulate and study the function of proteins.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct ChemicalProbe {
    /// Ensembl gene ID of the target for the chemical probe.
    target_from_source_id: String,
    /// Unique identifier for the chemical probe.
    id: String,
    /// Probe identifier from the source, used to cross-reference drug information.
    drug_from_source_id: String,
    /// Drug ID associated with the chemical probe.
    drug_id: Option<String>,
    /// Mechanism of action of the chemical probe.
    mechanism_of_action: Vec<String>,
    /// Origin of the chemical probe.
    origin: Vec<String>,
    /// Whether the chemical probe serves as a control.
    control: Option<String>,
    /// Indicates if the chemical probe is high quality.
    is_high_quality: bool,
    /// Score for chemical probes related to druggability.
    probes_drugs_score: f64,
    /// Score indicating chemical probe activity in cells.
    score_in_cells: Option<f64>,
    /// Score indicating chemical probe activity in organisms.
    score_in_organisms: Option<f64>,
    /// URLs linking to more information about the chemical probe.
    urls: Vec<URL>,
}

/// Identifier with source information.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct DBXrefs {
    /// Identifier value.
    id: String,
    /// Source database or organization providing the identifier.
    source: String,
}

/// Constraint scores for the target gene from GnomAD. Indicates gene intolerance to
/// loss-of-function mutations.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct Constraint {
    /// Type of constraint applied to the target.
    #[allow(clippy::struct_field_names)]
    constraint_type: ConstraintType,
    /// Constraint score indicating gene intolerance.
    score: Option<f32>,
    /// Expected constraint score.
    exp: Option<f32>,
    /// Observed constraint score.
    obs: Option<u32>,
    /// Observed/Expected (OE) constraint score.
    oe: Option<f32>,
    /// Lower bound of the OE constraint score.
    oe_lower: Option<f32>,
    /// Upper bound of the OE constraint score.
    oe_upper: Option<f32>,
    /// Upper rank classification for every coding gene assessed by GnomAD going from more
    /// constrained to less constrained.
    upper_rank: Option<u32>,
    /// Upper bin classification going from more constrained to less constrained.
    upper_bin: Option<u32>,
    /// Interpretable classification of constraint based on 6 bins. [GnomAD labels: 0: `very high`,
    /// 1: `high`, 2: `medium`, 3: `low`, 4: `very low`, 5: `very low`].
    upper_bin6: Option<u32>,
}

/// Genomic location information of the target gene.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
#[graphql(complex)]
pub struct GenomicLocation {
    #[graphql(skip)]
    chromosome: Chromosome,
    /// Genomic start position of the target gene.
    start: u32,
    /// Genomic end position of the target gene.
    end: u32,
    /// Strand orientation of the target gene.
    #[graphql(skip)]
    strand: i8,
}

#[ComplexObject]
impl GenomicLocation {
    /// Chromosome on which the target is located.
    async fn chromosome(&self) -> String { chromosome_label(self.chromosome) }

    /// Strand orientation of the canonical transcript.
    async fn strand(&self) -> Strand { Strand::from(self.strand) }
}

/// Gene Ontology (GO) annotations related to the target.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
#[graphql(complex)]
pub struct GeneOntologyAnnotation {
    #[graphql(visible = false)]
    /// Gene ontology term identifier [bioregistry:go].
    id: String, //TODO: replace with loader from GeneOntologyTerm
    /// Source database and identifier where the ontology term was sourced from.
    source: String,
    /// Evidence supporting the GO annotation.
    evidence: GoEvidenceCode,
    /// Type of the GO annotation: molecular function (F), biological process (P) and cellular
    /// localisation (C).
    aspect: GoAspect,
    /// Gene product associated with the GO annotation [bioregistry:uniprot].
    gene_product: String,
    #[graphql(skip)]
    #[allow(dead_code, reason = "read only to keep the tuple layout")]
    eco_id: Option<String>,
}

/// Cancer hallmarks associated with the target gene.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct CancerHallmarks {
    /// PubMed ID of the supporting literature for the cancer hallmark [bioregistry:pubmed].
    pmid: u32,
    /// Description of the cancer hallmark.
    description: String,
    /// Impact of the cancer hallmark on the target.
    impact: Option<String>,
    /// Label associated with the cancer hallmark.
    label: String,
}

/// Attributes of the hallmark annotation.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct Attributes {
    /// PubMed ID of the supporting literature for the hallmark attribute [bioregistry:pubmed].
    pmid: Option<u32>,
    /// Description of the hallmark attribute.
    description: String,
    /// Name of the hallmark attribute.
    name: String,
}

/// Hallmarks related to the target gene sourced from COSMIC.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct Hallmark {
    /// Attributes of the hallmark annotation.
    attributes: Vec<Attributes>,
    /// Cancer hallmarks associated with the target gene.
    cancer_hallmarks: Vec<CancerHallmarks>,
}

/// Homologues of the target gene in other species according to Ensembl Compara.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct Homologue {
    /// Species ID for the homologue.
    species_id: String,
    /// Species name for the homologue.
    species_name: String,
    /// Type of homology relationship.
    homology_type: HomologyType,
    /// Gene ID of the homologue.
    target_gene_id: String,
    /// Indicates if the homology is high confidence according to Ensembl Compara.
    is_high_confidence: Option<bool>,
    /// Gene symbol of the homologous target.
    target_gene_symbol: String,
    /// Percentage identity of the query gene in the homologue.
    query_percentage_identity: f64,
    /// Percentage identity of the homologue in the query gene.
    target_percentage_identity: f64,
    #[graphql(skip)]
    #[allow(dead_code, reason = "read only to keep the tuple layout")]
    priority: u32,
}

/// Pathway metadata from Reactome pathway database.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
#[graphql(name = "ReactomePathway")]
pub struct Pathways {
    /// Reactome pathway identifier [bioregistry:reactome].
    pathway_id: String,
    /// Reactome pathway name.
    pathway: String,
    top_level_term: String,
}

/// Identifier with source information.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct IdAndSource {
    /// Identifier value.
    id: String,
    /// Source database or organization providing the identifier.
    source: String,
}

/// Biosamples used in safety assessments.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct SafetyBiosamples {
    /// Label of the biosample tissue.
    tissue_label: Option<String>,
    /// Tissue ID for the biosample.
    tissue_id: Option<String>,
    /// Label of the biosample cell.
    cell_label: Option<String>,
    /// Format of the biosample cells.
    cell_format: Option<String>,
    /// Cell identifier for the biosample.
    cell_id: Option<String>,
}

/// Effects reported for safety events.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct SafetyEffects {
    /// Direction of the reported effect (e.g., increase or decrease).
    direction: String,
    /// Dosing conditions related to the reported effect.
    dosing: Option<String>,
}

/// Studies related to safety assessments.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
#[graphql(complex)]
pub struct SafetyStudies {
    /// Description of the safety study.
    description: Option<String>,
    /// Name of the safety study.
    name: Option<String>,
    #[graphql(skip)]
    #[serde(rename = "type")]
    r#type: Option<SafetyStudyType>,
}

#[ComplexObject]
impl SafetyStudies {
    /// Type of safety study.
    async fn r#type(&self) -> Option<&'static str> { self.r#type.map(Into::into) }
}

/// Safety liabilities associated with the target.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct SafetyLiability {
    /// Safety event associated with the target.
    event: String,
    /// Unique identifier for the safety event.
    event_id: Option<String>,
    /// Effects reported for the safety event.
    effects: Vec<SafetyEffects>,
    /// Biosamples used in safety assessments.
    biosamples: Vec<SafetyBiosamples>,
    /// Data source reporting the safety liability.
    datasource: String,
    /// Literature references for the safety liability.
    literature: Option<String>,
    /// URL linking to more details on safety liabilities.
    url: Option<String>,
    /// Studies related to safety assessments.
    studies: Vec<SafetyStudies>,
}

/// Subcellular location information with source.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct LocationAndSource {
    /// Name of the subcellular compartment where the protein was found.
    location: String,
    /// Source database for the subcellular location.
    source: String,
    /// Subcellular location term identifier from SwissProt [bioregistry:sl].
    term_s_l: Option<String>,
    /// Subcellular location category from SwissProt.
    label_s_l: Option<String>,
    /// Protein isoform or modification that specific for the given subcellular location.
    target_modifier: Option<String>,
}

/// Label with source information.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct LabelSource {
    /// Label value (e.g., synonym, symbol).
    label: String,
    /// Source database of the label.
    source: String,
}

/// Target classification categories from ChEMBL.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct TargetClass {
    /// Unique identifier for the target class.
    id: u32,
    /// Label for the target class.
    label: String,
    /// Hierarchical level of the target class.
    level: String,
}

/// Tractability information for the target. Indicates the feasibility of targeting the gene/protein
/// with different therapeutic modalities.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct Tractability {
    /// Modality of the tractability assessment.
    modality: TractabilityModality,
    #[graphql(name = "label")]
    /// Tractability category label.
    id: String,
    /// Tractability value assigned to the target (true indicates tractable).
    value: bool,
}

/// Core annotation for drug targets (gene/proteins). Targets are defined based on EMBL-EBI Ensembl
/// database and uses the Ensembl gene ID as the primary identifier. An Ensembl gene ID is
/// considered potential drug target if included in the canonical assembly or if present alternative
/// assemblies but encoding for a reviewed protein product according to the UniProt database.
#[derive(Debug, Clone, Row, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
#[graphql(complex)]
pub struct Target {
    /// Unique identifier for the target [bioregistry:ensembl].
    id: String,
    /// List of alternative Ensembl gene identifiers mapped to non-canonical chromosomes.
    alternative_genes: Vec<String>,
    /// Approved gene symbol of the target.
    pub(crate) approved_symbol: String,
    /// Approved full name of the target gene.
    approved_name: String,
    /// Biotype classification of the target gene, indicating if the gene is protein coding.
    biotype: String,
    /// The Ensembl canonical transcript of the target gene.
    canonical_transcript: CanonicalTranscript,
    /// Chemical probes with high selectivity and specificity for the target.
    chemical_probes: Vec<ChemicalProbe>,
    /// Database cross-references for the target.
    db_xrefs: Vec<IdAndSource>,
    /// Functional descriptions of the target gene sourced from UniProt.
    function_descriptions: Vec<String>,
    #[graphql(name = "geneticConstraint")]
    /// Constraint scores for the target gene from GnomAD based on loss-of-function intolerance.
    constraint: Vec<Constraint>,
    /// Genomic location information of the target gene.
    genomic_location: GenomicLocation,
    /// List of Gene Ontology (GO) annotations related to the target.
    #[graphql(name = "geneOntology")]
    go: Vec<GeneOntologyAnnotation>,
    /// Hallmarks related to the target gene sourced from COSMIC.
    hallmarks: Hallmark,
    /// Homologues of the target gene in other species.
    homologues: Vec<Homologue>,
    /// Pathway annotations for the target.
    pathways: Vec<Pathways>,
    /// Protein identifiers associated with the target.
    protein_ids: Vec<IdAndSource>,
    /// Known target safety effects and target safety risk information.
    safety_liabilities: Vec<SafetyLiability>,
    #[graphql(skip)]
    credible_set_ids: Vec<String>,
    #[graphql(skip)]
    pharmacogenomics_ids: Vec<u64>,
    /// List of subcellular locations where the target protein is found.
    subcellular_locations: Vec<LocationAndSource>,
    /// List of synonyms for the target gene.
    synonyms: Vec<LabelSource>,
    /// List of symbol-based synonyms for the target gene.
    symbol_synonyms: Vec<LabelSource>,
    /// List of name-based synonyms for the target gene.
    name_synonyms: Vec<LabelSource>,
    /// List of obsolete symbols previously used for the target gene.
    obsolete_symbols: Vec<LabelSource>,
    /// List of obsolete names previously used for the target gene.
    obsolete_names: Vec<LabelSource>,
    /// Target classification categories from ChEMBL.
    #[allow(clippy::struct_field_names)]
    target_class: Vec<TargetClass>,
    /// Tractability information for the target.
    tractability: Vec<Tractability>,
    /// List of Ensembl transcript identifiers associated with the target.
    transcript_ids: Vec<String>,
}

impl EntityWithAssociations for Target {
    const TABLE: &'static str = "associations_otf_target";
    const B_TABLE: Option<&'static str> = Some("disease_names");
    const B_SEARCH: &'static str = "lower(concat(id, ' ', name))";
    const B_FACET_ENTITY: FacetEntity = FacetEntity::Disease;
    type B = Disease;
    async fn a_ids(_: &ClickHouse, _: &str) -> async_graphql::Result<Vec<String>> { Ok(Vec::new()) }
}

// ---- query utilities ----

impl Entity for Target {
    fn id(&self) -> &str { &self.id }
}

// ---- loaders ----

pub type TargetCache = Cache<String, Option<Target>>;
static TARGET_CACHE: LazyLock<TargetCache> = LazyLock::new(entity_cache);

#[derive(From)]
pub struct TargetLoader {
    ch: ClickHouse,
}

impl CachedLoader for TargetLoader {
    type Key = String;
    type Value = Target;

    fn cache(&self) -> &TargetCache { &TARGET_CACHE }
    fn key_of(v: &Self::Value) -> Self::Key { v.id.clone() }

    #[tracing::instrument(skip_all, level = "debug", fields(n = misses.len()))]
    async fn fetch(&self, misses: &[Self::Key]) -> Result<Vec<Self::Value>, async_graphql::Error> {
        self.ch
            .query("SELECT ?fields FROM target_view WHERE id IN ?")
            .bind(misses)
            .fetch_all::<Target>()
            .await
            .map_err(Into::into)
    }
}

impl Loader<String> for TargetLoader {
    type Value = Target;
    type Error = async_graphql::Error;

    async fn load(&self, keys: &[String]) -> Result<HashMap<String, Target>, async_graphql::Error> {
        self.load_cached(keys).await
    }
}

/// Load targets by their Ensembl IDs.
///
/// This function uses a [`DataLoader`] to fetch targets from the cache or database.
///
/// # Returns
/// A [`Vec`] of [`Target`] entities.
/// # Errors
/// Returns an [`async_graphql::Error`] if the database query fails.
pub async fn load_targets(ctx: &Context<'_>, ids: &[String]) -> async_graphql::Result<Vec<Target>> {
    load_ordered(ctx.data_unchecked::<DataLoader<TargetLoader>>(), ids).await
}

/// Load a target by its Ensembl ID.
///
/// This function uses a [`DataLoader`] to fetch a target from the cache or database.
///
/// # Returns
/// An [`Option`] of [`Target`] entity.
/// # Errors
/// Returns an [`async_graphql::Error`] if the database query fails.
pub async fn load_target(ctx: &Context<'_>, id: String) -> async_graphql::Result<Option<Target>> {
    ctx.data_unchecked::<DataLoader<TargetLoader>>()
        .load_one(id)
        .await
}
// ---- resolvers ----

#[derive(Default)]
pub struct TargetQuery;

#[Object]
impl TargetQuery {
    /// Retrieve multiple targets by target identifiers.
    #[graphql(complexity = "capped_page_complexity(page, ensembl_ids.len(), child_complexity)")]
    async fn targets(
        &self,
        ctx: &Context<'_>,
        #[graphql(desc = "List of Ensembl IDs of targets to fetch.")] ensembl_ids: Vec<String>,
        #[graphql(default, desc = "Pagination for the targets.")] page: Page,
    ) -> async_graphql::Result<Paged<Target>> {
        let targets = load_targets(ctx, &ensembl_ids).await?;
        Ok(targets.query().paginate(page))
    }

    /// Retrieve a target (gene/protein) by target identifier (e.g. ENSG00000139618).
    async fn target(
        &self,
        ctx: &Context<'_>,
        #[graphql(desc = "Ensembl ID of the target to fetch.")] ensembl_id: String,
    ) -> async_graphql::Result<Option<Target>> {
        ctx.data_unchecked::<DataLoader<TargetLoader>>()
            .load_one(ensembl_id)
            .await
    }
}

#[ComplexObject]
impl GeneOntologyAnnotation {
    /// Gene ontology term
    async fn term(&self, ctx: &Context<'_>) -> async_graphql::Result<Option<GeneOntology>> {
        load_gene_ontology_one(ctx, self.id.clone()).await
    }
}

#[ComplexObject]
impl Target {
    /// Ensembl transcripts of the target, with protein, structure and exon annotations.
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn transcripts(
        &self,
        ctx: &Context<'_>,
        #[graphql(desc = "Whether to return only the Ensembl canonical transcript (`true`) or \
                          only the non-canonical ones (`false`). Returns all when omitted.")]
        canonical: Option<bool>,
        #[graphql(default, desc = "Pagination for the transcripts.")] page: Page,
    ) -> async_graphql::Result<Paged<Transcript>> {
        load_transcripts(ctx, self.id.clone(), canonical, page).await
    }

    /// Target-disease associations calculated on-the-fly using configurable data source weights and
    /// evidence filters. Returns associations with aggregated scores and evidence counts supporting
    /// the target-disease relationship.
    #[allow(clippy::unused_async)]
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn associated_diseases(
        &self,
        ctx: &Context<'_>,

        #[graphql(
            name = "Bs",
            default,
            desc = "List of `Disease` IDs to use as the second dimension for associations."
        )]
        bs: Vec<String>,

        #[graphql(name = "BFilter", desc = "Filter to apply to the `B` dimension items.")]
        b_filter: Option<String>,

        #[graphql(
            default,
            desc = "List of the facet ids to filter by. Facets within the same category are \
                    combined with OR; facets from different categories are combined with AND."
        )]
        facet_filters: Vec<String>,

        #[graphql(
            default = false,
            desc = "Whether to include diseases from the _measurement_ family in `B` set. Default is \
                   `false`."
        )]
        include_measurements: bool,

        #[graphql(
            default_with = "TARGET_INDIRECT_WEIGHT_DEFAULT",
            validator(minimum = 0.0, maximum = 1.0),
            desc = "Weight applied to indirect evidence (from descendant diseases), between 0 and \
                    1. Default is 0."
        )]
        indirect_weight: f64,

        #[graphql(
            default,
            desc = "Optional list of datasource policy overrides with changes to the defaults."
        )]
        datasource_policy_overrides: Vec<DatasourcePolicyOverride>,

        #[graphql(
            default,
            desc = "Ordering for the associations. Can either be `score` to use the overall \
                    association score (default), a datasource id (e.g., `impc`), or a datatype id \
                    (e.g., `animal_model`)."
        )]
        sort: AssociationSort,

        #[graphql(default, desc = "Pagination for the associations.")] page: Page,
    ) -> async_graphql::Result<Paged<DiseaseAssociation>> {
        load_associations::<Target>(
            ctx,
            &self.id,
            &AssociationArguments {
                bs,
                b_filter,
                facet_filters,
                include_measurements: Some(include_measurements),
                indirect_weight,
                datasource_policy_overrides,
                sort,
                page,
            },
        )
        .await
    }

    /// Mouse phenotype information linking this human target to observed phenotypes in mouse
    /// models. Provides data on phenotypes observed when the target gene is modified in mouse
    /// models.
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn mouse_phenotypes(
        &self,
        ctx: &Context<'_>,
        #[graphql(default, desc = "Pagination for the mouse phenotypes.")] page: Page,
    ) -> async_graphql::Result<Paged<MousePhenotype>> {
        let items = load_mouse_phenotype_by_target(ctx, self.id.clone()).await?;
        Ok(items.query().paginate(page))
    }

    /// Target-disease evidence from all data sources supporting associations between this target
    /// and diseases or phenotypes. Evidence entries are reported and scored according to confidence
    /// in the association.
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn evidences(
        &self,
        ctx: &Context<'_>,
        #[graphql(desc = "A list of disease ids to filter evidences on.")] efo_ids: Vec<String>,
        #[graphql(
            default,
            desc = "A list of datasources to narrow down the selection of evidences."
        )]
        datasource_ids: Vec<Datasource>,
        #[graphql(default, desc = "Pagination for the evidence.")] page: Page,
    ) -> async_graphql::Result<Paged<Evidence>> {
        let all = load_evidences(
            ctx,
            EvidenceKey {
                efo_ids,
                ensembl_ids: vec![self.id.clone()],
                datasource_ids,
            },
        )
        .await?;
        Ok(all.query().paginate(page))
    }

    /// Sorted, searched and paged evidence tables for this target and the given diseases, one
    /// field per datasource.
    async fn evidence_views(
        &self,
        #[graphql(desc = "A list of disease ids to filter evidences on.")] efo_ids: Vec<String>,
        #[graphql(
            default = true,
            desc = "Whether to include evidence for ontology-descendant diseases."
        )]
        enable_indirect: bool,
    ) -> EvidenceViews {
        EvidenceViews::new(EvidenceScope::new(
            efo_ids,
            vec![self.id.clone()],
            enable_indirect,
        ))
    }

    /// Target-drug associations derived from clinical reports for this target.
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn drug_and_clinical_candidates(
        &self,
        ctx: &Context<'_>,
        #[graphql(
            default_with = "clinical_target::SortField::default_sort()",
            validator(custom = "crate::query::sort::UniqueSortKeys"),
            desc = "List of sort statements. Each field can be used at most once."
        )]
        sort: Vec<crate::query::sort::Sort<clinical_target::SortField>>,
        #[graphql(desc = "Case-insensitive text search on the drug name.")] search: Option<
            clinical_target::Search,
        >,
        #[graphql(default, desc = "Pagination for the drug and clinical candidates.")] page: Page,
    ) -> async_graphql::Result<Paged<ClinicalTarget>> {
        let key =
            clinical_target::QueryParams::new(self.id.clone(), sort, search, page.index, page.size);
        load_clinical_targets_from_target(ctx, key).await
    }

    /// Baseline expression
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn baseline_expression(
        &self,
        ctx: &Context<'_>,
        #[graphql(default, desc = "Pagination for baseline expressions.")] page: Page,
    ) -> async_graphql::Result<Paged<BaselineExpression>> {
        load_baseline_expression_by_target(ctx, self.id.clone(), page).await
    }

    /// Target-specific properties used to prioritise targets for further investigation.
    /// Prioritisation factors cover several areas around clinical precedence, tractability,
    /// do-ability, and safety of the target. Values range from -1 (unfavourable/deprioritised) to 1
    /// (favourable/prioritised).
    async fn prioritisation(
        &self,
        ctx: &Context<'_>,
    ) -> async_graphql::Result<TargetPrioritisations> {
        load_target_prioritisations(ctx, &self.id).await
    }

    /// Essentiality measurements extracted from DepMap, stratified by tissue or anatomical units.
    /// Gene essentiality is assessed based on dependencies exhibited when knocking out genes in
    /// cancer cellular models using CRISPR screenings from the Cancer Dependency Map (DepMap)
    /// Project. Gene effects below -1 can be considered dependencies.
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn dep_map_essentiality(
        &self,
        ctx: &Context<'_>,
        #[graphql(default, desc = "Pagination for essentiality measurements.")] page: Page,
    ) -> async_graphql::Result<Paged<DepMapEssentiality>> {
        let target_essentiality = load_target_essentiality_by_target(ctx, self.id.clone()).await?;
        let dep_map = match target_essentiality {
            Some(te) => te.dep_map_essentiality,
            None => Vec::new(),
        };
        Ok(dep_map.query().paginate(page))
    }

    /// Flag indicating whether this target is essential based on CRISPR screening data from cancer
    /// cell line models. Essential genes are those that show dependency when knocked out in
    /// cellular models.
    async fn is_essential(&self, ctx: &Context<'_>) -> async_graphql::Result<Option<bool>> {
        let target_essentiality = load_target_essentiality_by_target(ctx, self.id.clone()).await?;
        Ok(target_essentiality.map(|t| t.is_essential))
    }

    /// Molecular interactions reporting experimental or functional interactions between this target
    /// and other molecules. This dataset contains pair-wise interactions deposited in several
    /// databases capturing: physical interactions (e.g. IntAct), directional interactions (e.g.
    /// Signor), pathway relationships (e.g. Reactome) or functional interactions (e.g.
    /// STRINGdb).
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn interactions(
        &self,
        ctx: &Context<'_>,
        #[graphql(
            validator(minimum = 0.0, maximum = 1.0),
            desc = "Minimum interaction score, between 0 and 1. Interactions without a score \
                    (Reactome, Signor) are always included."
        )]
        score_threshold: Option<f64>,
        #[graphql(desc = "Source database name.")] source_database: Option<
            InteractionSourceDatabase,
        >,
        #[graphql(default, desc = "Pagination for the interactions.")] page: Page,
    ) -> async_graphql::Result<Paged<ti::Interaction>> {
        let query_params = ti::QueryParams::new(
            self.id.clone(),
            score_threshold,
            source_database,
            page.index,
            page.size,
        );
        ti::load_interactions(ctx, query_params).await
    }

    /// Association time series.
    #[cfg(feature = "product-ppp")]
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn association_time_series(
        &self,
        ctx: &Context<'_>,
        #[graphql(desc = "EFO ID of the disease.")] efo_id: String,
        #[graphql(desc = "Whether to include only direct associations.")] is_direct: bool,
        #[graphql(desc = "Aggregation types.")] aggregation_types: Option<Vec<AggregationType>>,
        #[graphql(desc = "Year at the lower end of the filter.")] start_year: Option<i32>,
        #[graphql(desc = "Year at the higher end of the filter.")] end_year: Option<i32>,
        #[graphql(default, desc = "Pagination for the associations time series.")] page: Page,
    ) -> async_graphql::Result<Paged<AssociationTimeseries>> {
        load_association_timeseries(
            ctx,
            TimeseriesKey {
                disease_id: efo_id,
                target_id: self.id.clone(),
            },
            &AssociationTimeseriesArguments {
                is_direct,
                aggregation_types,
                start_year,
                end_year,
                page,
            },
        )
        .await
    }

    /// Return the list of publications that mention the main entity, alone or in combination with
    /// other entities.
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn literature_ocurrences(
        &self,
        ctx: &Context<'_>,
        #[graphql(
            desc = "Optional list of IDs (EFO disease IDs, Ensembl gene IDs, or ChEMBL molecule IDs) that the
                    literature must mention along with the main entity. The resulting list of publications will
                    be narrowed down to those papers mentioning the main entity and **ALL** IDs included in this
                    list."
        )]
        additional_ids: Option<Vec<String>>,
        #[graphql(desc = "Year at the lower end of the filter.")] start_year: Option<u32>,
        #[graphql(
            desc = "Month at the lower end of the filter (1–12). Defaults to 1. Ignored if `startYear` is not set.",
            validator(minimum = 1, maximum = 12)
        )]
        start_month: Option<u32>,
        #[graphql(desc = "Year at the higher end of the filter.")] end_year: Option<u32>,
        #[graphql(
            desc = "Month at the higher end of the filter (1–12). Defaults to 12. Ignored if `endYear` is not set.",
            validator(minimum = 1, maximum = 12)
        )]
        end_month: Option<u32>,
        #[graphql(default, desc = "Pagination for the publications.")] page: Page,
    ) -> async_graphql::Result<PagedWithStats<Publication>> {
        let mut ids = additional_ids.unwrap_or_default();
        ids.push(self.id.clone());

        load_publications(
            ctx,
            PublicationArguments {
                ids,
                start_year,
                start_month,
                end_year,
                end_month,
                page,
            },
        )
        .await?
        .ok_or_else(|| "missing publication".into())
    }

    /// Pharmacogenomics data linking genetic variants affecting this target to drug responses. Data
    /// is integrated from sources including ClinPGx and describes how genetic variants influence
    /// individual drug responses when targeting this gene product.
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

    /// Return similar labels using a model Word2CVec trained with PubMed.
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn similar_entities(
        &self,
        ctx: &Context<'_>,
        #[graphql(desc = "List of Ensembl gene IDs.")] additional_ids: Option<Vec<String>>,
        #[graphql(desc = "List of entity names to search for (target, disease, drug,...)")]
        entity_names: Option<Vec<String>>,
        #[graphql(
            desc = "Threshold similarity between 0 and 1",
            validator(minimum = 0.0, maximum = 1.0)
        )]
        threshold: Option<f64>,
        #[graphql(default, desc = "Pagination for Similar Entities.")] page: Page,
    ) -> async_graphql::Result<Paged<Similarity>> {
        let args = SimilarEntityArguments {
            id: self.id.clone(),
            ids: additional_ids.unwrap_or_default(),
            categories: entity_names.unwrap_or_default(),
            threshold: threshold.unwrap_or(0.1),
            page,
        };
        let entities = load_similar_entities(ctx, args).await?;
        Ok(entities)
    }

    /// 95% credible sets for GWAS and molQTL studies. Credible sets include all variants in the
    /// credible set as well as the fine-mapping method and statistics used to estimate the credible
    /// set.
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn credible_sets(
        &self,
        ctx: &Context<'_>,
        #[graphql(default, desc = "Pagination for credible sets.")] page: Page,
    ) -> async_graphql::Result<Paged<credible_set::CredibleSet>> {
        Ok(
            credible_set::load_credible_sets(ctx, &self.credible_set_ids)
                .await?
                .query()
                .paginate(page),
        )
    }

    /// Flat, sortable and searchable summary of the molQTL credible sets linked to this target,
    /// for tables. Use `credibleSets` for the full credible sets with locus, L2G, colocalisation,
    /// etc.
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn credible_sets_view(
        &self,
        ctx: &Context<'_>,
        #[graphql(
            default,
            desc = "Study types to include, e.g. `[eqtl, sqtl]`. Includes all when empty."
        )]
        study_types: Vec<crate::entity::study::StudyType>,
        #[graphql(
            default_with = "tcs::SortField::default_sort()",
            validator(custom = "UniqueSortKeys"),
            desc = "List of sort statements. Each field can be used at most once."
        )]
        sort: Vec<Sort<tcs::SortField>>,
        #[graphql(desc = "Case-insensitive text search across the credible sets' text \
                          fields. Searches all fields unless `fields` is given.")]
        search: Option<tcs::Search>,
        #[graphql(default, desc = "Pagination for the credible sets.")] page: Page,
    ) -> async_graphql::Result<Paged<tcs::TargetCredibleSet>> {
        let query_params = tcs::QueryParams::new(
            self.id.clone(),
            study_types,
            sort,
            search,
            page.index,
            page.size,
        );
        tcs::load_target_credible_sets(ctx, query_params).await
    }
}
