use std::{cmp::Ordering, collections::HashMap, sync::LazyLock};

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
    datasource::clickhouse::ClickHouse,
    entity::{
        adverse_event::{AdverseEvent, load_adverse_events},
        clinical_indication::{ClinicalIndication, by_drug, load_clinical_indications_from_drug},
        clinical_report::ClinicalStage,
        drug_warning::{DrugWarning, load_drug_warnings},
        label::Label,
        mechanisms_of_action::{MechanismsOfAction, load_mechanisms_of_action},
        pharmacogenomics::{
            Pharmacogenomics, Search as PharmacogenomicsSearch,
            SortField as PharmacogenomicsSortField, load_pharmacogenomics,
        },
        publication::{Publication, PublicationArguments, load_publications},
        similar_entity::{SimilarEntityArguments, Similarity, load_similar_entities},
    },
    query::{
        Entity, QueryExt,
        cache::{CachedLoader, entity_cache},
        load_ordered,
        paginate::{Page, Paged, PagedWithStats, capped_page_complexity, page_complexity},
        sort::{Nulls, Sort, SortDirection, SortKey, Term, UniqueSortKeys},
    },
};

// ---- models ----

/// Type of a drug molecule. Served as its data value: `Small molecule` is not a GraphQL enum name.
#[derive(
    Debug,
    Clone,
    Copy,
    Deserialize_repr,
    Eq,
    PartialEq,
    Ord,
    PartialOrd,
    strum::EnumIter,
    strum::IntoStaticStr,
)]
#[repr(i8)]
pub enum DrugType {
    Antibody = 1,
    #[strum(serialize = "Antibody drug conjugate")]
    AntibodyDrugConjugate = 2,
    Cell = 3,
    Enzyme = 4,
    Gene = 5,
    Oligonucleotide = 6,
    Oligosaccharide = 7,
    Protein = 8,
    #[strum(serialize = "Small molecule")]
    SmallMolecule = 9,
    Unknown = 10,
    #[strum(serialize = "Vaccine component")]
    VaccineComponent = 11,
}

/// Cross-reference information for a drug molecule.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
pub struct DrugReferences {
    /// Source database providing the cross-reference.
    source: String,
    /// List of identifiers from the source database.
    ids: Vec<String>,
}

/// Drug label with source information.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
pub struct DrugLabelAndSource {
    /// Label value (e.g., synonym, symbol).
    label: String,
    /// Source database of the label.
    source: String,
}

/// Core annotation for drug or clinical candidate molecules. A drug in the platform is understood
/// as any bioactive molecule with drug-like properties included in the EMBL-EBI ChEMBL database.
/// All ChEMBL molecules fullfilling any of the next criteria are included in the database: a)
/// Molecules with a known indication. b) Molecules with a known mechanism of action c) ChEMBL
/// molecules included in the DrugBank database d) Molecules that are acknowledged as chemical
/// probes.
#[derive(Debug, Clone, Deserialize, SimpleObject, Row)]
#[serde(rename_all = "camelCase")]
#[graphql(complex)]
pub struct Drug {
    /// Drug or clinical candidate molecule identifier.
    id: String,
    /// Generic name of the drug molecule.
    name: String,
    /// List of alternative names for the drug, each with its source (e.g. ChEMBL, or AACT for
    /// names mined from clinical trials).
    synonyms: Vec<DrugLabelAndSource>,
    /// List of brand names for the drug, each with its source.
    trade_names: Vec<DrugLabelAndSource>,
    /// Classification of the molecule's therapeutic category or chemical class (e.g. Antibody).
    #[allow(clippy::struct_field_names)]
    drug_type: Label<DrugType>,
    /// Cross-reference information for this molecule from external databases.
    cross_references: Vec<DrugReferences>,
    /// Parent molecule for derivative compounds.
    #[graphql(skip)]
    parent_id: Option<String>,
    /// Molecules corresponding to derivative compounds.
    #[graphql(skip)]
    child_chembl_ids: Vec<String>,
    /// Highest clinical stage reached by the drug or clinical candidate molecule.
    maximum_clinical_stage: ClinicalStage,
    /// Summary of the drug's clinical development.
    description: String,
    /// Mol Block is a chemical structure file format that serves as a connection table,
    /// representing molecules through a list of atoms, bonds, and spatial coordinates.
    molblock: Option<String>,
    #[graphql(skip)]
    pharmacogenomics_ids: Vec<u64>,
}

// ---- query utilities ----

impl Entity for Drug {
    fn id(&self) -> &str { &self.id }
}

/// Contains the fields available for sorting drugs.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Enum)]
pub enum DrugSortField {
    Id,
    Name,
    DrugType,
    MaximumClinicalStage,
}

impl SortKey<Drug> for DrugSortField {
    fn compare(&self, a: &Drug, b: &Drug, direction: SortDirection) -> Ordering {
        let primary = Term::new(direction, Nulls::Last);
        match self {
            Self::Id => primary.cmp(&a.id, &b.id),
            Self::Name => primary.cmp(&a.name, &b.name),
            Self::DrugType => primary.cmp(a.drug_type.as_str(), b.drug_type.as_str()),
            Self::MaximumClinicalStage => primary.cmp(
                &a.maximum_clinical_stage.rank(),
                &b.maximum_clinical_stage.rank(),
            ),
        }
    }
}

// ---- loaders ----

pub type DrugCache = Cache<String, Option<Drug>>;
static DRUG_CACHE: LazyLock<DrugCache> = LazyLock::new(entity_cache);

#[derive(From)]
pub struct DrugLoader {
    ch: ClickHouse,
}

impl CachedLoader for DrugLoader {
    type Key = String;
    type Value = Drug;

    fn cache(&self) -> &DrugCache { &DRUG_CACHE }
    fn key_of(v: &Self::Value) -> Self::Key { v.id.clone() }

    #[tracing::instrument(skip_all, level = "debug", fields(n = misses.len()))]
    async fn fetch(&self, misses: &[Self::Key]) -> Result<Vec<Self::Value>, async_graphql::Error> {
        self.ch
            .query("SELECT ?fields FROM drug_view WHERE id IN ?")
            .bind(misses)
            .fetch_all::<Drug>()
            .await
            .map_err(Into::into)
    }
}

impl Loader<String> for DrugLoader {
    type Value = Drug;
    type Error = async_graphql::Error;

    async fn load(&self, keys: &[String]) -> Result<HashMap<String, Drug>, async_graphql::Error> {
        self.load_cached(keys).await
    }
}

#[allow(clippy::missing_errors_doc)]
pub async fn load_drugs(ctx: &Context<'_>, ids: &[String]) -> async_graphql::Result<Vec<Drug>> {
    load_ordered(ctx.data_unchecked::<DataLoader<DrugLoader>>(), ids).await
}

#[allow(clippy::missing_errors_doc)]
pub async fn load_drug(ctx: &Context<'_>, id: String) -> async_graphql::Result<Option<Drug>> {
    ctx.data_unchecked::<DataLoader<DrugLoader>>()
        .load_one(id)
        .await
}

// ---- resolvers ----

#[derive(Default)]
pub struct DrugQuery;

#[Object]
impl DrugQuery {
    /// Retrieve multiple drugs or clinical candidates by identifiers.
    #[graphql(complexity = "capped_page_complexity(page, chembl_ids.len(), child_complexity)")]
    async fn drugs(
        &self,
        ctx: &Context<'_>,
        #[graphql(desc = "List of Chembl IDs of the drugs to fetch.")] chembl_ids: Vec<String>,
        #[graphql(default, desc = "Pagination for the drugs.")] page: Page,
    ) -> async_graphql::Result<Paged<Drug>> {
        let drugs = load_drugs(ctx, &chembl_ids).await?;
        Ok(drugs.query().paginate(page))
    }

    /// Retrieve a drug or a clinical candidate by an identifier.
    async fn drug(
        &self,
        ctx: &Context<'_>,
        #[graphql(desc = "Chembl ID of the drug to fetch.")] chembl_id: String,
    ) -> async_graphql::Result<Option<Drug>> {
        ctx.data_unchecked::<DataLoader<DrugLoader>>()
            .load_one(chembl_id)
            .await
    }
}

#[ComplexObject]
impl Drug {
    /// Parent molecule for derivative compounds.
    async fn parent_molecule(&self, ctx: &Context<'_>) -> async_graphql::Result<Option<Drug>> {
        match &self.parent_id {
            Some(pid) => {
                return load_drug(ctx, pid.clone()).await;
            }
            None => Ok(None),
        }
    }

    /// List of molecules corresponding to derivative compounds.
    async fn child_molecules(&self, ctx: &Context<'_>) -> async_graphql::Result<Vec<Drug>> {
        load_drugs(ctx, &self.child_chembl_ids).await
    }

    /// Warnings present on drug as identified by ChEMBL.
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn drug_warnings(
        &self,
        ctx: &Context<'_>,
        #[graphql(default, desc = "Pagination for the drug warnings.")] page: Page,
    ) -> async_graphql::Result<Paged<DrugWarning>> {
        let items = load_drug_warnings(ctx, self.id.clone()).await?;
        Ok(items.query().paginate(page))
    }

    /// Clinical indications for this drug as reported by clinical trial records.
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn indications(
        &self,
        ctx: &Context<'_>,
        #[graphql(
            default_with = "by_drug::SortField::default_sort()",
            validator(custom = "UniqueSortKeys"),
            desc = "List of sort statements. Each field can be used at most once."
        )]
        sort: Vec<Sort<by_drug::SortField>>,
        #[graphql(desc = "Case-insensitive text search on the disease name.")] search: Option<
            by_drug::Search,
        >,
        #[graphql(default, desc = "Pagination for the clinical indications.")] page: Page,
    ) -> async_graphql::Result<Paged<ClinicalIndication>> {
        let key = by_drug::QueryParams::new(self.id.clone(), sort, search, page.index, page.size);
        load_clinical_indications_from_drug(ctx, key).await
    }

    /// Mechanisms of action to produce intended pharmacological effects. Curated from scientific
    /// literature and post-marketing package inserts.
    async fn mechanisms_of_action(
        &self,
        ctx: &Context<'_>,
    ) -> async_graphql::Result<Option<MechanismsOfAction>> {
        load_mechanisms_of_action(ctx, self.id.clone()).await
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

    /// Pharmacogenomics data linking genetic variants to responses to this drug. Data is integrated
    /// from sources including ClinPGx and describes how genetic variants influence individual
    /// responses to this drug.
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

    /// Semantically similar drugs based on a PubMed word embedding model.
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn similar_entities(
        &self,
        ctx: &Context<'_>,
        #[graphql(desc = "List of ChEMBL molecule IDs.")] additional_ids: Option<Vec<String>>,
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

    /// Significant adverse events estimated from pharmacovigilance reports deposited in FAERS.
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn adverse_events(
        &self,
        ctx: &Context<'_>,
        #[graphql(default, desc = "Pagination for the adverse events.")] page: Page,
    ) -> async_graphql::Result<Option<PagedWithStats<AdverseEvent>>> {
        let items = load_adverse_events(ctx, self.id.clone()).await?;
        Ok(items.map(|r| r.paged_with_stats(page)))
    }
}
