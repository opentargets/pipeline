use std::{
    cmp::Ordering,
    collections::{HashMap, HashSet},
    sync::LazyLock,
};

use async_graphql::{
    ComplexObject, Context, Enum, InputObject, Object, SimpleObject,
    dataloader::{DataLoader, Loader},
};
use clickhouse::Row;
use derive_more::From;
use moka::future::Cache;
use serde::Deserialize;
use serde_repr::Deserialize_repr;
use strum::{EnumIter, IntoStaticStr};

use crate::{
    config::DEFAULT_CLICKHOUSE_FETCH_CHUNK,
    datasource::clickhouse::ClickHouse,
    entity::{
        biosample::{Biosample, load_biosample_by_id},
        credible_set,
        disease::{Disease, DiseaseLoader, load_diseases},
        target::{Target, load_target},
    },
    query::{
        Entity, QueryExt,
        cache::{CachedLoader, entity_cache},
        filter::{Filter, IntFilter, StringFilter},
        load_ordered,
        paginate::{Page, Paged, PagedWithStats, capped_page_complexity, page_complexity},
        search::{Search, Searchable, contains},
        sort::{Nulls, Sort, SortDirection, SortKey, Term, UniqueSortKeys},
        stats::{
            ComputeStats, HasStats,
            distribution::{StatsBucket, distribution},
            sumstats::{Sumstats, sumstats},
        },
    },
    view::study_credible_sets as scs,
};

// ---- models ----

/// Field specifying if study contains phenotype/disease or molecular genetic associations.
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
    IntoStaticStr,
    EnumIter,
)]
#[repr(i8)]
#[graphql(rename_items = "lowercase")]
// `IntoStaticStr` gives the `ClickHouse` enum name, e.g. `"gwas"`, for SQL filters.
#[strum(serialize_all = "lowercase")]
pub enum StudyType {
    /// Bulk tissue transcript uptake quantitative trait locus (tuQTL) study.
    Tuqtl = 1,
    /// Bulk tissue protein quantitative trait locus (pQTL) study.
    Pqtl = 2,
    /// Bulk tissue expression quantitative trait locus (eQTL) study.
    Eqtl = 3,
    /// Bulk tissue splicing quantitative trait locus (sQTL) study.
    Sqtl = 4,
    /// Single-cell transcript uptake quantitative trait locus (sc-tuQTL) study.
    Sctuqtl = 5,
    /// Single-cell protein quantitative trait locus (sc-pQTL) study.
    Scpqtl = 6,
    /// Single-cell expression quantitative trait locus (sc-eQTL) study.
    Sceqtl = 7,
    /// Single-cell splicing quantitative trait locus (sc-sQTL) study.
    Scsqtl = 8,
    /// Genome-wide association study (GWAS) of complex traits or diseases.
    Gwas = 9,
}

/// Represents a sample of biological material.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct Sample {
    /// Sample size.
    sample_size: u32,
    /// Sample ancestry name.
    ancestry: String,
}

/// A sample of the study's replication phase, whose size may be unreported.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct ReplicationSample {
    /// Sample size.
    sample_size: Option<u32>,
    /// Sample ancestry name.
    ancestry: String,
}

/// LD reference population.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Enum, Deserialize_repr, EnumIter, IntoStaticStr)]
#[repr(i8)]
#[graphql(rename_items = "lowercase")]
#[strum(serialize_all = "lowercase")]
pub enum LdPopulation {
    /// African.
    Afr = 1,
    /// Admixed American.
    Amr = 2,
    /// Ashkenazi Jewish.
    Asj = 3,
    /// East Asian.
    Eas = 4,
    /// Non-Finnish European.
    Nfe = 5,
    /// Estonian.
    Est = 6,
    /// Finnish.
    Fin = 7,
    /// North-western European.
    Nwe = 8,
    /// Southern European.
    Seu = 9,
    /// Central/South Asian.
    Csa = 10,
    /// Middle Eastern.
    Mid = 11,
}

/// Collection of populations.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct LdPopulationStructure {
    /// Population identifier.
    ld_population: LdPopulation,
    /// Fraction of the total sample represented by the population.
    relative_sample_size: Option<f64>,
}

/// Mapping of quality control flags.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct SumStatQC {
    #[graphql(name = "QCCheckName")]
    #[serde(rename = "QCCheckName")]
    /// Quality control metric identifier.
    qc_check_name: String,
    /// Quality control metric value.
    #[graphql(name = "QCCheckValue")]
    #[serde(rename = "QCCheckValue")]
    qc_check_value: f32,
}

/// Metadata for all complex trait GWAS and molecular QTL studies in the Platform. The dataset
/// includes study metadata, phenotype information, sample sizes, publication information and more.
/// Molecular QTL studies are split by their target trait (e.g. gene, splice junction, etc),
/// biosample (tissue, cell type or cell line) and condition (e.g. stimulation, time period, etc),
/// potentially leading to tens of thousands of studies derived from the same publication.
#[derive(Debug, Clone, Row, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
#[graphql(complex)]
pub struct Study {
    // Identity
    /// The GWAS or molQTL study identifier (e.g. GCST004132).
    #[graphql(name = "id")]
    #[allow(clippy::struct_field_names)]
    study_id: String,
    /// Identifier of the source project collection that the study information is derived from.
    project_id: String,
    /// Field specifying if study contains phenotype/disease or molecular genetic associations.
    #[allow(clippy::struct_field_names)]
    study_type: StudyType,

    // Trait
    /// Molecular or phenotypic trait, derived from source, analysed in the study.
    trait_from_source: String,
    /// Phenotypic trait IDs that map to the analysed trait reported by study.
    trait_from_source_mapped_ids: Vec<String>,
    /// Reported sample conditions.
    condition: Option<String>,

    // Sample composition
    /// Study initial sample size.
    initial_sample_size: Option<String>,
    /// The number of samples tested in GWAS analysis.
    n_samples: Option<u32>,
    /// The number of cases in this broad ancestry group.
    n_cases: Option<u32>,
    /// The number of controls in this broad ancestry group.
    n_controls: Option<u32>,
    /// List of cohort(s) represented in the discovery sample.
    cohorts: Vec<String>,
    /// Collection of ancestries reported by the study discovery phase.
    discovery_samples: Vec<Sample>,
    /// Collection of ancestries reported by the study replication phase.
    replication_samples: Vec<ReplicationSample>,
    /// Collection of populations referenced by the study.
    ld_population_structure: Vec<LdPopulationStructure>,

    // Summary statistics
    /// Indication whether the summary statistics exist in the source.
    has_sumstats: Option<bool>,
    /// Path to the source study summary statistics (if exists at the source).
    summarystats_location: Option<String>,

    // Analysis & QC
    /// Collection of flags indicating the type of the analysis conducted in the association study.
    analysis_flags: Vec<String>,
    /// Control metrics refining study validation.
    quality_controls: Vec<String>,
    /// Mapping of quality control flags.
    #[serde(rename = "sumstatQCValues")]
    #[graphql(name = "SumstatQCValues")]
    sumstat_qc_values: Vec<SumStatQC>,

    // Publication
    /// PubMed identifier of the publication that references the study [bioregistry:pubmed].
    pubmed_id: Option<String>,
    /// First name and initials of the author of the publication that references the study.
    publication_first_author: Option<String>,
    /// Title of the publication that references the study.
    publication_title: Option<String>,
    /// Abbreviated journal name where the publication referencing study was published.
    publication_journal: Option<String>,
    /// Date of the publication that references the study.
    publication_date: Option<String>,

    // embedded fields
    /// Disease associated with a studied trait.
    #[graphql(skip)]
    disease_ids: Vec<String>,
    /// Credible set IDs.
    #[graphql(skip)]
    credible_set_ids: Vec<String>,
    /// In molQTL studies, the gene under study for changes in expression, abundance, etc.
    #[graphql(skip)]
    gene_id: Option<String>,
    /// Tissue or cell type in which the molQTL has been detected.
    #[graphql(skip)]
    biosample_from_source_id: Option<String>,
    /// Any background trait(s) shared by all individuals in the study.
    #[graphql(skip)]
    background_trait_from_source_mapped_ids: Vec<String>,
}

// ---- query utilities ----

impl Entity for Study {
    fn id(&self) -> &str { &self.study_id }
}

impl Study {
    fn get_year(&self) -> Option<&str> { self.publication_date.as_deref().and_then(|d| d.get(..4)) }

    fn build_publication_author_date(&self) -> Option<String> {
        match (&self.publication_first_author, &self.get_year()) {
            (Some(author), Some(year)) => Some(format!("{author} et al. ({year})")),
            (Some(author), None) => Some(format!("{} et al.", author.clone())),
            (None, Some(year)) => Some(format!("({year})")),
            (None, None) => None,
        }
    }
}

/// Contains the fields available for sorting studies.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Enum)]
pub enum StudySortField {
    StudyType,
    TraitFromSource,
    NSamples,
    NCases,
    NControls,
    PublicationAuthorDate,
}

const DEFAULT_SORT: [Sort<StudySortField>; 1] = [Sort {
    key: StudySortField::NSamples,
    direction: SortDirection::Descending,
}];

impl StudySortField {
    /// Largest sample size first.
    fn default_sort() -> Vec<Sort<Self>> { DEFAULT_SORT.to_vec() }
}

impl SortKey<Study> for StudySortField {
    fn compare(&self, a: &Study, b: &Study, direction: SortDirection) -> Ordering {
        let primary = Term::new(direction, Nulls::Last);
        match self {
            Self::StudyType => primary.cmp(&a.study_type, &b.study_type),
            Self::TraitFromSource => primary.cmp(&a.trait_from_source, &b.trait_from_source),
            Self::NSamples => primary.cmp_opt(&a.n_samples, &b.n_samples),
            Self::NCases => primary.cmp_opt(&a.n_cases, &b.n_cases),
            Self::NControls => primary.cmp_opt(&a.n_controls, &b.n_controls),
            // When comparing publication author-date, sort by date first, then by author.
            // Also keeping nulls last.
            Self::PublicationAuthorDate => primary
                .cmp_opt(&a.publication_date, &b.publication_date)
                .then_with(|| {
                    Term::new(SortDirection::Ascending, Nulls::Last)
                        .cmp_opt(&a.publication_first_author, &b.publication_first_author)
                }),
        }
    }
}

/// Text fields that `search` can match against.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Ord, PartialOrd, Hash, Enum, EnumIter)]
pub enum StudySearchField {
    StudyId,
    TraitFromSource,
    ProjectId,
}

impl Searchable for Study {
    type Field = StudySearchField;

    fn field_matches(&self, field: StudySearchField, needle: &str) -> bool {
        use StudySearchField as F;
        match field {
            F::StudyId => contains(&self.study_id, needle),
            F::TraitFromSource => contains(&self.trait_from_source, needle),
            F::ProjectId => contains(&self.project_id, needle),
        }
    }
}

/// Filter for studies.
#[derive(Debug, InputObject)]
pub struct StudyFilter {
    /// Keep studies whose type is one of these.
    pub study_type: Option<Vec<StudyType>>,
    /// Keep studies whose project ID matches this filter.
    pub project_id: Option<StringFilter>,
    /// Keep studies whose number of samples matches this filter.
    pub n_samples: Option<IntFilter>,
}

impl Filter<Study> for StudyFilter {
    fn matches(&self, item: &Study) -> bool {
        self.study_type
            .as_ref()
            .is_none_or(|t| t.contains(&item.study_type))
            && self
                .project_id
                .as_ref()
                .is_none_or(|f| f.matches(Some(&item.project_id)))
            && self
                .n_samples
                .as_ref()
                .is_none_or(|f| f.matches(item.n_samples.map(i64::from)))
    }
}

/// Statistics for a set of studies.
#[derive(Clone, SimpleObject)]
pub struct StudyStats {
    /// The distribution of study types.
    study_type: Vec<StatsBucket<StudyType>>,
    /// The distribution of studies with sumstats.
    has_sumstats: Vec<StatsBucket<Option<bool>>>,
    /// The summary statistics of sample sizes.
    n_samples: Sumstats,
    /// Summary statistics of cases divided by samples, excluding studies with missing counts or
    /// zero samples. The count is the number of valid ratios.
    samples_by_case: Sumstats,
}

impl HasStats for Study {
    type Stats = StudyStats;
}

impl ComputeStats for Study {
    fn compute(items: &[Self]) -> StudyStats {
        let ratios: Vec<f64> = items
            .iter()
            .filter_map(|s| match (s.n_cases, s.n_samples) {
                (Some(cases), Some(samples)) if samples > 0 => {
                    Some(f64::from(cases) / f64::from(samples))
                }
                _ => None,
            })
            .collect();
        StudyStats {
            study_type: distribution(items, |s| s.study_type),
            has_sumstats: distribution(items, |s| s.has_sumstats),
            n_samples: sumstats(items, |s| s.n_samples.unwrap_or_default()),
            samples_by_case: sumstats(&ratios, |ratio| *ratio),
        }
    }
}

// ---- loaders ----

pub type StudyCache = Cache<String, Option<Study>>;
static STUDY_CACHE: LazyLock<StudyCache> = LazyLock::new(entity_cache);

#[derive(From)]
pub struct StudyLoader {
    ch: ClickHouse,
}

impl CachedLoader for StudyLoader {
    type Key = String;
    type Value = Study;

    fn cache(&self) -> &StudyCache { &STUDY_CACHE }
    fn key_of(v: &Self::Value) -> Self::Key { v.study_id.clone() }

    #[tracing::instrument(skip_all, level = "debug", fields(n = misses.len()))]

    async fn fetch(&self, misses: &[Self::Key]) -> Result<Vec<Self::Value>, async_graphql::Error> {
        // TODO: extract batched fetcher into an utility to be used in other places
        let mut out = Vec::with_capacity(misses.len());
        for chunk in misses.chunks(DEFAULT_CLICKHOUSE_FETCH_CHUNK) {
            let rows = self
                .ch
                .query("SELECT ?fields FROM study_view WHERE studyId IN ?")
                .bind(chunk)
                .fetch_all::<Study>()
                .await?;
            out.extend(rows);
        }
        Ok(out)
    }
}

impl Loader<String> for StudyLoader {
    type Value = Study;
    type Error = async_graphql::Error;

    async fn load(&self, keys: &[String]) -> Result<HashMap<String, Study>, Self::Error> {
        self.load_cached(keys).await
    }
}

async fn load_studies(
    ctx: &Context<'_>,
    study_ids: Option<&[String]>,
    disease_ids: Option<&[String]>,
    indirect: bool,
) -> async_graphql::Result<Vec<Study>> {
    let study_loader = ctx.data_unchecked::<DataLoader<StudyLoader>>();

    // no disease_ids: just fetch with study_ids
    let Some(disease_ids) = disease_ids else {
        return load_ordered(study_loader, study_ids.unwrap_or_default()).await;
    };

    // disease_ids: first get their related study_ids
    let disease_loader = ctx.data_unchecked::<DataLoader<DiseaseLoader>>();
    let mut study_ids_from_diseases: Vec<String> = disease_loader
        .load_many(disease_ids.iter().cloned())
        .await?
        .into_values()
        .flat_map(|d| d.into_study_ids(indirect))
        .collect();
    study_ids_from_diseases.sort_unstable();
    study_ids_from_diseases.dedup();

    // then filter if there are study_ids
    if let Some(study_ids) = study_ids {
        // convert to a HashSet to make membership test O(1)
        let keep: HashSet<&String> = study_ids.iter().collect();
        study_ids_from_diseases.retain(|id| keep.contains(id));
    }

    load_ordered(study_loader, &study_ids_from_diseases).await
}

/// Load a single study by its ID.
///
/// # Returns
/// Returns `None` if the study is not found.
/// # Errors
/// Returns an error if the study could not be loaded.
pub async fn load_study(
    ctx: &Context<'_>,
    study_id: String,
) -> async_graphql::Result<Option<Study>> {
    ctx.data_unchecked::<DataLoader<StudyLoader>>()
        .load_one(study_id)
        .await
}

// ---- resolvers ----

#[derive(Default)]
pub struct StudyQuery;

#[Object]
impl StudyQuery {
    // `studyIds` bounds the rows (alone or intersected with `diseaseIds`); `diseaseIds` alone
    // does not, so fall back to the page size.
    #[graphql(
        complexity = "capped_page_complexity(page, study_ids.as_ref().map_or(usize::MAX, Vec::len), child_complexity)"
    )]
    async fn studies(
        &self,
        ctx: &Context<'_>,
        #[graphql(
            desc = "List of Study IDs to fetch. If both `studyIds` and `diseaseIds` are provided,
                    the intersection of the two is returned."
        )]
        study_ids: Option<Vec<String>>,
        #[graphql(
            desc = "List of Disease IDs to fetch. If both `studyIds` and `diseaseIds` are provided,
                    the intersection of the two is returned."
        )]
        disease_ids: Option<Vec<String>>,
        #[graphql(
            default = false,
            desc = "Whether to add studies for ontology-descendant diseases in the result."
        )]
        enable_indirect: bool,
        #[graphql(desc = "Case-insensitive text search across the studies' text fields. \
                          Searches all fields unless `fields` is given.")]
        search: Option<Search<StudySearchField>>,
        #[graphql(desc = "Filter criteria to apply.")] filter: Option<StudyFilter>,
        #[graphql(
            default_with = "StudySortField::default_sort()",
            desc = "List of sort statements. Defaults to sample size, largest first."
        )]
        sort: Vec<Sort<StudySortField>>,
        #[graphql(default, desc = "Pagination for the Studies.")] page: Page,
    ) -> async_graphql::Result<PagedWithStats<Study>> {
        if study_ids.is_none() && disease_ids.is_none() {
            return Err("one of studyIds or diseaseIds is required".into());
        }
        let items = load_studies(
            ctx,
            study_ids.as_deref(),
            disease_ids.as_deref(),
            enable_indirect,
        )
        .await?;
        Ok(items
            .query()
            .filter(filter.as_ref())
            .search(search)
            .sort(&sort)
            .paginate_with_stats(page))
    }

    async fn study(
        &self,
        ctx: &Context<'_>,
        #[graphql(desc = "The Study ID to fetch.")] study_id: String,
    ) -> async_graphql::Result<Option<Study>> {
        ctx.data_unchecked::<DataLoader<StudyLoader>>()
            .load_one(study_id)
            .await
    }
}

#[ComplexObject]
impl Study {
    /// Disease associated with a studied trait.
    async fn diseases(&self, ctx: &Context<'_>) -> async_graphql::Result<Vec<Disease>> {
        load_diseases(ctx, &self.disease_ids).await
    }

    /// Publication in the narrative-in-text author-date style.
    async fn publication_author_date(&self) -> Option<String> {
        self.build_publication_author_date()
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

    /// Flat, sortable and searchable summary of this GWAS study's credible sets, for tables. Use
    /// `credibleSets` for the full credible sets with locus, L2G, colocalisation, etc.
    #[graphql(complexity = "page_complexity(page, child_complexity)")]
    async fn credible_sets_view(
        &self,
        ctx: &Context<'_>,
        #[graphql(
            default_with = "scs::SortField::default_sort()",
            validator(custom = "UniqueSortKeys"),
            desc = "List of sort statements. Each field can be used at most once."
        )]
        sort: Vec<Sort<scs::SortField>>,
        #[graphql(desc = "Case-insensitive text search across the credible sets' text \
                          fields. Searches all fields unless `fields` is given.")]
        search: Option<scs::Search>,
        #[graphql(default, desc = "Pagination for the credible sets.")] page: Page,
    ) -> async_graphql::Result<Paged<scs::StudyCredibleSet>> {
        let query_params =
            scs::QueryParams::new(self.study_id.clone(), sort, search, page.index, page.size);
        scs::load_study_credible_sets(ctx, query_params).await
    }

    /// In molQTL studies, the gene under study for changes in expression, abundance, etc.
    async fn target(&self, ctx: &Context<'_>) -> async_graphql::Result<Option<Target>> {
        match self.gene_id.as_ref() {
            Some(id) => Ok(load_target(ctx, id.clone()).await?),
            None => Ok(None),
        }
    }

    /// Tissue or cell type in which the molQTL has been detected.
    async fn biosample(&self, ctx: &Context<'_>) -> async_graphql::Result<Option<Biosample>> {
        match self.biosample_from_source_id.as_ref() {
            Some(id) => Ok(load_biosample_by_id(ctx, id.clone()).await?),
            None => Ok(None),
        }
    }

    /// Any background trait(s) shared by all individuals in the study.
    async fn background_traits(&self, ctx: &Context<'_>) -> async_graphql::Result<Vec<Disease>> {
        load_diseases(ctx, &self.background_trait_from_source_mapped_ids).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn study(id: &str, date: Option<&str>, author: Option<&str>) -> Study {
        Study {
            study_id: id.into(),
            project_id: "test".into(),
            study_type: StudyType::Gwas,
            trait_from_source: "test".into(),
            trait_from_source_mapped_ids: vec![],
            condition: None,
            initial_sample_size: None,
            n_samples: None,
            n_cases: None,
            n_controls: None,
            cohorts: vec![],
            discovery_samples: vec![],
            replication_samples: vec![],
            ld_population_structure: vec![],
            has_sumstats: None,
            summarystats_location: None,
            analysis_flags: vec![],
            quality_controls: vec![],
            sumstat_qc_values: vec![],
            pubmed_id: None,
            publication_first_author: author.map(str::to_owned),
            publication_title: None,
            publication_journal: None,
            publication_date: date.map(str::to_owned),
            disease_ids: vec![],
            credible_set_ids: vec![],
            gene_id: None,
            biosample_from_source_id: None,
            background_trait_from_source_mapped_ids: vec![],
        }
    }

    fn study_with_counts(id: &str, cases: Option<u32>, samples: Option<u32>) -> Study {
        Study {
            n_cases: cases,
            n_samples: samples,
            ..study(id, None, None)
        }
    }

    #[test]
    fn ratio_statistics_keep_zero_cases_and_divide_cases_by_samples() {
        for (cases, samples, ratio) in [(0, 100, 0.0), (25, 100, 0.25), (50, 25, 2.0)] {
            let stats = Study::compute(&[study_with_counts("valid", Some(cases), Some(samples))]);
            assert_eq!(
                stats.samples_by_case,
                sumstats(&[ratio], |value| *value),
                "cases: {cases}, samples: {samples}"
            );
        }
    }

    #[test]
    fn ratio_statistics_with_no_defined_ratios_keep_empty_statistics() {
        let empty = sumstats(&[] as &[f64], |value| *value);
        let mut undefined = Vec::new();
        for (cases, samples) in [
            (None, Some(100)),
            (Some(25), None),
            (Some(0), None),
            (None, None),
            (Some(25), Some(0)),
            (Some(0), Some(0)),
            (None, Some(0)),
        ] {
            let study = study_with_counts("undefined", cases, samples);
            let stats = Study::compute(std::slice::from_ref(&study));
            assert_eq!(
                stats.samples_by_case, empty,
                "cases: {cases:?}, samples: {samples:?}"
            );
            undefined.push(study);
        }
        assert_eq!(Study::compute(&undefined).samples_by_case, empty);
        assert_eq!(Study::compute(&[]).samples_by_case, empty);
    }

    #[test]
    fn ratio_statistics_exclude_undefined_values_without_removing_study_rows() {
        let studies = vec![
            study_with_counts("zero-cases", Some(0), Some(100)),
            study_with_counts("quarter", Some(25), Some(100)),
            study_with_counts("half", Some(1), Some(2)),
            study_with_counts("missing-cases", None, Some(50)),
            study_with_counts("missing-samples", Some(20), None),
            study_with_counts("zero-samples", Some(0), Some(0)),
            study_with_counts("positive-cases-zero-samples", Some(5), Some(0)),
        ];
        let result = studies
            .query()
            .paginate_with_stats(Page { index: 2, size: 2 });

        assert_eq!(result.count, 7);
        assert_eq!(
            result.rows.iter().map(Entity::id).collect::<Vec<_>>(),
            vec!["missing-samples", "zero-samples"]
        );
        // Summary maths has its own tests; these expected inputs protect ratio selection.
        assert_eq!(
            result.stats.samples_by_case,
            sumstats(&[0.0, 0.25, 0.5], |value| *value)
        );
        assert_eq!(
            result.stats.n_samples,
            sumstats(&[100, 100, 2, 50, 0, 0, 0], |value| *value)
        );
    }

    #[test]
    fn publication_sort_uses_date_then_author_ascending_with_nulls_last() {
        use SortDirection::{Ascending, Descending};

        let studies = vec![
            study("undated-none", None, None),
            study("new-z", Some("2024-06-01"), Some("Zulu")),
            study("old", Some("2020-06-01"), Some("Zulu")),
            study("new-none", Some("2024-06-01"), None),
            study("undated-z", None, Some("Zulu")),
            study("new-a", Some("2024-06-01"), Some("Alpha")),
            study("undated-a", None, Some("Alpha")),
        ];
        for (direction, expected) in [
            (
                Ascending,
                [
                    "old",
                    "new-a",
                    "new-z",
                    "new-none",
                    "undated-a",
                    "undated-z",
                    "undated-none",
                ],
            ),
            (
                Descending,
                [
                    "new-a",
                    "new-z",
                    "new-none",
                    "old",
                    "undated-a",
                    "undated-z",
                    "undated-none",
                ],
            ),
        ] {
            let sorted = studies
                .clone()
                .query()
                .sort(&[Sort {
                    key: StudySortField::PublicationAuthorDate,
                    direction,
                }])
                .into_vec();
            assert_eq!(
                sorted.iter().map(Entity::id).collect::<Vec<_>>(),
                expected,
                "{direction:?}"
            );
        }
    }
}
