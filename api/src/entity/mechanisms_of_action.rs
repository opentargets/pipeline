use std::{collections::HashMap, sync::LazyLock};

use async_graphql::{
    ComplexObject, Context, SimpleObject,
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
        label::Label,
        target::{Target, load_targets},
    },
    query::cache::{CachedLoader, entity_cache},
};

// ---- models ----

/// How a drug acts on its target, as ChEMBL spells it.
#[derive(
    Debug,
    Clone,
    Copy,
    Eq,
    PartialEq,
    Ord,
    PartialOrd,
    Deserialize_repr,
    strum::EnumIter,
    strum::IntoStaticStr,
)]
#[repr(i8)]
pub enum MechanismActionType {
    #[strum(serialize = "ACTIVATOR")]
    Activator = 1,
    #[strum(serialize = "AGONIST")]
    Agonist = 2,
    #[strum(serialize = "ALLOSTERIC ANTAGONIST")]
    AllostericAntagonist = 3,
    #[strum(serialize = "ANTAGONIST")]
    Antagonist = 4,
    #[strum(serialize = "ANTISENSE INHIBITOR")]
    AntisenseInhibitor = 5,
    #[strum(serialize = "BINDING AGENT")]
    BindingAgent = 6,
    #[strum(serialize = "BLOCKER")]
    Blocker = 7,
    #[strum(serialize = "CHELATING AGENT")]
    ChelatingAgent = 8,
    #[strum(serialize = "CROSS-LINKING AGENT")]
    CrossLinkingAgent = 9,
    #[strum(serialize = "DEGRADER")]
    Degrader = 10,
    #[strum(serialize = "DISRUPTING AGENT")]
    DisruptingAgent = 11,
    #[strum(serialize = "EXOGENOUS GENE")]
    ExogenousGene = 12,
    #[strum(serialize = "EXOGENOUS PROTEIN")]
    ExogenousProtein = 13,
    #[strum(serialize = "GENE EDITING NEGATIVE MODULATOR")]
    GeneEditingNegativeModulator = 14,
    #[strum(serialize = "HYDROLYTIC ENZYME")]
    HydrolyticEnzyme = 15,
    #[strum(serialize = "INHIBITOR")]
    Inhibitor = 16,
    #[strum(serialize = "INVERSE AGONIST")]
    InverseAgonist = 17,
    #[strum(serialize = "METHYLATING AGENT")]
    MethylatingAgent = 18,
    #[strum(serialize = "MODULATOR")]
    Modulator = 19,
    #[strum(serialize = "NEGATIVE ALLOSTERIC MODULATOR")]
    NegativeAllostericModulator = 20,
    #[strum(serialize = "NEGATIVE MODULATOR")]
    NegativeModulator = 21,
    #[strum(serialize = "OPENER")]
    Opener = 22,
    #[strum(serialize = "OXIDATIVE ENZYME")]
    OxidativeEnzyme = 23,
    #[strum(serialize = "PARTIAL AGONIST")]
    PartialAgonist = 24,
    #[strum(serialize = "POSITIVE ALLOSTERIC MODULATOR")]
    PositiveAllostericModulator = 25,
    #[strum(serialize = "POSITIVE MODULATOR")]
    PositiveModulator = 26,
    #[strum(serialize = "PROTEOLYTIC ENZYME")]
    ProteolyticEnzyme = 27,
    #[strum(serialize = "REDUCING AGENT")]
    ReducingAgent = 28,
    #[strum(serialize = "RELEASING AGENT")]
    ReleasingAgent = 29,
    #[strum(serialize = "RNAI INHIBITOR")]
    RnaiInhibitor = 30,
    #[strum(serialize = "SEQUESTERING AGENT")]
    SequesteringAgent = 31,
    #[strum(serialize = "STABILISER")]
    Stabiliser = 32,
    #[strum(serialize = "SUBSTRATE")]
    Substrate = 33,
    #[strum(serialize = "VACCINE ANTIGEN")]
    VaccineAntigen = 34,
    #[strum(serialize = "OTHER")]
    Other = 35,
}

/// Type of a drug's target, as ChEMBL spells it.
#[derive(
    Debug,
    Clone,
    Copy,
    Eq,
    PartialEq,
    Ord,
    PartialOrd,
    Deserialize_repr,
    strum::EnumIter,
    strum::IntoStaticStr,
)]
#[repr(i8)]
pub enum MechanismTargetType {
    #[strum(serialize = "3d cell culture")]
    Value3dCellCulture = 1,
    #[strum(serialize = "admet")]
    Admet = 2,
    #[strum(serialize = "cell-line")]
    CellLine = 3,
    #[strum(serialize = "chimeric protein")]
    ChimericProtein = 4,
    #[strum(serialize = "lipid")]
    Lipid = 5,
    #[strum(serialize = "macromolecule")]
    Macromolecule = 6,
    #[strum(serialize = "metal")]
    Metal = 7,
    #[strum(serialize = "no target")]
    NoTarget = 8,
    #[strum(serialize = "non-molecular")]
    NonMolecular = 9,
    #[strum(serialize = "nucleic-acid")]
    NucleicAcid = 10,
    #[strum(serialize = "oligosaccharide")]
    Oligosaccharide = 11,
    #[strum(serialize = "organism")]
    Organism = 12,
    #[strum(serialize = "phenotype")]
    Phenotype = 13,
    #[strum(serialize = "protein complex")]
    ProteinComplex = 14,
    #[strum(serialize = "protein complex group")]
    ProteinComplexGroup = 15,
    #[strum(serialize = "protein family")]
    ProteinFamily = 16,
    #[strum(serialize = "protein nucleic-acid complex")]
    ProteinNucleicAcidComplex = 17,
    #[strum(serialize = "protein-protein interaction")]
    ProteinProteinInteraction = 18,
    #[strum(serialize = "selectivity group")]
    SelectivityGroup = 19,
    #[strum(serialize = "single protein")]
    SingleProtein = 20,
    #[strum(serialize = "small molecule")]
    SmallMolecule = 21,
    #[strum(serialize = "subcellular")]
    Subcellular = 22,
    #[strum(serialize = "tissue")]
    Tissue = 23,
    #[strum(serialize = "unchecked")]
    Unchecked = 24,
    #[strum(serialize = "unknown")]
    Unknown = 25,
    #[strum(serialize = "other")]
    Other = 26,
}

/// How a mechanism of action was curated.
#[derive(
    Debug,
    Clone,
    Copy,
    Eq,
    PartialEq,
    Ord,
    PartialOrd,
    Deserialize_repr,
    strum::EnumIter,
    strum::IntoStaticStr,
)]
#[repr(i8)]
#[strum(serialize_all = "lowercase")]
pub enum MechanismCuration {
    Electronic = 1,
    Manual = 2,
}

/// Reference information supporting the drug mechanisms of action.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct Reference {
    /// Source of the reference (e.g., PubMed, FDA, package inserts).
    source: String,
    /// List of reference identifiers.
    ids: Vec<String>,
    /// List of URLs linking to the reference.
    urls: Vec<String>,
}

/// Collection of mechanisms of action for a drug molecule.
#[derive(Debug, Clone, Deserialize, SimpleObject, Row)]
#[serde(rename_all = "camelCase")]
pub struct MechanismsOfAction {
    #[graphql(skip)]
    chembl_id: String,
    /// List of mechanism of action entries.
    rows: Vec<MechanismOfActionRow>,
    ///Unique list of action types across all mechanisms.
    unique_action_types: Vec<Label<MechanismActionType>>,
    ///Unique list of target types across all mechanisms.
    unique_target_types: Vec<Label<MechanismTargetType>>,
}

/// Mechanism of action information for a drug.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
#[graphql(complex)]
pub struct MechanismOfActionRow {
    /// Description of the mechanism of action.
    mechanism_of_action: String,
    /// Classification of how the drug interacts with its target (e.g., ACTIVATOR, INHIBITOR).
    action_type: Label<MechanismActionType>,
    /// Reference information supporting the mechanism of action.
    references: Vec<Reference>,
    /// Name of the target molecule.
    target_name: String,
    /// List of on-target (genes or proteins) involved in the drug or clinical candidate mechanism
    /// of action.
    #[graphql(skip)]
    targets: Vec<String>,
    /// How the mechanism was curated, e.g. whether it was inferred from trial text or the
    /// literature.
    curation: Label<MechanismCuration>,
    #[allow(dead_code, reason = "read only to keep the column order")]
    #[graphql(skip)]
    target_symbols: Vec<Option<String>>,
}

#[ComplexObject]
impl MechanismOfActionRow {
    /// List of on-target (genes or proteins) involved in the drug or clinical candidate
    /// mechanism of action.
    async fn targets(&self, ctx: &Context<'_>) -> async_graphql::Result<Vec<Target>> {
        load_targets(ctx, &self.targets).await
    }
}

// ---- loaders ----

pub type MechanismsOfActionCache = Cache<String, Option<MechanismsOfAction>>;
static MECHANISMS_OF_ACTION_CACHE: LazyLock<MechanismsOfActionCache> = LazyLock::new(entity_cache);

#[derive(From)]
pub struct MechanismsOfActionLoader {
    ch: ClickHouse,
}

impl CachedLoader for MechanismsOfActionLoader {
    type Key = String;
    type Value = MechanismsOfAction;

    fn cache(&self) -> &MechanismsOfActionCache { &MECHANISMS_OF_ACTION_CACHE }
    fn key_of(v: &Self::Value) -> Self::Key { v.chembl_id.clone() }

    #[tracing::instrument(skip_all, level = "debug", fields(n = misses.len()))]
    async fn fetch(&self, misses: &[Self::Key]) -> Result<Vec<Self::Value>, async_graphql::Error> {
        self.ch
            .query("SELECT ?fields FROM drug_mechanism_of_action_by_drug_view WHERE chemblId IN ?")
            .bind(misses)
            .fetch_all::<MechanismsOfAction>()
            .await
            .map_err(Into::into)
    }
}

impl Loader<String> for MechanismsOfActionLoader {
    type Value = MechanismsOfAction;
    type Error = async_graphql::Error;

    async fn load(
        &self,
        keys: &[String],
    ) -> Result<HashMap<String, MechanismsOfAction>, Self::Error> {
        self.load_cached(keys).await
    }
}

/// Loads the mechanisms of action recorded for a single drug by its ChEMBL id.
///
/// # Returns
/// The mechanisms of action, or None if the drug has none.
/// # Errors
/// Returns an error if the mechanisms of action could not be loaded.
pub async fn load_mechanisms_of_action(
    ctx: &Context<'_>,
    chembl_id: String,
) -> async_graphql::Result<Option<MechanismsOfAction>> {
    ctx.data_unchecked::<DataLoader<MechanismsOfActionLoader>>()
        .load_one(chembl_id)
        .await
}
