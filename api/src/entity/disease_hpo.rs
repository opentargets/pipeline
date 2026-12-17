use std::collections::HashMap;

use async_graphql::{
    ComplexObject, Context, Enum, SimpleObject,
    dataloader::{DataLoader, Loader},
};
use clickhouse::Row;
use derive_more::From;
use serde::Deserialize;
use serde_repr::Deserialize_repr;

use crate::{
    datasource::clickhouse::ClickHouse,
    entity::{
        disease::{Disease, DiseaseLoader},
        hpo::{Hpo, HpoLoader, load_hpo, load_hpos},
    },
    query::Entity,
};

// ---- models ----

// CHRSNAMEDTUPLE The fields in this should be reordered to something more sane.
/// HPO annotation aspect.
#[derive(
    Debug, Clone, Copy, Eq, PartialEq, Enum, Deserialize_repr, strum::EnumIter, strum::IntoStaticStr,
)]
#[repr(i8)]
#[graphql(rename_items = "UPPERCASE")]
#[strum(serialize_all = "UPPERCASE")]
pub enum HpoAspect {
    /// Phenotypic abnormality.
    P = 1,
    /// Clinical course.
    C = 2,
    /// Mode of inheritance.
    I = 3,
    /// Clinical modifier.
    M = 4,
    /// Past medical history.
    H = 5,
}

/// HPO annotation evidence code.
#[derive(
    Debug, Clone, Copy, Eq, PartialEq, Enum, Deserialize_repr, strum::EnumIter, strum::IntoStaticStr,
)]
#[repr(i8)]
#[graphql(rename_items = "UPPERCASE")]
#[strum(serialize_all = "UPPERCASE")]
pub enum HpoEvidenceCode {
    /// Inferred from electronic annotation.
    Iea = 1,
    /// Traceable author statement.
    Tas = 2,
    /// Published clinical study.
    Pcs = 3,
}

/// Biological sex an HPO annotation is specific to.
#[derive(
    Debug, Clone, Copy, Eq, PartialEq, Enum, Deserialize_repr, strum::EnumIter, strum::IntoStaticStr,
)]
#[repr(i8)]
#[graphql(rename_items = "UPPERCASE")]
#[strum(serialize_all = "UPPERCASE")]
pub enum HpoSex {
    /// Male.
    Male = 1,
    /// Female.
    Female = 2,
}

/// Resource an HPO annotation comes from.
#[derive(
    Debug, Clone, Copy, Eq, PartialEq, Enum, Deserialize_repr, strum::EnumIter, strum::IntoStaticStr,
)]
#[repr(i8)]
#[graphql(rename_items = "UPPERCASE")]
#[strum(serialize_all = "UPPERCASE")]
pub enum HpoResource {
    /// Human Phenotype Ontology annotations.
    Hpo = 1,
}

/// A container for all evidence-related attributes supporting the disease-phenotype association.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
#[graphql(complex)]
pub struct PhenotypeEvidence {
    /// The category of biological information being provided (e.g., clinical, genetic, etc.).
    aspect: HpoAspect,
    /// Indicates whether the evidence has been manually curated.
    bio_curation: String,
    /// Unique identifier for the disease from the original source.
    disease_from_source_id: String,
    /// The disease name as recorded in the original source.
    disease_from_source: String,
    /// Standardised disease name.
    disease_name: String,
    /// The type of evidence supporting the disease-phenotype relationship.
    evidence_type: HpoEvidenceCode,
    /// The observed frequency of the phenotype in individuals with the disease.
    frequency: Option<String>,
    #[graphql(skip)]
    modifiers: Vec<String>,
    #[graphql(skip)]
    onset: Vec<String>,
    #[graphql(skip)]
    #[allow(dead_code, reason = "read only to keep the tuple layout")]
    qualifier: Option<String>,
    /// Specifies if a phenotype is not observed in a given disease.
    qualifier_not: bool,
    /// References or citations supporting the evidence [bioregistry:pubmed].
    references: Vec<String>,
    /// Indicates if the association is specific to a biological sex.
    sex: Option<HpoSex>,
    /// The data source from which the evidence was obtained.
    resource: HpoResource,
}

/// Clinical signs and symptoms observed in diseases or phenotypes. Signs and symptoms are
/// integrated from multiple sources including EFO, MONDO and HPO.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
#[graphql(complex)]
pub struct DiseasePhenotype {
    /// Disease identifier.
    #[graphql(skip)]
    #[allow(dead_code)]
    disease: String,
    /// The phenotype linked to the disease.
    #[graphql(skip)]
    phenotype: String,
    /// A container for all evidence-related attributes supporting the disease-phenotype
    /// association.
    evidence: Vec<PhenotypeEvidence>,
}

// A ClickHouse row representing a disease and its associated phenotypes.
#[derive(Debug, Row, Deserialize)]
struct DiseaseHpoRow {
    disease: String,
    phenotypes: Vec<DiseasePhenotype>,
}

impl Entity for DiseasePhenotype {
    fn id(&self) -> &str { &self.phenotype } // unique within one disease's list
}

// ---- loaders ----

#[derive(From)]
pub struct DiseasePhenotypeLoader {
    ch: ClickHouse,
}

impl Loader<String> for DiseasePhenotypeLoader {
    type Value = Vec<DiseasePhenotype>;
    type Error = async_graphql::Error;

    async fn load(
        &self,
        ids: &[String],
    ) -> Result<HashMap<String, Vec<DiseasePhenotype>>, Self::Error> {
        let rows: Vec<DiseaseHpoRow> = self
            .ch
            .query("SELECT ?fields FROM disease_phenotype_by_disease_view WHERE disease IN ?")
            .bind(ids)
            .fetch_all()
            .await?;
        Ok(rows
            .into_iter()
            .map(|r| (r.disease, r.phenotypes))
            .collect())
    }
}

// ---- resolvers ----

#[ComplexObject]
impl DiseasePhenotype {
    /// Resolved HPO term. Null when the phenotype id is not an HPO (e.g. MONDO).
    #[graphql(name = "phenotypeHPO")]
    async fn phenotype_hpo(&self, ctx: &Context<'_>) -> async_graphql::Result<Option<Hpo>> {
        ctx.data_unchecked::<DataLoader<HpoLoader>>()
            .load_one(self.phenotype.clone())
            .await
    }

    /// Resolved EFO term. Null when the phenotype id is an HPO.
    #[graphql(name = "phenotypeEFO")]
    async fn phenotype_efo(&self, ctx: &Context<'_>) -> async_graphql::Result<Option<Disease>> {
        ctx.data_unchecked::<DataLoader<DiseaseLoader>>()
            .load_one(self.phenotype.clone())
            .await
    }
}

fn fix_ids(ids: &[String]) -> Vec<String> { ids.iter().map(|id| id.replace(':', "_")).collect() }

#[ComplexObject]
impl PhenotypeEvidence {
    /// Additional characteristics or modifiers related to the phenotype.
    async fn modifiers(&self, ctx: &Context<'_>) -> async_graphql::Result<Vec<Hpo>> {
        load_hpos(ctx, &fix_ids(&self.modifiers)).await
    }

    /// Age or stage of disease onset for the phenotype.
    async fn onset(&self, ctx: &Context<'_>) -> async_graphql::Result<Vec<Hpo>> {
        load_hpos(ctx, &fix_ids(&self.onset)).await
    }

    /// HPO Entity
    #[graphql(name = "frequencyHPO")]
    async fn frequency_hpo(&self, ctx: &Context<'_>) -> async_graphql::Result<Option<Hpo>> {
        match &self.frequency {
            Some(id) => load_hpo(ctx, id.clone()).await,
            None => Ok(None),
        }
    }
}
