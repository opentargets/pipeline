//! Nested types that several per-source evidence views share, decoded by position like the
//! tuples of pos's `evidence_<source>_view` tables.

use async_graphql::{Enum, SimpleObject};
use serde::Deserialize;
use serde_repr::Deserialize_repr;

/// Assays used in the study.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct Assay {
    /// Description of the assay.
    description: String,
    /// Indicates if the assay was positive or negative for the target.
    is_hit: bool,
    /// Short name of the assay.
    short_name: String,
}

/// Cancer cell lines used to generate evidence.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct DiseaseCellLine {
    /// Cell type identifier in cell ontology or in cell model database.
    id: String,
    /// Name of the cell model.
    name: String,
    /// Name of the tissue from which the cells were sampled.
    tissue: String,
    /// Anatomical identifier of the sampled organ/tissue [bioregistry:uberon].
    tissue_id: String,
}

/// Whether the evidence's effect on the target is a gain or a loss of function.
#[derive(
    Debug, Clone, Copy, Deserialize_repr, Eq, PartialEq, Enum, strum::EnumIter, strum::IntoStaticStr,
)]
#[repr(i8)]
pub enum DirectionOnTarget {
    /// Gain of function.
    #[graphql(name = "GoF")]
    #[strum(serialize = "GoF")]
    GoF = 1,
    /// Loss of function.
    #[graphql(name = "LoF")]
    #[strum(serialize = "LoF")]
    LoF = 2,
}

/// Whether the evidence protects from the trait or raises its risk.
#[derive(
    Debug, Clone, Copy, Deserialize_repr, Eq, PartialEq, Enum, strum::EnumIter, strum::IntoStaticStr,
)]
#[repr(i8)]
#[graphql(rename_items = "lowercase")]
#[strum(serialize_all = "lowercase")]
pub enum DirectionOnTrait {
    /// Protective.
    Protect = 1,
    /// Raises the risk.
    Risk = 2,
}

/// Section of a publication.
#[derive(
    Debug, Clone, Copy, Deserialize_repr, Eq, PartialEq, Enum, strum::EnumIter, strum::IntoStaticStr,
)]
#[repr(i8)]
#[graphql(rename_items = "lowercase")]
#[strum(serialize_all = "lowercase")]
pub enum EuropePmcSection {
    Abstract = 1,
    Appendix = 2,
    Case = 3,
    Concl = 4,
    Discuss = 5,
    Figure = 6,
    Intro = 7,
    Other = 8,
    Results = 9,
    Table = 10,
    Title = 11,
}

/// Sentences of a publication supporting the disease/target relationship.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct EvidenceTextMiningSentence {
    /// End position of the disease label in sentence.
    d_end: u32,
    /// Start position of the disease label in the sentence.
    d_start: u32,
    /// Section of the publication the sentence was extracted from.
    section: EuropePmcSection,
    /// End position of the target label in the sentence.
    t_end: u32,
    /// Start position of the target label in the sentence.
    t_start: u32,
    /// Text of the sentence with the disease/target relationship.
    text: String,
}

/// An element with a label.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct LabelledElement {
    /// The unique identifier of the element.
    id: String,
    /// The human-readable label of the element.
    label: String,
}

/// Reference to linked external resource (e.g. clinical trials, studies, package inserts, reports,
/// etc.).
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct LabelledUri {
    /// Human readable label of the remote reference.
    nice_name: String,
    /// URL to remote resource.
    url: String,
}

/// An element with name and description.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct NameDescription {
    /// Description of the element.
    description: String,
    /// Name of the element.
    name: String,
}

/// Pathway annotations for a target.
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
pub struct Pathway {
    /// Unique identifier for the pathway.
    id: String,
    /// Name of the pathway.
    name: String,
}
