use std::collections::HashMap;

use async_graphql::{
    ComplexObject, Context, InputObject, SimpleObject,
    dataloader::{DataLoader, Loader},
};
use clickhouse::Row;
use derive_more::From;
use serde::Deserialize;

use crate::{
    datasource::clickhouse::ClickHouse,
    entity::{
        label::Label,
        variant::{Variant, load_variant},
    },
    query::filter::Filter,
};

// --- models ---

/// Quality control flag of a variant in a credible set. Served as its text, which is not a
/// GraphQL name.
#[derive(
    Debug,
    Clone,
    Copy,
    Eq,
    PartialEq,
    serde_repr::Deserialize_repr,
    strum::EnumIter,
    strum::IntoStaticStr,
)]
#[repr(i8)]
pub enum LocusQualityControl {
    #[strum(serialize = "Allele frequency reported by the study")]
    AlleleFrequencyFromStudy = 1,
    #[strum(serialize = "Allele frequency taken from gnomAD")]
    AlleleFrequencyFromGnomad = 2,
    #[strum(serialize = "Allele frequency is missing from the study and from gnomAD")]
    AlleleFrequencyMissing = 3,
    #[strum(serialize = "Allele frequency reported by the study is not in [0, 1]")]
    AlleleFrequencyOutOfRange = 4,
    #[strum(serialize = "Rescaled effect derived from the conditional effect")]
    RescaledFromConditional = 5,
    #[strum(serialize = "Rescaled effect derived from the marginal effect")]
    RescaledFromMarginal = 6,
    #[strum(serialize = "Variant in LD with the lead has no statistics in the locus")]
    LdWithoutStatistics = 7,
    #[strum(serialize = "Variant identifier is not a valid chromosome_position_ref_alt")]
    InvalidVariantId = 8,
    #[strum(serialize = "Variant appears more than once in its credible set")]
    DuplicateVariant = 9,
    #[strum(serialize = "Credible set of the variant is excluded")]
    CredibleSetExcluded = 10,
    #[strum(serialize = "Credible set identifier is not a 32-character hexadecimal md5")]
    InvalidCredibleSetId = 11,
    #[strum(serialize = "Variant is outside the 95% coverage of the credible set")]
    OutsideCoverage = 12,
    #[strum(
        serialize = "Credible set PIPs do not sum to the expected coverage, or a PIP is not in (0, 1]"
    )]
    InvalidPips = 13,
    #[strum(serialize = "Reported and conditional effects have opposite signs")]
    OppositeEffectSigns = 14,
    #[strum(serialize = "Only one of the reported beta and standard error is present")]
    IncompleteReportedEffect = 15,
    #[strum(serialize = "Only one of the conditional beta and standard error is present")]
    IncompleteConditionalEffect = 16,
    #[strum(serialize = "P-value mantissa or exponent is missing")]
    MissingPValue = 17,
    #[strum(serialize = "Credible set of the variant is not among the credible sets of its source")]
    CredibleSetNotInSource = 18,
    #[strum(serialize = "Chromosome of the variant differs from the credible set chromosome")]
    ChromosomeMismatch = 19,
}

/// A variant in a credible set, with its fine-mapping statistics.
///
/// Decoded by position from the `locus` tuple, so field order must match its element order.
#[allow(clippy::struct_field_names)]
#[derive(Debug, Clone, Deserialize, SimpleObject)]
#[serde(rename_all = "camelCase")]
#[graphql(complex)]
pub struct Locus {
    #[graphql(skip)]
    variant_id: String,
    /// Posterior inclusion probability for the variant within this credible set.
    posterior_probability: f32,
    /// Natural log Bayes factor for the variant from fine-mapping.
    log_bayes_factor: Option<f32>,
    /// Mantissa of the P-value for this variant in the credible set.
    p_value_mantissa: Option<f32>,
    /// Exponent of the P-value for this variant in the credible set.
    p_value_exponent: Option<i32>,
    /// Effect allele frequency of this variant.
    effect_allele_frequency: Option<f32>,
    /// Sample size for this variant.
    sample_size: Option<u32>,
    /// Beta coefficient of this variant, as reported by the source. Not comparable across studies.
    reported_beta: Option<f64>,
    /// Standard error of the reported beta.
    reported_standard_error: Option<f64>,
    /// R-squared (LD) between this credible set variant and the lead variant.
    r2_overall: Option<f32>,
    /// Effect of this variant from fine-mapping, conditional on the other signals in the locus.
    conditional_beta: Option<f32>,
    /// Standard error of the conditional beta.
    conditional_standard_error: Option<f32>,
    /// Absolute effect rescaled to be comparable across studies.
    rescaled_abs_beta: Option<f32>,
    /// Standard error of the rescaled effect.
    rescaled_standard_error: Option<f32>,
    /// Direction of the rescaled effect (1 or -1).
    rescaled_direction: Option<i8>,
    /// Quality control flags for this variant in the credible set.
    quality_controls: Vec<Label<LocusQualityControl>>,
}

#[derive(Debug, Clone, Deserialize, SimpleObject, Row, Default)]
#[serde(rename_all = "camelCase")]
pub struct LocusRow {
    credible_set_id: String,
    locus: Vec<Locus>,
}

// ---- filters ---

/// Filter for locus.
#[derive(Debug, InputObject)]
pub struct LocusFilter {
    /// Keep loci whose variant ID is one of these.
    pub variant_ids: Option<Vec<String>>,
}

impl Filter<Locus> for LocusFilter {
    fn matches(&self, item: &Locus) -> bool {
        self.variant_ids
            .as_ref()
            .is_none_or(|t| t.contains(&item.variant_id))
    }
}

// ---- loaders ----

#[derive(From)]
pub struct LocusLoader {
    ch: ClickHouse,
}

impl Loader<String> for LocusLoader {
    type Value = Vec<Locus>;
    type Error = async_graphql::Error;

    async fn load(&self, key: &[String]) -> Result<HashMap<String, Self::Value>, Self::Error> {
        let rows: Vec<LocusRow> = self
            .ch
            .query("SELECT ?fields FROM credible_set_locus_view WHERE credibleSetId IN ?")
            .bind(key)
            .fetch_all()
            .await?;
        let mut results: HashMap<String, Vec<Locus>> = HashMap::new();
        for row in rows {
            let id = row.credible_set_id.clone();
            results.entry(id).or_insert(row.locus);
        }
        Ok(results)
    }
}

/// Load a single locus by its ID.
///
/// # Returns
/// Returns `None` if the locus is not found.
/// # Errors
/// Returns an error if the locus could not be loaded.
pub async fn load_locus(
    ctx: &Context<'_>,
    id: String,
) -> async_graphql::Result<Option<Vec<Locus>>> {
    ctx.data_unchecked::<DataLoader<LocusLoader>>()
        .load_one(id.clone())
        .await
}

#[ComplexObject]
impl Locus {
    /// Variant in the credible set.
    async fn variant(&self, ctx: &Context<'_>) -> async_graphql::Result<Option<Variant>> {
        load_variant(ctx, self.variant_id.clone()).await
    }
}
