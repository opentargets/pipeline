//! Checks the Rust enums decoded from `ClickHouse` `Enum8`/`Enum16` columns against the views.
//!
//! The enums decode by number (`serde_repr`), so a value pos adds or renumbers fails a whole fetch
//! or is read as another value. The contract test `DESCRIBE`s each binding's expression on pos's
//! test bed and compares the value lists.
//!
//! Ported from opentargets/platform-api-nextgen pos-phase5 (e4c1eaf,
//! `src/datasource/enum_check.rs`).

use strum::IntoEnumIterator;

#[cfg(feature = "product-ppp")]
use crate::entity::association_timeseries_ppp::AggregationType;
use crate::entity::{
    association::{Datasource, Datatype},
    baseline_expression::{BaselineExpressionDatasource, BaselineExpressionDatatype},
    clinical_report::{
        ClinicalReportType, ClinicalSource, ClinicalStage, Origin, Provider, TrialAgencyClass,
        TrialLiteratureType, TrialOverallStatus, TrialPhase, TrialPrimaryPurpose,
        TrialStopReasonCategory, TrialStudyType,
    },
    credible_set::{CredibleSetQualityControl, FineMappingMethod},
    disease_hpo::{HpoAspect, HpoEvidenceCode, HpoResource, HpoSex},
    drug::DrugType,
    drug_warning::DrugWarningType,
    enhancer_to_gene::{EnhancerToGeneDatasource, IntervalType},
    evidence::{DirectionOnTarget, DirectionOnTrait, EuropePmcSection},
    interaction::InteractionSourceDatabase,
    locus::LocusQualityControl,
    mechanisms_of_action::{MechanismActionType, MechanismCuration, MechanismTargetType},
    pharmacogenomics::{PgxCategory, PgxDatasource, PgxDatatype, PgxEffectType, PgxEvidenceLevel},
    study::{LdPopulation, StudyType},
    target::{
        ConstraintType, GoAspect, GoEvidenceCode, HomologyType, SafetyStudyType,
        TractabilityModality,
    },
    transcript::{TranscriptBiotype, chromosome_label},
    variant::{
        AlleleFrequencyPopulation, Appris, Chromosome, LofteePrediction, VariantEffectMethod,
    },
};

/// A Rust enum and a `ClickHouse` expression it decodes.
pub struct EnumBinding {
    /// The Rust enum's name.
    pub rust: &'static str,
    /// Each variant's `ClickHouse` name and number.
    pub variants: fn() -> Vec<(String, i16)>,
    /// The view the expression reads.
    pub table: &'static str,
    /// A SQL expression over `table` whose type is the enum, possibly in `Array`s.
    pub expr: &'static str,
}

macro_rules! binding {
    ($ty:ident, $table:literal, $expr:literal) => {
        EnumBinding {
            rust: stringify!($ty),
            variants: || {
                $ty::iter()
                    .map(|v| (<&'static str>::from(v).to_owned(), v as i16))
                    .collect()
            },
            table: $table,
            expr: $expr,
        }
    };
}

fn chromosomes() -> Vec<(String, i16)> {
    Chromosome::iter()
        .map(|c| (chromosome_label(c), c as i16))
        .collect()
}

macro_rules! chromosome {
    ($table:literal, $expr:literal) => {
        EnumBinding {
            rust: "Chromosome",
            variants: chromosomes,
            table: $table,
            expr: $expr,
        }
    };
}

fn datasources() -> Vec<(String, i16)> {
    #[cfg_attr(feature = "product-ppp", expect(unused_mut, reason = "Platform adds the PPP tail"))]
    let mut values: Vec<(String, i16)> = Datasource::iter()
        .map(|d| (<&'static str>::from(d).to_owned(), d as i16))
        .collect();
    // Platform's pos keeps the PPP-only datasources in its `Enum8`; its data never holds them.
    #[cfg(not(feature = "product-ppp"))]
    values.extend(
        [
            ("encore", 21),
            ("ot_crispr", 22),
            ("ot_crispr_validation", 23),
        ]
        .map(|(name, number)| (name.to_owned(), number)),
    );
    values
}

/// Every (Rust enum, view expression) pair the API decodes.
#[must_use]
pub fn bindings() -> Vec<EnumBinding> {
    vec![
        chromosome!("target_view", "genomicLocation.chromosome"),
        chromosome!("target_view", "canonicalTranscript.chromosome"),
        chromosome!("target_by_region_view", "chromosome"),
        chromosome!("transcript_view", "transcripts.chromosome"),
        chromosome!("transcript_view", "transcripts.exons.chromosome"),
        binding!(GoEvidenceCode, "target_view", "go.evidence"),
        binding!(GoAspect, "target_view", "go.aspect"),
        binding!(ConstraintType, "target_view", "constraint.constraintType"),
        binding!(HomologyType, "target_view", "homologues.homologyType"),
        binding!(TractabilityModality, "target_view", "tractability.modality"),
        binding!(
            SafetyStudyType,
            "target_view",
            "safetyLiabilities.studies.type"
        ),
        binding!(TranscriptBiotype, "transcript_view", "transcripts.biotype"),
        binding!(ClinicalStage, "drug_view", "maximumClinicalStage"),
        binding!(DrugType, "drug_view", "drugType"),
        binding!(
            DrugWarningType,
            "drug_warning_by_drug_view",
            "drugWarnings.warningType"
        ),
        binding!(
            MechanismActionType,
            "drug_mechanism_of_action_by_drug_view",
            "rows.actionType"
        ),
        binding!(
            MechanismActionType,
            "drug_mechanism_of_action_by_drug_view",
            "uniqueActionTypes"
        ),
        binding!(
            MechanismTargetType,
            "drug_mechanism_of_action_by_drug_view",
            "uniqueTargetTypes"
        ),
        binding!(
            MechanismCuration,
            "drug_mechanism_of_action_by_drug_view",
            "rows.curation"
        ),
        binding!(
            HpoAspect,
            "disease_phenotype_by_disease_view",
            "phenotypes.evidence.aspect"
        ),
        binding!(
            HpoEvidenceCode,
            "disease_phenotype_by_disease_view",
            "phenotypes.evidence.evidenceType"
        ),
        binding!(
            HpoSex,
            "disease_phenotype_by_disease_view",
            "phenotypes.evidence.sex"
        ),
        binding!(
            HpoResource,
            "disease_phenotype_by_disease_view",
            "phenotypes.evidence.resource"
        ),
        EnumBinding {
            rust: "Datasource",
            variants: datasources,
            table: "evidence_crispr_screen_view",
            expr: "datasourceId",
        },
        binding!(Datatype, "evidence_crispr_screen_view", "datatypeId"),
        EnumBinding {
            rust: "Datasource",
            variants: datasources,
            table: "association_otf_disease_view",
            expr: "datasourceId",
        },
        binding!(Datatype, "association_otf_disease_view", "datatypeId"),
        EnumBinding {
            rust: "Datasource",
            variants: datasources,
            table: "association_otf_target_view",
            expr: "datasourceId",
        },
        binding!(Datatype, "association_otf_target_view", "datatypeId"),
        #[cfg(feature = "product-ppp")]
        binding!(
            AggregationType,
            "association_timeseries_view",
            "aggregationType"
        ),
        binding!(
            ClinicalStage,
            "evidence_clinical_precedence_view",
            "clinicalStage"
        ),
        binding!(
            DirectionOnTarget,
            "evidence_gene_burden_view",
            "directionOnTarget"
        ),
        binding!(
            DirectionOnTrait,
            "evidence_gene_burden_view",
            "directionOnTrait"
        ),
        binding!(
            EuropePmcSection,
            "evidence_europepmc_view",
            "textMiningSentences.section"
        ),
        binding!(ClinicalStage, "clinical_report_view", "clinicalStage"),
        binding!(Origin, "clinical_report_view", "origin"),
        binding!(ClinicalReportType, "clinical_report_view", "type"),
        binding!(ClinicalSource, "clinical_report_view", "source"),
        binding!(Provider, "clinical_report_view", "provider"),
        binding!(
            TrialAgencyClass,
            "clinical_report_view",
            "trialSponsor.agencyClass"
        ),
        binding!(
            TrialLiteratureType,
            "clinical_report_view",
            "trialLiterature.type"
        ),
        binding!(TrialPhase, "clinical_report_view", "trialPhase"),
        binding!(TrialStudyType, "clinical_report_view", "trialStudyType"),
        binding!(
            TrialPrimaryPurpose,
            "clinical_report_view",
            "trialPrimaryPurpose"
        ),
        binding!(
            TrialOverallStatus,
            "clinical_report_view",
            "trialOverallStatus"
        ),
        binding!(
            TrialStopReasonCategory,
            "clinical_report_view",
            "trialStopReasonCategories"
        ),
        binding!(
            ClinicalStage,
            "clinical_indication_by_disease_view",
            "maxClinicalStage"
        ),
        binding!(
            ClinicalStage,
            "clinical_indication_by_drug_view",
            "maxClinicalStage"
        ),
        binding!(
            ClinicalStage,
            "clinical_target_by_target_view",
            "maxClinicalStage"
        ),
        binding!(VariantEffectMethod, "variant_view", "variantEffect.method"),
        binding!(
            AlleleFrequencyPopulation,
            "variant_view",
            "alleleFrequencies.populationName"
        ),
        binding!(
            LofteePrediction,
            "transcript_consequence_by_variant_view",
            "lofteePrediction"
        ),
        binding!(Appris, "transcript_consequence_by_variant_view", "appris"),
        binding!(StudyType, "study_view", "studyType"),
        binding!(
            LdPopulation,
            "study_view",
            "ldPopulationStructure.ldPopulation"
        ),
        binding!(StudyType, "credible_set_view", "studyType"),
        binding!(FineMappingMethod, "credible_set_view", "fineMappingMethod"),
        binding!(
            CredibleSetQualityControl,
            "credible_set_view",
            "qualityControls"
        ),
        binding!(
            LocusQualityControl,
            "credible_set_locus_view",
            "locus.qualityControls"
        ),
        binding!(
            StudyType,
            "colocalisation_by_credible_set_view",
            "rightStudyType"
        ),
        binding!(
            FineMappingMethod,
            "study_credible_set_view",
            "fineMappingMethod"
        ),
        binding!(StudyType, "target_credible_set_view", "studyType"),
        binding!(
            FineMappingMethod,
            "target_credible_set_view",
            "fineMappingMethod"
        ),
        binding!(StudyType, "variant_credible_set_view", "studyType"),
        binding!(
            FineMappingMethod,
            "variant_credible_set_view",
            "fineMappingMethod"
        ),
        chromosome!("variant_view", "chromosome"),
        chromosome!("credible_set_view", "chromosome"),
        chromosome!("colocalisation_by_credible_set_view", "chromosome"),
        chromosome!("colocalisation_by_credible_set_view", "leadChromosome"),
        chromosome!("study_credible_set_view", "leadChromosome"),
        chromosome!("target_credible_set_view", "leadChromosome"),
        chromosome!("variant_credible_set_view", "leadChromosome"),
        binding!(
            BaselineExpressionDatasource,
            "baseline_expression_view",
            "datasourceId"
        ),
        binding!(
            BaselineExpressionDatatype,
            "baseline_expression_view",
            "datatypeId"
        ),
        binding!(
            EnhancerToGeneDatasource,
            "enhancer_to_gene_view",
            "datasourceId"
        ),
        binding!(IntervalType, "enhancer_to_gene_view", "intervalType"),
        binding!(
            InteractionSourceDatabase,
            "interaction_by_target_view",
            "sourceDatabase"
        ),
        binding!(
            InteractionSourceDatabase,
            "interaction_evidence_view",
            "interactionResources.sourceDatabase"
        ),
        binding!(PgxDatasource, "pharmacogenomics_view", "datasourceId"),
        binding!(PgxDatatype, "pharmacogenomics_view", "datatypeId"),
        binding!(PgxEvidenceLevel, "pharmacogenomics_view", "evidenceLevel"),
        binding!(PgxCategory, "pharmacogenomics_view", "pgxCategory"),
        binding!(
            PgxEffectType,
            "pharmacogenomics_view",
            "variantAnnotation.effectType"
        ),
        chromosome!("enhancer_to_gene_view", "chromosome"),
    ]
}

/// The names and numbers of an `Enum8`/`Enum16` type, inside any `Array`, `Nullable` or
/// `LowCardinality`, as `DESCRIBE` prints it with `print_pretty_type_names=0`.
///
/// # Errors
/// When `type_name` is not such an enum.
pub fn parse_enum_type(type_name: &str) -> Result<Vec<(String, i16)>, String> {
    let mut s = type_name.trim();
    let mut wrappers = 0;
    while let Some(inner) = ["Nullable(", "LowCardinality(", "Array("]
        .iter()
        .find_map(|w| s.strip_prefix(w))
    {
        s = inner;
        wrappers += 1;
    }
    let body = s
        .strip_prefix("Enum8(")
        .or_else(|| s.strip_prefix("Enum16("))
        .ok_or_else(|| format!("not an enum: {type_name}"))?;
    let mut chars = body.chars().peekable();
    let mut values = Vec::new();
    loop {
        while chars.next_if(|c| c.is_whitespace()).is_some() {}
        if chars.next() != Some('\'') {
            return Err(format!("expected a quoted name in {type_name}"));
        }
        let mut name = String::new();
        loop {
            match chars.next() {
                Some('\\') => match chars.next() {
                    Some(c) => name.push(c),
                    None => return Err(format!("unterminated name in {type_name}")),
                },
                Some('\'') => break,
                Some(c) => name.push(c),
                None => return Err(format!("unterminated name in {type_name}")),
            }
        }
        while chars.next_if(|c| c.is_whitespace()).is_some() {}
        if chars.next() != Some('=') {
            return Err(format!("expected '=' after '{name}' in {type_name}"));
        }
        while chars.next_if(|c| c.is_whitespace()).is_some() {}
        let mut number = String::new();
        while let Some(c) = chars.next_if(|c| *c == '-' || c.is_ascii_digit()) {
            number.push(c);
        }
        let number = number
            .parse::<i16>()
            .map_err(|e| format!("bad number for '{name}' in {type_name}: {e}"))?;
        values.push((name, number));
        while chars.next_if(|c| c.is_whitespace()).is_some() {}
        match chars.next() {
            Some(',') => {}
            Some(')') => break,
            _ => return Err(format!("expected ',' or ')' in {type_name}")),
        }
    }
    let rest: String = chars.filter(|c| !c.is_whitespace()).collect();
    if rest != ")".repeat(wrappers) {
        return Err(format!("unexpected trailing '{rest}' in {type_name}"));
    }
    Ok(values)
}

/// Differences between a Rust enum's values and a `ClickHouse` enum's values.
#[must_use]
pub fn mismatches(rust: &[(String, i16)], clickhouse: &[(String, i16)]) -> Vec<String> {
    let mut out = Vec::new();
    for (name, number) in clickhouse {
        match rust.iter().find(|(n, _)| n == name) {
            None => out.push(format!("missing value '{name}' = {number}")),
            Some((_, r)) if r != number => out.push(format!(
                "number differs for '{name}': rust {r}, clickhouse {number}"
            )),
            Some(_) => {}
        }
    }
    for (name, number) in rust {
        if !clickhouse.iter().any(|(n, _)| n == name) {
            out.push(format!("extra value '{name}' = {number}"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn owned(v: &[(&str, i16)]) -> Vec<(String, i16)> {
        v.iter().map(|(n, i)| ((*n).to_owned(), *i)).collect()
    }

    #[test]
    fn parses_enum8() {
        assert_eq!(
            parse_enum_type("Enum8('a' = 1, 'b' = 2)"),
            Ok(owned(&[("a", 1), ("b", 2)]))
        );
    }

    #[test]
    fn unwraps_wrappers_and_reads_negative_numbers() {
        assert_eq!(
            parse_enum_type("Array(Array(Nullable(Enum8('-1' = -1, 'cell-based' = 2))))"),
            Ok(owned(&[("-1", -1), ("cell-based", 2)]))
        );
    }

    #[test]
    fn unescapes_quotes_and_rejects_non_enums() {
        assert_eq!(
            parse_enum_type("LowCardinality(Enum8('it\\'s' = 1))"),
            Ok(owned(&[("it's", 1)]))
        );
        assert!(parse_enum_type("String").is_err());
    }

    #[test]
    fn reports_missing_extra_and_renumbered_values() {
        let found = mismatches(
            &owned(&[("a", 1), ("b", 2), ("x", 9)]),
            &owned(&[("a", 1), ("b", 3), ("c", 4)]),
        );
        assert_eq!(
            found,
            [
                "number differs for 'b': rust 2, clickhouse 3",
                "missing value 'c' = 4",
                "extra value 'x' = 9",
            ]
        );
    }

    #[test]
    fn variants_use_the_data_names() {
        let names = |b: &EnumBinding| {
            (b.variants)()
                .into_iter()
                .map(|(n, _)| n)
                .collect::<Vec<_>>()
        };
        let by_rust = |r: &str| bindings().into_iter().find(|b| b.rust == r).expect(r);
        assert!(names(&by_rust("Chromosome")).contains(&"MT".to_owned()));
        assert!(names(&by_rust("SafetyStudyType")).contains(&"cell-based".to_owned()));
        assert!(names(&by_rust("GoEvidenceCode")).contains(&"IEA".to_owned()));
        assert!(names(&by_rust("TranscriptBiotype")).contains(&"Mt_rRNA".to_owned()));
    }
}
