//! The definition of the `PPP` product.

use async_graphql::{MergedObject, Request};

use crate::{
    datasource::clickhouse::ClickHouse,
    entity::{
        adverse_event::AdverseEventLoader,
        association_timeseries_ppp::AssociationTimeseriesLoader,
        baseline_expression::BaselineExpressionLoader,
        biosample::BiosampleLoader,
        clinical_indication::{
            ClinicalIndicationFromDiseaseLoader, ClinicalIndicationFromDrugLoader,
        },
        clinical_report::{ClinicalReportLoader, ClinicalReportQuery},
        clinical_target::ClinicalTargetLoader,
        colocalisation::ColocalisationLoader,
        credible_set::{CredibleSetLoader, CredibleSetQuery},
        disease::{DiseaseLoader, DiseaseQuery},
        disease_hpo::DiseasePhenotypeLoader,
        drug::{DrugLoader, DrugQuery},
        drug_warning::DrugWarningLoader,
        enhancer_to_gene::EnhancerToGeneLoader,
        evidence_source::EvidenceSourceQuery,
        gene_ontology::GeneOntologyLoader,
        hpo::HpoLoader,
        interaction::InteractionLoader,
        interaction_resource::InteractionResourceQuery,
        l2g_predictions::L2GPredictionsLoader,
        locus::LocusLoader,
        mapping::MappingQuery,
        mechanisms_of_action::MechanismsOfActionLoader,
        meta::MetaQuery,
        mouse_phenotype::MousePhenotypeLoader,
        otar_project_ppp::OtarProjectsLoader,
        pharmacogenomics::PharmacogenomicsLoader,
        protein_coding_coordinates::ProteinCodingCoordinateVariantLoader,
        publication::PublicationLoader,
        region::{RegionQuery, TargetsByRegionLoader},
        search::SearchQuery,
        search_facet::FacetQuery,
        sequence_ontology::SequenceOntologyTermLoader,
        similar_entity::SimilarEntityLoader,
        study::{StudyLoader, StudyQuery},
        target::{TargetLoader, TargetQuery},
        target_essentiality::TargetEssentialityLoader,
        target_prioritisation::TargetPrioritisationsLoader,
        transcript::TranscriptsLoader,
        variant::{TranscriptConsequenceLoader, VariantLoader, VariantQuery},
    },
    product::{Flavor, Product, loader},
    view::{
        credible_set_colocalisations::CredibleSetColocalisationsLoader,
        credible_set_variants::CredibleSetVariantsLoader,
        disease_studies::DiseaseStudiesLoader,
        evidence::{
            by_variant::{EvaByVariantLoader, EvaSomaticByVariantLoader, UniprotVariantsByVariantLoader},
            cancer_biomarkers::EvidenceCancerBiomarkersLoader,
            cancer_gene_census::EvidenceCancerGeneCensusLoader, clingen::EvidenceClinGenLoader,
            clinical_precedence::EvidenceClinicalPrecedenceLoader, crispr::EvidenceCrisprLoader,
            crispr_screen::EvidenceCrisprScreenLoader, encore::EvidenceEncoreLoader,
            europe_pmc::EvidenceEuropePmcLoader, eva::EvidenceEvaLoader,
            eva_somatic::EvidenceEvaSomaticLoader, expression_atlas::EvidenceExpressionAtlasLoader,
            gene_burden::EvidenceGeneBurdenLoader, gene2phenotype::EvidenceGene2PhenotypeLoader,
            genomics_england_panel_app::EvidenceGenomicsEnglandPanelAppLoader,
            gwas_credible_sets::EvidenceGwasCredibleSetsLoader, impc::EvidenceImpcLoader,
            intogen::EvidenceIntogenLoader, orphanet::EvidenceOrphanetLoader,
            ot_crispr::EvidenceOtCrisprLoader,
            ot_crispr_validation::EvidenceOtCrisprValidationLoader,
            reactome::EvidenceReactomeLoader, uniprot_literature::EvidenceUniprotLiteratureLoader,
            uniprot_variants::EvidenceUniprotVariantsLoader,
        },
        study_credible_sets::StudyCredibleSetsLoader,
        target_credible_sets::TargetCredibleSetsLoader,
        variant_credible_sets::VariantCredibleSetsLoader,
        variant_transcript_consequences::VariantTranscriptConsequencesLoader,
    },
};

/// The query root for the `PPP` product.
#[derive(MergedObject, Default)]
pub struct Query(
    ClinicalReportQuery,      // Clinical reports
    CredibleSetQuery,         // Credible sets
    DiseaseQuery,             // Diseases
    DrugQuery,                // Drugs
    EvidenceSourceQuery,      // Evidence source
    FacetQuery,               // Facet search for AOTF
    InteractionResourceQuery, // Interaction resources
    MappingQuery,             // Map terms to entity IDs
    MetaQuery,                // API data (version, data release, product, etc.)
    RegionQuery,              // Region
    SearchQuery,              // Search bar functionality
    StudyQuery,               // Studies
    TargetQuery,              // Targets
    VariantQuery,             // Variants
);

pub struct Ppp;

impl Product for Ppp {
    const NAME: &'static Flavor = &Flavor::Ppp;
    type Query = Query;

    fn prepare_request(req: Request, ch: &ClickHouse) -> Request {
        req.data(loader::<AdverseEventLoader>(ch))
            .data(loader::<AssociationTimeseriesLoader>(ch))
            .data(loader::<BaselineExpressionLoader>(ch))
            .data(loader::<BiosampleLoader>(ch))
            .data(loader::<ClinicalIndicationFromDiseaseLoader>(ch))
            .data(loader::<ClinicalIndicationFromDrugLoader>(ch))
            .data(loader::<ClinicalReportLoader>(ch))
            .data(loader::<ClinicalTargetLoader>(ch))
            .data(loader::<CredibleSetLoader>(ch))
            .data(loader::<ColocalisationLoader>(ch))
            .data(loader::<DiseaseLoader>(ch))
            .data(loader::<DiseasePhenotypeLoader>(ch))
            .data(loader::<DrugLoader>(ch))
            .data(loader::<DrugWarningLoader>(ch))
            .data(loader::<EnhancerToGeneLoader>(ch))
            .data(loader::<GeneOntologyLoader>(ch))
            .data(loader::<HpoLoader>(ch))
            .data(loader::<InteractionLoader>(ch))
            .data(loader::<L2GPredictionsLoader>(ch))
            .data(loader::<LocusLoader>(ch))
            .data(loader::<MechanismsOfActionLoader>(ch))
            .data(loader::<MousePhenotypeLoader>(ch))
            .data(loader::<OtarProjectsLoader>(ch))
            .data(loader::<PharmacogenomicsLoader>(ch))
            .data(loader::<ProteinCodingCoordinateVariantLoader>(ch))
            .data(loader::<TranscriptConsequenceLoader>(ch))
            .data(loader::<PublicationLoader>(ch))
            .data(loader::<TargetsByRegionLoader>(ch))
            .data(loader::<SequenceOntologyTermLoader>(ch))
            .data(loader::<SimilarEntityLoader>(ch))
            .data(loader::<StudyLoader>(ch))
            .data(loader::<TargetLoader>(ch))
            .data(loader::<TargetEssentialityLoader>(ch))
            .data(loader::<TargetPrioritisationsLoader>(ch))
            .data(loader::<TranscriptsLoader>(ch))
            .data(loader::<VariantLoader>(ch))
            .data(loader::<DiseaseStudiesLoader>(ch))
            .data(loader::<EvidenceClinicalPrecedenceLoader>(ch))
            .data(loader::<EvidenceGwasCredibleSetsLoader>(ch))
            .data(loader::<EvidenceGeneBurdenLoader>(ch))
            .data(loader::<EvidenceOrphanetLoader>(ch))
            .data(loader::<EvidenceClinGenLoader>(ch))
            .data(loader::<EvidenceCancerGeneCensusLoader>(ch))
            .data(loader::<EvidenceEvaLoader>(ch))
            .data(loader::<EvaByVariantLoader>(ch))
            .data(loader::<EvaSomaticByVariantLoader>(ch))
            .data(loader::<UniprotVariantsByVariantLoader>(ch))
            .data(loader::<EvidenceExpressionAtlasLoader>(ch))
            .data(loader::<EvidenceReactomeLoader>(ch))
            .data(loader::<EvidenceCrisprLoader>(ch))
            .data(loader::<EvidenceCrisprScreenLoader>(ch))
            .data(loader::<EvidenceOtCrisprLoader>(ch))
            .data(loader::<EvidenceOtCrisprValidationLoader>(ch))
            .data(loader::<EvidenceEncoreLoader>(ch))
            .data(loader::<EvidenceIntogenLoader>(ch))
            .data(loader::<EvidenceCancerBiomarkersLoader>(ch))
            .data(loader::<EvidenceImpcLoader>(ch))
            .data(loader::<EvidenceEvaSomaticLoader>(ch))
            .data(loader::<EvidenceEuropePmcLoader>(ch))
            .data(loader::<EvidenceGene2PhenotypeLoader>(ch))
            .data(loader::<EvidenceUniprotLiteratureLoader>(ch))
            .data(loader::<EvidenceUniprotVariantsLoader>(ch))
            .data(loader::<EvidenceGenomicsEnglandPanelAppLoader>(ch))
            .data(loader::<StudyCredibleSetsLoader>(ch))
            .data(loader::<CredibleSetVariantsLoader>(ch))
            .data(loader::<CredibleSetColocalisationsLoader>(ch))
            .data(loader::<TargetCredibleSetsLoader>(ch))
            .data(loader::<VariantCredibleSetsLoader>(ch))
            .data(loader::<VariantTranscriptConsequencesLoader>(ch))
    }
}
