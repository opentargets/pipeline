"""The closed vocabularies of the release, each in its stored order.

A vocabulary is a `DescribedEnum`, whose members say what they mean, or a `Literal`; new ones are enums. The
categories stored, and the generated ClickHouse `Enum8` numbering, follow the order here.

A field uses an enum as its type, `Datasource`, or `Literal[Datasource.EVA]` to allow only part of it, and stores
the whole enum either way. A field uses a `Literal` vocabulary as `Annotated[Vocabulary, PolarsDtype(pl.Enum)]`,
or part of it as its own `Literal` with `enum_of`: `Annotated[Literal['gwas'], enum_of(StudyType)]`.
Where order carries no meaning, a new value is appended, so no existing value is renumbered.

Strand is the exception: an integer `Literal` stored as `Int32`, as gentropy reads
`genomicLocation.strand` from the target output as an integer. pos serves it as an `Enum8` labelled by
its values.

Order: the ClickHouse Enum order where one existed, else the API's GraphQL enum, else the standard's
published order, else sorted.
"""

from enum import StrEnum
from typing import Any, Literal, Self, get_args

import polars as pl

from ot_datamodels.base import PolarsDtype

__all__ = [
    'AggregationType',
    'Appris',
    'AssociationDatatype',
    'ChemblActionType',
    'ChemblActivityOutcome',
    'ChemblAssayType',
    'ChemblDocumentType',
    'ChemblMeasurementClass',
    'ChemblMoleculeType',
    'ChemblStandardType',
    'ChemblTargetType',
    'ChemblWarningType',
    'Chromosome',
    'ClinicalReportType',
    'ClinicalSource',
    'ClinicalStage',
    'CodingVariantDatasource',
    'ColocalisationMethod',
    'ConstraintType',
    'CredibleSetQualityControl',
    'Datasource',
    'Datatype',
    'DescribedEnum',
    'DirectionOnTarget',
    'DirectionOnTrait',
    'EnrichmentApproach',
    'EuropePmcSection',
    'EvidenceQualityControl',
    'ExpressionDatasource',
    'ExpressionDatatype',
    'FineMappingMethod',
    'GeneBurdenSex',
    'GnomadPopulation',
    'GoAspect',
    'GoEvidenceCode',
    'GoNamespace',
    'HomologyType',
    'HpoAspect',
    'HpoEvidenceCode',
    'HpoResource',
    'HpoSex',
    'InteractionSource',
    'IntervalDatasource',
    'IntervalType',
    'LdPopulation',
    'LiteratureKeywordType',
    'LofteePrediction',
    'MechanismCuration',
    'Origin',
    'OverallAggregationValue',
    'PgxCategory',
    'PgxEffectType',
    'PgxEvidenceLevel',
    'PharmacogenomicsDatasource',
    'PharmacogenomicsDatatype',
    'Provider',
    'SafetyStudyType',
    'SpeciesMnemonic',
    'SpeciesScientificName',
    'Strand',
    'StudyType',
    'TractabilityModality',
    'TranscriptBiotype',
    'TranscriptFlagLabel',
    'TranscriptFlagValue',
    'TrialAgencyClass',
    'TrialOverallStatus',
    'TrialPhase',
    'TrialPrimaryPurpose',
    'TrialReferenceType',
    'TrialStopReasonCategory',
    'TrialStudyType',
    'VariantEffectMethod',
    'VariantQualityControl',
    'enum_of',
]


class DescribedEnum(StrEnum):
    """A closed vocabulary whose members each carry a description: `NAME = 'value', 'What it means.'`."""

    description: str

    def __new__(cls, value: str, description: str) -> Self:
        """A member equal to `value`."""
        member = str.__new__(cls, value)
        member._value_ = value
        member.description = description
        return member


def enum_of(vocabulary: Any) -> PolarsDtype:
    """The Enum of a whole vocabulary, for a field whose `Literal` allows only part of it."""
    return PolarsDtype(pl.Enum(list(get_args(vocabulary))))


# A: the hand-written ClickHouse Enums before phase 5

Chromosome = Literal[
    '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '20',
    '21', '22', 'X', 'Y', 'MT',
]  # fmt: skip
StudyType = Literal['tuqtl', 'pqtl', 'eqtl', 'sqtl', 'sctuqtl', 'scpqtl', 'sceqtl', 'scsqtl', 'gwas']
InteractionSource = Literal['intact', 'reactome', 'signor', 'string']
FineMappingMethod = Literal['PICS', 'SuSiE', 'SuSiE-inf']
#: an integer, served as an `Enum8` labelled by its values
Strand = Literal[-1, 0, 1]

# B: Open Targets' own vocabularies


class Datasource(DescribedEnum):
    """The evidence datasources.

    API `Datasource` order, then those it lacks (PPP evidence); append new ones.
    """

    CLINICAL_PRECEDENCE = (
        'clinical_precedence',
        'Drugs in clinical trials or approved for a disease, linked to the targets they act on.',
    )
    GWAS_CREDIBLE_SETS = (
        'gwas_credible_sets',
        'GWAS credible sets, with the likely causal genes prioritised by the Locus-to-Gene model.',
    )
    GENE_BURDEN = 'gene_burden', 'Rare variant gene burden tests, from published analyses of large sequencing cohorts.'
    EVA = 'eva', 'Germline variants from ClinVar, provided by the European Variation Archive.'
    GENOMICS_ENGLAND = (
        'genomics_england',
        'Gene panels for rare diseases and cancer, curated in Genomics England PanelApp.',
    )
    GENE2PHENOTYPE = 'gene2phenotype', 'Gene-disease associations curated by the Gene2Phenotype consortium.'
    UNIPROT_LITERATURE = 'uniprot_literature', 'Gene-disease associations curated from the literature by UniProt.'
    UNIPROT_VARIANTS = 'uniprot_variants', 'Disease-associated protein variants curated by UniProt.'
    ORPHANET = 'orphanet', 'Genes associated with rare diseases, curated by Orphanet.'
    CLINGEN = 'clingen', 'Gene-disease validity classifications curated by ClinGen.'
    CANCER_GENE_CENSUS = (
        'cancer_gene_census',
        'Genes with mutations implicated in cancer, from the COSMIC Cancer Gene Census.',
    )
    INTOGEN = 'intogen', 'Cancer driver genes identified by IntOGen from large-scale tumour mutation data.'
    EVA_SOMATIC = 'eva_somatic', 'Somatic variants from ClinVar, provided by the European Variation Archive.'
    CANCER_BIOMARKERS = (
        'cancer_biomarkers',
        'Biomarkers of drug response in cancer, from the Cancer Genome Interpreter.',
    )
    CRISPR_SCREEN = 'crispr_screen', 'Genes identified in published CRISPR screens of disease-relevant phenotypes.'
    CRISPR = (
        'crispr',
        'Cancer dependencies prioritised as targets by Project Score, from genome-wide CRISPR-Cas9 screens.',
    )
    REACTOME = 'reactome', 'Pathways altered in disease, curated by Reactome.'
    EUROPEPMC = 'europepmc', 'Target-disease co-occurrences text-mined from the literature by Europe PMC.'
    EXPRESSION_ATLAS = 'expression_atlas', 'Genes differentially expressed in disease, from Expression Atlas.'
    IMPC = 'impc', 'Mouse knockout phenotypes from the IMPC, matched to human diseases by PhenoDigm.'
    ENCORE = 'encore', 'Genetic interactions from the dual-knockout CRISPR screens of the Open Targets ENCORE project.'
    OT_CRISPR = 'ot_crispr', 'CRISPR screens from Open Targets projects.'
    OT_CRISPR_VALIDATION = (
        'ot_crispr_validation',
        'CRISPR knockout screens by the Open Targets Validation Lab, testing hits of earlier projects.',
    )


class Datatype(DescribedEnum):
    """The datatypes of the evidence and of the associations, sorted; append new ones."""

    AFFECTED_PATHWAY = (
        'affected_pathway',
        'Pathways, gene perturbation screens and biomarkers linking a target to a disease.',
    )
    ANIMAL_MODEL = 'animal_model', 'Animal models whose phenotypes resemble a human disease.'
    CLINICAL = (
        'clinical',
        'Clinical trials and approved drugs, as named in the evidence; associations name it `known_drug`.',
    )
    GENETIC_ASSOCIATION = 'genetic_association', 'Germline genetic variation associated with a disease.'
    GENETIC_LITERATURE = (
        'genetic_literature',
        'Gene-disease associations curated by experts from the genetics literature.',
    )
    KNOWN_DRUG = (
        'known_drug',
        'Clinical trials and approved drugs, as named in the associations; the evidence names it `clinical`.',
    )
    LITERATURE = 'literature', 'Target-disease co-occurrences text-mined from the literature.'
    OT_PARTNER = 'ot_partner', 'Data from Open Targets projects.'
    OT_VALIDATION_LAB = 'ot_validation_lab', 'Experiments by the Open Targets Validation Lab.'
    RNA_EXPRESSION = 'rna_expression', 'Differential RNA expression in disease.'
    SOMATIC_MUTATION = 'somatic_mutation', 'Somatic mutations in cancer.'


# pts `association` datasource_weights
AssociationDatatype = Literal[
    Datatype.AFFECTED_PATHWAY,
    Datatype.ANIMAL_MODEL,
    Datatype.GENETIC_ASSOCIATION,
    Datatype.GENETIC_LITERATURE,
    Datatype.KNOWN_DRUG,
    Datatype.LITERATURE,
    Datatype.OT_PARTNER,
    Datatype.OT_VALIDATION_LAB,
    Datatype.RNA_EXPRESSION,
    Datatype.SOMATIC_MUTATION,
]
# baseline expression's sources and assay types
ExpressionDatasource = Literal['DICE', 'PRIDE', 'gtex', 'tabula_sapiens']
ExpressionDatatype = Literal['bulk rna-seq', 'mass-spectrometry proteomics', 'scrna-seq']
# enhancer-to-gene interval source
IntervalDatasource = Literal['E2G']
# pharmacogenomics provider and data type
PharmacogenomicsDatasource = Literal['clinpgx']
PharmacogenomicsDatatype = Literal['clinical_annotation']
# pts `coding_variant` datasources: its variant evidence, GWAS credible sets, `mol_qtl` and pharmacogenomics;
# sorted, as pts sorts `datasources[]` by it
CodingVariantDatasource = Literal['clinpgx', 'eva', 'eva_somatic', 'gwas_credible_sets', 'mol_qtl', 'uniprot_variants']
# API `AggregationType`, then datatypeId
AggregationType = Literal['overall', 'datasourceId', 'datatypeId']
OverallAggregationValue = Literal['None']
# API `ClinicalStage`
ClinicalStage = Literal[
    'UNKNOWN',
    'PRECLINICAL',
    'IND',
    'EARLY_PHASE_1',
    'PHASE_1',
    'PHASE_1_2',
    'PHASE_2',
    'PHASE_2_3',
    'PHASE_3',
    'PREAPPROVAL',
    'APPROVAL',
    'PHASE_4',
    'WITHDRAWAL',
]
# API `Provider` (which spells ChEMBL `CHEMBL`), then FDA, which the API lacks
Provider = Literal['ChEMBL', 'TTD', 'AACT', 'EMA', 'PMDA', 'FDA']
# API `Origin`
Origin = Literal['CLINICAL_TRIAL', 'DRUG_LABEL', 'REGULATORY_AGENCY', 'CURATED_RESOURCE']
ClinicalReportType = Literal['INDICATION', 'SAFETY']
# pts `clinical_report` sources: clinical_mira `ClinicalSource` and the ChEMBL indication and warning ref_types;
# the 2612-3 values, sorted
ClinicalSource = Literal[
    'ATC',
    'ClinicalTrials.gov',
    'DOI',
    'DailyMed',
    'Drugs@FDA',
    'EMA',
    'EMA Human Drugs',
    'FDA',
    'HIS',
    'HPRA',
    'Health Canada',
    'INN',
    'MEDSAFE',
    'MHRA',
    'NICE',
    'NTP',
    'Other',
    'PMDA',
    'PubMed',
    'TGA',
    'TTD',
    'USAN',
    'USGPO',
    'WHO',
]


class DirectionOnTarget(DescribedEnum):
    """The effect on the target's function of what the evidence reports: a variant, a knockout or a drug."""

    GOF = 'GoF', 'Gain of function: the activity of the target is increased.'
    LOF = 'LoF', 'Loss of function: the activity of the target is decreased.'


class DirectionOnTrait(DescribedEnum):
    """The effect on the disease of what the evidence reports."""

    PROTECT = 'protect', 'The risk or severity of the disease is decreased.'
    RISK = 'risk', 'The risk or severity of the disease is increased.'


ColocalisationMethod = Literal['COLOC_PIP_ECAVIAR']
ConstraintType = Literal['lof', 'mis', 'syn']
MechanismCuration = Literal['electronic', 'manual']
EnrichmentApproach = Literal['l2g_regression']
# sorted, then the types pts accepts that 2612-3 lacks; append new ones
IntervalType = Literal['genic', 'intergenic', 'promoter', 'enhancer', 'intragenic']
LiteratureKeywordType = Literal['CD', 'DS', 'GP']
LofteePrediction = Literal['HC', 'LC']
VariantEffectMethod = Literal[
    'AlphaMissense', 'FoldX', 'GERP', 'GPN-Star', 'LOFTEE', 'LossOfFunctionCuration', 'SIFT', 'VEP'
]
SpeciesMnemonic = Literal['human']
SpeciesScientificName = Literal['Homo sapiens']
HpoResource = Literal['HPO']
EuropePmcSection = Literal[
    'abstract', 'appendix', 'case', 'concl', 'discuss', 'figure', 'intro', 'other', 'results', 'table', 'title'
]
SafetyStudyType = Literal['biochemical', 'cell-based', 'clinical', 'preclinical']
# labels of the opentargets/clinical_trial_stop_reasons classifier (rev 5594f9e5, config.json id2label), then
# pts's `Uncategorised` (clinical_mira/stop_reasons.py)
TrialStopReasonCategory = Literal[
    'Another_Study',
    'Business_Administrative',
    'Covid19',
    'Endpoint_Met',
    'Ethical_Reason',
    'Insufficient_Data',
    'Insufficient_Enrollment',
    'Interim_Analysis',
    'Invalid_Reason',
    'Logistics_Resources',
    'Negative',
    'No_Context',
    'Regulatory',
    'Safety_Sideeffects',
    'Study_Design',
    'Study_Staff_Moved',
    'Success',
    'Uncategorised',
]
# pts `transcript` flag labels (_STATIC_FLAGS, then appris)
TranscriptFlagLabel = Literal['appris', 'ensembl_canonical', 'gencode_primary', 'mane']


class EvidenceQualityControl(DescribedEnum):
    """Every flag the evidence steps assign; a model names those its published evidence may carry."""

    INVALID_DISEASE = 'No valid disease', 'The disease could not be mapped to the disease index.'
    INVALID_TARGET = 'No valid target', 'The target could not be mapped to the target index.'
    DUPLICATED = 'Duplicated', 'Another record has the same evidence id; one of them is kept.'
    NO_VALID_SCORE = 'No valid score', 'No score could be computed.'
    INVALID_BIOTYPE = 'Invalid biotype', 'The target has a biotype the datasource excludes.'
    NO_VALID_PHENOTYPE = 'No valid phenotype', 'The mouse model has no valid mouse phenotype.'
    INVALID_DATE = 'Missing or invalid evidence date', 'No valid date could be assigned; the evidence is kept.'


# pts `credible_set` flags (credible_set/flags.py CredibleSetFlag), in its order
CredibleSetQualityControl = Literal[
    'Explained by a more significant variant in the same window',
    'Explained by a more significant variant in high LD',
    'Study does not have population annotation to resolve LD',
    'Variant not found in LD reference',
    'Study locus finemapped without in-sample LD reference',
    'Subsignificant p-value',
    'Composite association',
    'Variant inconsistency',
    'Palindrome alleles - cannot harmonize',
    'Study locus from curated top hit',
    'Trans QTL',
    'Lead variant is replicated in an independent study',
    'Study not found in the study index',
    'Curated top hit is flagged because summary statistics are available for study',
    'MHC region',
    'Chromosome not in 1:22, X, Y or MT',
    'PICS results from summary statistics available for this same study',
    'Study locus in region explained by a SuSiE credible set',
    'Credible set identifier repeated within its source',
    'Credible set identifier also in another source, whose copy is kept',
    'Credible set has a variant with an excluding quality flag',
    'Credible set identifier is not a 32-character hexadecimal md5',
    'Chromosome of the lead variant differs from the credible set chromosome',
    'Fine-mapping method is not supported',
    'Study type of the source is not a supported study type',
    'Study type of the credible set differs from the study index',
    'Lead variant of the credible set has no row among its variants',
    'Credible set variants lie on more than one chromosome',
    'Credible set variants span more than the maximum length',
    'Unresolved risk allele - cannot harmonize',
]
# pts `credible_set_variant` flags (credible_set/flags.py CredibleSetVariantFlag), in its order
VariantQualityControl = Literal[
    'Allele frequency reported by the study',
    'Allele frequency taken from gnomAD',
    'Allele frequency is missing from the study and from gnomAD',
    'Allele frequency reported by the study is not in [0, 1]',
    'Rescaled effect derived from the conditional effect',
    'Rescaled effect derived from the marginal effect',
    'Variant in LD with the lead has no statistics in the locus',
    'Variant identifier is not a valid chromosome_position_ref_alt',
    'Variant appears more than once in its credible set',
    'Credible set of the variant is excluded',
    'Credible set identifier is not a 32-character hexadecimal md5',
    'Variant is outside the 95% coverage of the credible set',
    'Credible set PIPs do not sum to the expected coverage, or a PIP is not in (0, 1]',
    'Reported and conditional effects have opposite signs',
    'Only one of the reported beta and standard error is present',
    'Only one of the conditional beta and standard error is present',
    'P-value mantissa or exponent is missing',
    'Credible set of the variant is not among the credible sets of its source',
    'Chromosome of the variant differs from the credible set chromosome',
]
# gene burden sample sex, as the gene burden sources write it
GeneBurdenSex = Literal['men', 'women']
# API `TrialStudyType`; ClinicalTrials.gov StudyType
TrialStudyType = Literal['INTERVENTIONAL', 'OBSERVATIONAL', 'EXPANDED_ACCESS']
# ClinicalTrials.gov ReferenceType, https://clinicaltrials.gov/api/v2/studies/enums (2026-11-22)
TrialReferenceType = Literal['BACKGROUND', 'RESULT', 'DERIVED']

# C: external standards

# ClinicalTrials.gov API v2 enums, https://clinicaltrials.gov/api/v2/studies/enums (2026-11-22)
TrialOverallStatus = Literal[
    'ACTIVE_NOT_RECRUITING',
    'COMPLETED',
    'ENROLLING_BY_INVITATION',
    'NOT_YET_RECRUITING',
    'RECRUITING',
    'SUSPENDED',
    'TERMINATED',
    'WITHDRAWN',
    'AVAILABLE',
    'NO_LONGER_AVAILABLE',
    'TEMPORARILY_NOT_AVAILABLE',
    'APPROVED_FOR_MARKETING',
    'WITHHELD',
    'UNKNOWN',
]
# Phase, with AACT's combined phases; pts nulls NA
TrialPhase = Literal['EARLY_PHASE1', 'PHASE1', 'PHASE1/PHASE2', 'PHASE2', 'PHASE2/PHASE3', 'PHASE3', 'PHASE4']
TrialPrimaryPurpose = Literal[
    'TREATMENT',
    'PREVENTION',
    'DIAGNOSTIC',
    'ECT',
    'SUPPORTIVE_CARE',
    'SCREENING',
    'HEALTH_SERVICES_RESEARCH',
    'BASIC_SCIENCE',
    'DEVICE_FEASIBILITY',
    'OTHER',
]
TrialAgencyClass = Literal['NIH', 'FED', 'OTHER_GOV', 'INDIV', 'INDUSTRY', 'NETWORK', 'AMBIG', 'OTHER', 'UNKNOWN']

# ChEMBL 37 (2026-05), terms of the chembl_mechanism and chembl_activity action_type fields of
# https://www.ebi.ac.uk/chembl/elk/es; sorted, OTHER last as in pts's ActionType
ChemblActionType = Literal[
    'ACTIVATOR',
    'AGONIST',
    'ALLOSTERIC ANTAGONIST',
    'ANTAGONIST',
    'ANTISENSE INHIBITOR',
    'BINDING AGENT',
    'BLOCKER',
    'CHELATING AGENT',
    'CROSS-LINKING AGENT',
    'DEGRADER',
    'DISRUPTING AGENT',
    'EXOGENOUS GENE',
    'EXOGENOUS PROTEIN',
    'GENE EDITING NEGATIVE MODULATOR',
    'HYDROLYTIC ENZYME',
    'INHIBITOR',
    'INVERSE AGONIST',
    'METHYLATING AGENT',
    'MODULATOR',
    'NEGATIVE ALLOSTERIC MODULATOR',
    'NEGATIVE MODULATOR',
    'OPENER',
    'OXIDATIVE ENZYME',
    'PARTIAL AGONIST',
    'POSITIVE ALLOSTERIC MODULATOR',
    'POSITIVE MODULATOR',
    'PROTEOLYTIC ENZYME',
    'REDUCING AGENT',
    'RELEASING AGENT',
    'RNAI INHIBITOR',
    'SEQUESTERING AGENT',
    'STABILISER',
    'SUBSTRATE',
    'VACCINE ANTIGEN',
    'OTHER',
]
# ChEMBL 37 target_type terms of chembl_target, lowercased as pts writes them; sorted, then pts's `other`
ChemblTargetType = Literal[
    '3d cell culture',
    'admet',
    'cell-line',
    'chimeric protein',
    'lipid',
    'macromolecule',
    'metal',
    'no target',
    'non-molecular',
    'nucleic-acid',
    'oligosaccharide',
    'organism',
    'phenotype',
    'protein complex',
    'protein complex group',
    'protein family',
    'protein nucleic-acid complex',
    'protein-protein interaction',
    'selectivity group',
    'single protein',
    'small molecule',
    'subcellular',
    'tissue',
    'unchecked',
    'unknown',
    'other',
]
# ChEMBL 37 assay_type: binding, functional, ADMET, toxicity, physicochemical, unclassified
ChemblAssayType = Literal['B', 'F', 'A', 'T', 'P', 'U']
# pts `chembl_bioactivity`: ACTIVITY_OUTCOMES, MEASUREMENT_CLASSES and its keys (the pChEMBL standard types)
ChemblActivityOutcome = Literal['active', 'inactive', 'inconclusive']
ChemblMeasurementClass = Literal['affinity', 'functional_potency', 'inhibition']
ChemblStandardType = Literal['AC50', 'EC50', 'ED50', 'IC50', 'Kd', 'Ki', 'Potency', 'XC50']
# ChEMBL 37 doc_type terms of chembl_document, sorted
ChemblDocumentType = Literal['BOOK', 'DATASET', 'PATENT', 'PUBLICATION']
# ChEMBL 37 molecule_type terms of chembl_molecule, sorted
ChemblMoleculeType = Literal[
    'Antibody',
    'Antibody drug conjugate',
    'Cell',
    'Enzyme',
    'Gene',
    'Oligonucleotide',
    'Oligosaccharide',
    'Protein',
    'Small molecule',
    'Unknown',
    'Vaccine component',
]
# ChEMBL 37 warning_type terms of chembl_drug_warning
ChemblWarningType = Literal['Black Box Warning', 'Withdrawn']

# GO evidence codes, https://geneontology.org/docs/guide-go-evidence-codes/ (2026-11-22)
GoEvidenceCode = Literal[
    'EXP', 'IDA', 'IPI', 'IMP', 'IGI', 'IEP', 'HTP', 'HDA', 'HMP', 'HGI', 'HEP',
    'IBA', 'IBD', 'IKR', 'IRD',
    'ISS', 'ISO', 'ISA', 'ISM', 'IGC', 'RCA',
    'TAS', 'NAS',
    'IC', 'ND',
    'IEA',
]  # fmt: skip
# GAF 2.2 column 9, https://geneontology.org/docs/go-annotation-file-gaf-format-2.2/
GoAspect = Literal['P', 'F', 'C']
GoNamespace = Literal['biological_process', 'molecular_function', 'cellular_component']
# phenotype.hpoa, https://obophenotype.github.io/human-phenotype-ontology/annotations/phenotype_hpoa/ (2026-11-22)
HpoAspect = Literal['P', 'C', 'I', 'M', 'H']
HpoEvidenceCode = Literal['IEA', 'TAS', 'PCS']
HpoSex = Literal['MALE', 'FEMALE']

# Ensembl Compara 116 homology.description,
# https://github.com/Ensembl/ensembl-compara/blob/release/116/sql/table.sql
HomologyType = Literal[
    'ortholog_one2one',
    'ortholog_one2many',
    'ortholog_many2many',
    'within_species_paralog',
    'other_paralog',
    'gene_split',
    'between_species_paralog',
    'alt_allele',
    'homoeolog_one2one',
    'homoeolog_one2many',
    'homoeolog_many2many',
]
# Ensembl appris transcript attributes (principal1-5, alternative1-2, and the M forms Ensembl 116 also
# writes), as VEP abbreviates them
Appris = Literal['P1', 'P2', 'P3', 'P4', 'P5', 'PM', 'A1', 'A2', 'AM']
# Ensembl 116 transcript biotypes of the human GTF (Homo_sapiens.GRCh38.116.gtf.gz); append new ones, checked
# at each `ensembl_version` bump
TranscriptBiotype = Literal[
    'IG_C_gene',
    'IG_C_pseudogene',
    'IG_D_gene',
    'IG_J_gene',
    'IG_J_pseudogene',
    'IG_V_gene',
    'IG_V_pseudogene',
    'IG_pseudogene',
    'Mt_rRNA',
    'Mt_tRNA',
    'TEC',
    'TR_C_gene',
    'TR_D_gene',
    'TR_J_gene',
    'TR_J_pseudogene',
    'TR_V_gene',
    'TR_V_pseudogene',
    'artifact',
    'lncRNA',
    'miRNA',
    'misc_RNA',
    'non_stop_decay',
    'nonsense_mediated_decay',
    'processed_pseudogene',
    'processed_transcript',
    'protein_coding',
    'protein_coding_CDS_not_defined',
    'protein_coding_LoF',
    'pseudogene',
    'rRNA',
    'rRNA_pseudogene',
    'retained_intron',
    'ribozyme',
    'sRNA',
    'scaRNA',
    'snRNA',
    'snoRNA',
    'transcribed_processed_pseudogene',
    'transcribed_unitary_pseudogene',
    'transcribed_unprocessed_pseudogene',
    'translated_processed_pseudogene',
    'unitary_pseudogene',
    'unprocessed_pseudogene',
    'vault_RNA',
]
# pts `transcript` flags: MANE (select, plus_clinical), gencode_primary and ensembl_canonical (true), and
# the appris attributes spelled as GENCODE tags them
TranscriptFlagValue = Literal[
    'select',
    'plus_clinical',
    'true',
    'principal_1',
    'principal_2',
    'principal_3',
    'principal_4',
    'principal_5',
    'principal_M',
    'alternative_1',
    'alternative_2',
    'alternative_M',
]

# LD populations, gentropy v4.1 `common/types.py` (LDPopulation), with the Pan-UKBB `csa`
# (Central/South Asian) and `mid` (Middle Eastern) panels
LdPopulation = Literal['afr', 'amr', 'asj', 'eas', 'nfe', 'est', 'fin', 'nwe', 'seu', 'csa', 'mid']
# gnomAD populations, gentropy v3.4.0 `common/types.py` (VariantPopulation with `_adj`)
GnomadPopulation = Literal[
    'afr_adj',
    'amr_adj',
    'ami_adj',
    'asj_adj',
    'eas_adj',
    'fin_adj',
    'nfe_adj',
    'mid_adj',
    'sas_adj',
    'remaining_adj',
]

# ClinPGx levels of evidence, https://pmc.ncbi.nlm.nih.gov/articles/PMC8457105/ (table 2)
PgxEvidenceLevel = Literal['1A', '1B', '2A', '2B', '3', '4']
# ClinPGx phenotype categories and variant annotation types, lowercased by the evidence parser; no
# fetchable published list, so the 2612-3 values
PgxCategory = Literal['dosage', 'efficacy', 'metabolism/pk', 'other', 'pd', 'toxicity']
PgxEffectType = Literal['drug', 'functional', 'phenotype']

# Open Targets tractability: small molecule, antibody, PROTAC, other clinical modalities
TractabilityModality = Literal['SM', 'AB', 'PR', 'OC']
