(
  SELECT
    e.id AS id,
    e.score AS score,
    e.diseaseId AS diseaseId,
    ifNull(e.diseaseName, '') AS diseaseName,
    e.diseaseFromSource AS diseaseFromSource,
    e.targetId AS targetId,
    e.variantId AS variantId,
    e.variantRsId AS variantRsId,
    e.studyId AS studyId,
    e.variantFunctionalConsequenceId AS variantFunctionalConsequenceId,
    e.variantFunctionalConsequenceLabel AS variantFunctionalConsequenceLabel,
    e.directionOnTarget AS directionOnTarget,
    e.directionOnTrait AS directionOnTrait,
    e.clinicalSignificances AS clinicalSignificances,
    e.allelicRequirements AS allelicRequirements,
    e.alleleOrigins AS alleleOrigins,
    e.confidence AS confidence,
    e.literature AS literature,
    e.cohortPhenotypes AS cohortPhenotypes
  FROM evidence_eva_somatic_view AS e
)
