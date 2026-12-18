(
  SELECT
    e.id AS id,
    e.score AS score,
    e.diseaseId AS diseaseId,
    ifNull(e.diseaseName, '') AS diseaseName,
    e.diseaseFromSource AS diseaseFromSource,
    e.targetId AS targetId,
    ifNull(e.targetApprovedSymbol, '') AS targetApprovedSymbol,
    ifNull(e.targetApprovedName, '') AS targetApprovedName,
    e.variantFunctionalConsequenceId AS variantFunctionalConsequenceId,
    e.variantFunctionalConsequenceLabel AS variantFunctionalConsequenceLabel,
    e.directionOnTarget AS directionOnTarget,
    e.directionOnTrait AS directionOnTrait,
    e.alleleOrigins AS alleleOrigins,
    e.confidence AS confidence,
    e.literature AS literature
  FROM evidence_orphanet_view AS e
)
