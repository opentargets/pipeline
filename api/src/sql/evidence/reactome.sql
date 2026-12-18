(
  SELECT
    e.id AS id,
    e.score AS score,
    e.diseaseId AS diseaseId,
    ifNull(e.diseaseName, '') AS diseaseName,
    e.diseaseFromSource AS diseaseFromSource,
    e.targetId AS targetId,
    ifNull(e.targetApprovedSymbol, '') AS targetApprovedSymbol,
    e.targetFromSourceId AS targetFromSourceId,
    e.pathways AS pathways,
    e.reactionId AS reactionId,
    e.reactionName AS reactionName,
    e.targetModulation AS targetModulation,
    e.variantAminoacidDescriptions AS variantAminoacidDescriptions,
    e.literature AS literature
  FROM evidence_reactome_view AS e
)
