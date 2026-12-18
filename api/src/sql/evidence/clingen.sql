(
  SELECT
    e.id AS id,
    e.score AS score,
    e.diseaseId AS diseaseId,
    ifNull(e.diseaseName, '') AS diseaseName,
    e.diseaseFromSource AS diseaseFromSource,
    e.targetId AS targetId,
    e.allelicRequirements AS allelicRequirements,
    e.confidence AS confidence
  FROM evidence_clingen_view AS e
)
