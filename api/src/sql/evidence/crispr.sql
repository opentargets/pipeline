(
  SELECT
    e.id AS id,
    e.score AS score,
    e.diseaseId AS diseaseId,
    ifNull(e.diseaseName, '') AS diseaseName,
    e.diseaseFromSource AS diseaseFromSource,
    e.targetId AS targetId,
    ifNull(e.targetApprovedSymbol, '') AS targetApprovedSymbol,
    e.diseaseCellLines AS diseaseCellLines,
    e.resourceScore AS resourceScore,
    e.literature AS literature
  FROM evidence_crispr_view AS e
)
