(
  SELECT
    e.id AS id,
    e.score AS score,
    e.diseaseId AS diseaseId,
    ifNull(e.diseaseName, '') AS diseaseName,
    e.targetId AS targetId,
    ifNull(e.targetApprovedSymbol, '') AS targetApprovedSymbol,
    e.studyId AS studyId,
    e.studyOverview AS studyOverview,
    e.contrast AS contrast,
    e.confidence AS confidence,
    e.log2FoldChangeValue AS log2FoldChangeValue,
    e.log2FoldChangePercentileRank AS log2FoldChangePercentileRank,
    e.resourceScore AS resourceScore
  FROM evidence_expression_atlas_view AS e
)
