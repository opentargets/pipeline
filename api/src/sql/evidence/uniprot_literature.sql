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
    e.confidence AS confidence,
    e.literature AS literature
  FROM evidence_uniprot_literature_view AS e
)
