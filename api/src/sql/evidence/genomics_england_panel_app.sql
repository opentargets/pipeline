(
  SELECT
    e.id AS id,
    e.score AS score,
    e.diseaseId AS diseaseId,
    ifNull(e.diseaseName, '') AS diseaseName,
    e.targetId AS targetId,
    ifNull(e.targetApprovedSymbol, '') AS targetApprovedSymbol,
    e.allelicRequirements AS allelicRequirements,
    e.studyId AS panelId,
    e.studyOverview AS panelName,
    e.confidence AS confidence,
    e.literature AS literature,
    -- Ascending rating order, so `DESC` puts green first. Unknown and NULL ratings get 0.
    toUInt64(indexOf(['red', 'amber', 'green'], ifNull(e.confidence, ''))) AS confidenceRank
  FROM evidence_genomics_england_view AS e
)
