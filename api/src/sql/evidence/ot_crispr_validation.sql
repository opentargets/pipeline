(
  SELECT
    e.id AS id,
    e.score AS score,
    e.diseaseId AS diseaseId,
    ifNull(e.diseaseName, '') AS diseaseName,
    e.targetId AS targetId,
    ifNull(e.targetApprovedSymbol, '') AS targetApprovedSymbol,
    e.projectId AS projectId,
    e.primaryProjectId AS primaryProjectId,
    e.primaryProjectHit AS primaryProjectHit,
    e.studyOverview AS studyOverview,
    e.diseaseCellLines AS diseaseCellLines,
    e.biomarkerList AS biomarkerList,
    e.assays AS assays,
    e.assessments AS assessments,
    e.resourceScore AS resourceScore,
    e.releaseVersion AS releaseVersion
  FROM evidence_ot_crispr_validation_view AS e
)
