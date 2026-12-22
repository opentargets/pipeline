(
  SELECT
    e.id AS id,
    e.score AS score,
    e.diseaseId AS diseaseId,
    dictGet('disease_names', 'name', e.diseaseId) AS diseaseName,
    e.targetId AS targetId,
    dictGet('target_symbols', 'approvedSymbol', e.targetId) AS targetApprovedSymbol,
    e.projectId AS projectId,
    e.projectDescription AS projectDescription,
    e.studyId AS studyId,
    e.studyOverview AS studyOverview,
    e.contrast AS contrast,
    e.cellType AS cellType,
    e.cellLineBackground AS cellLineBackground,
    e.crisprScreenLibrary AS crisprScreenLibrary,
    e.log2FoldChangeValue AS log2FoldChangeValue,
    e.resourceScore AS resourceScore,
    e.statisticalTestTail AS statisticalTestTail,
    e.releaseVersion AS releaseVersion
  FROM evidence_ot_crispr_view AS e
)
