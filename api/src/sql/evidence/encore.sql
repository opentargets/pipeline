(
  SELECT
    e.id AS id,
    e.score AS score,
    e.diseaseId AS diseaseId,
    dictGet('disease_names', 'name', e.diseaseId) AS diseaseName,
    e.targetId AS targetId,
    dictGet('target_symbols', 'approvedSymbol', e.targetId) AS targetApprovedSymbol,
    e.targetRole AS targetRole,
    e.interactingTargetFromSourceId AS interactingTargetFromSourceId,
    e.interactingTargetRole AS interactingTargetRole,
    e.projectId AS projectId,
    e.diseaseCellLines AS diseaseCellLines,
    e.biomarkerList AS biomarkerList,
    e.phenotypicConsequenceLogFoldChange AS phenotypicConsequenceLogFoldChange,
    e.phenotypicConsequencePValue AS phenotypicConsequencePValue,
    e.geneticInteractionScore AS geneticInteractionScore,
    e.geneticInteractionType AS geneticInteractionType,
    e.statisticalMethod AS statisticalMethod,
    e.validationReadouts AS validationReadouts,
    -- The validation lab assessment the table sorts by: 1 per validated readout, 0.1 per other.
    arraySum(r -> if(ifNull(r.isValidated, false), 1., 0.1), e.validationReadouts)
      AS validationLabAssessmentRank,
    e.releaseVersion AS releaseVersion
  FROM evidence_encore_view AS e
)
