(
  SELECT
    e.id AS id,
    e.score AS score,
    e.diseaseId AS diseaseId,
    dictGet('disease_names', 'name', e.diseaseId) AS diseaseName,
    e.targetId AS targetId,
    dictGet('target_symbols', 'approvedSymbol', e.targetId) AS targetApprovedSymbol,
    e.drugId AS drugId,
    nullIf(d.name, '') AS drugName,
    arrayDistinct(arrayFlatten(arrayMap(r -> r.targets, m.rows))) AS drugTargetIds,
    arrayMap(
      t -> dictGet('target_symbols', 'approvedSymbol', t),
      drugTargetIds
    ) AS drugTargetSymbols,
    e.directionOnTarget AS directionOnTarget,
    e.directionOnTrait AS directionOnTrait,
    e.clinicalStage AS clinicalStage,
    -- The Enum8 number: the datamodels stage order, least to most advanced, so `DESC`
    -- puts the most advanced first.
    toUInt64(e.clinicalStage) AS clinicalStageRank,
    e.clinicalReportId AS clinicalReportId,
    e.studyStartDate AS studyStartDate
  FROM
    evidence_clinical_precedence_view AS e
    LEFT JOIN drug_view AS d ON d.id = ifNull(e.drugId, '')
    LEFT JOIN drug_mechanism_of_action_by_drug_view AS m ON m.chemblId = ifNull(e.drugId, '')
)
