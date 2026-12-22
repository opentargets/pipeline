(
  SELECT
    ci.id AS id,
    ci.drugId AS drugId,
    ci.diseaseId AS diseaseId,
    ci.maxClinicalStage AS maxClinicalStage,
    ci.clinicalReportIds AS clinicalReportIds,
    nullIf(d.name, '') AS drugName,
    nullIf(dictGet('disease_names', 'name', ci.diseaseId), '') AS diseaseName,
    toUInt32(length(ci.clinicalReportIds)) AS clinicalReportCount,
    -- The Enum8 number: the datamodels stage order, least to most advanced, so `DESC`
    -- puts the most advanced first.
    toUInt64(ci.maxClinicalStage) AS maxClinicalStageRank
  FROM
    clinical_indication_by_disease_view AS ci
    -- A key lookup on the EmbeddedRocksDB drug table.
    LEFT JOIN drug_view AS d ON d.id = ci.drugId
)
