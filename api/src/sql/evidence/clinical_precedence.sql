(
  SELECT
    e.id AS id,
    e.score AS score,
    e.diseaseId AS diseaseId,
    ifNull(e.diseaseName, '') AS diseaseName,
    e.targetId AS targetId,
    ifNull(e.targetApprovedSymbol, '') AS targetApprovedSymbol,
    e.drugId AS drugId,
    e.drugName AS drugName,
    -- each distinct (target, symbol) of the drug's mechanisms; a symbol list is resized to its
    -- targets so a short one cannot fail the query
    arrayMap(
      t -> t.1,
      arrayDistinct(
        arrayZip(
          arrayFlatten(arrayMap(r -> r.targets, m.rows)),
          arrayFlatten(
            arrayMap(
              (r, s) -> arrayResize(s, length(r.targets)),
              m.rows,
              arrayResize(m.targetSymbols, length(m.rows))
            )
          )
        )
      )
    ) AS drugTargetIds,
    arrayMap(
      t -> ifNull(t.2, ''),
      arrayDistinct(
        arrayZip(
          arrayFlatten(arrayMap(r -> r.targets, m.rows)),
          arrayFlatten(
            arrayMap(
              (r, s) -> arrayResize(s, length(r.targets)),
              m.rows,
              arrayResize(m.targetSymbols, length(m.rows))
            )
          )
        )
      )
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
    LEFT JOIN drug_mechanism_of_action_by_drug_view AS m ON m.chemblId = ifNull(e.drugId, '')
)
