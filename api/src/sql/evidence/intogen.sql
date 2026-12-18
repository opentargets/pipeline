(
  SELECT
    e.id AS id,
    e.score AS score,
    e.diseaseId AS diseaseId,
    ifNull(e.diseaseName, '') AS diseaseName,
    e.diseaseFromSource AS diseaseFromSource,
    e.targetId AS targetId,
    ifNull(e.targetApprovedSymbol, '') AS targetApprovedSymbol,
    -- one label per mutated sample, in order; resized so a short list cannot fail the query
    arrayMap(
      (m, label) -> (
        m.functionalConsequenceId,
        label,
        m.numberMutatedSamples,
        m.numberSamplesTested,
        m.numberSamplesWithMutationType
      ),
      e.mutatedSamples,
      arrayResize(e.mutatedSampleConsequenceLabels, length(e.mutatedSamples))
    ) AS mutatedSamples,
    e.resourceScore AS resourceScore,
    e.significantDriverMethods AS significantDriverMethods,
    e.cohortId AS cohortId,
    e.cohortShortName AS cohortShortName,
    e.cohortDescription AS cohortDescription
  FROM evidence_intogen_view AS e
)
