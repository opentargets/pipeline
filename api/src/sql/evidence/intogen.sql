(
  SELECT
    e.id AS id,
    e.score AS score,
    e.diseaseId AS diseaseId,
    ifNull(e.diseaseName, '') AS diseaseName,
    e.diseaseFromSource AS diseaseFromSource,
    e.targetId AS targetId,
    ifNull(e.targetApprovedSymbol, '') AS targetApprovedSymbol,
    arrayMap(
      m -> (
        m.functionalConsequenceId,
        nullIf(
          dictGet(
            'sequence_ontology',
            'label',
            replaceOne(ifNull(m.functionalConsequenceId, ''), '_', ':')
          ),
          ''
        ),
        m.numberMutatedSamples,
        m.numberSamplesTested,
        m.numberSamplesWithMutationType
      ),
      e.mutatedSamples
    ) AS mutatedSamples,
    e.resourceScore AS resourceScore,
    e.significantDriverMethods AS significantDriverMethods,
    e.cohortId AS cohortId,
    e.cohortShortName AS cohortShortName,
    e.cohortDescription AS cohortDescription
  FROM evidence_intogen_view AS e
)
