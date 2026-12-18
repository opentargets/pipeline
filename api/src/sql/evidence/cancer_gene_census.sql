(
  SELECT
    e.id AS id,
    e.score AS score,
    e.diseaseId AS diseaseId,
    ifNull(e.diseaseName, '') AS diseaseName,
    e.targetId AS targetId,
    ifNull(e.targetApprovedSymbol, '') AS targetApprovedSymbol,
    -- One entry per mutation type, with the Sequence Ontology label of the consequence.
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
    -- Mutated over total samples. Every mutation type of an evidence carries the same two
    -- totals, so the first one stands for the evidence. Unknown or empty totals give 0.
    ifNull(e.mutatedSamples[1].numberMutatedSamples, 0)
      / greatest(ifNull(e.mutatedSamples[1].numberSamplesTested, 0), 1) AS mutatedSamplesRatio,
    e.literature AS literature
  FROM evidence_cancer_gene_census_view AS e
)
