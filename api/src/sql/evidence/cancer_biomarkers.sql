(
  SELECT
    e.id AS id,
    e.score AS score,
    e.diseaseId AS diseaseId,
    ifNull(e.diseaseName, '') AS diseaseName,
    e.diseaseFromSource AS diseaseFromSource,
    e.targetId AS targetId,
    ifNull(e.targetApprovedSymbol, '') AS targetApprovedSymbol,
    e.biomarkerName AS biomarkerName,
    -- one label per element, in order; resized so a short list cannot fail the query
    arrayMap(
      (v, label) -> (v.id, v.name, v.functionalConsequenceId, label),
      e.biomarkers.geneticVariation,
      arrayResize(e.geneticVariationConsequenceLabels, length(e.biomarkers.geneticVariation))
    ) AS biomarkerGeneticVariations,
    arrayMap(
      (g, label) -> (g.name, g.id, label),
      e.biomarkers.geneExpression,
      arrayResize(e.geneExpressionLabels, length(e.biomarkers.geneExpression))
    ) AS biomarkerGeneExpressions,
    e.drugId AS drugId,
    e.drugName AS drugName,
    e.drugFromSource AS drugFromSource,
    e.drugResponse AS drugResponseId,
    -- Drug responses are disease terms (e.g. drug resistance) or GO terms.
    coalesce(e.drugResponseDiseaseName, e.drugResponseGoLabel) AS drugResponseName,
    e.confidence AS confidence,
    e.literature AS literature,
    e.urls AS urls
  FROM evidence_cancer_biomarkers_view AS e
)
