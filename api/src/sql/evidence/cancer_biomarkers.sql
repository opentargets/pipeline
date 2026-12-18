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
    arrayMap(
      v -> (
        v.id,
        v.name,
        v.functionalConsequenceId,
        nullIf(
          dictGet(
            'sequence_ontology',
            'label',
            ifNull(v.functionalConsequenceId, '')
          ),
          ''
        )
      ),
      e.biomarkers.geneticVariation
    ) AS biomarkerGeneticVariations,
    -- GO labels come from key lookups on gene_ontology, one per element. The data holds at most
    -- two terms per evidence; a third would get no label.
    arrayMap(
      (g, i) -> (g.name, g.id, nullIf([go1.label, go2.label][i], '')),
      e.biomarkers.geneExpression,
      arrayEnumerate(e.biomarkers.geneExpression)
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
  FROM
    evidence_cancer_biomarkers_view AS e
    LEFT JOIN go_view AS go1
      ON go1.id = ifNull(e.biomarkers.geneExpression[1].id, '')
    LEFT JOIN go_view AS go2
      ON go2.id = ifNull(e.biomarkers.geneExpression[2].id, '')
)
