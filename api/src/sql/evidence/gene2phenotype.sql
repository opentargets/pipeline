(
  SELECT
    e.id AS id,
    e.score AS score,
    e.diseaseId AS diseaseId,
    ifNull(e.diseaseName, '') AS diseaseName,
    e.diseaseFromSource AS diseaseFromSource,
    e.targetId AS targetId,
    ifNull(e.targetApprovedSymbol, '') AS targetApprovedSymbol,
    e.targetFromSourceId AS targetFromSourceId,
    e.variantFunctionalConsequenceId AS variantFunctionalConsequenceId,
    nullIf(
      dictGet(
        'sequence_ontology',
        'label',
        replaceOne(ifNull(e.variantFunctionalConsequenceId, ''), '_', ':')
      ),
      ''
    ) AS variantFunctionalConsequenceLabel,
    e.directionOnTarget AS directionOnTarget,
    e.directionOnTrait AS directionOnTrait,
    e.allelicRequirements AS allelicRequirements,
    e.studyId AS studyId,
    e.confidence AS confidence,
    e.literature AS literature
  FROM evidence_gene2phenotype_view AS e
)
