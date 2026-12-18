(
  SELECT
    p.id AS id,
    p.score AS score,
    p.diseaseId AS diseaseId,
    p.diseaseName AS diseaseName,
    p.diseaseFromSource AS diseaseFromSource,
    p.targetId AS targetId,
    p.variantId AS variantId,
    if(v.variantId = '', NULL, v.chromosome) AS variantChromosome,
    if(v.variantId = '', NULL, v.position) AS variantPosition,
    if(v.variantId = '', NULL, v.referenceAllele) AS variantReferenceAllele,
    if(v.variantId = '', NULL, v.alternateAllele) AS variantAlternateAllele,
    v.hgvsId AS variantHgvsId,
    p.variantRsId AS variantRsId,
    p.studyId AS studyId,
    p.variantFunctionalConsequenceId AS variantFunctionalConsequenceId,
    nullIf(
      dictGet(
        'sequence_ontology',
        'label',
        replaceOne(ifNull(p.variantFunctionalConsequenceId, ''), '_', ':')
      ),
      ''
    ) AS variantFunctionalConsequenceLabel,
    p.directionOnTarget AS directionOnTarget,
    p.directionOnTrait AS directionOnTrait,
    p.clinicalSignificances AS clinicalSignificances,
    p.allelicRequirements AS allelicRequirements,
    p.alleleOrigins AS alleleOrigins,
    p.confidence AS confidence,
    p.literature AS literature,
    p.cohortPhenotypes AS cohortPhenotypes
  FROM paged AS p
  LEFT JOIN variant_view AS v ON v.variantId = ifNull(p.variantId, '')
)
