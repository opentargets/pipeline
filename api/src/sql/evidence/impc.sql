(
  SELECT
    e.id AS id,
    e.score AS score,
    e.diseaseId AS diseaseId,
    ifNull(e.diseaseName, '') AS diseaseName,
    e.diseaseFromSource AS diseaseFromSource,
    e.targetId AS targetId,
    ifNull(e.targetApprovedSymbol, '') AS targetApprovedSymbol,
    e.targetInModel AS targetInModel,
    e.directionOnTarget AS directionOnTarget,
    e.directionOnTrait AS directionOnTrait,
    e.biologicalModelId AS biologicalModelId,
    e.biologicalModelGeneticBackground AS biologicalModelGeneticBackground,
    e.biologicalModelAllelicComposition AS biologicalModelAllelicComposition,
    e.diseaseModelAssociatedModelPhenotypes AS diseaseModelAssociatedModelPhenotypes,
    e.diseaseModelAssociatedHumanPhenotypes AS diseaseModelAssociatedHumanPhenotypes
  FROM evidence_impc_view AS e
)
