(
  SELECT
    e.id AS id,
    e.score AS score,
    e.diseaseId AS diseaseId,
    ifNull(e.diseaseName, '') AS diseaseName,
    e.targetId AS targetId,
    ifNull(e.targetApprovedSymbol, '') AS targetApprovedSymbol,
    e.literature AS literature,
    e.pmcIds AS pmcIds,
    e.publicationYear AS publicationYear,
    e.textMiningSentences AS textMiningSentences,
    e.resourceScore AS resourceScore
  FROM evidence_europepmc_view AS e
)
