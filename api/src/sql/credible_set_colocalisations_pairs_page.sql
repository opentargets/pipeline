(
  -- Joined onto the page's pairs only (Table::PAGE_JOIN): the other credible set, its study and
  -- lead variant, in the row's column order. Each join is a key lookup on an EmbeddedRocksDB table.
  SELECT
    p.credibleSetId AS credibleSetId,
    p.otherCredibleSetId AS otherCredibleSetId,
    p.studyType AS studyType,
    cs.studyId AS studyId,
    s.projectId AS projectId,
    s.traitFromSource AS traitFromSource,
    s.publicationFirstAuthor AS publicationFirstAuthor,
    s.condition AS condition,
    s.geneId AS targetId,
    s.targetApprovedSymbol AS targetApprovedSymbol,
    s.biosampleFromSourceId AS biosampleId,
    s.biosampleName AS biosampleName,
    s.biosampleDescription AS biosampleDescription,
    cs.isTransQtl AS isTransQtl,
    cs.leadVariantId AS leadVariantId,
    cs.chromosome AS leadChromosome,
    cs.leadPosition AS leadPosition,
    cs.leadPValueMantissa AS pValueMantissa,
    cs.leadPValueExponent AS pValueExponent,
    p.colocalisationMethod AS colocalisationMethod,
    p.numberColocalisingVariants AS numberColocalisingVariants,
    p.h3 AS h3,
    p.h4 AS h4,
    p.clpp AS clpp,
    p.betaRatioSignAverage AS betaRatioSignAverage,
    nullIf(v.referenceAllele, '') AS leadReferenceAllele,
    nullIf(v.alternateAllele, '') AS leadAlternateAllele
  FROM
    paged AS p
    LEFT JOIN credible_set_view AS cs ON cs.credibleSetId = p.otherCredibleSetId
    LEFT JOIN study_view AS s ON s.studyId = cs.studyId
    LEFT JOIN variant_view AS v ON v.variantId = cs.leadVariantId
)
