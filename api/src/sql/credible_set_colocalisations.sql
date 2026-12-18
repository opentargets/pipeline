(
  SELECT
    c.credibleSetId AS credibleSetId,
    x.otherCredibleSetId AS otherCredibleSetId,
    x.rightStudyType AS studyType,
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
    x.colocalisationMethod AS colocalisationMethod,
    x.numberColocalisingVariants AS numberColocalisingVariants,
    x.h3 AS h3,
    x.h4 AS h4,
    x.clpp AS clpp,
    x.betaRatioSignAverage AS betaRatioSignAverage
  FROM
    colocalisation_by_credible_set_view AS c
    ARRAY JOIN c.colocalisation AS x
    -- Both joins are key lookups on EmbeddedRocksDB tables.
    LEFT JOIN credible_set_view AS cs ON cs.credibleSetId = x.otherCredibleSetId
    LEFT JOIN study_view AS s ON s.studyId = cs.studyId
)
