(
  -- The pairs alone: filtered, counted, sorted and paged without the other credible set.
  SELECT
    c.credibleSetId AS credibleSetId,
    x.otherCredibleSetId AS otherCredibleSetId,
    x.rightStudyType AS studyType,
    x.colocalisationMethod AS colocalisationMethod,
    x.numberColocalisingVariants AS numberColocalisingVariants,
    x.h3 AS h3,
    x.h4 AS h4,
    x.clpp AS clpp,
    x.betaRatioSignAverage AS betaRatioSignAverage
  FROM
    colocalisation_by_credible_set_view AS c
    ARRAY JOIN c.colocalisation AS x
)
