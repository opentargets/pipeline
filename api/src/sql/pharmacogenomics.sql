(
  -- In `Pharmacogenomics`'s field order: rows are decoded by position.
  SELECT
    p.pharmacogenomicsId AS pharmacogenomicsId,
    p.datasourceId AS datasourceId,
    p.datatypeId AS datatypeId,
    p.drugs AS drugs,
    p.evidenceLevel AS evidenceLevel,
    p.genotype AS genotype,
    p.genotypeAnnotationText AS genotypeAnnotationText,
    p.genotypeId AS genotypeId,
    p.haplotypeFromSourceId AS haplotypeFromSourceId,
    p.haplotypeId AS haplotypeId,
    p.literature AS literature,
    p.pgxCategory AS pgxCategory,
    p.phenotypeFromSourceId AS phenotypeFromSourceId,
    p.phenotypeText AS phenotypeText,
    p.variantAnnotation AS variantAnnotation,
    p.studyId AS studyId,
    p.targetFromSourceId AS targetFromSourceId,
    p.targetId AS targetId,
    p.variantFunctionalConsequenceId AS variantFunctionalConsequenceId,
    p.variantRsId AS variantRsId,
    p.variantId AS variantId,
    p.isDirectTarget AS isDirectTarget,
    nullIf(
      dictGet(
        'target_symbols',
        'approvedSymbol',
        ifNull(p.targetId, '')
      ),
      ''
    ) AS targetApprovedSymbol,
    nullIf(
      dictGet(
        'sequence_ontology',
        'label',
        replaceOne(
          ifNull(p.variantFunctionalConsequenceId, ''),
          '_',
          ':'
        )
      ),
      ''
    ) AS variantFunctionalConsequenceLabel,
    arrayMap(d -> ifNull(toString(d.drugId), ''), p.drugs) AS drugIds,
    arrayMap(d -> toString(d.drugFromSource), p.drugs) AS drugFromSources
  FROM
    pharmacogenomics_view AS p
)
