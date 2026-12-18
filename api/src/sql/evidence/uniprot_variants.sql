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
    e.variantId AS variantId,
    v.hgvsId AS variantHgvsId,
    e.variantRsId AS variantRsId,
    -- amino acid change on this evidence's own target, not on the variant's other genes
    arrayFirst(
      t -> ifNull(t.targetId, '') = e.targetId,
      v.transcriptConsequences
    ).aminoAcidChange AS variantAminoAcidChange,
    nullIf(v.mostSevereConsequenceId, '') AS variantConsequenceId,
    nullIf(
      dictGet(
        'sequence_ontology',
        'label',
        replaceOne(v.mostSevereConsequenceId, '_', ':')
      ),
      ''
    ) AS variantConsequenceLabel,
    e.confidence AS confidence,
    e.literature AS literature
  FROM evidence_uniprot_variants_view AS e
  LEFT JOIN variant_view AS v ON v.variantId = ifNull(e.variantId, '')
)
