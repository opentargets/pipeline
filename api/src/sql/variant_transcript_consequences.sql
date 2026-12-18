(
  SELECT
    v.variantId AS variantId,
    tc.variantFunctionalConsequenceIds AS variantFunctionalConsequenceIds,
    tc.aminoAcidChange AS aminoAcidChange,
    tc.uniprotAccessions AS uniprotAccessions,
    tc.isEnsemblCanonical AS isEnsemblCanonical,
    tc.codons AS codons,
    tc.distanceFromFootprint AS distanceFromFootprint,
    tc.distanceFromTss AS distanceFromTss,
    tc.targetId AS targetId,
    tc.impact AS impact,
    tc.transcriptId AS transcriptId,
    tc.lofteePrediction AS lofteePrediction,
    tc.transcriptIndex AS transcriptIndex,
    tc.consequenceScore AS consequenceScore,
    nullIf(
      dictGet(
        'target_symbols',
        'approvedSymbol',
        ifNull(tc.targetId, '')
      ),
      ''
    ) AS targetApprovedSymbol,
    -- one per consequence id, '' for a term with no label, as the dictionary gave
    arrayMap(l -> ifNull(l, ''), arrayResize(labels, length(tc.variantFunctionalConsequenceIds)))
      AS variantConsequenceLabels
  FROM
    variant_view AS v
    -- the labels resized to the consequences so a short list cannot fail the join
    ARRAY JOIN
      v.transcriptConsequences AS tc,
      arrayResize(v.transcriptConsequenceLabels, length(v.transcriptConsequences)) AS labels
)
