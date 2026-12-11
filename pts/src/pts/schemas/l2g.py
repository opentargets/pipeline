"""Schemas of the L2G effector gene list and training set steps."""

import polars as pl

otg_gold_standard_schema = {
    'gold_standard_info': pl.Struct({'gene_id': pl.String, 'highest_confidence': pl.String}),
    'trait_info': pl.Struct({'ontology': pl.List(pl.String)}),
    'metadata': pl.Struct({'set_label': pl.String}),
}
"""The fields the effector gene list reads from the legacy OTG gold standard curation (JSON lines)."""

effector_gene_list_schema = pl.Schema({
    'diseaseId': pl.String,
    'targetId': pl.String,
    'isPlausible': pl.Boolean,
})
"""The effector gene list; plausible pairs are not positives and are dropped from the negatives."""

training_set_schema = pl.Schema({
    'credibleSetId': pl.String,
    'variantId': pl.String,
    'studyId': pl.String,
    'geneId': pl.String,
    'goldStandardSet': pl.String,
})
