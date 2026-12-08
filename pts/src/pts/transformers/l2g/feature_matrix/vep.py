"""VEP features: how severe the credible set's predicted consequences on a gene are."""

import polars as pl

from pts.schemas.dataset.conform import without_enums
from pts.transformers.l2g.feature_matrix.inputs import KEYS
from pts.transformers.utils.dataset import scan_dataset


def vep_features(variant_path: str, variants: pl.DataFrame) -> pl.DataFrame:
    """`vepMaximum` and `vepMean` per credible set and gene with a consequence.

    `vepMaximum` is the highest `consequenceScore` on the gene over the credible set's variants.
    `vepMean` is gentropy's: the mean of `posteriorProbability * consequenceScore` over the
    variant-transcript rows of the gene, so a variant counts once per transcript.

    Args:
        variant_path: the variant index.
        variants: `credibleSetId`, `variantId`, `posteriorProbability` and `chromosome`.

    Returns:
        `credibleSetId`, `geneId`, `vepMaximum` and `vepMean`.
    """
    # one chromosome at a time: the credible-set variant x gene rows of the whole release do not
    # fit in memory together
    variant_index = without_enums(
        scan_dataset(variant_path).select('variantId', 'chromosome', 'transcriptConsequences')
    )
    frames = []
    for (chromosome,), on_chromosome in variants.partition_by('chromosome', as_dict=True).items():
        consequences = (
            variant_index
            .filter(pl.col('chromosome') == chromosome)
            .join(on_chromosome.lazy().select('variantId').unique(), on='variantId', how='semi')
            .explode('transcriptConsequences')
            .select(
                'variantId',
                pl.col('transcriptConsequences').struct.field('targetId').alias('geneId'),
                pl.col('transcriptConsequences').struct.field('consequenceScore').cast(pl.Float64).alias('score'),
            )
            .drop_nulls()
        )
        frames.append(
            on_chromosome
            .lazy()
            .select('credibleSetId', 'variantId', 'posteriorProbability')
            .join(consequences, on='variantId')
            .group_by(KEYS)
            .agg(
                pl.col('score').max().alias('vepMaximum'),
                (pl.col('score') * pl.col('posteriorProbability')).mean().alias('vepMean'),
            )
            .collect(engine='streaming')
        )
    schema = {'credibleSetId': pl.String, 'geneId': pl.String, 'vepMaximum': pl.Float64, 'vepMean': pl.Float64}
    return pl.concat(frames) if frames else pl.DataFrame(schema=schema)
