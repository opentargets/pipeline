"""The L2G feature matrix: one row per GWAS credible set and candidate gene, with every feature.

Replaces gentropy's `LocusToGeneFeatureMatrixStep`. The candidate genes of a credible set are
fixed first: every gene of the target index whose footprint lies within `window` of one of its
variants. Each feature is then joined onto the candidates, and a candidate with no value for a
feature gets 0, so no feature is missing for a gene that should have it.

`<feature>Neighbourhood` is the feature relative to its maximum over the credible set's
protein-coding candidates; for the prior features it is min-max scaled within the credible set.
"""

from typing import Any

import polars as pl
from loguru import logger
from otter.config.model import Config

from pts.transformers.l2g.feature_matrix import inputs
from pts.transformers.l2g.feature_matrix.candidates import candidates, neighbourhood
from pts.transformers.l2g.feature_matrix.colocalisation import (
    QTL_TYPES,
    cis_features,
    colocalisations,
    trans_pqtl_features,
)
from pts.transformers.l2g.feature_matrix.distance import distance_features
from pts.transformers.l2g.feature_matrix.e2g import e2g_features
from pts.transformers.l2g.feature_matrix.enriched_biosample import enriched_biosample_features
from pts.transformers.l2g.feature_matrix.inputs import KEYS
from pts.transformers.l2g.feature_matrix.locus import locus_features
from pts.transformers.l2g.feature_matrix.pathway import gwas_diseases, pathway_features, prioritised_genes
from pts.transformers.l2g.feature_matrix.prior import prior_features
from pts.transformers.l2g.feature_matrix.vep import vep_features
from pts.transformers.utils.dataset import write_dataset

#: The base features of each family; every one but the credible-set and count features also has
#: a `Neighbourhood` variant.
FAMILIES: dict[str, tuple[str, ...]] = {
    'distance': ('distanceSentinelTss', 'distanceSentinelFootprint', 'distanceTssMean', 'distanceFootprintMean'),
    'vep': ('vepMaximum', 'vepMean'),
    'colocalisation': tuple(f'{family}Coloc{metric}Maximum' for family in QTL_TYPES for metric in ('Clpp', 'H4')),
    'trans_pqtl': ('transPQtlColocH4Maximum',),
    'e2g': ('e2gMean',),
    'locus': ('geneCount', 'proteinGeneCount', 'credibleSetConfidence'),
    'pathway': ('pathwayEnrichment', 'pathwayCount'),
    'enriched_biosample': ('eQtlColocH4MaximumEnrichedBiosample',),
    'prior': ('predictedPleiotropyPrior', 'approxPops'),
}
WITHOUT_NEIGHBOURHOOD = frozenset({*FAMILIES['locus'], 'pathwayCount'})
#: Features whose family computes its own neighbourhood version (min-max within the credible set).
OWN_NEIGHBOURHOOD = frozenset(FAMILIES['prior'])
FEATURES: tuple[str, ...] = tuple(
    name
    for base in FAMILIES.values()
    for feature in base
    for name in ((feature,) if feature in WITHOUT_NEIGHBOURHOOD else (feature, f'{feature}Neighbourhood'))
)
"""Every feature the matrix can hold."""

DEFAULT_WINDOW = 500_000


def families_for(features: list[str]) -> list[str]:
    """The families `features` need, in computation order.

    Pathway and enriched-biosample features need distance and vep, for the prioritised genes.

    Raises:
        ValueError: for a feature the matrix cannot hold.
    """
    if unknown := sorted(set(features) - set(FEATURES)):
        raise ValueError(f'unknown L2G features: {unknown}')
    bases = {feature.removesuffix('Neighbourhood') for feature in features}
    needed = {family for family, names in FAMILIES.items() if bases & set(names)}
    if {'pathway', 'enriched_biosample'} & needed:
        needed |= {'distance', 'vep'}
    return [family for family in FAMILIES if family in needed]


def build_matrix(
    source: dict[str, str],
    features: list[str],
    window: int,
) -> pl.DataFrame:
    """Compute `features` for every GWAS credible set and candidate gene.

    Returns:
        `credibleSetId`, `geneId`, `isProteinCoding` (1 or 0) and `features` as `Float32`.
    """
    families = families_for(features)
    credible_sets = inputs.credible_sets(source['credible_set'])
    loci = credible_sets.filter(pl.col('studyType') == 'gwas')
    variants = inputs.locus_variants(source['credible_set_variant'], loci)
    genes = inputs.genes(source['target'])
    matrix = candidates(variants, genes, window)
    logger.info(f'{matrix.height} candidates for {loci.height} gwas credible sets')

    def add(frame: pl.DataFrame, on: list[str] = KEYS) -> None:
        nonlocal matrix
        new = [name for name in frame.columns if name not in on]
        matrix = matrix.join(frame, on=on, how='left').with_columns(pl.col(new).fill_null(0.0))

    coloc = None
    if {'colocalisation', 'trans_pqtl', 'enriched_biosample'} & set(families):
        coloc = colocalisations(source['colocalisation'], credible_sets, source['study'])

    for family in families:
        logger.info(f'computing the {family} features')
        if family == 'distance':
            add(distance_features(matrix, variants, loci, window))
        elif family == 'vep':
            add(vep_features(source['variant'], variants))
        elif family == 'colocalisation' and coloc is not None:
            add(cis_features(coloc))
        elif family == 'trans_pqtl' and coloc is not None:
            add(trans_pqtl_features(coloc, source['interaction']))
        elif family == 'e2g':
            add(e2g_features(source['enhancer_to_gene'], variants))
        elif family == 'locus':
            add(locus_features(loci, genes), on=['credibleSetId'])
        elif family == 'pathway':
            add(
                pathway_features(
                    matrix, loci, genes, source['study'], source['target'], source['go'], source['reactome']
                )
            )
        elif family == 'prior':
            add(prior_features(matrix, credible_sets, genes, source))
        elif family == 'enriched_biosample' and coloc is not None:
            loci_diseases = loci.join(gwas_diseases(source['study']), on='studyId')
            add(
                enriched_biosample_features(
                    matrix,
                    coloc,
                    loci,
                    genes,
                    prioritised_genes(matrix, loci_diseases),
                    loci_diseases,
                    source['baseline_expression'],
                    source['biosample'],
                )
            )

    neighbourhoods = [
        feature
        for feature in features
        if feature.endswith('Neighbourhood') and feature.removesuffix('Neighbourhood') not in OWN_NEIGHBOURHOOD
    ]
    return matrix.with_columns(
        neighbourhood(feature.removesuffix('Neighbourhood')) for feature in neighbourhoods
    ).select(
        *KEYS,
        pl.col('isProteinCoding').cast(pl.Int32),
        *(pl.col(feature).cast(pl.Float32) for feature in features),
    )


def feature_matrix(
    source: dict[str, str],
    destination: str,
    settings: dict[str, Any],
    config: Config,
) -> None:
    """Build the L2G feature matrix and write it to `destination`.

    Args:
        source: keys `credible_set`, `credible_set_variant`, `target`, and those of the families
            the features need: `variant`, `colocalisation`, `study`, `interaction`,
            `enhancer_to_gene`, `go`, `reactome`, `baseline_expression`, `biosample`,
            `mouse_phenotype`, `target_essentiality`.
        destination: the output dataset directory.
        settings: `features_list` (default: every feature) and `window` (default 500 kb), the
            distance from the credible set's variants within which a gene is a candidate.
        config: otter config; unused.
    """
    features = list(settings.get('features_list') or FEATURES)
    window = int(settings.get('window') or DEFAULT_WINDOW)
    matrix = build_matrix(source, features, window)
    logger.info(f'writing {matrix.height} rows')
    write_dataset(matrix, destination)
