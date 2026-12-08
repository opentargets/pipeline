"""Credible-set features: the same value for every candidate gene of a credible set."""

import numpy as np
import polars as pl

#: Distance on either side of the lead variant within which a TSS counts, as gentropy's
#: `geneCount500kb`.
GENE_COUNT_WINDOW = 250_000


def gene_counts(loci: pl.DataFrame, genes: pl.DataFrame) -> pl.DataFrame:
    """Number of genes, all and protein-coding, with a TSS within `GENE_COUNT_WINDOW` of the lead.

    Args:
        loci: `credibleSetId`, `chromosome` and `leadPosition`.
        genes: as returned by `inputs.genes`.

    Returns:
        `credibleSetId`, `geneCount` and `proteinGeneCount`, one row per credible set.
    """
    by_chromosome = {
        chromosome: group.sort('tss')
        for (chromosome,), group in genes
        .select('chromosome', 'tss', 'isProteinCoding')
        .partition_by('chromosome', as_dict=True)
        .items()
    }
    counts = []
    for (chromosome,), sets in (
        loci.select('credibleSetId', 'chromosome', 'leadPosition').partition_by('chromosome', as_dict=True).items()
    ):
        lead = sets['leadPosition'].to_numpy()
        group = by_chromosome.get(chromosome)
        if group is None:
            every, coding = np.zeros(len(lead)), np.zeros(len(lead))
        else:
            tss = group['tss'].to_numpy()
            coding_before = np.concatenate([[0], np.cumsum(group['isProteinCoding'].to_numpy())])
            low = np.searchsorted(tss, lead - GENE_COUNT_WINDOW, side='left')
            high = np.searchsorted(tss, lead + GENE_COUNT_WINDOW, side='right')
            every, coding = high - low, coding_before[high] - coding_before[low]
        counts.append(
            pl.DataFrame({
                'credibleSetId': sets['credibleSetId'],
                'geneCount': np.asarray(every, dtype=np.float64),
                'proteinGeneCount': np.asarray(coding, dtype=np.float64),
            })
        )
    schema = {'credibleSetId': pl.String, 'geneCount': pl.Float64, 'proteinGeneCount': pl.Float64}
    return pl.concat(counts) if counts else pl.DataFrame(schema=schema)


def locus_features(loci: pl.DataFrame, genes: pl.DataFrame) -> pl.DataFrame:
    """`geneCount`, `proteinGeneCount` and `credibleSetConfidence` per credible set.

    The gene counts follow gentropy: genes of the target index with a TSS within 250 kb on either
    side of the lead variant. The confidence class 0-4 is scaled to 0-1.

    Returns:
        `credibleSetId` and the three features.
    """
    confidence = loci.select(
        'credibleSetId', (pl.col('confidence').cast(pl.Float64) / 4).alias('credibleSetConfidence')
    )
    return gene_counts(loci, genes).join(confidence, on='credibleSetId', how='left')
