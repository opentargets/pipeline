"""LD score regression in numpy: heritability, genetic covariance and genetic correlation.

A port of the single-annotation path of github.com/bulik/ldsc, checked against it in
`tests/test_ldsc.py`. `rg` holds the entry points; `regression` and `jackknife` are the pieces
they are built from.
"""

from pts.transformers.genetic_correlation.ldsc.rg import (
    GeneticCorrelation,
    genetic_correlation,
    genetic_correlation_given_heritability,
)

__all__ = ['GeneticCorrelation', 'genetic_correlation', 'genetic_correlation_given_heritability']
