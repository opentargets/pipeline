"""Pathway enrichment among disease genes: a logistic score test, leaving one chromosome out.

Ported from gentropy `method/pathway_enrichment.py`. The statistics are unchanged; only the data
preparation moves from Spark and pandas to polars.
"""

import multiprocessing
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import polars as pl
import scipy.sparse
from loguru import logger
from scipy.special import expit
from scipy.stats import norm

#: Pathways whose saddlepoint is solved together: bounds the genes x pathways block in memory.
_SADDLEPOINT_BLOCK = 400


def gene_covariates(genes: pl.DataFrame, density_window: int) -> pl.DataFrame:
    """Chromosome, log length and log protein-coding TSS density of every protein-coding gene.

    Args:
        genes: `geneId`, `chromosome`, `start`, `end`, `tss` and `isProteinCoding`.
        density_window: distance from a TSS within which protein-coding TSSs count, the gene's own
            included.

    Returns:
        `geneId`, `chromosome`, `tss`, `logLength` and `logDensity`, one row per protein-coding gene with a
        usable location, sorted by `geneId`.
    """
    coding = (
        genes
        .filter(pl.col('isProteinCoding'))
        .select('geneId', 'chromosome', 'tss', (pl.col('end') - pl.col('start')).abs().alias('length'))
        .filter(pl.col('tss').is_not_null() & pl.col('chromosome').is_not_null() & (pl.col('length') > 0))
    )
    tss = coding['tss'].to_numpy().astype(np.int64)
    density = np.empty(coding.height, dtype=np.int64)
    for rows in coding.with_row_index().group_by('chromosome').agg('index')['index']:
        rows = rows.to_numpy()
        ordered = np.sort(tss[rows])
        density[rows] = np.searchsorted(ordered, tss[rows] + density_window, side='right') - np.searchsorted(
            ordered, tss[rows] - density_window, side='left'
        )
    return (
        coding
        .with_columns(
            pl.col('length').cast(pl.Float64).log10().alias('logLength'),
            pl.Series('logDensity', np.log1p(density)),
        )
        .select('geneId', 'chromosome', 'tss', 'logLength', 'logDensity')
        .sort('geneId')
    )


def enriched_pathways(
    gene_lists: pl.DataFrame,
    gene_sets: pl.DataFrame,
    covariates: pl.DataFrame,
    held_out_chromosomes: Sequence[str],
    *,
    p_value_adjusted_threshold: float,
    min_genes: int,
    saddlepoint_z: float = 2.0,
    workers: int | None = None,
) -> pl.DataFrame:
    """Test every pathway for enrichment among the genes of each disease, one chromosome held out.

    For each disease, a logistic model of whether a protein-coding gene is on the disease's list is
    fitted on covariates only: `logLength`, `logDensity` and `log(1 + nPathways)`. Each pathway is
    then tested by the score test for adding its membership to that model. The p-value is one-sided,
    from the normal approximation, or from the saddlepoint approximation where `z > saddlepoint_z`.
    P-values are adjusted with Benjamini-Hochberg within each disease and held-out chromosome.

    Each disease is tested once per held-out chromosome, with the genes of that chromosome removed,
    so a locus is never scored with an enrichment its own genes took part in. Diseases with fewer
    than `min_genes` listed genes, counted over all chromosomes, are not tested.

    Args:
        gene_lists: `diseaseId` and `geneId`, the prioritised genes of each disease.
        gene_sets: `pathwayId` and `geneId`.
        covariates: as returned by `gene_covariates`.
        held_out_chromosomes: chromosomes to hold out, one at a time.
        p_value_adjusted_threshold: only pathways with an adjusted p-value below this are returned.
        min_genes: smallest number of listed genes a disease needs to be tested.
        saddlepoint_z: z-score above which the saddlepoint p-value is used.
        workers: processes running the tests (default: one per CPU); 1 runs them in this process.
            The pool uses `spawn`, so a script calling this at module scope needs an
            `if __name__ == '__main__':` guard, as for `l2g.explain`.

    Returns:
        `diseaseId`, `chromosome` (the one held out) and `pathwayId`, for the enriched pathways.
    """
    empty = pl.DataFrame(schema={'diseaseId': pl.String, 'chromosome': pl.String, 'pathwayId': pl.String})
    gene_index = covariates.select('geneId', pl.int_range(pl.len(), dtype=pl.Int64).alias('row'))

    sets = gene_sets.select('pathwayId', 'geneId').unique().join(gene_index, on='geneId')
    pathway_ids = np.sort(sets['pathwayId'].unique().to_numpy())
    membership = scipy.sparse.csc_matrix(
        (
            np.ones(sets.height),
            (sets['row'].to_numpy(), np.searchsorted(pathway_ids, sets['pathwayId'].to_numpy())),
        ),
        shape=(covariates.height, len(pathway_ids)),
    )
    design = np.column_stack([
        np.ones(covariates.height),
        covariates['logLength'].to_numpy(),
        covariates['logDensity'].to_numpy(),
        np.log1p(np.asarray(membership.sum(axis=1)).ravel()),
    ])

    lists = gene_lists.select('diseaseId', 'geneId').unique().join(gene_index, on='geneId')
    disease_ids = np.sort(lists['diseaseId'].unique().to_numpy())
    outcomes = scipy.sparse.csc_matrix(
        (
            np.ones(lists.height),
            (lists['row'].to_numpy(), np.searchsorted(disease_ids, lists['diseaseId'].to_numpy())),
        ),
        shape=(covariates.height, len(disease_ids)),
    )
    tested = np.flatnonzero(np.asarray(outcomes.sum(axis=0)).ravel() >= min_genes)
    if not len(tested) or not len(pathway_ids):
        return empty

    # diseases with the same gene list share one test
    outcomes = outcomes.tocsc()
    outcomes.sort_indices()
    representatives: dict[bytes, int] = {}
    sharing: dict[int, list[int]] = {}
    for disease in tested.tolist():
        key = outcomes.indices[outcomes.indptr[disease] : outcomes.indptr[disease + 1]].tobytes()
        sharing.setdefault(representatives.setdefault(key, disease), []).append(disease)
    unique = np.array(sorted(sharing))

    workers = workers or os.cpu_count() or 1
    chunks = min(len(unique), max(1, -(-workers * 4 // max(1, len(held_out_chromosomes)))))
    tasks = [(chromosome, chunk) for chromosome in held_out_chromosomes for chunk in np.array_split(unique, chunks)]
    logger.info(
        f'pathway score tests: {len(tested)} diseases, {len(unique)} distinct lists, '
        f'{len(held_out_chromosomes)} held-out chromosomes, {len(tasks)} tasks on {workers} workers'
    )
    context = (
        design,
        membership,
        outcomes,
        covariates['chromosome'].to_numpy(),
        saddlepoint_z,
        p_value_adjusted_threshold,
    )
    if workers > 1 and len(tasks) > 1:
        # one thread per worker: spawned workers read these at import, and the default of one
        # thread per CPU in every worker oversubscribes the machine
        saved = {name: os.environ.get(name) for name in _THREAD_VARIABLES}
        os.environ.update(dict.fromkeys(_THREAD_VARIABLES, '1'))
        try:
            with ProcessPoolExecutor(
                workers, mp_context=multiprocessing.get_context('spawn'), initializer=_set_context, initargs=(context,)
            ) as pool:
                found = list(pool.map(_test_diseases, *zip(*tasks, strict=True)))
        finally:
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
    else:
        _set_context(context)
        found = [_test_diseases(chromosome, chunk) for chromosome, chunk in tasks]

    results = [
        pl.DataFrame({
            'diseaseId': [disease_ids[disease]] * len(enriched),
            'chromosome': [chromosome] * len(enriched),
            'pathwayId': pathway_ids[enriched],
        }).cast(pl.String)
        for (chromosome, _), hits in zip(tasks, found, strict=True)
        for representative, enriched in hits
        for disease in sharing[representative]
    ]
    return pl.concat(results) if results else empty


_THREAD_VARIABLES = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'POLARS_MAX_THREADS')

#: What `_test_diseases` needs, set once per worker process.
_CONTEXT: tuple | None = None


def _set_context(context: tuple) -> None:
    global _CONTEXT  # noqa: PLW0603
    _CONTEXT = context


def _test_diseases(chromosome: str, diseases: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """Enriched pathways of each disease with `chromosome` held out, as (disease, pathway indices)."""
    assert _CONTEXT is not None
    design, membership, outcomes, gene_chromosomes, saddlepoint_z, threshold = _CONTEXT
    kept = gene_chromosomes != chromosome
    if not kept.any():
        return []
    z_kept, x_kept, y_kept = design[kept], membership[kept], outcomes[kept]
    hits = []
    for disease in diseases:
        y = y_kept[:, disease].toarray().ravel()
        if not 0 < y.sum() < len(y):
            continue
        _, p_value = _score_test(z_kept, x_kept, y, saddlepoint_z)
        (enriched,) = np.nonzero(benjamini_hochberg(p_value[None, :])[0] < threshold)
        if len(enriched):
            hits.append((int(disease), enriched))
    return hits


def _logistic_fit(covariates: np.ndarray, outcome: np.ndarray, iterations: int = 25) -> np.ndarray:
    """Fitted probabilities of a logistic regression, by iteratively reweighted least squares.

    Args:
        covariates: genes x covariates, the intercept included.
        outcome: 0/1 per gene, with both values present.
        iterations: largest number of Newton steps.

    Returns:
        Fitted probability per gene.
    """
    coefficients = np.zeros(covariates.shape[1])
    rate = outcome.mean()
    coefficients[0] = np.log(rate / (1 - rate))
    for _ in range(iterations):
        fitted = expit(covariates @ coefficients)
        weight = fitted * (1 - fitted)
        step = np.linalg.lstsq(
            covariates.T @ (covariates * weight[:, None]),
            covariates.T @ (outcome - fitted),
            rcond=None,
        )[0]
        coefficients += step
        if np.abs(step).max() < 1e-8:
            break
    return expit(covariates @ coefficients)


def _score_test(
    covariates: np.ndarray,
    membership: scipy.sparse.csc_matrix,
    outcome: np.ndarray,
    saddlepoint_z: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Score test of every pathway's membership added to a covariates-only logistic model.

    With `Z` the covariates, `mu` the fitted probabilities and `W = diag(mu (1 - mu))`, the
    membership `x` is adjusted to `x~ = x - Z (Z'WZ)^-1 Z'W x`. The score `x~'(y - mu)` equals
    `x'(y - mu)`, since `Z'(y - mu)` is zero at the fit, and its variance is `x~'W x~`.

    Args:
        covariates: genes x covariates, the intercept included.
        membership: genes x pathways, 1 for members.
        outcome: 0/1 per gene.
        saddlepoint_z: z-score above which the saddlepoint p-value is used.

    Returns:
        z-score and one-sided p-value per pathway, NaN for pathways with no information left after
        the covariates.
    """
    fitted = _logistic_fit(covariates, outcome)
    weight = fitted * (1 - fitted)
    weighted_covariates = covariates * weight[:, None]
    cross = np.asarray((membership.T @ weighted_covariates).T)
    covariate_information = covariates.T @ weighted_covariates
    projection = np.linalg.pinv(covariate_information) @ cross
    score = np.asarray(membership.T @ (outcome - fitted)).ravel()
    information = np.asarray(membership.T @ weight).ravel()
    variance = information - np.einsum('kp,kp->p', cross, projection)
    valid = variance > 1e-10 * np.maximum(information, 1e-300)
    z_score = np.where(valid, score / np.sqrt(np.where(valid, variance, 1.0)), np.nan)
    p_value = norm.sf(z_score)

    # the test is one-sided: below -saddlepoint_z the p-value is near 1 either way, so keep the normal one
    tail = np.flatnonzero(valid & (z_score > saddlepoint_z))
    for block in np.array_split(tail, max(1, -(-len(tail) // _SADDLEPOINT_BLOCK))):
        if len(block) == 0:
            continue
        members = membership[:, block]
        column = np.repeat(np.arange(len(block)), np.diff(members.indptr))
        # covariate part of the adjusted membership, Z q, for the member genes only
        member_part = np.einsum('ek,ke->e', covariates[members.indices], projection[:, block][:, column])
        # non-members contribute -Z q each: many small terms, taken as normal; their variance is the
        # total q'Z'WZq less the members' share
        total = np.einsum('kp,kl,lp->p', projection[:, block], covariate_information, projection[:, block])
        rest_variance = np.maximum(
            total - np.bincount(column, member_part**2 * weight[members.indices], len(block)),
            0.0,
        )
        p_saddle = _saddlepoint_upper(
            score[block],
            1.0 - member_part,
            fitted[members.indices],
            column,
            rest_variance,
        )
        p_value[block] = np.where(np.isfinite(p_saddle), np.clip(p_saddle, 0.0, 1.0), p_value[block])
    return z_score, np.where(valid, p_value, np.nan)


def _saddlepoint_upper(
    score: np.ndarray,
    coefficient: np.ndarray,
    probability: np.ndarray,
    column: np.ndarray,
    rest_variance: np.ndarray,
) -> np.ndarray:
    """Upper-tail probability of `S = sum_g a_g (y_g - mu_g)` by the Lugannani-Rice saddlepoint.

    The member genes' terms, `y_g ~ Bernoulli(mu_g)`, enter the cumulant generating function
    exactly; the other genes' terms are folded into a normal with variance `rest_variance`. Solved
    for all pathways together with Newton steps.

    Args:
        score: observed score per pathway.
        coefficient: `a_g` of each member gene, pathway by pathway.
        probability: `mu_g` of each member gene, aligned with `coefficient`.
        column: pathway of each member gene, aligned with `coefficient`.
        rest_variance: variance of the non-member part per pathway.

    Returns:
        `P(S >= score)` per pathway.
    """
    n = len(score)
    t = score / np.maximum(_cumulants(np.zeros(n), coefficient, probability, column, rest_variance)[2], 1e-300)
    # Newton steps on the pathways that have not converged yet
    active = np.ones(n, dtype=bool)
    for _ in range(50):
        pathways = np.flatnonzero(active)
        if not len(pathways):
            break
        entries = np.flatnonzero(active[column])
        position = np.full(n, -1)
        position[pathways] = np.arange(len(pathways))
        _, k1, k2 = _cumulants(
            t[pathways], coefficient[entries], probability[entries], position[column[entries]], rest_variance[pathways]
        )
        step = np.clip((k1 - score[pathways]) / np.maximum(k2, 1e-300), -5.0, 5.0)
        t[pathways] -= step
        active[pathways] = np.abs(step) >= 1e-10
    k0, _, k2 = _cumulants(t, coefficient, probability, column, rest_variance)
    w = np.sign(t) * np.sqrt(np.maximum(2 * (t * score - k0), 0.0))
    v = t * np.sqrt(k2)
    with np.errstate(divide='ignore', invalid='ignore'):
        return norm.sf(w) + norm.pdf(w) * (1 / v - 1 / w)


def _cumulants(
    t: np.ndarray, coefficient: np.ndarray, probability: np.ndarray, column: np.ndarray, rest_variance: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cumulant generating function of the score and its first two derivatives at `t`, per pathway."""
    n = len(t)
    exponent = t[column] * coefficient
    tilted = probability * np.exp(exponent)
    denominator = 1 - probability + tilted
    shifted = tilted / denominator
    k0 = np.bincount(column, np.log(denominator) - exponent * probability, n) + 0.5 * rest_variance * t**2
    k1 = np.bincount(column, coefficient * (shifted - probability), n) + rest_variance * t
    k2 = np.bincount(column, coefficient**2 * shifted * (1 - shifted), n) + rest_variance
    return k0, k1, k2


def benjamini_hochberg(p_value: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values along each row, ignoring NaN.

    Args:
        p_value: units x tests.

    Returns:
        Adjusted p-values of the same shape, NaN where `p_value` is NaN.
    """
    finite = np.isfinite(p_value)
    tests = finite.sum(axis=1, keepdims=True)
    order = np.argsort(np.where(finite, p_value, np.inf), axis=1)
    ranked = np.take_along_axis(p_value, order, axis=1)
    rank = np.arange(1, p_value.shape[1] + 1)[None, :]
    with np.errstate(invalid='ignore'):
        step = np.where(np.isfinite(ranked), ranked * tests / rank, np.inf)
    step = np.minimum(np.minimum.accumulate(step[:, ::-1], axis=1)[:, ::-1], 1.0)
    adjusted = np.empty_like(step)
    np.put_along_axis(adjusted, order, step, axis=1)
    return np.where(finite, adjusted, np.nan)
