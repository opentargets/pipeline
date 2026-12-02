"""Gene priors: the predicted pleiotropy prior and approxPops, with their neighbourhood versions.

Ported from gentropy `method/pleiotropy_prior.py` and `dataset/l2g_features/pleiotropy_prior.py`
(branch `feat/l2g-enriched-biosample-coloc`), after PoPS (Weeks et al. 2023, Nat Genet 55:1267):

1. Background: protein-coding genes with a TSS. Covariates: log gene length, log number of
   protein-coding TSSs within `NEIGHBOURING_TSS_WINDOW`, and one coverage flag per source. Genes
   in the MHC and on X, Y and MT are scored but kept out of every fit.
2. Gene features: membership of GO terms, Reactome pathways, PPI hubs and mouse phenotypes with
   `MIN_TERM_SIZE`-`MAX_TERM_SIZE` background genes; expression level and within-source
   specificity per context; gnomAD constraint; DepMap essentiality.
3. Nearest gene of a GWAS credible set: the protein-coding candidate whose TSS is closest to the
   lead variant, within `NEAREST_GENE_WINDOW`; ties keep every gene.
4. `predictedPleiotropyPrior`: kernel ridge regression of `log(1 + diseases the gene is nearest
   for)` on the standardised features, one chromosome held out at a time.
5. `approxPops`: for each disease with `APPROX_POPS_MIN_GENES` nearest genes, ridge regression of
   its 0/1 nearest-gene labels on the top principal components of the block-weighted features,
   scored leave-one-out, z-scored and clipped; a disease is kept when the lower bound of its AUC
   is above 0.5. A credible set takes the maximum over its study's diseases.

Only protein-coding candidates are scored; `<feature>Neighbourhood` is the feature min-max scaled
over them within the credible set.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl
import scipy.linalg
import scipy.sparse
import scipy.stats
from loguru import logger

from pts.schemas.dataset.conform import without_enums
from pts.transformers.l2g.feature_matrix.inputs import KEYS
from pts.transformers.utils.dataset import scan_dataset

NEAREST_GENE_WINDOW = 500_000
NEIGHBOURING_TSS_WINDOW = 500_000
MHC = ('6', 25_726_063, 33_400_556)
UNFITTED_CHROMOSOMES = ('X', 'Y', 'MT')
MIN_TERM_SIZE = 10
MAX_TERM_SIZE = 2_000
#: Smallest interaction score kept per source; other sources are left out.
PPI_MIN_SCORE = {'string': 0.7, 'intact': 0.5}
EXPRESSION_SOURCES = ('gtex', 'tabula_sapiens', 'dice', 'pride')
#: gnomAD metrics as (constraint type, field), with the cap of the observed/expected ratios.
CONSTRAINT_CAPS: dict[tuple[str, str], float | None] = {
    ('lof', 'oeUpper'): 2.0,
    ('mis', 'oe'): 2.0,
    ('mis', 'score'): None,
    ('syn', 'score'): None,
}
APPROX_POPS_MIN_GENES = 50
APPROX_POPS_COMPONENTS = 100
LAMBDA_GRID = np.logspace(-2, 10, 25)
#: Feature columns made dense at a time when the kernel is built.
CHUNK_SIZE = 500

FEATURES = (
    'predictedPleiotropyPrior',
    'predictedPleiotropyPriorNeighbourhood',
    'approxPops',
    'approxPopsNeighbourhood',
)


@dataclass
class GeneData:
    """Background genes and their features; rows follow `genes`."""

    genes: pl.DataFrame
    """`geneId`, `chromosome` and `fitted`, sorted by `geneId`."""
    matrix: scipy.sparse.csc_array
    """Genes x features, not standardised."""
    columns: pl.DataFrame
    """`block` and `term` of every feature column."""
    covariates: np.ndarray
    """Genes x covariates, without intercept."""


# --- linear algebra ---


def column_moments(matrix: scipy.sparse.csc_array, rows: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Mean and population standard deviation of every column over `rows` (default all)."""
    means, sds = [], []
    for low in range(0, matrix.shape[1], CHUNK_SIZE):
        chunk = matrix[:, low : low + CHUNK_SIZE].toarray()
        if rows is not None:
            chunk = chunk[rows]
        means.append(chunk.mean(axis=0))
        sds.append(chunk.std(axis=0))
    return np.concatenate(means), np.concatenate(sds)


def non_constant(mean: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """Which columns vary; the tolerance keeps a repeated float such as 0.1 out."""
    return sd > 1e-12 * np.maximum(1.0, np.abs(mean))


def kernel(matrix: scipy.sparse.csc_array, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Linear kernel `X X'` with `X = (matrix - mean) * scale`, in single precision.

    Columns with `scale == 0` are skipped. Built over column chunks with a symmetric rank-k
    update, so the dense `X` is never held whole.

    Raises:
        ValueError: when no column has a non-zero scale.
    """
    n = matrix.shape[0]
    total = np.zeros((n, n), order='F')
    syrk = scipy.linalg.get_blas_funcs('syrk', dtype=np.float64)
    used = 0
    for low in range(0, matrix.shape[1], CHUNK_SIZE):
        keep = np.flatnonzero(scale[low : low + CHUNK_SIZE]) + low
        if not keep.size:
            continue
        x = (matrix[:, keep].toarray() - mean[keep]) * scale[keep]
        used += keep.size
        # upper triangle of x x'; x.T is Fortran-ordered, so no copy
        total = syrk(1.0, x.T, beta=1.0, c=total, trans=1, overwrite_c=True)
    if not used:
        raise ValueError('no gene feature varies')
    block = 2_048
    for low in range(0, n, block):
        high = min(low + block, n)
        total[low:high, :low] = total[:low, low:high].T
        diagonal = total[low:high, low:high]
        total[low:high, low:high] = np.triu(diagonal) + np.triu(diagonal, 1).T
    return total.astype(np.float32)


def residualise(y: np.ndarray, covariates: np.ndarray | None) -> np.ndarray:
    """`y` (one or more columns) minus its least-squares fit on an intercept and `covariates`."""
    design = np.ones((y.shape[0], 1))
    if covariates is not None and covariates.size:
        design = np.column_stack([design, covariates])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    return y - design @ beta


def gcv(
    eigenvalues: np.ndarray,
    projected: np.ndarray,
    lambdas: np.ndarray,
    n: int | None = None,
    outside: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Generalised cross-validation of a kernel ridge fit for every penalty, `penalties x targets`.

    With `w_i = s_i / (s_i + lambda)` and `u = U'r`:
    `GCV = n (outside + sum_i (1 - w_i)^2 u_i^2) / (n - sum_i w_i)^2`, where `outside` is the
    squared norm of `r` outside the components (0 for a full eigendecomposition).
    """
    n = eigenvalues.shape[0] if n is None else n
    # rounding leaves tiny negative eigenvalues on a rank-deficient kernel
    s = np.clip(eigenvalues, 0.0, None)[None, :]
    kept = s / (s + lambdas[:, None])
    rss = outside + ((1 - kept) ** 2) @ projected**2
    dof = kept.sum(axis=1)
    if projected.ndim > 1:
        dof = dof[:, None]
    return n * rss / (n - dof) ** 2


def choose_penalty(kernel_fit: np.ndarray, y: np.ndarray, covariates: np.ndarray | None, lambdas: np.ndarray) -> float:
    """Penalty minimising GCV over the fitted genes, from one eigendecomposition of their kernel (overwritten)."""
    if lambdas.size == 1:
        return float(lambdas[0])
    target = residualise(y, covariates)
    # `kernel_fit` is overwritten
    eigenvalues, eigenvectors = scipy.linalg.eigh(
        np.asarray(kernel_fit, dtype=np.float32), overwrite_a=True, check_finite=False, driver='evd'
    )
    projected = (eigenvectors.T @ target.astype(np.float32)).astype(np.float64)
    best = int(np.argmin(gcv(eigenvalues.astype(np.float64), projected, lambdas)))
    if best in {0, lambdas.size - 1}:
        logger.warning(f'ridge penalty {lambdas[best]:.3g} is at the edge of the grid')
    return float(lambdas[best])


def loco_kernel_ridge(
    kernel_all: np.ndarray,
    y: np.ndarray,
    chromosomes: np.ndarray,
    covariates: np.ndarray | None,
    fitted: np.ndarray,
    lambdas: np.ndarray = LAMBDA_GRID,
) -> tuple[np.ndarray, float]:
    """Score every gene with a kernel ridge regression fitted without its chromosome.

    For chromosome `k`, the training genes `T` are the fitted genes on other chromosomes:
    `r_T` is `y_T` with the covariates projected out within the fold, `a = (K_TT + lambda I)^-1 r_T`
    and a gene `g` on `k` scores `K_gT a`. One penalty, chosen by GCV over all fitted genes,
    serves every fold. Genes outside `fitted` are scored but never trained on.

    Returns:
        The score of every gene and the penalty.
    """
    sorted_lambdas = np.sort(np.asarray(lambdas, dtype=np.float64))
    penalty = choose_penalty(
        kernel_all[np.ix_(fitted, fitted)],
        y[fitted],
        None if covariates is None else covariates[fitted],
        sorted_lambdas,
    )
    scores = np.zeros(y.shape[0])
    for chromosome in np.unique(chromosomes):
        held_out = chromosomes == chromosome
        train = ~held_out & fitted
        if not train.any():
            continue
        r_train = residualise(y[train], None if covariates is None else covariates[train])
        # double precision: a small penalty on a rank-deficient kernel is too ill-conditioned for single
        system = kernel_all[np.ix_(train, train)].astype(np.float64)
        system[np.diag_indices_from(system)] += penalty
        factor = scipy.linalg.cho_factor(system, lower=True, overwrite_a=True, check_finite=False)
        weights = scipy.linalg.cho_solve(factor, r_train, check_finite=False)
        scores[held_out] = kernel_all[np.ix_(held_out, train)] @ weights
    return scores, penalty


def top_components(kernel_fit: np.ndarray, n_components: int) -> tuple[np.ndarray, np.ndarray]:
    """Leading eigenvalues and eigenvectors of a kernel, largest first, in double precision."""
    n = kernel_fit.shape[0]
    n_components = min(n_components, n)
    eigenvalues, eigenvectors = scipy.linalg.eigh(
        np.array(kernel_fit, dtype=np.float32),
        overwrite_a=True,
        check_finite=False,
        subset_by_index=[n - n_components, n - 1],
        driver='evr',
    )
    order = np.argsort(eigenvalues)[::-1]
    return np.clip(eigenvalues[order].astype(np.float64), 0.0, None), eigenvectors[:, order].astype(np.float64)


def auc_with_lower_bound(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """AUC of every column of `scores` against its 0/1 `labels`, and `AUC - 1.96 SE` (Hanley-McNeil).

    NaN for a column without both labels.
    """
    ranks = scipy.stats.rankdata(scores, axis=0)
    n_pos = labels.sum(axis=0)
    n_neg = labels.shape[0] - n_pos
    with np.errstate(divide='ignore', invalid='ignore'):
        auc = ((ranks * labels).sum(axis=0) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
        q1 = auc / (2 - auc)
        q2 = 2 * auc**2 / (1 + auc)
        variance = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc**2) + (n_neg - 1) * (q2 - auc**2)) / (n_pos * n_neg)
        return auc, auc - 1.96 * np.sqrt(variance)


def approx_pops(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    labels: np.ndarray,
    covariates: np.ndarray | None,
    held_out_kernel: np.ndarray,
    lambdas: np.ndarray = LAMBDA_GRID,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ridge regression of every disease's labels on the top components, scored leave-one-out.

    With `r` the labels with the covariates projected out, `u = U'r` and `w = s / (s + lambda)`:
    `fitted = U diag(w) u`, leverage `h_g = sum_i w_i U_gi^2` and `loo_g = (fitted_g - h_g r_g) /
    (1 - h_g)`. `lambda` minimises GCV per disease. A held-out gene `h` scores
    `K_hT U diag(1 / (s + lambda)) u`. Diseases whose LOO AUC lower bound is above 0.5 are kept;
    their scores are z-scored over the fitted genes and clipped to `sqrt(2 ln n)`.

    Args:
        eigenvalues: top eigenvalues `s` of the fitted genes' kernel.
        eigenvectors: fitted genes x components, `U`.
        labels: fitted genes x diseases, 0/1.
        covariates: fitted genes x covariates, without intercept.
        held_out_kernel: held-out genes x fitted genes kernel rows.
        lambdas: penalties searched.

    Returns:
        Fitted-gene scores and held-out-gene scores of the kept diseases, and the kept mask.
    """
    grid = np.sort(np.asarray(lambdas, dtype=np.float64))
    n = labels.shape[0]
    s = np.clip(eigenvalues, 0.0, None)
    residuals = residualise(labels, covariates)
    projected = eigenvectors.T @ residuals
    outside = (residuals**2).sum(axis=0) - (projected**2).sum(axis=0)
    penalty = grid[gcv(s, projected, grid, n=n, outside=outside).argmin(axis=0)][None, :]
    kept_fraction = s[:, None] / (s[:, None] + penalty)
    leverage = eigenvectors**2 @ kept_fraction
    loo = (eigenvectors @ (kept_fraction * projected) - leverage * residuals) / (1 - leverage)
    _, lower = auc_with_lower_bound(loo, labels)
    mean, sd = loo.mean(axis=0), loo.std(axis=0)
    kept = (lower > 0.5) & non_constant(mean, sd)
    cap = np.sqrt(2 * np.log(n))
    scores = np.clip((loo[:, kept] - mean[kept]) / sd[kept], -cap, cap)
    coefficients = eigenvectors @ (projected[:, kept] / (s[:, None] + penalty[:, kept]))
    held_out = np.clip(
        (held_out_kernel.astype(np.float64) @ coefficients - mean[kept]) / sd[kept],
        -cap,
        cap,
    )
    return scores, held_out, kept


# --- gene data ---


def background(genes: pl.DataFrame) -> pl.DataFrame:
    """Protein-coding genes with a TSS, with their positional covariates.

    Returns:
        `geneId`, `chromosome`, `logGeneLength`, `logNeighbouringGenes` (protein-coding TSSs within
        `NEIGHBOURING_TSS_WINDOW`, the gene's own included) and `fitted` (False in the MHC and on
        `UNFITTED_CHROMOSOMES`), sorted by `geneId`.
    """
    coding = genes.filter(pl.col('isProteinCoding') & pl.col('tss').is_not_null()).sort('geneId')
    tss = coding['tss'].to_numpy()
    neighbours = np.zeros(coding.height, dtype=np.int64)
    for rows in coding.with_row_index().group_by('chromosome').agg('index')['index']:
        rows = rows.to_numpy()
        ordered = np.sort(tss[rows])
        neighbours[rows] = np.searchsorted(ordered, tss[rows] + NEIGHBOURING_TSS_WINDOW, side='right') - (
            np.searchsorted(ordered, tss[rows] - NEIGHBOURING_TSS_WINDOW, side='left')
        )
    mhc_chromosome, mhc_start, mhc_end = MHC
    in_mhc = (pl.col('chromosome') == mhc_chromosome) & pl.col('tss').is_between(mhc_start, mhc_end)
    return coding.with_columns(pl.Series('neighbours', neighbours)).select(
        'geneId',
        'chromosome',
        (pl.col('end') - pl.col('start')).abs().cast(pl.Float64).log1p().alias('logGeneLength'),
        pl.col('neighbours').cast(pl.Float64).log1p().alias('logNeighbouringGenes'),
        ~(in_mhc | pl.col('chromosome').is_in(UNFITTED_CHROMOSOMES)).alias('fitted'),
    )


def memberships(ids: pl.LazyFrame, source: dict[str, str]) -> pl.LazyFrame:
    """Background genes in GO terms (any aspect, as annotated), Reactome pathways, PPI hubs and mouse phenotypes.

    A PPI hub's members are its first-degree neighbours in the high-confidence network.

    Returns:
        Distinct `geneId`, `block` and `term`.
    """
    target = without_enums(scan_dataset(source['target']).select('id', 'go', 'pathways'))
    go = target.select(
        pl.col('id').alias('geneId'),
        pl.lit('go').alias('block'),
        pl.col('go').list.eval(pl.element().struct.field('id')).alias('term'),
    ).explode('term')
    reactome = target.select(
        pl.col('id').alias('geneId'),
        pl.lit('reactome').alias('block'),
        pl.col('pathways').list.eval(pl.element().struct.field('pathwayId')).alias('term'),
    ).explode('term')
    database, score = pl.col('sourceDatabase'), pl.col('scoring')
    kept = pl.lit(False)
    for name, threshold in PPI_MIN_SCORE.items():
        kept |= (database == name) & (score >= threshold)
    edges = (
        without_enums(scan_dataset(source['interaction']).select('sourceDatabase', 'targetA', 'targetB', 'scoring'))
        .filter(kept & (pl.col('targetA') != pl.col('targetB')))
        .select('targetA', 'targetB')
    )
    ppi = (
        pl
        .concat([
            edges.select(pl.col('targetA').alias('term'), pl.col('targetB').alias('geneId')),
            edges.select(pl.col('targetB').alias('term'), pl.col('targetA').alias('geneId')),
        ])
        .join(ids.select(pl.col('geneId').alias('term')), on='term', how='semi')
        .select('geneId', pl.lit('ppi').alias('block'), 'term')
    )
    mouse = scan_dataset(source['mouse_phenotype']).select(
        pl.col('targetFromSourceId').alias('geneId'),
        pl.lit('mouse_phenotype').alias('block'),
        pl.col('modelPhenotypeId').alias('term'),
    )
    return pl.concat([go, reactome, ppi, mouse]).join(ids, on='geneId', how='semi').drop_nulls('term').unique()


def expression(ids: pl.LazyFrame, path: str) -> pl.LazyFrame:
    """Expression level and within-source specificity of every background gene in every context.

    A context is a tissue|cell type pair. The level is `log(1 + max(median, 0))`, averaged over
    repeated measurements; rows without a median are left out. The specificity is the level
    z-scored over the gene's contexts in the same source, 0 when they do not vary.

    Returns:
        `geneId`, `block` (`<source>:level` or `<source>:specificity`), `term` and `value`.
    """
    source = pl.col('datasourceId').str.to_lowercase()
    levels = (
        without_enums(
            scan_dataset(path).select('targetId', 'datasourceId', 'tissueBiosampleId', 'celltypeBiosampleId', 'median')
        )
        .filter(source.is_in(EXPRESSION_SOURCES) & pl.col('median').is_not_null())
        .select(
            pl.col('targetId').alias('geneId'),
            source.alias('source'),
            pl.concat_str(
                pl.col('tissueBiosampleId').fill_null(''), pl.col('celltypeBiosampleId').fill_null(''), separator='|'
            ).alias('term'),
            pl.col('median').cast(pl.Float64).clip(lower_bound=0.0).log1p().alias('level'),
        )
        .join(ids, on='geneId', how='semi')
        .group_by('geneId', 'source', 'term')
        .agg(pl.col('level').mean())
    )
    gene_source = ['geneId', 'source']
    sd = pl.col('level').std(ddof=0).over(gene_source)
    specificity = pl.when(sd > 0).then((pl.col('level') - pl.col('level').mean().over(gene_source)) / sd).otherwise(0.0)
    return pl.concat([
        levels.select('geneId', (pl.col('source') + ':level').alias('block'), 'term', pl.col('level').alias('value')),
        levels.select('geneId', (pl.col('source') + ':specificity').alias('block'), 'term', specificity.alias('value')),
    ])


def constraint(ids: pl.LazyFrame, path: str) -> pl.LazyFrame:
    """The gnomAD constraint of every background gene; ratios capped, missing values set to the mean.

    Returns:
        `geneId`, `block`, `term`, `value` and `observed` (False where the mean was filled in).
    """
    rows = (
        without_enums(scan_dataset(path).select('id', 'constraint'))
        .select(pl.col('id').alias('geneId'), 'constraint')
        .join(ids, on='geneId', how='semi')
        .explode('constraint')
        .unnest('constraint')
    )
    observed = []
    for (constraint_type, field), cap in CONSTRAINT_CAPS.items():
        value = pl.col(field).cast(pl.Float64)
        observed.append(
            rows.filter(pl.col('constraintType') == constraint_type).select(
                'geneId',
                pl.lit(f'{constraint_type}:{field}').alias('term'),
                (value if cap is None else value.clip(upper_bound=cap)).alias('value'),
            )
        )
    terms = pl.LazyFrame({'term': [f'{kind}:{field}' for kind, field in CONSTRAINT_CAPS]})
    means = pl.concat(observed).group_by('geneId', 'term').agg(pl.col('value').mean())
    return (
        ids
        .join(terms, how='cross')
        .join(means, on=['geneId', 'term'], how='left')
        .select(
            'geneId',
            pl.lit('constraint').alias('block'),
            'term',
            pl.col('value').fill_null(pl.col('value').mean().over('term')),
            pl.col('value').is_not_null().alias('observed'),
        )
    )


def gene_data(genes: pl.DataFrame, source: dict[str, str]) -> GeneData:
    """Background genes, their sparse feature matrix and their covariates.

    Coverage flags mark the genes with any annotation in a source, before the term-size filter;
    for constraint, a LOEUF.
    """
    genes = background(genes)
    ids = genes.lazy().select('geneId')
    members = memberships(ids, source).collect()
    levels = expression(ids, source['baseline_expression']).collect()
    gnomad = constraint(ids, source['target']).collect()
    essential = (
        scan_dataset(source['target_essentiality'])
        .select(
            pl.col('targetId').alias('geneId'),
            pl.lit('essentiality').alias('block'),
            pl.lit('isEssential').alias('term'),
            pl.col('isEssential').cast(pl.Float64).alias('value'),
        )
        .join(ids, on='geneId', how='semi')
        .drop_nulls('value')
        .collect()
    )
    binary = members.filter(pl.len().over('block', 'term').is_between(MIN_TERM_SIZE, MAX_TERM_SIZE)).with_columns(
        pl.lit(1.0).alias('value')
    )
    features = pl.concat([binary, levels, gnomad.drop('observed'), essential]).drop_nulls('value')
    columns = features.select('block', 'term').unique().sort('block', 'term').with_row_index('column')
    entries = features.join(genes.select('geneId').with_row_index('row'), on='geneId').join(
        columns, on=['block', 'term']
    )
    matrix = scipy.sparse.csc_array(
        (entries['value'].to_numpy(), (entries['row'].to_numpy(), entries['column'].to_numpy())),
        shape=(genes.height, columns.height),
    )

    coverage = pl.concat([
        members.select('geneId', pl.col('block').alias('source')),
        levels.select('geneId', pl.col('block').str.split(':').list.first().alias('source')),
        gnomad.filter(pl.col('observed') & (pl.col('term') == 'lof:oeUpper')).select(
            'geneId', pl.lit('constraint').alias('source')
        ),
        essential.select('geneId', pl.lit('essentiality').alias('source')),
    ]).unique()
    sources = sorted(coverage['source'].unique().to_list())
    flags = [
        genes['geneId'].is_in(coverage.filter(pl.col('source') == name)['geneId'].implode()).cast(pl.Float64)
        for name in sources
    ]
    covariates = np.column_stack([
        genes['logGeneLength'].to_numpy(),
        genes['logNeighbouringGenes'].to_numpy(),
        *(flag.to_numpy() for flag in flags),
    ])
    logger.info(
        f'gene priors: {genes.height} genes ({(~genes["fitted"]).sum()} out of the fits), '
        f'{columns.height} features, coverage flags {sources}'
    )
    return GeneData(
        genes=genes.select('geneId', 'chromosome', 'fitted'),
        matrix=matrix,
        columns=columns.select('block', 'term'),
        covariates=covariates,
    )


# --- fits ---


def study_diseases(study_path: str) -> pl.DataFrame:
    """`studyId` and `diseaseId`, one row per disease a study is mapped to."""
    return (
        scan_dataset(study_path)
        .select('studyId', pl.col('diseaseIds').alias('diseaseId'))
        .explode('diseaseId')
        .drop_nulls()
        .unique()
        .collect()
    )


def nearest_gene_diseases(candidates: pl.DataFrame, loci: pl.DataFrame, diseases: pl.DataFrame) -> pl.DataFrame:
    """Distinct `geneId` and `diseaseId`: the diseases of the GWAS credible sets each gene is nearest to.

    The nearest gene is the protein-coding candidate with the smallest lead-to-TSS distance, within
    `NEAREST_GENE_WINDOW`; ties keep every gene.
    """
    distance = (pl.col('tss') - pl.col('leadPosition')).abs()
    nearest = (
        candidates
        .filter(pl.col('isProteinCoding'))
        .join(
            loci.filter(pl.col('studyType') == 'gwas').select('credibleSetId', 'studyId', 'leadPosition'),
            on='credibleSetId',
        )
        .with_columns(distance.alias('distance'))
        .filter(pl.col('distance') <= NEAREST_GENE_WINDOW)
        .filter(pl.col('distance') == pl.col('distance').min().over('credibleSetId'))
    )
    return nearest.join(diseases, on='studyId').select('geneId', 'diseaseId').unique()


def fit_prior(data: GeneData, pairs: pl.DataFrame) -> pl.DataFrame:
    """`geneId` and `predictedPleiotropyPrior` for every background gene."""
    counts = pairs.group_by('geneId').agg(pl.len().alias('count'))
    target = data.genes.join(counts, on='geneId', how='left', maintain_order='left')['count'].fill_null(0).to_numpy()
    mean, sd = column_moments(data.matrix)
    scale = np.where(non_constant(mean, sd), 1 / np.where(sd > 0, sd, 1.0), 0.0)
    fitted = data.genes['fitted'].to_numpy()
    scores, penalty = loco_kernel_ridge(
        kernel(data.matrix, mean, scale),
        np.log1p(target.astype(np.float64)),
        data.genes['chromosome'].to_numpy(),
        data.covariates,
        fitted,
    )
    logger.info(
        f'predictedPleiotropyPrior: {int(non_constant(mean, sd).sum())} varying features, '
        f'{int((target > 0).sum())} genes nearest to a disease, lambda {penalty:.3g}'
    )
    return data.genes.select('geneId', pl.Series('predictedPleiotropyPrior', scores))


@dataclass
class ApproxPopsScores:
    """approxPops scores of the background genes for the kept diseases."""

    genes: pl.DataFrame
    """`geneId` and `row` in `scores`."""
    diseases: pl.DataFrame
    """`diseaseId` and `column` in `scores`."""
    scores: np.ndarray
    """Genes x kept diseases."""


def fit_approx_pops(data: GeneData, pairs: pl.DataFrame) -> ApproxPopsScores:
    """The approxPops score of every background gene for every kept disease.

    Features are standardised over the fitted genes and each weighted by `1 / sqrt(block size)`,
    so every block carries the same variance. No disease when none is kept.
    """
    fitted = data.genes['fitted'].to_numpy()
    # fitted genes first, so the kernel splits into contiguous blocks
    order = np.argsort(~fitted, kind='stable')
    n_fit = int(fitted.sum())
    gene_index = pl.DataFrame({'geneId': data.genes['geneId'].to_numpy()[order], 'row': np.arange(order.size)})
    none = ApproxPopsScores(
        gene_index,
        pl.DataFrame(schema={'diseaseId': pl.String, 'column': pl.Int64}),
        np.zeros((order.size, 0)),
    )
    pairs = pairs.join(gene_index.filter(pl.col('row') < n_fit), on='geneId')
    sizes = pairs.group_by('diseaseId').agg(pl.len().alias('size'))
    diseases = np.sort(sizes.filter(pl.col('size') >= APPROX_POPS_MIN_GENES)['diseaseId'].to_numpy())
    if not diseases.size:
        logger.warning(f'approxPops: no disease has {APPROX_POPS_MIN_GENES} nearest genes')
        return none
    pairs = pairs.filter(pl.col('diseaseId').is_in(diseases.tolist()))
    labels = np.zeros((n_fit, diseases.size))
    labels[pairs['row'].to_numpy(), np.searchsorted(diseases, pairs['diseaseId'].to_numpy())] = 1.0

    matrix = scipy.sparse.csc_array(data.matrix[order, :])
    mean, sd = column_moments(matrix, np.arange(order.size) < n_fit)
    varying = non_constant(mean, sd)
    column_blocks = data.columns['block'].to_numpy()
    blocks, counts = np.unique(column_blocks[varying], return_counts=True)
    block_size = dict(zip(blocks.tolist(), counts.tolist(), strict=True))
    weights = np.array([block_size.get(block, 1) for block in column_blocks], dtype=np.float64) ** -0.5
    scale = np.where(varying, weights / np.where(sd > 0, sd, 1.0), 0.0)
    gram = kernel(matrix, mean, scale)
    eigenvalues, eigenvectors = top_components(gram[:n_fit, :n_fit], APPROX_POPS_COMPONENTS)
    scores, held_out, kept = approx_pops(
        eigenvalues, eigenvectors, labels, data.covariates[order][:n_fit], gram[n_fit:, :n_fit]
    )
    del gram
    logger.info(
        f'approxPops: {int(varying.sum())} varying features in {blocks.size} blocks, {eigenvalues.size} components; '
        f'{int(kept.sum())} of {diseases.size} diseases kept'
    )
    return ApproxPopsScores(
        gene_index,
        pl.DataFrame({'diseaseId': diseases[kept].astype(str), 'column': np.arange(int(kept.sum()))}),
        np.vstack([scores, held_out]),
    )


# --- features ---


def min_max(value: str) -> pl.Expr:
    """`value` min-max scaled within the credible set; 1 where every row has the same value."""
    low, high = pl.col(value).min().over('credibleSetId'), pl.col(value).max().over('credibleSetId')
    return pl.when(high > low).then((pl.col(value) - low) / (high - low)).otherwise(1.0).alias(f'{value}Neighbourhood')


def prior_features(
    candidates: pl.DataFrame,
    loci: pl.DataFrame,
    genes: pl.DataFrame,
    source: dict[str, str],
) -> pl.DataFrame:
    """The predicted pleiotropy prior and approxPops features for every candidate.

    A protein-coding candidate without a prior takes the mean prior of the background genes, and
    one without an approxPops score for any of the study's kept diseases takes 0. Credible sets
    whose study has no kept disease, and non-protein-coding candidates, get 0 for both approxPops
    features; non-protein-coding candidates get 0 for every feature.

    Args:
        candidates: as returned by `candidates.candidates`.
        loci: as returned by `inputs.credible_sets`.
        genes: as returned by `inputs.genes`.
        source: keys `target`, `study`, `interaction`, `mouse_phenotype`, `baseline_expression`
            and `target_essentiality`.

    Returns:
        `credibleSetId`, `geneId` and the four features as `Float64`, one row per candidate.
    """
    data = gene_data(genes, source)
    diseases = study_diseases(source['study'])
    pairs = nearest_gene_diseases(candidates, loci, diseases)
    prior = fit_prior(data, pairs)
    approx = fit_approx_pops(data, pairs)

    coding = candidates.filter(pl.col('isProteinCoding')).select(KEYS)
    average = prior['predictedPleiotropyPrior'].mean()
    prior_rows = (
        coding
        .join(prior, on='geneId', how='left')
        .with_columns(pl.col('predictedPleiotropyPrior').fill_null(average))
        .with_columns(min_max('predictedPleiotropyPrior'))
    )
    # a credible set's kept diseases, with each gene's row in the score matrix
    triples = (
        coding
        .join(loci.select('credibleSetId', 'studyId'), on='credibleSetId')
        .join(diseases.join(approx.diseases, on='diseaseId'), on='studyId')
        .join(approx.genes, on='geneId', how='left')
    )
    found = triples['row'].is_not_null().to_numpy()
    values = np.full(triples.height, np.nan)
    values[found] = approx.scores[
        triples['row'].to_numpy()[found].astype(np.int64), triples['column'].to_numpy()[found].astype(np.int64)
    ]
    approx_rows = (
        triples
        .select(*KEYS, pl.Series('approxPops', values).fill_nan(None))
        .group_by(KEYS)
        .agg(pl.col('approxPops').max().fill_null(0.0))
        .with_columns(min_max('approxPops'))
    )
    return (
        candidates
        .select(KEYS)
        .join(prior_rows, on=KEYS, how='left', maintain_order='left')
        .join(approx_rows, on=KEYS, how='left', maintain_order='left')
        .select(*KEYS, *(pl.col(name).cast(pl.Float64).fill_null(0.0) for name in FEATURES))
    )
