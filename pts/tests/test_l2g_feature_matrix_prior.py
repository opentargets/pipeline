"""Tests for the L2G gene priors: predicted pleiotropy prior and approxPops."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import scipy.sparse

from pts.transformers.l2g.feature_matrix import prior
from pts.transformers.l2g.feature_matrix.candidates import candidates
from pts.transformers.l2g.feature_matrix.inputs import genes as read_genes


def _standardised(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(axis=0)) / x.std(axis=0)


def _direct_ridge(x: np.ndarray, r: np.ndarray, penalty: float) -> np.ndarray:
    """Primal ridge coefficients without intercept."""
    return np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ r)


def test_kernel_matches_standardised_features(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prior, 'CHUNK_SIZE', 3)
    rng = np.random.default_rng(0)
    dense = np.column_stack([rng.normal(size=(20, 7)), np.full(20, 0.1), rng.integers(0, 2, size=20)])
    matrix = scipy.sparse.csc_array(dense)
    mean, sd = prior.column_moments(matrix)
    varying = prior.non_constant(mean, sd)
    assert varying.tolist() == [True] * 7 + [False, True]
    scale = np.where(varying, 1 / np.where(sd > 0, sd, 1.0), 0.0)
    x = _standardised(dense[:, varying])
    np.testing.assert_allclose(prior.kernel(matrix, mean, scale), x @ x.T, rtol=1e-5, atol=1e-4)


def test_penalty_minimises_direct_gcv() -> None:
    rng = np.random.default_rng(1)
    x = _standardised(rng.normal(size=(40, 6)))
    covariates = rng.normal(size=(40, 2))
    y = x @ rng.normal(size=6) + rng.normal(size=40)
    k = x @ x.T
    r = prior.residualise(y, covariates)
    direct = []
    for penalty in prior.LAMBDA_GRID:
        hat = k @ np.linalg.inv(k + penalty * np.eye(40))
        direct.append(40 * np.sum((r - hat @ r) ** 2) / (40 - np.trace(hat)) ** 2)
    expected = prior.LAMBDA_GRID[int(np.argmin(direct))]
    assert prior.choose_penalty(k.copy(), y, covariates, prior.LAMBDA_GRID) == pytest.approx(expected)


def _loco_case() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(2)
    x = _standardised(rng.normal(size=(30, 5)))
    y = x @ rng.normal(size=5) + rng.normal(size=30)
    chromosomes = np.repeat(np.array(['1', '2', '3']), 10)
    covariates = rng.normal(size=(30, 2))
    return x, y, chromosomes, covariates, np.ones(30, dtype=bool)


def test_loco_matches_direct_ridge() -> None:
    x, y, chromosomes, covariates, fitted = _loco_case()
    fitted[[0, 15]] = False
    scores, penalty = prior.loco_kernel_ridge(
        (x @ x.T).astype(np.float32), y, chromosomes, covariates, fitted, np.array([2.0])
    )
    assert penalty == 2.0
    for chromosome in ('1', '2', '3'):
        held_out = chromosomes == chromosome
        train = ~held_out & fitted
        beta = _direct_ridge(x[train], prior.residualise(y[train], covariates[train]), 2.0)
        np.testing.assert_allclose(scores[held_out], x[held_out] @ beta, rtol=1e-4, atol=1e-4)


def test_loco_ignores_the_held_out_chromosome_and_unfitted_genes() -> None:
    x, y, chromosomes, covariates, fitted = _loco_case()
    fitted[[0, 15]] = False
    k = (x @ x.T).astype(np.float32)
    grid = np.array([1.0])
    base, _ = prior.loco_kernel_ridge(k, y, chromosomes, covariates, fitted, grid)

    on_one = y.copy()
    on_one[chromosomes == '1'] += 10.0
    moved, _ = prior.loco_kernel_ridge(k, on_one, chromosomes, covariates, fitted, grid)
    np.testing.assert_allclose(moved[chromosomes == '1'], base[chromosomes == '1'])
    assert not np.allclose(moved[chromosomes != '1'], base[chromosomes != '1'])

    unfitted = y.copy()
    unfitted[[0, 15]] += 10.0
    moved, _ = prior.loco_kernel_ridge(k, unfitted, chromosomes, covariates, fitted, grid)
    np.testing.assert_allclose(moved, base)
    assert np.all(base[[0, 15]] != 0)


def test_mhc_and_sex_chromosomes_are_out_of_the_fit() -> None:
    _, mhc_start, mhc_end = prior.MHC
    genes = pl.DataFrame(
        [
            ('gA', '1', 1_000, 2_000, 1_000, True),
            ('gMhcStart', '6', mhc_start, mhc_start + 10, mhc_start, True),
            ('gMhcEnd', '6', mhc_end - 10, mhc_end, mhc_end, True),
            ('gPastMhc', '6', mhc_end + 1, mhc_end + 10, mhc_end + 1, True),
            ('gX', 'X', 1_000, 2_000, 1_000, True),
            ('gY', 'Y', 1_000, 2_000, 1_000, True),
            ('gMt', 'MT', 1_000, 2_000, 1_000, True),
            ('gRna', '1', 3_000, 4_000, 3_000, False),
            ('gNoTss', '1', 5_000, 6_000, None, True),
        ],
        schema=['geneId', 'chromosome', 'start', 'end', 'tss', 'isProteinCoding'],
        orient='row',
    )
    fitted = dict(prior.background(genes).select('geneId', 'fitted').iter_rows())
    assert fitted == {
        'gA': True,
        'gMhcStart': False,
        'gMhcEnd': False,
        'gPastMhc': True,
        'gX': False,
        'gY': False,
        'gMt': False,
    }


def test_neighbouring_genes_count_protein_coding_tss_in_window() -> None:
    w = prior.NEIGHBOURING_TSS_WINDOW
    genes = pl.DataFrame(
        [
            ('g1', '1', 0, 10, 0, True),
            ('g2', '1', w, w + 10, w, True),
            ('g3', '1', w + 1, w + 11, w + 1, True),
            ('g4', '1', 1, 11, 1, False),
            ('g5', '2', 0, 10, 0, True),
        ],
        schema=['geneId', 'chromosome', 'start', 'end', 'tss', 'isProteinCoding'],
        orient='row',
    )
    counts = prior.background(genes).select('geneId', pl.col('logNeighbouringGenes').exp() - 1)
    assert dict(counts.iter_rows()) == pytest.approx({'g1': 2, 'g2': 3, 'g3': 2, 'g5': 1})


def test_auc_matches_pair_counting() -> None:
    rng = np.random.default_rng(3)
    scores = rng.normal(size=(25, 2))
    scores[3, 0] = scores[4, 0]
    labels = (rng.random((25, 2)) < 0.4).astype(float)
    auc, lower = prior.auc_with_lower_bound(scores, labels)
    for column in range(2):
        positive = scores[labels[:, column] == 1, column]
        negative = scores[labels[:, column] == 0, column]
        pairs = (positive[:, None] > negative[None, :]) + 0.5 * (positive[:, None] == negative[None, :])
        assert auc[column] == pytest.approx(pairs.mean())
    assert np.all(lower < auc)


def test_approx_pops_matches_leave_one_out_and_filters_diseases() -> None:
    rng = np.random.default_rng(4)
    n = 200
    x = _standardised(rng.normal(size=(n, 5)))
    eigenvalues, eigenvectors = prior.top_components(x @ x.T, 5)
    predictable = (x[:, 0] > np.quantile(x[:, 0], 0.8)).astype(float)
    noise = np.zeros(n)
    noise[rng.choice(n, 40, replace=False)] = 1.0
    labels = np.column_stack([predictable, noise])
    held_out_kernel = np.zeros((0, n), dtype=np.float32)
    scores, held_out, kept = prior.approx_pops(
        eigenvalues, eigenvectors, labels, None, held_out_kernel, np.array([1.0])
    )
    assert kept.tolist() == [True, False]
    assert held_out.shape == (0, 1)

    # leave-one-out by refitting: ridge on the component scores without gene g
    components = eigenvectors * np.sqrt(eigenvalues)
    r = prior.residualise(predictable, None)
    loo = np.array([components[g] @ _direct_ridge(np.delete(components, g, 0), np.delete(r, g), 1.0) for g in range(n)])
    cap = np.sqrt(2 * np.log(n))
    np.testing.assert_allclose(scores[:, 0], np.clip(_standardised(loo), -cap, cap), atol=1e-6)


def test_approx_pops_scores_held_out_genes_like_fitted_ones() -> None:
    rng = np.random.default_rng(5)
    x = _standardised(rng.normal(size=(120, 4)))
    k = x @ x.T
    labels = (x[:, 0] > 0.8).astype(float)[:100, None]
    eigenvalues, eigenvectors = prior.top_components(k[:100, :100], 4)
    scores, held_out, kept = prior.approx_pops(eigenvalues, eigenvectors, labels, None, k[100:, :100], np.array([0.5]))
    assert kept.tolist() == [True]
    # a held-out gene scores the full-data ridge prediction, on the fitted genes' z scale
    components = eigenvectors * np.sqrt(eigenvalues)
    beta = _direct_ridge(components, prior.residualise(labels[:, 0], None), 0.5)
    r = prior.residualise(labels[:, 0], None)
    fitted = components @ beta
    leverage = np.sum(eigenvectors**2 * (eigenvalues / (eigenvalues + 0.5)), axis=1)
    loo = (fitted - leverage * r) / (1 - leverage)
    projection = x[100:] @ np.linalg.lstsq(x[:100], components, rcond=None)[0]
    cap = np.sqrt(2 * np.log(100))
    expected = np.clip((projection @ beta - loo.mean()) / loo.std(), -cap, cap)
    np.testing.assert_allclose(held_out[:, 0], expected, atol=1e-4)
    assert scores.shape == (100, 1)


def _gene_data(n: int, members: list[int]) -> prior.GeneData:
    rng = np.random.default_rng(6)
    dense = rng.normal(size=(n, 3))
    dense[members, 0] += 3.0
    return prior.GeneData(
        genes=pl.DataFrame({
            'geneId': [f'g{i:02d}' for i in range(n)],
            'chromosome': ['X' if i == n - 1 else str(1 + i % 3) for i in range(n)],
            'fitted': [i != n - 1 for i in range(n)],
        }),
        matrix=scipy.sparse.csc_array(dense),
        columns=pl.DataFrame({'block': ['a', 'a', 'b'], 'term': ['1', '2', '1']}),
        covariates=rng.normal(size=(n, 1)),
    )


def test_fit_approx_pops_needs_enough_fitted_nearest_genes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prior, 'APPROX_POPS_MIN_GENES', 15)
    members = list(range(15))
    data = _gene_data(60, members)
    pairs = pl.DataFrame({
        'geneId': [f'g{i:02d}' for i in members] + ['g00', 'g01', 'g59'] + [f'g{i:02d}' for i in range(20, 34)],
        'diseaseId': ['big'] * 15 + ['small'] * 3 + ['edge'] * 14,
    })
    # the unfitted gene g59 does not count towards `edge`
    pairs = pl.concat([pairs, pl.DataFrame({'geneId': ['g59'], 'diseaseId': ['edge']})])
    fit = prior.fit_approx_pops(data, pairs)
    assert fit.diseases['diseaseId'].to_list() == ['big']
    assert fit.scores.shape == (60, 1)
    rows = dict(fit.genes.iter_rows())
    member_scores = fit.scores[[rows[f'g{i:02d}'] for i in members], 0]
    assert member_scores.mean() > fit.scores[:, 0].mean()
    assert np.isfinite(fit.scores[rows['g59'], 0])

    monkeypatch.setattr(prior, 'APPROX_POPS_MIN_GENES', 16)
    assert prior.fit_approx_pops(data, pairs).scores.shape == (60, 0)


def test_min_max_within_credible_set() -> None:
    frame = pl.DataFrame({
        'credibleSetId': ['cs1', 'cs1', 'cs1', 'cs2', 'cs2', 'cs3'],
        'value': [1.0, 3.0, 2.0, -5.0, -5.0, 7.0],
    })
    scaled = frame.select(prior.min_max('value'))['valueNeighbourhood'].to_list()
    assert scaled == [0.0, 1.0, 0.5, 1.0, 1.0, 1.0]


def test_nearest_gene_diseases() -> None:
    w = prior.NEAREST_GENE_WINDOW
    cands = pl.DataFrame(
        [
            ('cs1', 'gTieA', 900, True),
            ('cs1', 'gTieB', 1_100, True),
            ('cs1', 'gRna', 1_000, False),
            ('cs1', 'gFar', 5_000, True),
            ('cs2', 'gOut', 1_000 + w + 1, True),
            ('cs3', 'gQtl', 1_000, True),
        ],
        schema=['credibleSetId', 'geneId', 'tss', 'isProteinCoding'],
        orient='row',
    )
    loci = pl.DataFrame({
        'credibleSetId': ['cs1', 'cs2', 'cs3'],
        'studyId': ['s1', 's1', 's2'],
        'studyType': ['gwas', 'gwas', 'eqtl'],
        'leadPosition': [1_000, 1_000, 1_000],
    })
    diseases = pl.DataFrame({'studyId': ['s1', 's1', 's2'], 'diseaseId': ['d1', 'd2', 'd3']})
    pairs = prior.nearest_gene_diseases(cands, loci, diseases).sort('geneId', 'diseaseId')
    assert pairs.rows() == [('gTieA', 'd1'), ('gTieA', 'd2'), ('gTieB', 'd1'), ('gTieB', 'd2')]


# --- end to end ---

GENES_PER_CHROMOSOME = 10


def _write(root: Path, name: str, frame: pl.DataFrame) -> str:
    path = root / name
    path.mkdir()
    frame.write_parquet(path / 'part-0.parquet')
    return str(path)


def _target(gene_id: str, chromosome: str, tss: int, index: int, *, biotype: str = 'protein_coding') -> dict:
    rng = np.random.default_rng(index)
    return {
        'id': gene_id,
        'biotype': biotype,
        'genomicLocation': {'chromosome': chromosome, 'start': tss, 'end': tss + 20_000, 'strand': 1},
        'tss': tss,
        'go': [{'id': 'GO:A'}] * (index % 2 == 0) + [{'id': 'GO:B'}] * (index % 3 == 1),
        'pathways': [{'pathwayId': 'R-1'}] * (index % 3 == 0),
        'constraint': (
            [
                {'constraintType': 'lof', 'score': None, 'oe': 0.5, 'oeUpper': float(rng.uniform(0.1, 3.0))},
                {
                    'constraintType': 'mis',
                    'score': float(rng.normal()),
                    'oe': float(rng.uniform(0.5, 2.5)),
                    'oeUpper': None,
                },
                {'constraintType': 'syn', 'score': float(rng.normal()), 'oe': 1.0, 'oeUpper': None},
            ]
            if index % 4
            else None
        ),
    }


@pytest.fixture
def release(tmp_path: Path) -> tuple[dict[str, str], pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Ten genes 400 kb apart on chromosomes 1-3 and X, one in the MHC, and a lncRNA.

    The even genes are in `GO:A`; on chromosomes 1-3 each is the nearest gene of two GWAS credible
    sets, of studies mapped to `EFO_1` and to `EFO_2` and `EFO_1`.
    """
    _, mhc_start, _ = prior.MHC
    rows = [
        _target(f'g{chromosome}_{i}', chromosome, (i + 1) * 400_000, index)
        for index, (chromosome, i) in enumerate(
            (chromosome, i) for chromosome in ('1', '2', '3', 'X') for i in range(GENES_PER_CHROMOSOME)
        )
    ]
    rows += [
        _target('gMhc', '6', mhc_start + 1_000, 1),
        _target('gRna', '1', 405_000, 99, biotype='lncRNA'),
    ]
    struct = pl.Struct
    target = pl.DataFrame(
        rows,
        schema_overrides={
            'go': pl.List(struct({'id': pl.String})),
            'pathways': pl.List(struct({'pathwayId': pl.String})),
            'constraint': pl.List(
                struct({'constraintType': pl.String, 'score': pl.Float64, 'oe': pl.Float64, 'oeUpper': pl.Float64})
            ),
        },
    )
    ids = [row['id'] for row in rows if row['biotype'] == 'protein_coding']
    interaction = pl.DataFrame({
        'sourceDatabase': ['string', 'string', 'intact', 'intact', 'string'],
        'targetA': ['g1_0', 'g1_0', 'g2_0', 'g2_0', 'g3_9'],
        'targetB': ['g1_1', 'g1_2', 'g2_1', 'g2_2', 'g3_8'],
        'scoring': [0.9, 0.7, 0.5, 0.6, 0.69],
    })
    mouse = pl.DataFrame({
        'targetFromSourceId': ids[::3],
        'modelPhenotypeId': ['MP:1'] * len(ids[::3]),
    })
    rng = np.random.default_rng(7)
    expression = pl.DataFrame({
        'targetId': [gene for gene in ids for _ in range(3)],
        'datasourceId': ['gtex', 'gtex', 'DICE'] * len(ids),
        'tissueBiosampleId': ['UBERON_1', 'UBERON_2', None] * len(ids),
        'celltypeBiosampleId': [None, None, 'CL_1'] * len(ids),
        'median': rng.uniform(0, 50, size=3 * len(ids)).tolist(),
    })
    essentiality = pl.DataFrame({'targetId': ids[1::3], 'isEssential': [i % 2 == 0 for i in range(len(ids[1::3]))]})

    gwas = [
        (f'cs_{gene}_{study}', study, gene, row['genomicLocation']['chromosome'], row['tss'] + 1_000)
        for row in rows
        if row['id'][:3] in {'g1_', 'g2_', 'g3_'} and int(row['id'][3:]) % 2 == 0
        for gene in (row['id'],)
        for study in ('s1', 's2')
    ]
    loci = pl.DataFrame(
        [(cs, study, 'gwas', chromosome, position, 3, False) for cs, study, _, chromosome, position in gwas]
        + [('cs_qtl', 'q1', 'eqtl', '1', 7_000_000, 4, False)],
        schema=['credibleSetId', 'studyId', 'studyType', 'chromosome', 'leadPosition', 'confidence', 'isTransQtl'],
        orient='row',
    )
    study = pl.DataFrame({
        'studyId': ['s1', 's2', 'q1'],
        'studyType': ['gwas', 'gwas', 'eqtl'],
        'diseaseIds': [['EFO_1'], ['EFO_2', 'EFO_1'], []],
    })
    source = {
        'target': _write(tmp_path, 'target', target),
        'interaction': _write(tmp_path, 'interaction', interaction),
        'mouse_phenotype': _write(tmp_path, 'mouse_phenotype', mouse),
        'baseline_expression': _write(tmp_path, 'baseline_expression', expression),
        'target_essentiality': _write(tmp_path, 'target_essentiality', essentiality),
        'study': _write(tmp_path, 'study', study),
    }
    genes = read_genes(source['target'])
    variants = loci.filter(pl.col('studyType') == 'gwas').select(
        'credibleSetId', 'chromosome', pl.col('leadPosition').alias('position')
    )
    return source, candidates(variants, genes, 500_000), loci, genes


@pytest.fixture
def small_terms(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prior, 'MIN_TERM_SIZE', 2)
    monkeypatch.setattr(prior, 'APPROX_POPS_MIN_GENES', 10)
    monkeypatch.setattr(prior, 'APPROX_POPS_COMPONENTS', 10)


@pytest.mark.usefixtures('small_terms')
def test_gene_data(release: tuple) -> None:
    source, _, _, genes = release
    data = prior.gene_data(genes, source)
    assert data.genes.height == 41
    assert data.genes.filter(~pl.col('fitted'))['geneId'].sort().to_list() == [
        'gMhc',
        *(f'gX_{i}' for i in range(GENES_PER_CHROMOSOME)),
    ]
    columns = data.columns.with_row_index('column')
    terms = set(columns.select(pl.concat_str('block', 'term', separator=':')).to_series())
    # PPI hubs: g1_0 (two string partners) and g2_0 (two intact partners); `g3_9` has a 0.69 edge
    assert {'go:GO:A', 'go:GO:B', 'reactome:R-1', 'ppi:g1_0', 'ppi:g2_0', 'mouse_phenotype:MP:1'} <= terms
    assert not any(term.startswith('ppi:g3_') for term in terms)
    assert {'gtex:level:UBERON_1|', 'dice:specificity:|CL_1', 'essentiality:isEssential'} <= terms
    loeuf = columns.filter(pl.col('term') == 'lof:oeUpper')['column'][0]
    values = data.matrix[:, [loeuf]].toarray().ravel()
    assert values.max() <= 2.0
    assert np.all(values > 0)  # missing values take the mean
    # length, neighbours and one flag per source
    assert data.covariates.shape == (41, 2 + 8)


@pytest.mark.usefixtures('small_terms')
def test_prior_features_end_to_end(release: tuple) -> None:
    source, cands, loci, genes = release
    out = prior.prior_features(cands, loci, genes, source)
    assert out.columns == ['credibleSetId', 'geneId', *prior.FEATURES]
    assert out.height == cands.height
    assert out.null_count().sum_horizontal()[0] == 0
    assert all(out.schema[name] == pl.Float64 for name in prior.FEATURES)

    rna = out.filter(pl.col('geneId') == 'gRna')
    assert rna.height > 0
    assert (rna.select(prior.FEATURES).to_numpy() == 0).all()

    coding = out.join(cands.filter('isProteinCoding').select('credibleSetId', 'geneId'), on=['credibleSetId', 'geneId'])
    per_set = coding.group_by('credibleSetId').agg(
        pl.col('predictedPleiotropyPriorNeighbourhood').max().alias('prior'),
        pl.col('approxPopsNeighbourhood').max().alias('approx'),
    )
    assert (per_set['prior'] == 1.0).all()
    assert (per_set['approx'] == 1.0).all()

    # nearest genes look like the other nearest genes
    gene_prior = out.group_by('geneId').agg(pl.col('predictedPleiotropyPrior', 'approxPops').first())
    pleiotropic = pl.col('geneId').str.extract(r'_(\d+)$').cast(pl.Int64) % 2 == 0
    means = gene_prior.group_by(pleiotropic.alias('pleiotropic')).agg(pl.all().exclude('geneId').mean())
    high = means.filter('pleiotropic').row(0, named=True)
    low = means.filter(~pl.col('pleiotropic')).row(0, named=True)
    assert high['predictedPleiotropyPrior'] > low['predictedPleiotropyPrior']
    assert high['approxPops'] > low['approxPops']


@pytest.mark.usefixtures('small_terms')
def test_prior_features_without_any_approx_pops_disease(release: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prior, 'APPROX_POPS_MIN_GENES', 1_000)
    source, cands, loci, genes = release
    out = prior.prior_features(cands, loci, genes, source)
    assert out.height == cands.height
    assert (out.select('approxPops', 'approxPopsNeighbourhood').to_numpy() == 0).all()
    assert out['predictedPleiotropyPriorNeighbourhood'].max() == 1.0
