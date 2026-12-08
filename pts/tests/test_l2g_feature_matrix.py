"""Tests for the L2G feature matrix."""

import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import scipy.sparse
import yaml
from scipy.special import expit
from scipy.stats import binom, norm

from pts.transformers.l2g.feature_matrix import (
    FEATURES,
    build_matrix,
    enriched_biosample,
    families_for,
    feature_matrix,
    locus,
    score_test,
)
from pts.transformers.l2g.feature_matrix.candidates import candidates, neighbourhood
from pts.transformers.l2g.feature_matrix.pathway import gene_sets
from pts.transformers.l2g.features import FEATURES as MODEL_FEATURES
from tests.credible_set_fixtures import published_credible_set, published_credible_set_variant

WINDOW = 500_000
LOG_WINDOW = math.log10(WINDOW + 1)


def _gene(gene_id: str, start: int, end: int, *, biotype: str = 'protein_coding', chromosome: str = '1') -> dict:
    return {
        'id': gene_id,
        'biotype': biotype,
        'genomicLocation': {'chromosome': chromosome, 'start': start, 'end': end, 'strand': 1},
        'tss': start,
        'go': [],
        'pathways': [],
        'constraint': [],
    }


def _write(root: Path, name: str, frame: pl.DataFrame) -> str:
    path = root / name
    path.mkdir()
    frame.write_parquet(path / 'part-0.parquet')
    return str(path)


@pytest.fixture
def release(tmp_path: Path) -> dict[str, str]:
    """One GWAS credible set on chromosome 1 with its lead at 1,000,000 and a second variant at 1,400,000.

    - `gNear` holds the lead; `gFar` starts 450 kb past the second variant, so it is a candidate
      only through it, as SOX5 was in opentargets/issues#3674; `gOut` is 600 kb past it.
    - `gRna` is a lncRNA next to the lead; `gOther` sits on chromosome 2.
    - A cis eQTL, a trans-QTL eQTL, and a trans pQTL of `gOther` whose partner is `gFar`.
    """
    targets = pl.DataFrame(
        [
            _gene('gNear', 990_000, 1_010_000),
            _gene('gRna', 1_020_000, 1_030_000, biotype='lncRNA'),
            _gene('gFar', 1_850_000, 1_900_000),
            _gene('gOut', 2_000_001, 2_100_000),
            _gene('gOther', 1_000_000, 1_010_000, chromosome='2'),
        ],
        schema_overrides={
            'go': pl.List(pl.Struct({'id': pl.String, 'evidence': pl.String, 'aspect': pl.String})),
            'pathways': pl.List(pl.Struct({'pathwayId': pl.String})),
            'constraint': pl.List(
                pl.Struct({'constraintType': pl.String, 'score': pl.Float64, 'oe': pl.Float64, 'oeUpper': pl.Float64})
            ),
        },
    )
    credible_sets = published_credible_set(
        *(
            {
                'id': set_id,
                'studyId': study_id,
                'studyType': study_type,
                'chromosome': '1',
                'leadVariantId': '1_1000000_A_T',
                'confidence': confidence,
                'qualityControls': flags,
            }
            for set_id, study_id, study_type, confidence, flags in [
                ('cs1', 'gwas1', 'gwas', 3, []),
                ('qtl_cis', 'eqtl1', 'eqtl', 4, []),
                ('qtl_trans', 'eqtl2', 'eqtl', 4, ['Trans QTL']),
                ('pqtl_trans', 'pqtl1', 'pqtl', 4, ['Trans QTL']),
            ]
        )
    )
    credible_set_variant = published_credible_set_variant(
        {'credibleSetId': 'cs1', 'variantId': '1_1000000_A_T', 'posteriorProbability': 0.8},
        {'credibleSetId': 'cs1', 'variantId': '1_1400000_C_G', 'posteriorProbability': 0.2},
    )
    study = pl.DataFrame({
        'studyId': ['gwas1', 'eqtl1', 'eqtl2', 'pqtl1'],
        'studyType': ['gwas', 'eqtl', 'eqtl', 'pqtl'],
        'geneId': [None, 'gNear', 'gRna', 'gOther'],
        'biosampleId': [None, 'UBERON_1', 'UBERON_1', 'UBERON_1'],
        'diseaseIds': [['EFO_1'], [], [], []],
    })
    colocalisation = pl.DataFrame({
        'leftLocusId': ['cs1', 'cs1', 'cs1'],
        'rightLocusId': ['qtl_cis', 'qtl_trans', 'pqtl_trans'],
        'rightStudyType': ['eqtl', 'eqtl', 'pqtl'],
        'h4': [0.9, 0.99, 0.7],
        'clpp': [0.4, 0.5, 0.1],
    })
    interaction = pl.DataFrame({
        'sourceDatabase': ['intact', 'string'],
        'targetA': ['gOther', 'gOther'],
        'targetB': ['gFar', 'gNear'],
        'scoring': [0.5, 0.5],
    })
    variant = pl.DataFrame(
        {
            'variantId': ['1_1000000_A_T', '1_1400000_C_G'],
            'chromosome': ['1', '1'],
            'transcriptConsequences': [
                [{'targetId': 'gNear', 'consequenceScore': 0.1}, {'targetId': 'gRna', 'consequenceScore': 0.2}],
                [
                    {'targetId': 'gNear', 'consequenceScore': 0.66},
                    {'targetId': 'gNear', 'consequenceScore': 0.3},
                    {'targetId': 'gOut', 'consequenceScore': 0.5},
                ],
            ],
        },
        schema_overrides={
            'transcriptConsequences': pl.List(pl.Struct({'targetId': pl.String, 'consequenceScore': pl.Float32}))
        },
    )
    enhancer_to_gene = pl.DataFrame({
        'chromosome': ['1', '1', '1'],
        'start': [999_000, 999_500, 1_399_000],
        'end': [1_001_000, 1_000_500, 1_401_000],
        'geneId': ['gNear', 'gNear', 'gFar'],
        'score': [0.5, 0.7, 0.3],
    })
    go = pl.DataFrame(
        schema={
            'id': pl.String,
            'namespace': pl.String,
            'isObsolete': pl.Boolean,
            'altIds': pl.List(pl.String),
            'isA': pl.List(pl.String),
            'partOf': pl.List(pl.String),
        }
    )
    reactome = pl.DataFrame(schema={'id': pl.String, 'ancestors': pl.List(pl.String)})
    # the prior needs at least one gene feature that varies
    baseline_expression = pl.DataFrame(
        {
            'datasourceId': 'gtex',
            'tissueBiosampleId': 'UBERON_1',
            'celltypeBiosampleId': None,
            'targetId': ['gNear', 'gFar', 'gOut', 'gOther'],
            'specificity_score': [0.1, 0.5, 0.2, 0.9],
            'median': [1.0, 5.0, 2.0, 9.0],
        },
        schema_overrides={'celltypeBiosampleId': pl.String},
    )
    mouse_phenotype = pl.DataFrame(schema={'targetFromSourceId': pl.String, 'modelPhenotypeId': pl.String})
    target_essentiality = pl.DataFrame(schema={'targetId': pl.String, 'isEssential': pl.Boolean})
    biosample = pl.DataFrame(
        {'biosampleId': ['UBERON_1'], 'children': [[]]}, schema_overrides={'children': pl.List(pl.String)}
    )
    frames = {
        'target': targets,
        'credible_set': credible_sets,
        'credible_set_variant': credible_set_variant,
        'study': study,
        'colocalisation': colocalisation,
        'interaction': interaction,
        'variant': variant,
        'enhancer_to_gene': enhancer_to_gene,
        'go': go,
        'reactome': reactome,
        'baseline_expression': baseline_expression,
        'biosample': biosample,
        'mouse_phenotype': mouse_phenotype,
        'target_essentiality': target_essentiality,
    }
    return {name: _write(tmp_path, name, frame) for name, frame in frames.items()}


def _rows(matrix: pl.DataFrame) -> dict[str, dict]:
    return {row['geneId']: row for row in matrix.iter_rows(named=True)}


def test_features_cover_the_model() -> None:
    assert set(MODEL_FEATURES) <= set(FEATURES)
    assert len(FEATURES) == len(set(FEATURES)) == 40


def test_unknown_feature_is_refused() -> None:
    with pytest.raises(ValueError, match='unknown L2G features'):
        families_for(['vepMean', 'isProteinCoding'])


def test_pathway_needs_distance_and_vep() -> None:
    assert families_for(['pathwayCount']) == ['distance', 'vep', 'pathway']


def test_enriched_biosample_needs_distance_vep_and_coloc() -> None:
    assert families_for(['eQtlColocH4MaximumEnrichedBiosample']) == ['distance', 'vep', 'enriched_biosample']


def test_candidates_are_genes_within_the_window_of_any_variant(release: dict[str, str]) -> None:
    matrix = build_matrix(release, ['geneCount', 'proteinGeneCount'], WINDOW)
    rows = _rows(matrix)
    assert sorted(rows) == ['gFar', 'gNear', 'gRna']
    assert {gene: row['isProteinCoding'] for gene, row in rows.items()} == {'gFar': 1, 'gNear': 1, 'gRna': 0}
    # genes with a TSS within 250 kb of the lead (gNear, gRna), the same for every candidate,
    # gFar included (#3674: it got 0)
    assert {row['geneCount'] for row in rows.values()} == {2.0}
    assert {row['proteinGeneCount'] for row in rows.values()} == {1.0}


def test_a_wider_window_adds_genes(release: dict[str, str]) -> None:
    rows = _rows(build_matrix(release, ['geneCount'], 750_000))
    assert sorted(rows) == ['gFar', 'gNear', 'gOut', 'gRna']


def test_distance_features(release: dict[str, str]) -> None:
    rows = _rows(build_matrix(release, [f for f in FEATURES if f.startswith('distance')], WINDOW))
    near, far = rows['gNear'], rows['gFar']
    assert near['distanceSentinelFootprint'] == 1.0
    assert near['distanceSentinelTss'] == pytest.approx(math.log10(WINDOW - 10_000 + 1) / LOG_WINDOW)
    # the lead is 850 kb from gFar, beyond the window; the second variant is 450 kb away
    assert far['distanceSentinelTss'] == 0.0
    expected = math.log10(0.2 * (WINDOW - 450_000 + 1)) / LOG_WINDOW
    assert far['distanceFootprintMean'] == pytest.approx(expected, rel=1e-6)
    assert near['distanceSentinelFootprintNeighbourhood'] == 1.0
    assert 0.0 < far['distanceFootprintMeanNeighbourhood'] < 1.0


def test_vep_features(release: dict[str, str]) -> None:
    rows = _rows(build_matrix(release, ['vepMaximum', 'vepMean', 'vepMeanNeighbourhood'], WINDOW))
    assert rows['gNear']['vepMaximum'] == pytest.approx(0.66)
    # one term per variant-transcript row: gNear has one transcript row on the lead, two on the other
    assert rows['gNear']['vepMean'] == pytest.approx((0.8 * 0.1 + 0.2 * 0.66 + 0.2 * 0.3) / 3)
    assert rows['gRna']['vepMean'] == pytest.approx(0.8 * 0.2)
    assert rows['gFar']['vepMaximum'] == 0.0
    assert rows['gNear']['vepMeanNeighbourhood'] == 1.0
    # gRna is above the protein-coding maximum, so it is clipped
    assert rows['gRna']['vepMeanNeighbourhood'] == 1.0


def test_colocalisation_features(release: dict[str, str]) -> None:
    features = ['eQtlColocH4Maximum', 'eQtlColocClppMaximum', 'pQtlColocH4Maximum', 'transPQtlColocH4Maximum']
    rows = _rows(build_matrix(release, features, WINDOW))
    assert rows['gNear']['eQtlColocH4Maximum'] == pytest.approx(0.9)
    assert rows['gNear']['eQtlColocClppMaximum'] == pytest.approx(0.4)
    # the trans eQTL of gRna does not count as cis
    assert rows['gRna']['eQtlColocH4Maximum'] == 0.0
    assert rows['gNear']['pQtlColocH4Maximum'] == 0.0
    # intact 0.5 passes its 0.42 threshold; string 0.5 is below 0.75
    assert rows['gFar']['transPQtlColocH4Maximum'] == pytest.approx(0.7)
    assert rows['gNear']['transPQtlColocH4Maximum'] == 0.0


def test_e2g_features(release: dict[str, str]) -> None:
    rows = _rows(build_matrix(release, ['e2gMean', 'e2gMeanNeighbourhood'], WINDOW))
    assert rows['gNear']['e2gMean'] == pytest.approx(0.8 * 0.7)
    assert rows['gFar']['e2gMean'] == pytest.approx(0.2 * 0.3)
    assert rows['gFar']['e2gMeanNeighbourhood'] == pytest.approx(0.06 / 0.56)


def test_gene_counts_include_both_window_edges() -> None:
    loci = pl.DataFrame({'credibleSetId': ['a', 'b'], 'chromosome': ['1', '3'], 'leadPosition': [1_000_000, 10]})
    genes = pl.DataFrame({
        'geneId': ['edge_low', 'edge_high', 'outside', 'rna'],
        'chromosome': ['1', '1', '1', '1'],
        'start': [750_000, 1_250_000, 1_250_001, 900_000],
        'end': [760_000, 1_260_000, 1_260_001, 910_000],
        'tss': [750_000, 1_250_000, 1_250_001, 900_000],
        'isProteinCoding': [True, True, True, False],
    })
    counts = {row['credibleSetId']: row for row in locus.gene_counts(loci, genes).iter_rows(named=True)}
    assert (counts['a']['geneCount'], counts['a']['proteinGeneCount']) == (3.0, 2.0)
    # no gene on the chromosome
    assert (counts['b']['geneCount'], counts['b']['proteinGeneCount']) == (0.0, 0.0)


def test_credible_set_confidence(release: dict[str, str]) -> None:
    rows = _rows(build_matrix(release, ['credibleSetConfidence'], WINDOW))
    assert {row['credibleSetConfidence'] for row in rows.values()} == {0.75}


def test_feature_matrix_writes_every_feature(release: dict[str, str], tmp_path: Path) -> None:
    destination = str(tmp_path / 'out')
    feature_matrix(release, destination, {'window': WINDOW}, None)
    written = pl.read_parquet(destination)
    assert written.columns == ['credibleSetId', 'geneId', 'isProteinCoding', *FEATURES]
    assert written.schema['isProteinCoding'] == pl.Int32
    assert all(written.schema[feature] == pl.Float32 for feature in FEATURES)
    assert written.height == 3
    assert written.select(pl.col(FEATURES).null_count().sum()).sum_horizontal().item() == 0


def test_overlapping_bins_find_each_pair_once() -> None:
    variants = pl.DataFrame({'credibleSetId': ['cs'] * 2, 'chromosome': ['1'] * 2, 'position': [100, 3_500_000]})
    genes = pl.DataFrame({
        'geneId': ['long'],
        'chromosome': ['1'],
        'start': [0],
        'end': [5_000_000],
        'tss': [0],
        'isProteinCoding': [True],
    })
    assert candidates(variants, genes, WINDOW)['geneId'].to_list() == ['long']


def test_neighbourhood_is_zero_without_a_protein_coding_signal() -> None:
    frame = pl.DataFrame({
        'credibleSetId': ['cs', 'cs'],
        'isProteinCoding': [True, False],
        'x': [0.0, 0.5],
    })
    assert frame.select(neighbourhood('x'))['xNeighbourhood'].to_list() == [0.0, 0.0]


def test_neighbourhood_is_relative_to_protein_coding_genes_and_clipped() -> None:
    frame = pl.DataFrame({
        'credibleSetId': ['cs', 'cs', 'cs'],
        'isProteinCoding': [True, True, False],
        'x': [0.2, 0.4, 0.8],
    })
    assert frame.select(neighbourhood('x'))['xNeighbourhood'].to_list() == [0.5, 1.0, 1.0]


def test_gene_sets_propagate_and_deduplicate(tmp_path: Path) -> None:
    genes = [f'g{i}' for i in range(6)]
    target = pl.DataFrame(
        [
            {
                'id': gene,
                'biotype': 'protein_coding',
                'go': [{'id': 'GO:child', 'evidence': 'IDA', 'aspect': 'P'}]
                + ([{'id': 'GO:other', 'evidence': 'IEA', 'aspect': 'P'}] if index < 5 else []),
                'pathways': [{'pathwayId': 'R-1'}],
            }
            for index, gene in enumerate(genes)
        ]
        + [
            {
                'id': 'rna',
                'biotype': 'lncRNA',
                'go': [{'id': 'GO:child', 'evidence': 'IDA', 'aspect': 'P'}],
                'pathways': [],
            }
        ]
    )
    go = pl.DataFrame({
        'id': ['GO:child', 'GO:parent', 'GO:other'],
        'namespace': ['biological_process'] * 3,
        'isObsolete': [False] * 3,
        'altIds': [[], [], []],
        'isA': [['GO:parent'], [], []],
        'partOf': [[], [], []],
    })
    reactome = pl.DataFrame({'id': ['R-1', 'R-0'], 'ancestors': [['R-0'], []]})
    sets = gene_sets(
        _write(tmp_path, 'target', target), _write(tmp_path, 'go', go), _write(tmp_path, 'reactome', reactome)
    )
    # GO:child, GO:parent, R-1 and R-0 all hold g0-g5: one copy is kept, the lowest id;
    # GO:other is IEA only
    assert sets['pathwayId'].unique().to_list() == ['GO:child']
    assert sorted(sets['geneId'].to_list()) == genes


def test_score_test_matches_a_direct_computation() -> None:
    rng = np.random.default_rng(0)
    n_genes, n_pathways = 400, 6
    covariates = np.column_stack([
        np.ones(n_genes),
        rng.normal(size=n_genes),
        rng.poisson(5, n_genes),
        np.full(n_genes, 3.0),
    ])
    membership = (rng.random((n_genes, n_pathways)) < 0.2).astype(float)
    membership[:, -1] = 0.0
    outcome = (rng.random(n_genes) < expit(-2 + 0.5 * covariates[:, 1])).astype(float)

    z_score, p_value = score_test._score_test(
        covariates, scipy.sparse.csc_matrix(membership), outcome, saddlepoint_z=np.inf
    )

    fitted = score_test._logistic_fit(covariates, outcome)
    np.testing.assert_allclose(covariates.T @ (outcome - fitted), 0.0, atol=1e-6)
    weight = np.diag(fitted * (1 - fitted))
    adjusted = membership - covariates @ np.linalg.pinv(covariates.T @ weight @ covariates) @ (
        covariates.T @ weight @ membership
    )
    expected = (adjusted.T @ (outcome - fitted))[:-1] / np.sqrt(np.diag(adjusted.T @ weight @ adjusted)[:-1])
    np.testing.assert_allclose(z_score[:-1], expected, rtol=1e-6)
    np.testing.assert_allclose(p_value[:-1], norm.sf(expected), rtol=1e-6)
    assert np.isnan(z_score[-1]) and np.isnan(p_value[-1])


def test_saddlepoint_matches_the_exact_tail() -> None:
    n_genes, size, listed = 2000, 5, 30
    outcome = np.zeros(n_genes)
    outcome[:listed] = 1.0
    membership = np.zeros((n_genes, 1))
    membership[:size, 0] = 1.0
    covariates = np.ones((n_genes, 1))
    sparse = scipy.sparse.csc_matrix(membership)

    _, p_normal = score_test._score_test(covariates, sparse, outcome, saddlepoint_z=np.inf)
    _, p_saddle = score_test._score_test(covariates, sparse, outcome, saddlepoint_z=2.0)

    rate, share = outcome.mean(), size / n_genes
    observed = (1 - share) * size - share * (listed - size)
    k_in = np.arange(size + 1)
    k_out = np.arange(n_genes - size + 1)
    statistic = (1 - share) * k_in[:, None] - share * k_out[None, :]
    probability = binom.pmf(k_in, size, rate)[:, None] * binom.pmf(k_out, n_genes - size, rate)[None, :]
    exact = probability[statistic >= observed - 1e-9].sum()

    assert exact / 2 < p_saddle[0] < exact * 2
    assert p_normal[0] < exact / 100


def test_score_test_is_calibrated_on_random_lists() -> None:
    rng = np.random.default_rng(1)
    n_genes, n_pathways = 3000, 300
    covariates = np.column_stack([np.ones(n_genes), rng.normal(size=n_genes)])
    membership = np.zeros((n_genes, n_pathways))
    for pathway, size in enumerate(rng.integers(5, 200, n_pathways)):
        membership[rng.choice(n_genes, size, replace=False), pathway] = 1.0
    sparse = scipy.sparse.csc_matrix(membership)
    p_values = []
    for _ in range(20):
        outcome = (rng.random(n_genes) < expit(-3 + covariates[:, 1])).astype(float)
        p_values.append(score_test._score_test(covariates, sparse, outcome, saddlepoint_z=2.0)[1])
    share = np.nanmean(np.array(p_values) < 0.05)
    assert 0.03 < share < 0.07


def test_gene_covariates_count_protein_coding_tss_only() -> None:
    genes = pl.DataFrame({
        'geneId': ['g2', 'g1', 'g3', 'g4'],
        'chromosome': ['1', '1', '1', '1'],
        'start': [1_500_000, 1_000_000, 1_100_000, 5_000_000],
        'end': [1_500_999, 1_000_999, 1_100_999, 5_000_999],
        'tss': [1_500_000, 1_000_000, 1_100_000, 5_000_000],
        'isProteinCoding': [True, True, False, True],
    })
    covariates = score_test.gene_covariates(genes, 1_000_000)
    assert covariates['geneId'].to_list() == ['g1', 'g2', 'g4']
    np.testing.assert_allclose(covariates['logDensity'].to_numpy(), np.log1p([2, 2, 1]))
    np.testing.assert_allclose(covariates['logLength'].to_numpy(), np.log10(999))


def test_benjamini_hochberg_ignores_missing_p_values() -> None:
    adjusted = score_test.benjamini_hochberg(np.array([[0.01, 0.04, np.nan, 0.03], [0.5, np.nan, np.nan, np.nan]]))
    np.testing.assert_allclose(adjusted, [[0.03, 0.04, np.nan, 0.04], [0.5, np.nan, np.nan, np.nan]])


def test_enriched_pathways_finds_a_planted_pathway() -> None:
    """Four hundred genes over two chromosomes; most of the planted pathway is on the disease list."""
    rng = np.random.default_rng(2)
    n = 400
    genes = pl.DataFrame({
        'geneId': [f'g{i:03d}' for i in range(n)],
        'chromosome': ['1' if i % 2 else '2' for i in range(n)],
        'start': [i * 10_000_000 for i in range(n)],
        'end': [i * 10_000_000 + int(rng.integers(1_000, 100_000)) for i in range(n)],
        'tss': [i * 10_000_000 for i in range(n)],
        'isProteinCoding': [True] * n,
    })
    planted = [f'g{i:03d}' for i in range(60)]
    sets = pl.concat([
        pl.DataFrame({'pathwayId': 'P-planted', 'geneId': planted}),
        *(
            pl.DataFrame({'pathwayId': f'P-{p}', 'geneId': [f'g{i:03d}' for i in rng.choice(n, 40, replace=False)]})
            for p in range(20)
        ),
    ])
    # EFO_2 has the same list as EFO_1, so it shares its test
    lists = pl.concat([pl.DataFrame({'diseaseId': disease, 'geneId': planted[:50]}) for disease in ('EFO_1', 'EFO_2')])
    runs = [
        score_test.enriched_pathways(
            lists,
            sets,
            score_test.gene_covariates(genes, 1_000_000),
            ['1', '2'],
            p_value_adjusted_threshold=0.05,
            min_genes=25,
            workers=workers,
        ).sort(pl.all())
        for workers in (1, 2)
    ]
    assert runs[0].equals(runs[1])
    enriched = runs[0]
    assert set(enriched.filter(pl.col('diseaseId') == 'EFO_2').drop('diseaseId').iter_rows()) == set(
        enriched.filter(pl.col('diseaseId') == 'EFO_1').drop('diseaseId').iter_rows()
    )
    assert set(enriched.filter(pl.col('pathwayId') == 'P-planted')['chromosome']) == {'1', '2'}


def _chain_biosamples(tmp_path: Path) -> str:
    """A has child B, B has child C, C has child D."""
    frame = pl.DataFrame(
        {'biosampleId': ['A', 'B', 'C', 'D'], 'children': [['B'], ['C'], ['D'], []]},
        schema_overrides={'children': pl.List(pl.String)},
    )
    return _write(tmp_path, 'biosample', frame)


def test_enriched_biosamples_finds_a_planted_biosample() -> None:
    """Disease genes are specifically expressed in `B-hit`, not in `B-null`; a small disease is untested."""
    rng = np.random.default_rng(3)
    n = 400
    genes = pl.DataFrame({
        'geneId': [f'g{i:03d}' for i in range(n)],
        'chromosome': ['1' if i % 2 else '2' for i in range(n)],
        'start': [i * 10_000_000 for i in range(n)],
        'end': [i * 10_000_000 + int(rng.integers(1_000, 100_000)) for i in range(n)],
        'tss': [i * 10_000_000 for i in range(n)],
        'isProteinCoding': [True] * n,
    })
    disease_genes = [f'g{i:03d}' for i in range(60)]
    hit = rng.normal(0, 1, n) + np.r_[np.full(60, 2.0), np.zeros(n - 60)]
    tissues = pl.DataFrame(
        {
            'tissueBiosampleId': None,
            'biosampleId': ['B-hit'] * n + ['B-null'] * n,
            'geneId': genes['geneId'].to_list() * 2,
            'specificityScore': np.r_[hit, rng.normal(0, 1, n)],
        },
        schema_overrides={'tissueBiosampleId': pl.String},
    )
    lists = pl.concat([
        pl.DataFrame({'diseaseId': 'EFO_1', 'geneId': disease_genes}),
        pl.DataFrame({'diseaseId': 'EFO_small', 'geneId': disease_genes[:10]}),
    ])
    enriched = enriched_biosample.enriched_biosamples(
        lists, [tissues], score_test.gene_covariates(genes, 1_000_000), ['1', '2']
    )
    assert sorted(enriched.iter_rows()) == [('EFO_1', '1', 'B-hit'), ('EFO_1', '2', 'B-hit')]


def test_descendants_go_two_levels_down(tmp_path: Path) -> None:
    enriched = pl.DataFrame({'diseaseId': ['EFO_1'], 'chromosome': ['1'], 'biosampleId': ['A']})
    relatives = enriched_biosample.with_descendants(enriched, _chain_biosamples(tmp_path))
    assert sorted(relatives['biosampleId']) == ['A', 'B', 'C']


def test_enriched_biosample_keeps_cis_eqtls_of_enriched_biosamples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A is enriched for EFO_1 with chromosome 1 held out, so only `cs1` (on chromosome 1) uses it."""
    enriched = pl.DataFrame({'diseaseId': ['EFO_1'], 'chromosome': ['1'], 'biosampleId': ['A']})
    monkeypatch.setattr(enriched_biosample, 'enriched_biosamples', lambda *_: enriched)
    monkeypatch.setattr(enriched_biosample, 'specificity', lambda *_: None)
    coloc = pl.DataFrame({
        'credibleSetId': ['cs1', 'cs1', 'cs1', 'cs1', 'cs1', 'cs2'],
        'geneId': ['gB', 'gB', 'gD', 'gP', 'gT', 'gB'],
        'rightStudyType': ['eqtl', 'sceqtl', 'eqtl', 'pqtl', 'eqtl', 'eqtl'],
        'rightBiosampleId': ['B', 'A', 'D', 'A', 'A', 'A'],
        'isTransQtl': [False, False, False, False, True, False],
        'h4': [0.6, 0.8, 0.9, 0.9, 0.9, 0.9],
    })
    loci = pl.DataFrame({'credibleSetId': ['cs1', 'cs2'], 'chromosome': ['1', '2']})
    features = enriched_biosample.enriched_biosample_features(
        loci,
        coloc,
        loci,
        pl.DataFrame(
            schema={
                'geneId': pl.String,
                'chromosome': pl.String,
                'start': pl.Int64,
                'end': pl.Int64,
                'tss': pl.Int64,
                'isProteinCoding': pl.Boolean,
            }
        ),
        pl.DataFrame(schema={'diseaseId': pl.String, 'geneId': pl.String}),
        pl.DataFrame({'credibleSetId': ['cs1', 'cs2'], 'diseaseIds': [['EFO_1'], ['EFO_1']]}),
        'unused',
        _chain_biosamples(tmp_path),
    )
    assert features.rows() == [('cs1', 'gB', 0.8)]


def test_config_builds_every_feature_the_model_reads() -> None:
    config = yaml.safe_load((Path(__file__).parents[1] / 'config.yaml').read_text())['steps']
    (task,) = config['l2g_feature_matrix']
    assert task['transformer'] == 'l2g.feature_matrix'
    assert task['destination'] == 'intermediate/l2g_feature_matrix'
    assert sorted(task['settings']['features_list']) == sorted(FEATURES)
    for model_task in config['l2g']:
        assert set(model_task['settings']['features_list']) <= set(FEATURES)


def test_a_credible_set_spanning_two_chromosomes_scores_each_variant_on_its_own(tmp_path: Path) -> None:
    from pts.transformers.l2g.feature_matrix.distance import distance_features
    from pts.transformers.l2g.feature_matrix.inputs import locus_variants

    pl.DataFrame({
        'credibleSetId': ['cs', 'cs'],
        'variantId': ['9_1000_A_G', '6_5000_C_T'],
        'posteriorProbability': [0.5, 0.5],
    }).write_parquet(tmp_path / 'part-0.parquet')
    # the credible set says chromosome 9; one of its variants is on chromosome 6
    loci = pl.DataFrame({'credibleSetId': ['cs'], 'chromosome': ['9'], 'leadPosition': [1000]})
    variants = locus_variants(str(tmp_path), loci)
    assert sorted(variants['chromosome'].to_list()) == ['6', '9']

    genes = pl.DataFrame({
        'geneId': ['g6', 'g9'],
        'chromosome': ['6', '9'],
        'start': [5000, 1000],
        'end': [6000, 2000],
        'tss': [5000, 1000],
        'isProteinCoding': [True, True],
    })
    matrix = candidates(variants, genes, WINDOW)
    assert matrix['geneId'].to_list() == ['g6', 'g9']
    rows = {row['geneId']: row for row in distance_features(matrix, variants, loci, WINDOW).iter_rows(named=True)}
    # g6 is scored by the chromosome-6 variant only; the chromosome-9 lead scores g9 only
    assert rows['g6']['distanceSentinelTss'] is None
    assert rows['g6']['distanceFootprintMean'] == pytest.approx(math.log10(0.5 * (WINDOW + 1)) / LOG_WINDOW)
    assert rows['g9']['distanceSentinelTss'] == pytest.approx(1.0)
