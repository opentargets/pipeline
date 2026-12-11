"""Tests for the LD score regression port.

`test_estimates_match_ldsc` pins the port to the estimates of ldsc itself; the other tests pin its
pieces, and that it recovers what it is given.
"""

import math

import numpy as np
import pytest

from pts.transformers.genetic_correlation.ldsc import jackknife, regression
from pts.transformers.genetic_correlation.ldsc.rg import genetic_correlation, genetic_correlation_given_heritability

N_SNPS = 6000
M = 1.1e6
H2 = (0.25, 0.4)
RHO = 0.3
SAMPLE_SIZES = (50_000.0, 120_000.0)


def _uniform(n: int, stream: int) -> np.ndarray:
    """`n` uniforms in (0, 1) from SplitMix64, the same on every numpy version and platform."""
    z = np.arange(1, n + 1, dtype=np.uint64) + np.uint64((stream * 0x9E3779B97F4A7C15) % 2**64)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z ^= z >> np.uint64(31)
    return ((z >> np.uint64(11)).astype(np.float64) + 0.5) / 2.0**53


def _normal(n: int, stream: int) -> np.ndarray:
    return np.sqrt(-2 * np.log(_uniform(n, 2 * stream))) * np.cos(2 * np.pi * _uniform(n, 2 * stream + 1))


def _traits(ld: np.ndarray, noise: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> dict:
    """Two traits simulated under the LDSC model, with different sample sizes."""
    n1, n2 = SAMPLE_SIZES
    g1 = noise[0] * np.sqrt(H2[0] * ld / M)
    g2 = RHO * math.sqrt(H2[1] / H2[0]) * g1 + noise[1] * np.sqrt((1 - RHO**2) * H2[1] * ld / M)
    return {
        'z1': math.sqrt(n1) * g1 + noise[2],
        'z2': math.sqrt(n2) * g2 + noise[3],
        'n1': np.full(len(ld), n1),
        'n2': np.full(len(ld), n2),
        'ld': ld,
        'w_ld': ld,
        'm': M,
    }


def reference_traits() -> dict:
    """The traits the estimates of ldsc were computed for: reproducible to the last bit but for libm."""
    ld = -25.0 * sum(np.log(_uniform(N_SNPS, stream)) for stream in range(1, 5))
    return _traits(ld, (_normal(N_SNPS, 10), _normal(N_SNPS, 11), _normal(N_SNPS, 12), _normal(N_SNPS, 13)))


@pytest.fixture
def traits() -> dict[str, np.ndarray | float]:
    rng = np.random.default_rng(11)
    ld = rng.gamma(4.0, 25.0, size=N_SNPS)
    return _traits(
        ld, (rng.normal(size=N_SNPS), rng.normal(size=N_SNPS), rng.normal(size=N_SNPS), rng.normal(size=N_SNPS))
    )


LDSC_ESTIMATES: dict[tuple[float | None, int], dict[str, float]] = {
    (30.0, 200): {
        'rg': 0.18303292537060098,
        'rg_se': 0.04870248378401057,
        'genetic_covariance': 0.06169263640348603,
        'genetic_covariance_se': 0.017179392006081054,
        'intercept': 0.16882334676649935,
        'intercept_se': 0.08936899525320914,
        'h2_1': 0.3081156083707105,
        'h2_1_se': 0.022711387430039663,
        'h2_1_intercept': 0.818273641379807,
        'h2_2': 0.36871815233938127,
        'h2_2_se': 0.020549626421185664,
        'h2_2_intercept': 1.2952355822246833,
    },
    (None, 37): {
        'rg': 0.2217031012267389,
        'rg_se': 0.06056521771936795,
        'genetic_covariance': 0.07868909475317347,
        'genetic_covariance_se': 0.021897772557397804,
        'intercept': 0.08412119375704033,
        'intercept_se': 0.10470926677297705,
        'h2_1': 0.31068579898307,
        'h2_1_se': 0.02455238945614588,
        'h2_1_intercept': 0.8098824159950028,
        'h2_2': 0.40547507175322356,
        'h2_2_se': 0.02515402073494556,
        'h2_2_intercept': 1.028518448840035,
    },
}
"""The estimates of ldsc for `reference_traits`, by two-step cut-off and number of blocks: `Hsq`,
`Gencov` and the ratio jackknife of `RG` in `ldscore/regressions.py` of github.com/bulik/ldsc, as
ported to Python 3 in github.com/CBIIT/ldsc (commit 9c78156)."""

LDSC_FIXED_INTERCEPT = {
    'total': 0.25512360463906636,
    'total_se': 0.01001290811773173,
    'lambda_gc': 2.081942740419679,
    'mean_chisq': 2.15816686364174,
}
"""The same `Hsq` for the first trait with the intercept fixed at 1, over 200 blocks."""


@pytest.mark.parametrize(('twostep', 'n_blocks'), list(LDSC_ESTIMATES))
def test_estimates_match_ldsc(twostep: float | None, n_blocks: int) -> None:
    result = genetic_correlation(**reference_traits(), n_blocks=n_blocks, twostep=twostep)
    expected = LDSC_ESTIMATES[twostep, n_blocks]
    assert {name: getattr(result, name) for name in expected} == pytest.approx(expected, rel=1e-7)


def test_heritability_with_a_fixed_intercept_matches_ldsc() -> None:
    t = reference_traits()
    fit = regression.heritability(np.square(t['z1']), t['ld'], t['w_ld'], t['n1'], M, n_blocks=200, intercept=1.0)
    assert {name: getattr(fit, name) for name in LDSC_FIXED_INTERCEPT} == pytest.approx(LDSC_FIXED_INTERCEPT, rel=1e-7)
    assert fit.intercept == 1.0
    assert math.isnan(fit.intercept_se)


def test_block_jackknife_matches_leaving_each_block_out() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(size=(300, 2))
    y = (x @ np.array([[1.5], [-0.5]])) + rng.normal(size=(300, 1))
    boundaries = jackknife.separators(300, 10)
    fit = jackknife.least_squares(x, y, boundaries)
    assert fit.est == pytest.approx(np.linalg.lstsq(x, y, rcond=None)[0].reshape((1, 2)))
    for i in range(10):
        keep = np.ones(300, dtype=bool)
        keep[boundaries[i] : boundaries[i + 1]] = False
        refit = np.linalg.lstsq(x[keep], y[keep], rcond=None)[0].reshape(2)
        assert fit.delete_values[i] == pytest.approx(refit)
    assert fit.jackknife_se.shape == (1, 2)
    assert np.all(fit.jackknife_se > 0)


def test_ratio_jackknife_uses_ratio_pseudovalues() -> None:
    numerator = np.array([2.0, 4.0, 6.0])
    denominator = np.array([1.0, 2.0, 2.0])
    est, se = jackknife.ratio(2.5, numerator, denominator)
    values = 3 * 2.5 - 2 * numerator / denominator
    assert est == pytest.approx(values.mean())
    assert se == pytest.approx(math.sqrt(values.var(ddof=1) / 3))
    assert all(math.isnan(v) for v in jackknife.ratio(1.0, numerator, np.array([1.0, 0.0, 1.0])))


def test_unmask_separators_maps_back_to_full_rows() -> None:
    mask = np.array([True, False, True, True, False, True, True])
    masked = jackknife.separators(5, 2)  # [0, 2, 5] over the five kept rows
    assert jackknife.unmask_separators(masked, mask).tolist() == [0, 3, 7]


def test_genomic_blocks_cut_rows_by_position() -> None:
    blocks = jackknife.GenomicBlocks(np.array([0, 1, 5, 6, 7, 11]), np.array([0, 4, 8, 12]))
    assert blocks.n_blocks == 3
    assert blocks.separators().tolist() == [0, 2, 5, 6]
    assert blocks.separators(np.array([True, False, True, True, False, True])).tolist() == [0, 1, 3, 4]
    # no row in the middle block
    assert jackknife.GenomicBlocks(np.array([0, 1, 9]), np.array([0, 4, 8, 12])).separators().tolist() == [0, 2, 2, 3]


def test_heritability_recovers_the_simulated_value(traits: dict) -> None:
    chisq = np.square(traits['z1'])
    fit = regression.heritability(chisq, traits['ld'], traits['w_ld'], traits['n1'], M, n_blocks=100, twostep=30.0)
    assert abs(fit.total - H2[0]) < 4 * fit.total_se
    assert abs(fit.intercept - 1.0) < 4 * fit.intercept_se
    assert fit.lambda_gc > 1
    assert fit.mean_chisq == pytest.approx(chisq.mean())
    assert fit.total_delete_values.shape == (100,)


def test_genetic_correlation_recovers_the_simulated_value(traits: dict) -> None:
    result = genetic_correlation(**traits, n_blocks=100)
    assert abs(result.rg - RHO) < 4 * result.rg_se
    assert abs(result.intercept) < 4 * result.intercept_se
    assert abs(result.h2_1 - H2[0]) < 4 * result.h2_1_se
    assert abs(result.h2_2 - H2[1]) < 4 * result.h2_2_se
    assert result.genetic_covariance == pytest.approx(result.rg * math.sqrt(result.h2_1 * result.h2_2))
    assert result.n_snps == N_SNPS


def test_rg_is_undefined_when_a_heritability_is_not_positive(traits: dict) -> None:
    # chi-square falling with LD score: a negative slope, so a negative heritability
    rng = np.random.default_rng(5)
    ld = traits['ld']
    z1 = rng.normal(size=N_SNPS) * np.sqrt(2 - ld / ld.max())
    result = genetic_correlation(z1, traits['z2'], traits['n1'], traits['n2'], ld, ld, M, n_blocks=100)
    assert result.h2_1 < 0
    assert math.isnan(result.rg)
    assert math.isnan(result.rg_se)
    assert not math.isnan(result.genetic_covariance)


def test_genetic_correlation_rejects_bad_inputs(traits: dict) -> None:
    with pytest.raises(ValueError, match='one length'):
        genetic_correlation(
            traits['z1'][:-1], traits['z2'], traits['n1'], traits['n2'], traits['ld'], traits['w_ld'], M
        )
    with pytest.raises(ValueError, match='jackknife blocks'):
        genetic_correlation(*(traits[k][:50] for k in ('z1', 'z2', 'n1', 'n2', 'ld', 'w_ld')), M, n_blocks=100)


def _own_heritability(traits: dict, trait: int, rows: np.ndarray, edges: np.ndarray) -> regression.Heritability:
    """A trait's heritability on the SNPs `rows`, jackknifed over the blocks `edges` of all the SNPs."""
    z, n, ld = traits[f'z{trait}'][rows], traits[f'n{trait}'][rows], traits['ld'][rows]
    return regression.heritability(
        np.square(z), ld, ld, n, M, twostep=30.0, blocks=jackknife.GenomicBlocks(rows, edges)
    )


@pytest.mark.parametrize('twostep', [None, 30.0])
def test_genomic_blocks_over_every_snp_give_the_estimates_of_equal_blocks(traits: dict, twostep: float | None) -> None:
    chisq, ld, n = np.square(traits['z1']), traits['ld'], traits['n1']
    blocks = jackknife.GenomicBlocks(np.arange(N_SNPS), jackknife.separators(N_SNPS, 100))
    equal = regression.heritability(chisq, ld, ld, n, M, n_blocks=100, twostep=twostep)
    genomic = regression.heritability(chisq, ld, ld, n, M, twostep=twostep, blocks=blocks)
    assert (genomic.total, genomic.intercept) == pytest.approx((equal.total, equal.intercept), rel=1e-12)
    if twostep is None:
        # the same blocks: the jackknife is the same too
        assert genomic.total_delete_values == pytest.approx(equal.total_delete_values, rel=1e-12)
        assert genomic.total_se == pytest.approx(equal.total_se, rel=1e-12)
    else:
        # LDSC cuts the blocks of a two-step fit on the SNPs of its first step
        assert genomic.total_se == pytest.approx(equal.total_se, rel=0.1)


def test_a_genomic_block_without_snps_leaves_the_estimate_unchanged(traits: dict) -> None:
    edges = jackknife.separators(N_SNPS, 100)
    rows = np.flatnonzero((np.arange(N_SNPS) < edges[40]) | (np.arange(N_SNPS) >= edges[42]))
    fit = _own_heritability(traits, 1, rows, edges)
    assert fit.total_delete_values[40:42] == pytest.approx([fit.total, fit.total])
    assert len(set(np.round(fit.total_delete_values, 12))) > 90


def test_given_heritability_matches_the_pair_fit_when_the_traits_share_every_snp(traits: dict) -> None:
    rows, edges = np.arange(N_SNPS), jackknife.separators(N_SNPS, 100)
    first, second = _own_heritability(traits, 1, rows, edges), _own_heritability(traits, 2, rows, edges)
    given = genetic_correlation_given_heritability(
        **traits, first=first, second=second, blocks=jackknife.GenomicBlocks(rows, edges)
    )
    pair = genetic_correlation(**traits, n_blocks=100)
    for name in ('rg', 'genetic_covariance', 'intercept', 'h2_1', 'h2_2', 'h2_1_intercept', 'h2_2_intercept'):
        assert getattr(given, name) == pytest.approx(getattr(pair, name), rel=1e-9), name
    for name in ('rg_se', 'genetic_covariance_se', 'intercept_se', 'h2_1_se', 'h2_2_se'):
        assert getattr(given, name) == pytest.approx(getattr(pair, name), rel=0.1), name


def test_given_heritability_takes_each_trait_as_fitted_on_its_own_snps(traits: dict) -> None:
    # the first trait has two SNPs in three, the second three in four: they share half
    snps = np.arange(N_SNPS)
    own = (np.flatnonzero(snps % 3 != 0), np.flatnonzero(snps % 4 != 0))
    both = np.intersect1d(*own)
    edges = jackknife.separators(N_SNPS, 100)
    first, second = _own_heritability(traits, 1, own[0], edges), _own_heritability(traits, 2, own[1], edges)
    result = genetic_correlation_given_heritability(
        traits['z1'][both],
        traits['z2'][both],
        traits['n1'][both],
        traits['n2'][both],
        traits['ld'][both],
        traits['ld'][both],
        M,
        first,
        second,
        jackknife.GenomicBlocks(both, edges),
    )
    assert result.n_snps == len(both) == N_SNPS // 2
    assert (result.h2_1, result.h2_2) == (first.total, second.total)
    assert abs(result.rg - RHO) < 4 * result.rg_se
    assert result.rg == pytest.approx(result.genetic_covariance / math.sqrt(first.total * second.total))
    # the ratio is jackknifed from the three fits' delete values, block by block
    pair = regression.genetic_covariance(
        traits['z1'][both],
        traits['z2'][both],
        traits['ld'][both],
        traits['ld'][both],
        traits['n1'][both],
        traits['n2'][both],
        M,
        first,
        second,
        twostep=30.0,
        blocks=jackknife.GenomicBlocks(both, edges),
    )
    _, se = jackknife.ratio(
        result.rg, pair.total_delete_values, np.sqrt(first.total_delete_values * second.total_delete_values)
    )
    assert result.rg_se == pytest.approx(se)


def test_given_heritability_needs_fits_over_the_blocks_of_the_pair(traits: dict) -> None:
    rows = np.arange(N_SNPS)
    first = _own_heritability(traits, 1, rows, jackknife.separators(N_SNPS, 100))
    second = _own_heritability(traits, 2, rows, jackknife.separators(N_SNPS, 50))
    blocks = jackknife.GenomicBlocks(rows, jackknife.separators(N_SNPS, 100))
    with pytest.raises(ValueError, match='jackknife blocks'):
        genetic_correlation_given_heritability(**traits, first=first, second=second, blocks=blocks)
