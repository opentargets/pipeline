"""Tests for the genetic correlation tasks: representatives, munge and pairs."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import polars as pl
import pytest

from pts.pyspark import genetic_correlation_munge
from pts.pyspark.genetic_correlation_munge import _munge_task, _reusable
from pts.pyspark.genetic_correlation_pairs import _previous
from pts.schemas.genetic_correlation import (
    genetic_correlation_schema,
    heritability_schema,
    missing_heritability_schema,
    munged_schema,
    representatives_schema,
)
from pts.transformers.genetic_correlation.munge import MUNGE_VERSION, munge_one, munge_study, panel_size, read_panel
from pts.transformers.genetic_correlation.pairs import (
    Panel,
    Study,
    Tile,
    assemble,
    heritabilities,
    parameters,
    results,
    run_heritability,
    run_tile,
    shared,
    tiles,
)
from pts.transformers.genetic_correlation.previous import previous_path
from pts.transformers.genetic_correlation.representatives import (
    ld_ancestry,
    representative_changes,
    representatives,
)
from pts.transformers.genetic_correlation.settings import (
    MungeDestination,
    MungeSettings,
    MungeSource,
    PairsDestination,
    PairsSettings,
    PairsSource,
)
from pts.transformers.study import QualityFlag
from pts.transformers.utils.dataset import scan_dataset


def _study(
    study_id: str,
    diseases: list[str],
    *,
    populations: list[tuple[str, float]] | None = None,
    cases: int | None = 20_000,
    controls: int | None = 20_000,
    samples: int = 40_000,
    quality: list[str] | None = None,
    flags: list[str] | None = None,
    study_type: str = 'gwas',
    sumstats: bool = True,
    significant: float = 100.0,
) -> dict:
    return {
        'studyId': study_id,
        'studyType': study_type,
        'diseaseIds': diseases,
        'traitFromSourceMappedIds': diseases,
        'nCases': cases,
        'nControls': controls,
        'nSamples': samples,
        'ldPopulationStructure': [
            {'ldPopulation': p, 'relativeSampleSize': w} for p, w in (populations or [('nfe', 1.0)])
        ],
        'qualityControls': quality,
        'analysisFlags': flags,
        'hasSumstats': sumstats,
        'sumstatQCValues': [
            {'QCCheckName': 'gc_lambda', 'QCCheckValue': 1.0},
            {'QCCheckName': 'n_variants_sig', 'QCCheckValue': significant},
        ],
    }


def _h2(
    study_id: str, h2: float = 0.2, se: float = 0.02, lambda_gc: float | None = 1.1, status: str = 'success'
) -> dict:
    return {'studyId': study_id, 'runStatus': status, 'h2': h2, 'h2_se': se, 'lambda_gc': lambda_gc}


STUDIES = [
    _study('BIG', ['D1']),
    _study('SMALL', ['D1'], cases=5_000, controls=5_000),
    _study('QC', ['D1'], quality=[QualityFlag.FAILED_PZ_CHECK.value]),
    _study('FLAG', ['D1'], flags=['pQTL']),
    _study('EAS', ['D1'], populations=[('eas', 0.95), ('nfe', 0.05)]),
    _study('MIXED', ['D1'], populations=[('nfe', 0.85), ('sas', 0.15)]),
    _study('NOSIG', ['D1'], significant=0.0),
    _study('NOH2', ['D1']),
    _study('WEAKH2', ['D1']),
    _study('QUANT', ['D2', 'D3'], cases=None, controls=None, samples=30_000),
    _study('LOWZ', ['D2'], cases=None, controls=None, samples=100_000),
    _study('TINY', ['D2'], cases=None, controls=None, samples=5_000),
    _study('QTL', ['D3'], study_type='eqtl'),
]
EXCLUDED_STUDIES = [
    _study('PZ', ['D1', 'D4'], quality=[QualityFlag.FAILED_PZ_CHECK.value]),
    _study('PZGC', ['D4'], quality=[QualityFlag.FAILED_PZ_CHECK.value, QualityFlag.FAILED_GC_LAMBDA_CHECK.value]),
    _study('BETA', ['D5'], quality=[QualityFlag.FAILED_MEAN_BETA_CHECK.value]),
]
HERITABILITY = [
    _h2('BIG'),
    _h2('SMALL'),
    _h2('QC'),
    _h2('FLAG'),
    _h2('EAS'),
    _h2('MIXED'),
    _h2('NOSIG'),
    _h2('NOH2', status='error'),
    _h2('WEAKH2', h2=0.1),
    _h2('QUANT', lambda_gc=None),
    _h2('LOWZ', se=0.025),
    _h2('TINY'),
    _h2('QTL'),
    _h2('PZ'),
    _h2('PZGC', se=0.01),
    _h2('BETA'),
]
# lead p-values as mantissa and exponent: SMALL's two significant loci outrank BIG's one, whose
# 1e-6 leads do not count; every ineligible study has more
LEADS = [
    ('BIG', 1.0, -10),
    ('BIG', 1.0, -6),
    ('BIG', 1.0, -6),
    ('SMALL', 5.0, -8),
    ('SMALL', 1.0, -400),
    *[(study, 1.0, -20) for study in ('QC', 'FLAG', 'EAS', 'MIXED', 'NOSIG', 'WEAKH2', 'PZ', 'PZGC') for _ in range(3)],
]


def _representatives_destination(root: Path) -> dict[str, str]:
    return {
        'representatives': str(root / 'representatives'),
        'changes': str(root / 'changes'),
        'missing_heritability': str(root / 'missing_heritability'),
    }


@pytest.fixture
def inputs(tmp_path: Path) -> dict[str, str]:
    names = ('study', 'excluded_study', 'heritability', 'credible_set', 'credible_set_variant')
    paths = {name: str(tmp_path / f'{name}.parquet') for name in names}
    studies = pl.DataFrame(STUDIES + EXCLUDED_STUDIES)
    excluded = pl.col('studyId').is_in([study['studyId'] for study in EXCLUDED_STUDIES])
    studies.filter(~excluded).write_parquet(paths['study'])
    studies.filter(excluded).write_parquet(paths['excluded_study'])
    pl.DataFrame(HERITABILITY).write_parquet(paths['heritability'])
    sets = pl.DataFrame(LEADS, schema=['studyId', 'pValueMantissa', 'pValueExponent'], orient='row').with_row_index()
    sets = sets.with_columns(
        pl.format('cs{}', 'index').alias('id'), pl.format('1_{}_A_G', 'index').alias('leadVariantId')
    )
    sets.select('id', 'studyId', 'leadVariantId').write_parquet(paths['credible_set'])
    leads = sets.select(pl.col('id').alias('credibleSetId'), pl.col('leadVariantId').alias('variantId'), '^pValue.*$')
    # every credible set also has a variant more significant than its lead, which does not count
    others = leads.with_columns(pl.lit('1_0_C_T').alias('variantId'), pl.lit(-500, pl.Int64).alias('pValueExponent'))
    pl.concat([leads, others]).write_parquet(paths['credible_set_variant'])
    return paths


def test_ld_ancestry_takes_the_dominant_population_and_its_share() -> None:
    frame = pl.DataFrame({
        'studyId': ['a', 'b', 'c', 'd', 'e'],
        'ldPopulationStructure': [
            [{'ldPopulation': 'EAS', 'relativeSampleSize': 0.6}, {'ldPopulation': 'nfe', 'relativeSampleSize': 0.4}],
            [{'ldPopulation': 'afr', 'relativeSampleSize': 0.5}, {'ldPopulation': 'nfe', 'relativeSampleSize': 0.5}],
            [{'ldPopulation': 'afr', 'relativeSampleSize': 0.5}, {'ldPopulation': 'amr', 'relativeSampleSize': 0.5}],
            [{'ldPopulation': 'sas', 'relativeSampleSize': 0.25}, {'ldPopulation': 'nfe', 'relativeSampleSize': 0.75}],
            [{'ldPopulation': 'sas', 'relativeSampleSize': 1.0}],
        ],
    })
    result = ld_ancestry(frame.lazy()).collect().sort('studyId')
    assert result.select('studyId', 'ldAncestry').rows() == [('a', 'eas'), ('b', 'nfe'), ('c', 'afr'), ('d', 'nfe')]
    assert result['ancestryShare'].to_list() == pytest.approx([0.6, 0.5, 0.5, 0.75])


def test_representatives_choose_the_study_with_the_most_significant_loci(
    inputs: dict[str, str], tmp_path: Path
) -> None:
    destination = _representatives_destination(tmp_path)
    representatives(inputs, destination, {}, Mock())
    result = scan_dataset(destination['representatives']).collect().sort('diseaseId')
    assert result.schema == representatives_schema
    # D2's studies have no significant loci, so the higher heritability z-score wins over the larger sample;
    # the excluded studies are not read by default
    assert result.select('diseaseId', 'ldAncestry', 'studyId').rows() == [
        ('D1', 'nfe', 'SMALL'),
        ('D2', 'nfe', 'QUANT'),
        ('D3', 'nfe', 'QUANT'),
    ]
    small = result.row(0, named=True)
    assert small['effectiveSampleSize'] == 10_000
    assert small['ancestryShare'] == 1.0
    assert small['nSignificantVariants'] == 100
    assert small['nSignificantCredibleSets'] == 2
    assert small['h2ZScore'] == pytest.approx(10)
    assert small['lambdaGc'] == 1.1
    assert not small['excludedFromRelease']


def test_representatives_can_include_another_ancestry(inputs: dict[str, str], tmp_path: Path) -> None:
    destination = _representatives_destination(tmp_path)
    representatives(inputs, destination, {'ancestries': ['nfe', 'eas']}, Mock())
    result = (
        scan_dataset(destination['representatives']).collect().filter(pl.col('diseaseId') == 'D1').sort('ldAncestry')
    )
    assert result['studyId'].to_list() == ['EAS', 'SMALL']


def test_representatives_fall_back_on_studies_excluded_only_for_tolerated_checks(
    inputs: dict[str, str], tmp_path: Path
) -> None:
    destination = _representatives_destination(tmp_path)
    representatives(inputs, destination, {'include_excluded_studies': True}, Mock())
    result = scan_dataset(destination['representatives']).collect().sort('diseaseId')
    # PZ has more loci than SMALL but is only a fallback; PZGC also failed the GC lambda check;
    # BETA has no credible sets, so an unknown count rather than none
    assert result.select('diseaseId', 'studyId', 'excludedFromRelease', 'nSignificantCredibleSets').rows() == [
        ('D1', 'SMALL', False, 2),
        ('D2', 'QUANT', False, 0),
        ('D3', 'QUANT', False, 0),
        ('D4', 'PZ', True, 3),
        ('D5', 'BETA', True, None),
    ]


def test_representatives_fall_back_only_with_the_excluded_studies(inputs: dict[str, str], tmp_path: Path) -> None:
    del inputs['excluded_study']
    with pytest.raises(ValueError, match='excluded_study'):
        representatives(inputs, _representatives_destination(tmp_path), {'include_excluded_studies': True}, Mock())


def test_representatives_list_the_studies_eligible_but_for_a_heritability_estimate(
    inputs: dict[str, str], tmp_path: Path
) -> None:
    estimates = pl.read_parquet(inputs['heritability']).filter(pl.col('studyId') != 'BIG')
    estimates.write_parquet(inputs['heritability'])
    destination = _representatives_destination(tmp_path)
    representatives(inputs, destination, {}, Mock())
    missing = scan_dataset(destination['missing_heritability']).collect()
    assert missing.schema == missing_heritability_schema
    # BIG has no run, NOH2 a failed one; WEAKH2 and LOWZ have an estimate, though below the thresholds
    assert missing.select('studyId', 'heritabilityRunStatus').rows() == [('BIG', None), ('NOH2', 'error')]
    assert missing.row(0, named=True)['diseaseIds'] == ['D1']


def test_representatives_read_a_study_index_with_enums(inputs: dict[str, str], tmp_path: Path) -> None:
    population = pl.Enum(['nfe', 'eas', 'sas'])
    structure = pl.List(pl.Struct({'ldPopulation': population, 'relativeSampleSize': pl.Float64}))
    pl.read_parquet(inputs['study']).cast({
        'studyType': pl.Enum(['gwas', 'eqtl']),
        'ldPopulationStructure': structure,
    }).write_parquet(inputs['study'])
    destination = _representatives_destination(tmp_path)
    representatives(inputs, destination, {}, Mock())
    result = scan_dataset(destination['representatives']).collect().sort('diseaseId')
    assert result['studyId'].to_list() == ['SMALL', 'QUANT', 'QUANT']


def _sumstats(rng: np.random.Generator, positions: np.ndarray, *, sample_size: float | None) -> pl.DataFrame:
    return pl.DataFrame({
        'studyId': 'S',
        'variantId': [f'1_{p}_A_G' for p in positions],
        'chromosome': '1',
        'position': positions,
        'beta': rng.normal(size=len(positions)),
        'standardError': np.abs(rng.normal(size=len(positions))) + 0.1,
        'sampleSize': sample_size,
    })


@pytest.fixture
def munge_inputs(tmp_path: Path) -> tuple[dict[str, str], dict[str, str]]:
    rng = np.random.default_rng(0)
    positions = np.arange(100, 1100, 10)
    sumstats = tmp_path / 'sumstats'
    for study_id, size in (('S1', 1000.0), ('S2', None)):
        (sumstats / study_id).mkdir(parents=True)
        frame = _sumstats(rng, positions, sample_size=size).with_columns(pl.lit(study_id).alias('studyId'))
        # a variant with no effect, one with a non-positive error and a duplicate key are dropped;
        # the first two are panel positions, the panel covering every other position
        frame[2, 'beta'] = None
        frame[4, 'standardError'] = 0.0
        pl.concat([frame, frame.tail(1)]).write_parquet(sumstats / study_id / 'part-0.parquet')
    ldscore = tmp_path / 'ldscore'
    ldscore.mkdir()
    # the panel covers every other position, one with the alleles the other way round, and one rare SNP
    panel = pl.DataFrame({
        'CHR': '1',
        'BP': positions[::2],
        'ref': 'A',
        'alt': 'G',
        'AC': 10,
        'AF': 0.3,
        'AN': 100,
        'homozygote_count': 0,
        'L2': rng.gamma(4.0, 25.0, size=len(positions[::2])),
        'BP_hg38': positions[::2],
    })
    panel[0, 'ref'], panel[0, 'alt'] = 'G', 'A'
    panel[1, 'AF'] = 0.01
    panel.write_csv(ldscore / 'panel_nfe.csv', separator='\t')
    reps = tmp_path / 'representatives'
    reps.mkdir()
    pl.DataFrame({
        'studyId': ['S1', 'S2'],
        'ldAncestry': 'nfe',
        'effectiveSampleSize': [1000.0, 2500.0],
    }).write_parquet(reps / 'part-0.parquet')
    source = {'representatives': str(reps), 'ldscore': str(ldscore), 'sumstats': str(sumstats)}
    destination = {'munged': str(tmp_path / 'munged'), 'panels': str(tmp_path / 'panels')}
    return source, destination


def test_munge_one_joins_a_study_to_its_panel(munge_inputs: tuple[dict, dict], tmp_path: Path) -> None:
    source, destination = munge_inputs
    panel = read_panel(f'{source["ldscore"]}/panel_nfe.csv', tmp_path / 'panel')
    assert panel_size(panel, 0.05) == 49
    for study in pl.read_parquet(f'{source["representatives"]}/*.parquet').iter_rows(named=True):
        n_snps = munge_one(study, panel, source['sumstats'], destination['munged'], tmp_path / 'scratch')
        assert n_snps == 48
    s1 = pl.read_parquet(f'{destination["munged"]}/nfe/S1.parquet')
    s2 = pl.read_parquet(f'{destination["munged"]}/nfe/S2.parquet')
    assert s1.schema == munged_schema
    # 50 panel SNPs, minus the one with no effect and the one with no error
    assert s1.height == 48
    assert s1['snp'].is_sorted()
    assert s1['sampleSize'].unique().to_list() == [1000.0]
    assert s2['sampleSize'].unique().to_list() == [2500.0]
    assert s1['snp'].to_list() == s2['snp'].to_list()
    # the panel lists position 100 as G>A and the study as A>G: kept, with the z-score negated
    raw = pl.read_parquet(f'{source["sumstats"]}/S1/part-0.parquet').row(0, named=True)
    swapped = panel.filter(pl.col('position') == 100)['snp'][0]
    assert s1.filter(pl.col('snp') == swapped)['z'][0] == pytest.approx(-raw['beta'] / raw['standardError'])


def _munge_models(source: dict[str, str], destination: dict[str, str]) -> tuple[MungeSource, MungeDestination]:
    studies = str(Path(destination['munged']).parent / 'munged_studies')
    return MungeSource.model_validate(source), MungeDestination.model_validate(destination | {'studies': studies})


def test_a_study_that_cannot_be_munged_is_recorded(
    munge_inputs: tuple[dict, dict], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(genetic_correlation_munge, '_RETRY_SECONDS', 0.0)
    sources, destinations = _munge_models(*munge_inputs)
    options = MungeSettings(ldscore_template='panel_{ancestry}.csv')
    study = {'ldAncestry': 'nfe', 'effectiveSampleSize': 1000.0, 'previousMunged': None, 'previousSnps': None}
    munged = _munge_task(study | {'studyId': 'S1'}, sources, destinations, options)
    assert (munged['nSnps'], munged['error'], munged['isReused']) == (48, None, False)
    # no summary statistics of this study
    failed = _munge_task(study | {'studyId': 'S9'}, sources, destinations, options)
    assert failed['nSnps'] is None and failed['isReused'] is False
    assert failed['error'] is not None and 'S9' in failed['error']
    assert not Path(destinations.munged, 'nfe', 'S9.parquet').exists()


def test_a_study_whose_previous_file_cannot_be_copied_is_munged(
    munge_inputs: tuple[dict, dict], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(genetic_correlation_munge, '_RETRY_SECONDS', 0.0)
    sources, destinations = _munge_models(*munge_inputs)
    options = MungeSettings(ldscore_template='panel_{ancestry}.csv')
    study = {'studyId': 'S1', 'ldAncestry': 'nfe', 'effectiveSampleSize': 1000.0, 'previousSnps': 7}
    previous = tmp_path / 'previous' / 'S1.parquet'
    missing = _munge_task(study | {'previousMunged': str(previous)}, sources, destinations, options)
    assert (missing['nSnps'], missing['error'], missing['isReused']) == (48, None, False)
    previous.parent.mkdir()
    Path(destinations.munged, 'nfe', 'S1.parquet').rename(previous)
    copied = _munge_task(study | {'previousMunged': str(previous)}, sources, destinations, options)
    assert (copied['nSnps'], copied['error'], copied['isReused']) == (7, None, True)
    assert Path(destinations.munged, 'nfe', 'S1.parquet').exists()


def test_munge_keeps_one_entry_of_a_snp_listed_several_times(tmp_path: Path) -> None:
    panel = pl.DataFrame({
        'CHR': '1',
        'BP_hg38': [100, 100, 200],
        'ref': 'A',
        'alt': 'G',
        'L2': [9.0, 3.0, 5.0],
    })
    panel.write_csv(tmp_path / 'panel.csv', separator='\t')
    panel = read_panel(str(tmp_path / 'panel.csv'), tmp_path / 'scratch')
    # the panel's own duplicate keeps its lowest LD score
    assert panel.select('snp', 'position', 'ldScore').rows() == [(0, 100, 3.0), (1, 200, 5.0)]
    sumstats = pl.DataFrame({
        'variantId': ['1_100_A_G', '1_100_G_A', '1_100_A_G', '1_200_A_G', '1_200_A_G'],
        'chromosome': '1',
        'position': [100, 100, 100, 200, 200],
        'beta': [0.4, 0.5, 0.1, 0.3, -0.2],
        'standardError': 0.1,
        'sampleSize': 10.0,
    })
    # a direct match before a swapped one, then the lowest z-score, whatever the order of the rows
    for frame in (sumstats, sumstats.reverse()):
        munged = munge_study(frame.lazy(), None, panel)
        assert munged.select('snp', 'z').rows() == [(0, pytest.approx(1.0)), (1, pytest.approx(-2.0))]


def _munged(
    rng: np.random.Generator, positions: np.ndarray, ld: np.ndarray, genetic: np.ndarray, n: float
) -> pl.DataFrame:
    return pl.DataFrame({
        'snp': np.arange(len(positions)),
        'z': np.sqrt(n) * genetic + rng.normal(size=len(positions)),
        'sampleSize': n,
        'ldScore': ld,
    }).cast(munged_schema)


PANELS = {'nfe': Panel(n_snps=3000, m_snps=100_000)}


@pytest.fixture
def pairs_inputs(tmp_path: Path) -> tuple[dict[str, str], str]:
    rng = np.random.default_rng(1)
    n_snps, m = 3000, 1e5
    positions = np.arange(n_snps) * 100
    ld = rng.gamma(4.0, 25.0, size=n_snps)
    g1 = rng.normal(size=n_snps) * np.sqrt(0.3 * ld / m)
    g2 = 0.8 * g1 + rng.normal(size=n_snps) * np.sqrt(0.36 * 0.3 * ld / m)
    g3 = rng.normal(size=n_snps) * np.sqrt(0.3 * ld / m)
    munged = tmp_path / 'munged' / 'nfe'
    munged.mkdir(parents=True)
    for study_id, genetic in (('A', g1), ('B', g2), ('C', g3)):
        _munged(rng, positions, ld, genetic, 50_000.0).write_parquet(munged / f'{study_id}.parquet')
    studies = tmp_path / 'studies'
    studies.mkdir()
    pl.DataFrame({'studyId': ['A', 'B', 'C'], 'ldAncestry': 'nfe', 'nSnps': n_snps, 'isUsable': True}).write_parquet(
        studies / 'part-0.parquet'
    )
    source = {'studies': str(studies), 'munged': str(tmp_path / 'munged')}
    return source, str(tmp_path / 'output')


def test_tiles_cover_every_pair_within_an_ancestry_once() -> None:
    ids = [f's{i:02d}' for i in range(7)]
    studies = pl.DataFrame({'ldAncestry': ['nfe'] * 7 + ['eas'] * 2, 'studyId': [*ids, 'x', 'y']})
    work = tiles(studies, 3)
    pairs = [(tile.ancestry, *pair) for tile in work for pair in tile.pairs()]
    assert sorted(pairs) == sorted(
        [('nfe', a, b) for i, a in enumerate(ids) for b in ids[i + 1 :]] + [('eas', 'x', 'y')]
    )
    assert len(pairs) == len(set(pairs))
    assert max(len(set(tile.left + tile.right)) for tile in work) <= 6


def test_shared_snps_are_matched_in_genomic_order() -> None:
    left = Study(np.array([2, 5, 9, 11]), np.zeros(4), np.ones(4), np.ones(4))
    right = Study(np.array([1, 5, 9, 12]), np.zeros(4), np.ones(4), np.ones(4))
    i, j = shared(left, right)
    assert left.snp[i].tolist() == right.snp[j].tolist() == [5, 9]


def _fits(source: dict[str, str], tmp_path: Path, options: PairsSettings) -> pl.DataFrame:
    studies = pl.read_parquet(f'{source["studies"]}/*.parquet')
    keys = list(studies.select('ldAncestry', 'studyId').iter_rows())
    rows = run_heritability(keys, source['munged'], PANELS, options, tmp_path / 'scratch')
    return pl.DataFrame(rows, schema=heritability_schema)


def _run_pairs(source: dict[str, str], tmp_path: Path, **settings) -> pl.DataFrame:
    studies = pl.read_parquet(f'{source["studies"]}/*.parquet')
    options = PairsSettings.model_validate(settings)
    fits = heritabilities(_fits(source, tmp_path, options)) if options.heritability == 'study' else None
    rows = [
        row
        for tile in tiles(studies, options.tile_studies)
        for row in run_tile(tile, source['munged'], PANELS, options, tmp_path / 'scratch', fits)
    ]
    return results(rows)


def test_a_tile_off_the_diagonal_pairs_its_two_blocks() -> None:
    assert Tile('nfe', ('a', 'b'), ('c',)).pairs() == [('a', 'c'), ('b', 'c')]
    assert Tile('nfe', ('a', 'b', 'c'), ('a', 'b', 'c')).pairs() == [('a', 'b'), ('a', 'c'), ('b', 'c')]


def test_heritability_is_fitted_once_per_study(pairs_inputs: tuple[dict, str], tmp_path: Path) -> None:
    source, _ = pairs_inputs
    fits = _fits(source, tmp_path, PairsSettings(n_blocks=20))
    assert fits.select('studyId', 'nSnps').rows() == [('A', 3000), ('B', 3000), ('C', 3000)]
    assert fits['error'].null_count() == 3
    assert fits['h2DeleteValues'].list.len().to_list() == [20] * 3
    # simulated at 0.3
    assert ((fits['h2'] - 0.3).abs() < 4 * fits['h2StandardError']).all()
    fit = heritabilities(fits)['nfe', 'A']
    assert (fit.total, fit.total_se, fit.intercept) == fits.select('h2', 'h2StandardError', 'intercept').row(0)
    assert fit.total_delete_values.tolist() == fits['h2DeleteValues'][0].to_list()


def test_a_heritability_that_cannot_be_fitted_is_recorded(pairs_inputs: tuple[dict, str], tmp_path: Path) -> None:
    source, _ = pairs_inputs
    munged = pl.read_parquet(f'{source["munged"]}/nfe/C.parquet')
    # every SNP in one jackknife block: leaving it out leaves nothing to fit
    munged.filter(pl.col('snp') < 100).write_parquet(f'{source["munged"]}/nfe/C.parquet')
    options = PairsSettings(n_blocks=20)
    fits = _fits(source, tmp_path, options)
    failed = fits.filter(pl.col('studyId') == 'C').row(0, named=True)
    assert failed['h2'] is None
    assert failed['error'].startswith('LinAlgError')
    assert sorted(heritabilities(fits)) == [('nfe', 'A'), ('nfe', 'B')]
    result = _run_pairs(source, tmp_path, n_blocks=20)
    assert result.select('leftStudyId', 'rightStudyId', 'runStatus').rows() == [
        ('A', 'B', 'success'),
        ('A', 'C', 'error'),
        ('B', 'C', 'error'),
    ]
    assert result['skipReason'].to_list()[1:] == ['a study of the pair has no heritability fit'] * 2


@pytest.mark.parametrize('heritability', ['study', 'pair'])
def test_pairs_correlate_every_pair(pairs_inputs: tuple[dict, str], tmp_path: Path, heritability: str) -> None:
    source, _ = pairs_inputs
    result = _run_pairs(source, tmp_path, n_blocks=20, tile_studies=2, heritability=heritability)
    assert result.schema == genetic_correlation_schema
    assert result.select('leftStudyId', 'rightStudyId').rows() == [('A', 'B'), ('A', 'C'), ('B', 'C')]
    assert result['runStatus'].to_list() == ['success'] * 3
    assert result['nSnps'].to_list() == [3000] * 3
    assert result['mSnps'].to_list() == [100_000] * 3
    by_pair = {(r['leftStudyId'], r['rightStudyId']): r for r in result.iter_rows(named=True)}
    assert by_pair['A', 'B']['rg'] > 0.5
    assert abs(by_pair['A', 'C']['rg']) < 4 * by_pair['A', 'C']['rgStandardError']
    assert by_pair['A', 'B']['leftH2'] == pytest.approx(by_pair['A', 'C']['leftH2'])


@pytest.mark.parametrize('twostep', [None, 30.0])
def test_the_two_sources_of_heritability_agree_for_studies_sharing_every_snp(
    pairs_inputs: tuple[dict, str], tmp_path: Path, twostep: float | None
) -> None:
    source, _ = pairs_inputs
    by_study = _run_pairs(source, tmp_path, n_blocks=20, twostep=twostep, heritability='study')
    by_pair = _run_pairs(source, tmp_path, n_blocks=20, twostep=twostep, heritability='pair')
    columns = ['rg', 'geneticCovariance', 'intercept', 'leftH2', 'rightH2']
    if twostep is None:
        # the blocks of the panel are then the equal blocks of the pair: the jackknife agrees too
        columns += ['rgStandardError', 'geneticCovarianceStandardError', 'leftH2StandardError']
    for column in columns:
        assert by_study[column].to_list() == pytest.approx(by_pair[column].to_list(), rel=1e-9), column


def test_a_pair_takes_each_heritability_from_all_the_snps_of_its_study(
    pairs_inputs: tuple[dict, str], tmp_path: Path
) -> None:
    source, _ = pairs_inputs
    munged = pl.read_parquet(f'{source["munged"]}/nfe/B.parquet')
    munged.filter(pl.col('snp') % 2 == 0).write_parquet(f'{source["munged"]}/nfe/B.parquet')
    options = PairsSettings(n_blocks=20)
    fits = _fits(source, tmp_path, options).sort('studyId')
    result = _run_pairs(source, tmp_path, n_blocks=20)
    pair = result.row(0, named=True)
    assert (pair['leftStudyId'], pair['rightStudyId'], pair['nSnps']) == ('A', 'B', 1500)
    assert (pair['leftH2'], pair['rightH2']) == (fits['h2'][0], fits['h2'][1])
    assert pair['rg'] > 0.5


def test_pairs_skip_pairs_with_too_few_shared_snps(pairs_inputs: tuple[dict, str], tmp_path: Path) -> None:
    source, _ = pairs_inputs
    result = _run_pairs(source, tmp_path, n_blocks=5000, heritability='pair')
    assert result['runStatus'].to_list() == ['skipped'] * 3
    assert result['skipReason'][0] == '3000 shared SNPs, fewer than 5000 jackknife blocks'
    assert result['rg'].null_count() == 3


def test_representative_changes_compare_each_cell_with_the_previous_run(inputs: dict[str, str], tmp_path: Path) -> None:
    first = _representatives_destination(tmp_path / 'first')
    representatives(inputs, first, {}, Mock())
    assert scan_dataset(first['changes']).collect()['change'].unique().to_list() == ['added']
    second = _representatives_destination(tmp_path / 'second' / 'output')
    representatives({**inputs, 'previous_output': str(tmp_path / 'first')}, second, {}, Mock())
    assert scan_dataset(second['changes']).collect()['change'].unique().to_list() == ['unchanged']


def test_representative_changes_name_every_kind_of_change() -> None:
    def cells(rows: list[tuple[str, str]]) -> pl.DataFrame:
        return pl.DataFrame(rows, schema=['diseaseId', 'studyId'], orient='row').with_columns(
            pl.lit('nfe').alias('ldAncestry')
        )

    current = cells([('D1', 'A'), ('D2', 'B2'), ('D4', 'C')])
    previous = cells([('D1', 'A'), ('D2', 'B1'), ('D3', 'X')])
    changes = representative_changes(current, previous)
    assert changes.select('diseaseId', 'studyId', 'previousStudyId', 'change').rows() == [
        ('D1', 'A', 'A', 'unchanged'),
        ('D2', 'B2', 'B1', 'replaced'),
        ('D3', None, 'X', 'dropped'),
        ('D4', 'C', None, 'added'),
    ]


def test_previous_path_reads_the_same_name_in_the_previous_output(tmp_path: Path) -> None:
    (tmp_path / 'old' / 'munged').mkdir(parents=True)
    assert previous_path(None, 'gs://b/run/output/munged') is None
    assert previous_path(str(tmp_path / 'old'), 'gs://b/run/output/munged') == str(tmp_path / 'old' / 'munged')
    with pytest.raises(FileNotFoundError, match='no'):
        previous_path(str(tmp_path / 'old'), 'gs://b/run/output/panels')


def test_tiles_with_reused_studies_cover_only_the_pairs_with_a_new_study() -> None:
    ids = [f's{i}' for i in range(6)]
    studies = pl.DataFrame({'ldAncestry': 'nfe', 'studyId': ids})
    reused = studies.filter(pl.col('studyId').is_in(['s0', 's1', 's2', 's3']))
    pairs = sorted(pair for tile in tiles(studies, 2, reused) for pair in tile.pairs())
    expected = sorted((a, b) for i, a in enumerate(ids) for b in ids[i + 1 :] if not {a, b} <= {'s0', 's1', 's2', 's3'})
    assert pairs == expected


def _pair_rows(pairs: list[tuple[str, str]], rg: float) -> pl.DataFrame:
    return results([
        {'ldAncestry': 'nfe', 'leftStudyId': a, 'rightStudyId': b, 'runStatus': 'success', 'rg': rg} for a, b in pairs
    ])


def test_assemble_copies_reused_pairs_and_deprecates_the_rest() -> None:
    # previous run: A, B, C, D, F; now D has been dropped, E added, C has too few SNPs and F could not be munged
    previous = _pair_rows([('A', 'B'), ('A', 'C'), ('A', 'D'), ('A', 'F'), ('B', 'C'), ('B', 'D'), ('C', 'D')], 0.5)
    studies = pl.DataFrame({
        'ldAncestry': 'nfe',
        'studyId': ['A', 'B', 'C', 'E', 'F'],
        'error': [None, None, None, None, 'FileNotFoundError: no summary statistics'],
        'isUsable': [True, True, False, True, False],
        'isReused': [True, True, True, False, False],
    })
    reused = pl.DataFrame({'ldAncestry': 'nfe', 'studyId': ['A', 'B']})
    computed = _pair_rows([('A', 'E'), ('B', 'E')], 0.1)
    output = assemble(computed, studies, previous, reused)
    current = output.filter(~pl.col('isDeprecated'))
    assert current.select('leftStudyId', 'rightStudyId', 'rg').rows() == [
        ('A', 'B', 0.5),
        ('A', 'E', 0.1),
        ('B', 'E', 0.1),
    ]
    deprecated = dict(
        output
        .filter(pl.col('isDeprecated'))
        .select(pl.concat_str('leftStudyId', 'rightStudyId'), 'deprecationReason')
        .iter_rows()
    )
    assert deprecated == {
        'AC': 'C has too few panel SNPs',
        'AD': 'D is no longer a representative study',
        'AF': 'F could not be munged',
        'BC': 'C has too few panel SNPs',
        'BD': 'D is no longer a representative study',
        'CD': 'C has too few panel SNPs; D is no longer a representative study',
    }
    # a later run keeps the deprecated pairs with their reasons, and a pair current again replaces its deprecated row
    later = assemble(
        _pair_rows([('A', 'D')], 0.9),
        studies.vstack(
            pl.DataFrame(
                {'ldAncestry': ['nfe'], 'studyId': ['D'], 'error': [None], 'isUsable': [True], 'isReused': [False]},
                schema=studies.schema,
            )
        ),
        output,
        None,
    )
    assert later.filter(pl.col('leftStudyId') == 'A', pl.col('rightStudyId') == 'D').select(
        'rg', 'isDeprecated'
    ).rows() == [(0.9, False)]
    assert later.filter(pl.col('isDeprecated'))['deprecationReason'].null_count() == 0


def test_munge_reuses_a_study_only_with_the_same_panel_and_version(tmp_path: Path) -> None:
    previous = tmp_path / 'previous'
    for name, frame in {
        'munged_studies': pl.DataFrame({
            'studyId': ['A', 'B', 'D'],
            'ldAncestry': ['nfe', 'eas', 'nfe'],
            'nSnps': [900_000, 800_000, None],
            'error': [None, None, 'OSError: could not be read'],
        }),
        'panels': pl.DataFrame({
            'ldAncestry': ['nfe', 'eas'],
            'mSnps': [1, 1],
            'panelChecksum': ['x', 'y'],
            'mungeVersion': MUNGE_VERSION,
        }),
    }.items():
        (previous / name).mkdir(parents=True)
        frame.write_parquet(previous / name / 'part-0.parquet')
    (previous / 'munged').mkdir()
    studies = pl.DataFrame({
        'studyId': ['A', 'B', 'C', 'D'],
        'ldAncestry': ['nfe', 'eas', 'nfe', 'nfe'],
        'effectiveSampleSize': 1.0,
    })
    # the eas panel changed since the previous run, C is new, and D could not be munged in that run
    panels = pl.DataFrame({
        'ldAncestry': ['nfe', 'eas'],
        'mSnps': [1, 1],
        'panelChecksum': ['x', 'changed'],
        'mungeVersion': MUNGE_VERSION,
    })
    sources = MungeSource(representatives='r', ldscore='l', sumstats='s', previous_output=str(previous))
    run = tmp_path / 'run' / 'output'
    destinations = MungeDestination(
        munged=str(run / 'munged'), studies=str(run / 'munged_studies'), panels=str(run / 'panels')
    )
    reusable = _reusable(studies, panels, sources, destinations).sort('studyId')
    assert reusable.select('studyId', 'previousSnps').rows() == [
        ('A', 900_000),
        ('B', None),
        ('C', None),
        ('D', None),
    ]
    assert reusable['previousMunged'][0] == f'{previous}/munged/nfe/A.parquet'


def _previous_run(root: Path, options: PairsSettings) -> None:
    """The outputs a run of the pairs step leaves for the next: studies A to D, D with a failed fit."""
    fit = dict.fromkeys(heritability_schema) | {
        'ldAncestry': 'nfe',
        'h2': 0.2,
        'h2DeleteValues': [0.2],
        'isReused': False,
    }
    frames = {
        'genetic_correlation': _pair_rows([('A', 'B'), ('A', 'C'), ('B', 'C')], 0.5),
        'parameters': parameters(options),
        'munged_studies': pl.DataFrame({
            'studyId': ['A', 'B', 'C', 'D'],
            'ldAncestry': 'nfe',
            'nSnps': 9,
            'isUsable': [True, True, False, True],
        }),
        'heritability': pl.DataFrame(
            [fit | {'studyId': 'A'}, fit | {'studyId': 'B'}, fit | {'studyId': 'D', 'h2': None, 'error': 'x'}],
            schema=heritability_schema,
        ),
    }
    for name, frame in frames.items():
        (root / name).mkdir(parents=True)
        frame.write_parquet(root / name / 'part-0.parquet')


def test_pairs_reuse_the_studies_the_previous_run_fitted_with_the_same_parameters(tmp_path: Path) -> None:
    options = PairsSettings()
    _previous_run(tmp_path / 'previous', options)
    run = tmp_path / 'run' / 'output'
    sources = PairsSource(
        studies=str(run / 'munged_studies'),
        munged=str(run / 'munged'),
        panels=str(run / 'panels'),
        previous_output=str(tmp_path / 'previous'),
    )
    destinations = PairsDestination(
        heritability=str(run / 'heritability'),
        genetic_correlation=str(run / 'genetic_correlation'),
        parameters=str(run / 'parameters'),
    )
    # A, C and D are munged files copied from the previous run, B was munged again, E is new
    studies = pl.DataFrame({
        'studyId': ['A', 'B', 'C', 'D', 'E'],
        'ldAncestry': 'nfe',
        'isUsable': True,
        'isReused': [True, False, True, True, False],
    })
    # a copied study the run no longer finds usable is not reused
    unusable = studies.with_columns(pl.col('studyId').ne('A').alias('isUsable'))
    still_reused = _previous(sources, destinations, unusable, options)[1]
    assert still_reused is not None and sorted(still_reused['studyId']) == ['D']
    previous, reused, fits = _previous(sources, destinations, studies, options)
    assert previous is not None and reused is not None and fits is not None
    assert previous.height == 3
    # C was not correlated in the previous run; D was, and its failed fit is reused as it is
    assert sorted(reused['studyId']) == ['A', 'D']
    assert dict(fits.select('studyId', 'error').iter_rows()) == {'A': None, 'D': 'x'}
    # other parameters: nothing is reused, and the previous pairs are still known, to be deprecated
    previous, reused, fits = _previous(sources, destinations, studies, PairsSettings(n_blocks=100))
    assert previous is not None and reused is None and fits is None
    # the size of the tiles is not a parameter of the estimates
    assert _previous(sources, destinations, studies, PairsSettings(tile_studies=3, min_tiles=7))[1] is not None
