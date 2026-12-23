"""The fine-mapping planner step: one task per route, configured in config.yaml."""

import copy
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import yaml
from pydantic import ValidationError

from gentropy.dataset.fine_mapping import FineMappingRoute
from pts.transformers.fine_mapping_planner import FineMappingPlannerSettings, SuSiEParameters, fine_mapping_planner
from pts.transformers.study import AnalysisFlag, QualityFlag, validate_ccs
from pts.transformers.utils.dataset import write_dataset
from tests.gentropy.studies import flag, studies, study_row

CONFIG = Path(__file__).resolve().parents[1] / 'config.yaml'
TASKS = {
    FineMappingRoute(task['settings']['route']): task
    for task in yaml.safe_load(CONFIG.read_text())['steps']['fine_mapping_planner']
}


def _settings(route: FineMappingRoute, **parameters: Any) -> dict[str, Any]:
    """The configured settings of the `route` task, with `parameters` overriding its constraint set's."""
    settings = copy.deepcopy(TASKS[route]['settings'])
    settings['constraint_set_parameters'] = {**settings['constraint_set_parameters'], **parameters}
    return settings


def _resolve_eligibility(
    row: dict[str, Any], route: FineMappingRoute = FineMappingRoute.MULTI_SUSIE_ROUTE, **parameters: Any
) -> dict[str, Any]:
    constraint_set = FineMappingPlannerSettings.model_validate(_settings(route, **parameters)).constraint_set()
    return next(constraint_set.resolve(validate_ccs(studies(row).lazy()).collect()).df.iter_rows(named=True))


def _row(ld_population_structure: list[tuple[str, float]], **overrides: object) -> dict[str, Any]:
    return study_row('GCST90002357', ['EFO_0004340'], ld_population_structure, **{'n_samples': 100_000, **overrides})


def test_the_config_has_one_task_per_route() -> None:
    assert set(TASKS) == set(FineMappingRoute)
    assert len({task['destination'] for task in TASKS.values()}) == len(FineMappingRoute)


@pytest.mark.parametrize(
    ('route', 'other'),
    [
        pytest.param(FineMappingRoute.PICS_ROUTE, FineMappingRoute.SUSIE_ROUTE, id='pics given susie parameters'),
        pytest.param(FineMappingRoute.SUSIE_ROUTE, FineMappingRoute.MULTI_SUSIE_ROUTE, id='susie given multi_susie'),
        pytest.param(FineMappingRoute.MULTI_SUSIE_ROUTE, FineMappingRoute.SUSIE_ROUTE, id='multi_susie given susie'),
    ],
)
def test_a_route_refuses_the_parameters_of_another(route: FineMappingRoute, other: FineMappingRoute) -> None:
    settings = {
        **TASKS[route]['settings'],
        'constraint_set_parameters': TASKS[other]['settings']['constraint_set_parameters'],
    }
    with pytest.raises(ValidationError):
        FineMappingPlannerSettings.model_validate(settings)


@pytest.mark.parametrize(
    ('route', 'parameters'),
    [
        pytest.param(
            FineMappingRoute.PICS_ROUTE, {'allowed_study_types': ['gwas', 'not_a_study_type']}, id='study type'
        ),
        pytest.param(FineMappingRoute.SUSIE_ROUTE, {'allowed_ancestries': ['nfe', 'mars']}, id='LD population'),
        pytest.param(FineMappingRoute.SUSIE_ROUTE, {'disallowed_reasons': ['NOT_A_FLAG']}, id='QC flag'),
        pytest.param(FineMappingRoute.SUSIE_ROUTE, {'relative_sample_size_threshold': 1.5}, id='share above 1'),
    ],
)
def test_parameters_outside_their_vocabulary_are_refused(route: FineMappingRoute, parameters: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        FineMappingPlannerSettings.model_validate(_settings(route, **parameters))


def test_flags_are_configured_by_name() -> None:
    parameters = FineMappingPlannerSettings.model_validate(
        _settings(FineMappingRoute.SUSIE_ROUTE)
    ).constraint_set_parameters
    assert isinstance(parameters, SuSiEParameters)
    assert QualityFlag.FAILED_GC_LAMBDA_CHECK in parameters.disallowed_reasons
    assert AnalysisFlag.CASE_CASE_STUDY in parameters.disallowed_flags


@pytest.mark.parametrize(
    'route', [FineMappingRoute.MULTI_SUSIE_ROUTE, FineMappingRoute.SUSHIE_ROUTE, FineMappingRoute.SUSIE_ROUTE]
)
@pytest.mark.parametrize(
    ('population', 'expected'),
    [
        pytest.param('nfe', True, id='nfe'),
        pytest.param('csa', True, id='csa'),
        pytest.param('afr', True, id='afr'),
        pytest.param('eas', False, id='eas has no LD panel'),
        pytest.param('fin', False, id='fin has no LD panel'),
    ],
)
def test_the_susie_and_sushie_routes_allow_the_populations_with_an_ld_panel(
    population: str, expected: bool, route: FineMappingRoute
) -> None:
    row = _resolve_eligibility(_row([(population, 1.0)]), route=route)
    assert flag(row, 'hasAllowedMajorAncestry') is expected


@pytest.mark.parametrize(
    ('study_type', 'expected'),
    [
        pytest.param('gwas', True, id='gwas'),
        pytest.param('pqtl', True, id='pqtl'),
        pytest.param('eqtl', False, id='eqtl'),
    ],
)
def test_susie_plans_gwas_and_pqtl_studies(study_type: str, expected: bool) -> None:
    row = _resolve_eligibility(_row([('nfe', 1.0)], study_type=study_type), route=FineMappingRoute.SUSIE_ROUTE)
    assert flag(row, 'isAllowedStudyType') is expected
    assert (row['runId'] == 'GCST90002357') is expected


def test_susie_plans_a_study_without_a_mapped_trait_or_a_large_sample() -> None:
    row = _resolve_eligibility(
        study_row('GCST90002357', None, [('nfe', 1.0)], n_samples=10), route=FineMappingRoute.SUSIE_ROUTE
    )
    assert row['runId'] == 'GCST90002357'


def test_multi_susie_disallows_a_case_case_study() -> None:
    row = _resolve_eligibility(_row([('nfe', 1.0)], analysis_flags=[AnalysisFlag.CASE_CASE_STUDY.value]))
    assert flag(row, 'hasAllowedAnalysisFlags') is False


@pytest.mark.parametrize('reason', [QualityFlag.FAILED_GC_LAMBDA_CHECK, QualityFlag.SUMSTATS_NOT_AVAILABLE])
def test_multi_susie_disallows_failed_sumstat_qc(reason: QualityFlag) -> None:
    assert flag(_resolve_eligibility(_row([('nfe', 1.0)], quality_controls=[reason.value])), 'passSumstatQC') is False


def test_multi_susie_needs_a_major_ancestry_share_of_at_least_095() -> None:
    assert flag(_resolve_eligibility(_row([('nfe', 0.9), ('afr', 0.1)])), 'hasAllowedMajorAncestry') is False


@pytest.mark.parametrize(('min_ess', 'expected'), [(1000, False), (100, True)])
def test_the_minimum_effective_sample_size_is_configurable(min_ess: int, expected: bool) -> None:
    row = _resolve_eligibility(_row([('nfe', 1.0)], n_samples=500), min_ess=min_ess)
    assert flag(row, 'hasSufficientESS') is expected


def test_the_study_design_is_derived_from_the_sample_sizes() -> None:
    case_control = _resolve_eligibility(
        _row([('nfe', 1.0)], n_samples=20_000, n_cases=10_000, n_controls=10_000, quality_controls=[])
    )
    measurement = _resolve_eligibility(_row([('nfe', 1.0)], n_samples=20_000, quality_controls=[]))
    for row in (case_control, measurement):
        assert flag(row, 'hasSufficientESS') is True
        assert flag(row, 'representativeStudy') is True


@pytest.fixture
def study_paths(tmp_path: Path) -> list[str]:
    """Accepted and excluded GWAS Catalog studies, and one UKB-PPP pQTL study, without design flags."""
    accepted = studies(
        study_row('GCST90002357', ['EFO_0004340'], [('nfe', 1.0)], n_samples=20_000, quality_controls=[]),
        study_row('GCST90002412', ['EFO_0004340'], [('afr', 1.0)], n_samples=20_000, quality_controls=[]),
        study_row('UKB_PPP_EUR_A1BG_P04217_OID30771_v1', None, [('nfe', 1.0)], study_type='pqtl'),
    ).with_columns(
        pl.col('studyType').cast(pl.Enum(['gwas', 'pqtl', 'eqtl'])),
        pl.when(pl.col('studyType') == 'pqtl').then(pl.lit('UKB_PPP_EUR')).otherwise('projectId').alias('projectId'),
    )
    excluded = studies(
        study_row(
            'GCST90002999', ['EFO_0004340'], [('nfe', 1.0)], quality_controls=[QualityFlag.FAILED_GC_LAMBDA_CHECK]
        )
    ).with_columns(pl.lit('Excluded study').alias('traitFromSource'))
    paths = [str(tmp_path / 'study'), str(tmp_path / 'excluded')]
    for path, frame in zip(paths, (accepted, excluded), strict=True):
        write_dataset(frame, path)
    return paths


@pytest.mark.parametrize(
    ('route', 'run_ids'),
    [
        pytest.param(
            FineMappingRoute.MULTI_SUSIE_ROUTE,
            [None, 'GCST90002357,GCST90002412', 'GCST90002357,GCST90002412'],
            id='multi_susie',
        ),
        pytest.param(
            FineMappingRoute.SUSHIE_ROUTE,
            [None, 'GCST90002357,GCST90002412', 'GCST90002357,GCST90002412'],
            id='sushie',
        ),
        pytest.param(FineMappingRoute.SUSIE_ROUTE, [None, 'GCST90002357', 'GCST90002412'], id='susie'),
        # PICS has no QC gate: the excluded study is planned too
        pytest.param(FineMappingRoute.PICS_ROUTE, ['GCST90002357', 'GCST90002412', 'GCST90002999'], id='pics'),
    ],
)
def test_each_task_writes_the_plan_of_its_route(
    tmp_path: Path, study_paths: list[str], route: FineMappingRoute, run_ids: list[str | None]
) -> None:
    destination = tmp_path / 'plan'
    fine_mapping_planner({'study': study_paths}, str(destination), TASKS[route]['settings'], None)

    plan = pl.read_parquet(destination / '*.parquet')
    assert plan.columns == ['runId', 'studyId', 'route', 'constraints']
    assert plan['route'].unique().to_list() == [route]
    assert plan['runId'].to_list() == run_ids
    assert 'UKB_PPP_EUR_A1BG_P04217_OID30771_v1' not in plan['studyId'].to_list()
