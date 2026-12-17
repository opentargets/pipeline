"""The SuShiE constraint set plans as MultiSuSiE does, on its own route."""

import polars as pl

from gentropy.dataset.fine_mapping import FineMappingRoute
from gentropy.method.fine_mapping.multi_susie import MultiSuSiEConstraintSet
from gentropy.method.fine_mapping.sushie import SuShiEConstraintSet
from pts.transformers.fine_mapping_planner import STUDY_DESIGN
from tests.gentropy.studies import studies, study_row

TRAIT = ['EFO_0004340']


def test_sushie_plans_the_multi_susie_runs_on_the_sushie_route() -> None:
    frame = studies(
        study_row('GCST90002357', TRAIT, [('nfe', 1.0)]),
        study_row('GCST90002412', TRAIT, [('afr', 1.0)]),
        study_row('GCST90002999', TRAIT, [('nfe', 1.0)], n_samples=500),
    )
    arguments = (['gwas'], ['nfe', 'afr'], 0.95, [], [], STUDY_DESIGN)
    multi_susie = MultiSuSiEConstraintSet(*arguments, min_ess=1000).resolve(frame).df
    sushie = SuShiEConstraintSet(*arguments, min_ess=1000).resolve(frame).df
    assert sushie['route'].unique().to_list() == [FineMappingRoute.SUSHIE_ROUTE]
    assert sushie.drop('route').equals(multi_susie.drop('route'))
    assert sushie.filter(pl.col('runId').is_not_null()).height == 2
