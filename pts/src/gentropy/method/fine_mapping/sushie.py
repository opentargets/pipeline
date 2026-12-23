"""The SuShiE constraint set: the MultiSuSiE constraints and runs, on the SuShiE route."""

from gentropy.dataset.fine_mapping import FineMappingRoute
from gentropy.method.fine_mapping.multi_susie import MultiSuSiEConstraintSet


class SuShiEConstraintSet(MultiSuSiEConstraintSet):
    """The constraints of multi-ancestry SuShiE fine-mapping: those of MultiSuSiE.

    >>> from gentropy.common.stats import StudyDesign
    >>> design = StudyDesign(case_control='cc', measurement='m')
    >>> SuShiEConstraintSet(['gwas'], ['nfe', 'afr'], 0.95, [], [], design, min_ess=1000).route.value
    'sushie_route'
    """

    route = FineMappingRoute.SUSHIE_ROUTE
