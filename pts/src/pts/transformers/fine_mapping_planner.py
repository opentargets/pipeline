"""Fine-mapping planner: the eligibility of every study for one fine-mapping route.

The step reads the studies of the projects we fine-map, derives their study design from the
sample sizes (the `study` step runs after fine-mapping, so the flags are not there yet), resolves
the constraint set of its route (`gentropy.method.fine_mapping`) over them and writes the plan.
Each route is a task of its own, with the parameters of its constraint set in its settings.
"""

from typing import Any

import polars as pl
from loguru import logger
from ot_datamodels.vocabularies import LdPopulation, StudyType
from otter.config.model import Config
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from gentropy.common.stats import StudyDesign
from gentropy.dataset.fine_mapping import FineMappingRoute
from gentropy.method.fine_mapping.constraint_set import ConstraintSet
from gentropy.method.fine_mapping.multi_susie import MultiSuSiEConstraintSet
from gentropy.method.fine_mapping.pics import PICSConstraintSet
from gentropy.method.fine_mapping.sushie import SuShiEConstraintSet
from gentropy.method.fine_mapping.susie import SuSiEConstraintSet
from pts.schemas.dataset.conform import without_enums
from pts.schemas.fine_mapping_planner import planner_study_schema
from pts.transformers.study import AnalysisFlag, QualityFlag, validate_ccs
from pts.transformers.utils.dataset import scan_dataset, write_dataset
from pts.transformers.utils.quality_flags import resolve_flag_names

STUDY_DESIGN = StudyDesign(
    case_control=QualityFlag.CASE_CONTROL_STUDY_DESIGN.value,
    measurement=QualityFlag.MEASUREMENT_STUDY_DESIGN.value,
)


class PICSParameters(BaseModel):
    """The parameters of the PICS constraint set."""

    model_config = ConfigDict(extra='forbid', frozen=True, use_attribute_docstrings=True)

    allowed_study_types: list[StudyType] = Field(min_length=1)
    """The study types the route fine-maps."""


class SuSiEParameters(PICSParameters):
    """The parameters of the SuSiE constraint set."""

    allowed_ancestries: list[LdPopulation] = Field(min_length=1)
    """The major ancestries the route fine-maps: those with an LD panel."""
    relative_sample_size_threshold: float = Field(ge=0, le=1)
    """The smallest share of its samples the major ancestry holds."""
    disallowed_reasons: list[QualityFlag]
    """The study QC flags, by name, that make a study ineligible."""
    disallowed_flags: list[AnalysisFlag]
    """The analysis flags, by name, that make a study ineligible."""

    @field_validator('disallowed_reasons', mode='before')
    @classmethod
    def _reason_names(cls, value: Any) -> Any:
        return resolve_flag_names(QualityFlag, value)

    @field_validator('disallowed_flags', mode='before')
    @classmethod
    def _flag_names(cls, value: Any) -> Any:
        return resolve_flag_names(AnalysisFlag, value)


class MultiAncestryParameters(SuSiEParameters):
    """The parameters of the multi-ancestry constraint sets: MultiSuSiE and SuShiE."""

    min_ess: int = Field(ge=0)
    """The minimum effective sample size of an eligible study."""


ROUTE_PARAMETERS: dict[FineMappingRoute, type[PICSParameters]] = {
    FineMappingRoute.MULTI_SUSIE_ROUTE: MultiAncestryParameters,
    FineMappingRoute.SUSHIE_ROUTE: MultiAncestryParameters,
    FineMappingRoute.SUSIE_ROUTE: SuSiEParameters,
    FineMappingRoute.PICS_ROUTE: PICSParameters,
}
"""The parameters each route's constraint set takes."""


class FineMappingPlannerSource(BaseModel):
    """The study datasets to plan."""

    model_config = ConfigDict(extra='forbid', use_attribute_docstrings=True)

    study: list[str]
    """Study datasets, concatenated."""


class FineMappingPlannerSettings(BaseModel):
    """The route a planner task resolves, and the parameters of its constraint set.

    >>> settings = FineMappingPlannerSettings.model_validate({
    ...     'route': 'pics_route', 'constraint_set_parameters': {'allowed_study_types': ['gwas', 'pqtl']},
    ... })
    >>> type(settings.constraint_set_parameters).__name__
    'PICSParameters'
    >>> FineMappingPlannerSettings.model_validate({
    ...     'route': 'pics_route', 'constraint_set_parameters': {'allowed_study_types': ['gwas'], 'min_ess': 1000},
    ... })  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    pydantic_core._pydantic_core.ValidationError: 1 validation error for PICSParameters
    """

    model_config = ConfigDict(extra='forbid', use_attribute_docstrings=True)

    route: FineMappingRoute
    """The route the task plans."""
    constraint_set_parameters: PICSParameters
    """The parameters of the route's constraint set, as `ROUTE_PARAMETERS` defines them."""
    project_ids: list[str] = Field(default_factory=lambda: ['GCST'], min_length=1)
    """The projects whose studies are planned; the other projects' studies arrive fine-mapped."""

    @model_validator(mode='before')
    @classmethod
    def _parameters_of_the_route(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get('route') in set(FineMappingRoute):
            parameters = ROUTE_PARAMETERS[FineMappingRoute(data['route'])]
            return {
                **data,
                'constraint_set_parameters': parameters.model_validate(data.get('constraint_set_parameters')),
            }
        return data

    def constraint_set(self) -> ConstraintSet:
        """The constraint set of the route, built from its parameters.

        >>> settings = FineMappingPlannerSettings.model_validate({
        ...     'route': 'pics_route', 'constraint_set_parameters': {'allowed_study_types': ['gwas']},
        ... })
        >>> type(settings.constraint_set()).__name__
        'PICSConstraintSet'
        """
        parameters = self.constraint_set_parameters.model_dump()
        match self.route:
            case FineMappingRoute.MULTI_SUSIE_ROUTE:
                return MultiSuSiEConstraintSet(**parameters, design=STUDY_DESIGN)
            case FineMappingRoute.SUSHIE_ROUTE:
                return SuShiEConstraintSet(**parameters, design=STUDY_DESIGN)
            case FineMappingRoute.SUSIE_ROUTE:
                return SuSiEConstraintSet(**parameters)
            case FineMappingRoute.PICS_ROUTE:
                return PICSConstraintSet(**parameters)


def fine_mapping_planner(
    source: dict[str, str | list[str]],
    destination: str,
    settings: dict[str, Any],
    config: Config,
) -> None:
    """Resolve the constraint set of the task's route over the studies and write its plan."""
    sources = FineMappingPlannerSource.model_validate(source)
    planner_settings = FineMappingPlannerSettings.model_validate(settings)
    studies = read_studies(sources.study, planner_settings.project_ids).pipe(validate_ccs).collect()
    plan = planner_settings.constraint_set().resolve(studies).df
    logger.info('Writing the {} plan of {} studies', planner_settings.route, plan.height)
    write_dataset(plan.sort(['runId', 'studyId'], nulls_last=False), destination)


def read_studies(paths: list[str], project_ids: list[str]) -> pl.LazyFrame:
    """The planner columns of the studies of `project_ids` in every dataset of `paths`, Enums as strings."""
    return pl.concat([
        without_enums(scan_dataset(path)).select(planner_study_schema.names()).cast(dict(planner_study_schema))
        for path in paths
    ]).filter(pl.col('projectId').is_in(project_ids))
