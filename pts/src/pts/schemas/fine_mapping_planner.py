"""Schema of the study columns the fine-mapping planner reads."""

import polars as pl

from pts.schemas.study import study_schema

PLANNER_STUDY_COLUMNS = (
    'studyId',
    'projectId',
    'studyType',
    'hasSumstats',
    'qualityControls',
    'analysisFlags',
    'ldPopulationStructure',
    'traitFromSourceMappedIds',
    'nSamples',
    'nCases',
    'nControls',
)

planner_study_schema = pl.Schema({name: study_schema[name] for name in PLANNER_STUDY_COLUMNS})
