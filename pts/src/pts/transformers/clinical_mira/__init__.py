"""Clinical report datasets, schemas, helpers and provider extractors re-exported from their submodules.

The package also holds the staging steps that feed the release: ``aact_trial_extraction_v2``, ``aact_trial_models`` and
``clinical_mining_models``, with the ``staged_outputs`` they publish and the ``record_store`` they compute through.
Those modules are not re-exported here.

Ported from mira (opentargets/mira, by @ireneisdoomed).
"""

from pts.transformers.clinical_mira.datasets import (
    STAGE_ORDER,
    ClinicalIndication,
    ClinicalReport,
    clinical_stage,
    stage_for_max,
)
from pts.transformers.clinical_mira.helpers import filter_df, union_dfs
from pts.transformers.clinical_mira.mapping import map_entities
from pts.transformers.clinical_mira.providers.aact import extract_clinical_report as extract_aact_clinical_report
from pts.transformers.clinical_mira.providers.aact_llm import build_prompts, sample_report
from pts.transformers.clinical_mira.providers.chembl_drug_warnings import (
    extract_clinical_report as extract_drug_warning_clinical_report,
)
from pts.transformers.clinical_mira.providers.chembl_indications import (
    extract_clinical_report as extract_chembl_clinical_report,
)
from pts.transformers.clinical_mira.schemas import (
    ClinicalProvider,
    ClinicalReportType,
    ClinicalSource,
    ClinicalStageCategory,
)

__all__ = [
    'STAGE_ORDER',
    'ClinicalIndication',
    'ClinicalProvider',
    'ClinicalReport',
    'ClinicalReportType',
    'ClinicalSource',
    'ClinicalStageCategory',
    'build_prompts',
    'clinical_stage',
    'extract_aact_clinical_report',
    'extract_chembl_clinical_report',
    'extract_drug_warning_clinical_report',
    'filter_df',
    'map_entities',
    'sample_report',
    'stage_for_max',
    'union_dfs',
]
