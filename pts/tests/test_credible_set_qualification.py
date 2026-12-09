"""The QUALIFIED flags of credible sets, from the study's qualification and the lead variant."""

from typing import Any

import polars as pl
import pytest

from pts.transformers.credible_set.flags import CredibleSetFlag
from pts.transformers.credible_set.qualification import flag_qualified_sets
from pts.transformers.study import QualityFlag as StudyQualityFlag

CASE_CONTROL = StudyQualityFlag.CASE_CONTROL_STUDY_DESIGN.value
QUANTITATIVE = StudyQualityFlag.QUANTITATIVE_TRAIT_STUDY_DESIGN.value
LOW_PREVALENCE = StudyQualityFlag.LOW_PREVALENCE.value
Q = CredibleSetFlag.QUALIFIED_QUANTITATIVE_TRAIT
CC = CredibleSetFlag.QUALIFIED_CASE_CONTROL


def _flags(lead: dict[str, Any], study: dict[str, Any], study_type: str = 'gwas') -> list[str]:
    """The QUALIFIED flags of one set, by default a common lead of a qualified disease study."""
    credible_set = pl.LazyFrame({
        'id': ['cs'],
        'studyId': ['s'],
        'studyType': [study_type],
        'leadVariantId': ['v'],
        'qualityControls': [[]],
    })
    lead = {'credibleSetId': 'cs', 'variantId': 'v', 'effectAlleleFrequency': 0.2, 'rescaledAbsBeta': 0.1, **lead}
    variant = pl.LazyFrame(
        [lead],
        schema={
            'credibleSetId': pl.String,
            'variantId': pl.String,
            'effectAlleleFrequency': pl.Float32,
            'rescaledAbsBeta': pl.Float32,
        },
        orient='row',
    )
    study = {'studyId': 's', 'qualityControls': [CASE_CONTROL], 'nCases': 1_000, 'nSamples': 10_000, **study}
    study_frame = pl.LazyFrame(
        [study],
        schema={
            'studyId': pl.String,
            'qualityControls': pl.List(pl.String),
            'nCases': pl.Int32,
            'nSamples': pl.Int32,
        },
        orient='row',
    )
    return flag_qualified_sets(credible_set, variant, study_frame).collect()['qualityControls'][0].to_list()


@pytest.mark.parametrize(
    ('lead', 'study', 'flags'),
    [
        ({}, {}, [CC]),
        ({'effectAlleleFrequency': 0.0101}, {}, [CC]),
        ({'effectAlleleFrequency': 0.0099}, {}, []),
        ({'effectAlleleFrequency': 0.9899}, {}, [CC]),
        ({'effectAlleleFrequency': 0.995}, {}, []),
        ({'effectAlleleFrequency': None}, {}, []),
        ({'rescaledAbsBeta': 3.0}, {}, [CC]),
        ({'rescaledAbsBeta': 3.01}, {}, []),
        ({'rescaledAbsBeta': None}, {}, []),
        ({'variantId': 'other'}, {}, []),
        ({}, {'nCases': None}, []),
        ({}, {'qualityControls': [CASE_CONTROL, LOW_PREVALENCE]}, []),
        ({}, {'qualityControls': []}, []),
        ({'effectAlleleFrequency': 0.00101}, {'qualityControls': [QUANTITATIVE], 'nCases': None}, [Q]),
        ({'effectAlleleFrequency': 0.0009}, {'qualityControls': [QUANTITATIVE], 'nCases': None}, []),
        ({'effectAlleleFrequency': 0.00101}, {'qualityControls': [QUANTITATIVE, LOW_PREVALENCE]}, [Q]),
        ({}, {'qualityControls': [QUANTITATIVE], 'nSamples': None}, []),
    ],
    ids=[
        'qualified',
        'cases-mac-above-20',
        'cases-mac-below-20',
        'minor-allele-is-other-mac-above-20',
        'minor-allele-is-other-mac-below-20',
        'no-frequency',
        'beta-3',
        'beta-above-3',
        'no-beta',
        'no-lead-row',
        'case-control-without-cases',
        'low-prevalence',
        'no-design-flag',
        'quantitative-mac-above-20',
        'quantitative-mac-below-20',
        'quantitative-ignores-case-flags',
        'quantitative-without-samples',
    ],
)
def test_flag_qualified_sets(lead: dict[str, Any], study: dict[str, Any], flags: list[CredibleSetFlag]) -> None:
    """A GWAS set qualifies after its design when its study qualifies and its lead has power and a plausible effect."""
    assert _flags(lead, study) == flags


def test_flag_qualified_sets_skips_qtl_sets() -> None:
    """Only GWAS sets qualify."""
    assert _flags({}, {'qualityControls': [QUANTITATIVE]}, 'eqtl') == []
