"""Validation: row exclusion, the lead and orphan flags, and the explanation of every excluded row."""

import polars as pl
import pytest
from pydantic import ValidationError

from pts.schemas.credible_set import credible_set_schema, credible_set_variant_schema
from pts.transformers.credible_set.flags import CredibleSetFlag, CredibleSetVariantFlag
from pts.transformers.credible_set.set_qc import SetQcSource
from pts.transformers.credible_set.validation import ValidationSettings
from pts.transformers.credible_set.variant_qc import VariantQcSource

EXCEEDS = CredibleSetVariantFlag.EXCEEDS_COVERAGE_95.value
SETTINGS = ValidationSettings(
    cs_invalid_qc_reasons=['IN_MHC', 'LEAD_VARIANT_MISSING'],
    csv_set_invalid_qc_reasons=['INVALID_VARIANT_ID'],
    csv_row_invalid_qc_reasons=['EXCEEDS_COVERAGE_95', 'ORPHAN_VARIANT'],
)


def _sets(*rows: tuple[str, str, str, list[str]]) -> pl.LazyFrame:
    """Sets of (id, chromosome, leadVariantId, qualityControls)."""
    return pl.LazyFrame(
        [
            {
                name: {'id': i, 'chromosome': c, 'leadVariantId': lead, 'qualityControls': qc}.get(name)
                for name in credible_set_schema
            }
            for i, c, lead, qc in rows
        ],
        schema=credible_set_schema,
    )


def _variants(*rows: tuple[str, str, list[str]]) -> pl.LazyFrame:
    """Variants of (credibleSetId, variantId, qualityControls)."""
    return pl.LazyFrame(
        [
            {
                name: {'credibleSetId': cs, 'variantId': v, 'qualityControls': qc}.get(name)
                for name in credible_set_variant_schema
            }
            for cs, v, qc in rows
        ],
        schema=credible_set_variant_schema,
    )


def _flags(frame: pl.LazyFrame, key: str) -> dict[str, set[str]]:
    return {row[key]: set(row['qualityControls']) for row in frame.collect().iter_rows(named=True)}


def _validate(validate_source, sets: pl.LazyFrame, variants: pl.LazyFrame) -> tuple[dict, dict, dict, dict]:
    valid_set, valid_variant, excluded_set, excluded_variant = validate_source(sets, variants, SETTINGS)
    return (
        _flags(valid_set, 'id'),
        _flags(valid_variant, 'variantId'),
        _flags(excluded_set, 'id'),
        _flags(excluded_variant, 'variantId'),
    )


# Validation.


def test_a_member_beyond_the_coverage_is_excluded_alone_and_its_set_stays_valid(validate_source) -> None:
    valid_sets, valid_variants, excluded_sets, excluded_variants = _validate(
        validate_source, _sets(('a', '1', '1_1_A_T', [])), _variants(('a', '1_1_A_T', []), ('a', '1_2_A_T', [EXCEEDS]))
    )
    assert valid_sets.keys() == {'a'}
    assert valid_variants.keys() == {'1_1_A_T'}
    assert excluded_sets == {}
    assert excluded_variants == {'1_2_A_T': {EXCEEDS}}


def test_a_set_whose_lead_row_is_excluded_loses_its_lead_and_is_excluded(validate_source) -> None:
    valid_sets, valid_variants, excluded_sets, excluded_variants = _validate(
        validate_source, _sets(('a', '1', '1_1_A_T', [])), _variants(('a', '1_1_A_T', [EXCEEDS]), ('a', '1_2_A_T', []))
    )
    assert valid_sets == {} and valid_variants == {}
    assert excluded_sets == {'a': {CredibleSetFlag.LEAD_VARIANT_MISSING}}
    assert excluded_variants == {
        '1_1_A_T': {EXCEEDS},
        '1_2_A_T': {CredibleSetVariantFlag.CREDIBLE_SET_EXCLUDED},
    }


def test_an_invalid_member_beyond_the_coverage_does_not_exclude_its_set(validate_source) -> None:
    invalid = CredibleSetVariantFlag.INVALID_VARIANT_ID.value
    valid_sets, valid_variants, excluded_sets, excluded_variants = _validate(
        validate_source,
        _sets(('a', '1', '1_1_A_T', [])),
        _variants(('a', '1_1_A_T', []), ('a', '1_2_A_A', [EXCEEDS, invalid])),
    )
    assert valid_sets == {'a': set()}
    assert valid_variants.keys() == {'1_1_A_T'}
    assert excluded_sets == {}
    assert excluded_variants == {'1_2_A_A': {EXCEEDS, invalid}}


def test_an_orphan_variant_is_excluded_without_excluding_any_set(validate_source) -> None:
    """An orphan has no set to compare its chromosome with, so it is not a chromosome mismatch."""
    valid_sets, valid_variants, _, excluded_variants = _validate(
        validate_source, _sets(('a', '1', '1_1_A_T', [])), _variants(('a', '1_1_A_T', []), ('gone', '3_9_A_T', []))
    )
    assert valid_sets.keys() == {'a'}
    assert valid_variants.keys() == {'1_1_A_T'}
    assert excluded_variants == {'3_9_A_T': {CredibleSetVariantFlag.ORPHAN_VARIANT}}


def test_a_set_missing_its_lead_at_input_is_excluded_with_its_variants(validate_source) -> None:
    sets = _sets(('a', '1', '1_9_A_T', []))
    valid_sets, _, excluded_sets, excluded_variants = _validate(validate_source, sets, _variants(('a', '1_1_A_T', [])))
    assert valid_sets == {}
    assert excluded_sets == {'a': {CredibleSetFlag.LEAD_VARIANT_MISSING}}
    assert excluded_variants == {'1_1_A_T': {CredibleSetVariantFlag.CREDIBLE_SET_EXCLUDED}}


def test_a_variant_on_another_chromosome_is_flagged_and_stays_valid(validate_source) -> None:
    mismatch = CredibleSetVariantFlag.VARIANT_CHROMOSOME_MISMATCH.value
    valid_sets, valid_variants, _, _ = _validate(
        validate_source, _sets(('a', '1', '1_1_A_T', [])), _variants(('a', '1_1_A_T', []), ('a', '2_5_A_T', []))
    )
    assert valid_sets.keys() == {'a'}
    assert valid_variants == {'1_1_A_T': set(), '2_5_A_T': {mismatch}}


def test_a_set_on_two_chromosomes_is_flagged_and_excluded(validate_source) -> None:
    """The variant flag says which variant is off; the set flag excludes the set."""
    settings = ValidationSettings(cs_invalid_qc_reasons=['MULTIPLE_CHROMOSOMES'])
    sets = _sets(('a', '9', '9_1_A_T', []))
    variants = _variants(('a', '9_1_A_T', []), ('a', '6_5_A_T', []))
    valid_set, valid_variant, excluded_set, _ = validate_source(sets, variants, settings)
    assert valid_set.collect().height == 0 and valid_variant.collect().height == 0
    assert _flags(excluded_set, 'id') == {'a': {CredibleSetFlag.MULTIPLE_CHROMOSOMES}}


@pytest.mark.parametrize(('last', 'excluded'), [('1_1500001_A_T', False), ('1_1500002_A_T', True)])
def test_a_set_longer_than_the_maximum_span_is_excluded(validate_source, last: str, excluded: bool) -> None:
    settings = ValidationSettings(cs_invalid_qc_reasons=['SPAN_TOO_LONG'], max_span=1_500_000)
    sets = _sets(('a', '1', '1_1_A_T', []))
    variants = _variants(('a', '1_1_A_T', []), ('a', last, []))
    valid_set, _, excluded_set, _ = validate_source(sets, variants, settings)
    assert _flags(excluded_set, 'id') == ({'a': {CredibleSetFlag.SPAN_TOO_LONG}} if excluded else {})
    assert valid_set.collect().height == (0 if excluded else 1)


def test_a_variant_beyond_the_coverage_does_not_count_in_the_span(validate_source) -> None:
    settings = ValidationSettings(
        cs_invalid_qc_reasons=['SPAN_TOO_LONG'], csv_row_invalid_qc_reasons=['EXCEEDS_COVERAGE_95']
    )
    sets = _sets(('a', '1', '1_1_A_T', []))
    variants = _variants(('a', '1_1_A_T', []), ('a', '1_9000000_A_T', [EXCEEDS]))
    valid_set, _, _, _ = validate_source(sets, variants, settings)
    assert _flags(valid_set, 'id') == {'a': set()}


def test_every_excluded_row_carries_the_flag_that_explains_it(validate_source) -> None:
    sets = _sets(
        ('mhc', '6', '6_30000000_A_T', [CredibleSetFlag.IN_MHC.value]),
        ('bad_variant', '1', '1_1_A_T', []),
        ('lead_cut', '1', '1_5_A_T', []),
        ('fine', '1', '1_7_A_T', []),
    )
    variants = _variants(
        ('mhc', '6_30000000_A_T', []),
        ('bad_variant', '1_1_A_T', []),
        ('bad_variant', '1_2_A_A', [CredibleSetVariantFlag.INVALID_VARIANT_ID.value]),
        ('lead_cut', '1_5_A_T', [EXCEEDS]),
        ('fine', '1_7_A_T', []),
        ('fine', '1_8_A_T', [EXCEEDS]),
        ('orphan', '1_9_A_T', []),
    )
    valid_set, _, excluded_set, excluded_variant = validate_source(sets, variants, SETTINGS)
    set_reasons = [*SETTINGS.cs_invalid_qc_reasons, CredibleSetFlag.INVALID_VARIANT_IN_SET]
    variant_reasons = [*SETTINGS.csv_row_invalid_qc_reasons, CredibleSetVariantFlag.CREDIBLE_SET_EXCLUDED]
    excluded_sets = excluded_set.collect()
    excluded_variants = excluded_variant.collect()
    assert sorted(excluded_sets['id']) == ['bad_variant', 'lead_cut', 'mhc']
    assert valid_set.collect()['id'].to_list() == ['fine']
    set_explained = excluded_sets['qualityControls'].list.set_intersection([f.value for f in set_reasons])
    variant_explained = excluded_variants['qualityControls'].list.set_intersection([f.value for f in variant_reasons])
    assert all(count > 0 for count in set_explained.list.len())
    assert all(count > 0 for count in variant_explained.list.len())


# Configuration.


@pytest.mark.parametrize(
    ('setting', 'flag'),
    [
        ('cs_invalid_qc_reasons', 'INVALID_VARIANT_IN_SET'),
        ('csv_set_invalid_qc_reasons', 'CREDIBLE_SET_EXCLUDED'),
        ('csv_row_invalid_qc_reasons', 'CREDIBLE_SET_EXCLUDED'),
    ],
)
def test_a_structural_flag_in_an_exclusion_list_fails_validation(setting: str, flag: str) -> None:
    with pytest.raises(ValidationError, match='structural'):
        ValidationSettings.model_validate({setting: [flag]})


def test_the_lead_and_orphan_flags_are_ordinary_flags() -> None:
    settings = ValidationSettings.model_validate({
        'cs_invalid_qc_reasons': ['LEAD_VARIANT_MISSING'],
        'csv_row_invalid_qc_reasons': ['ORPHAN_VARIANT'],
    })
    assert settings.cs_invalid_qc_reasons == [CredibleSetFlag.LEAD_VARIANT_MISSING]
    assert settings.csv_row_invalid_qc_reasons == [CredibleSetVariantFlag.ORPHAN_VARIANT]


@pytest.mark.parametrize(
    ('transformer', 'other'),
    [('set_qc', 'credible_set_variant'), ('variant_qc', 'credible_set')],
)
def test_qc_reads_only_its_own_dataset(transformer: str, other: str) -> None:
    """The checks that need both datasets of a source run in validation, so QC rejects the other dataset."""
    model = {'set_qc': SetQcSource, 'variant_qc': VariantQcSource}[transformer]
    assert other not in model.model_fields
