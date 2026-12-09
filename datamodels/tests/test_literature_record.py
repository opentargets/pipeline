"""The raw publication-type mapping of `literature_record`."""

from typing import get_args

from ot_datamodels.outputs.literature_record import (
    RAW_PREPRINT_SERVERS,
    RAW_PUBLICATION_TYPES,
    SOURCE_RAW_PUBLICATION_TYPES,
)
from ot_datamodels.vocabularies import PreprintServer, PublicationType, StudyDesign

TABLES = [RAW_PUBLICATION_TYPES, *SOURCE_RAW_PUBLICATION_TYPES.values()]


def test_raw_values_are_lower_case_and_trimmed() -> None:
    for table in TABLES:
        assert all(raw == raw.strip().lower() for raw in table)


def test_mapped_values_are_in_the_vocabularies() -> None:
    for table in TABLES:
        for types, designs in table.values():
            assert set(types) <= set(get_args(PublicationType))
            assert set(designs) <= set(get_args(StudyDesign))


def test_every_vocabulary_value_is_reachable() -> None:
    types = {t for table in TABLES for mapped, _ in table.values() for t in mapped}
    designs = {d for table in TABLES for _, mapped in table.values() for d in mapped}

    assert types == set(get_args(PublicationType))
    assert designs == set(get_args(StudyDesign))


def test_source_overrides_replace_known_raw_values() -> None:
    for overrides in SOURCE_RAW_PUBLICATION_TYPES.values():
        assert set(overrides) <= set(RAW_PUBLICATION_TYPES)


def test_every_preprint_server_is_mapped_from_a_lower_case_spelling() -> None:
    assert all(raw == raw.strip().lower() for raw in RAW_PREPRINT_SERVERS)
    assert set(RAW_PREPRINT_SERVERS.values()) == set(get_args(PreprintServer))
