"""Tests for the evidence runner and its raw evidence check."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import polars as pl
import pytest
import yaml
from ot_datamodels.outputs.evidence_eva import EvidenceEva
from ot_datamodels.vocabularies import Datasource, Datatype, EvidenceQualityControl
from pydantic import ValidationError

from pts.transformers.evidence.utils.datasource import EvidenceDatasource
from pts.transformers.evidence.utils.evidence import QC_COLUMN
from pts.transformers.evidence.utils.luts import ValidationLuts
from pts.transformers.evidence.utils.run import EvidenceSettings, run_evidence
from tests.evidence.fixtures import SETTINGS, write_disease, write_literature, write_target

SPEC = EvidenceDatasource(
    datasource_id=Datasource.EVA,
    datatype_id=Datatype.GENETIC_ASSOCIATION,
    unique_fields=['targetId', 'targetFromSourceId', 'diseaseId', 'datasourceId'],
    score=pl.col('resourceScore'),
)


def raw(**columns: list) -> pl.LazyFrame:
    base = {
        'datasourceId': ['eva', 'eva'],
        'datatypeId': ['genetic_association', 'genetic_association'],
        'targetFromSourceId': ['ENSG1', 'NOT_A_TARGET'],
        'diseaseFromSourceMappedId': ['EFO_1', 'EFO_1'],
        'resourceScore': [0.5, 0.5],
    }
    return pl.LazyFrame(base | columns)


class TestCheckRawEvidence:
    def test_accepts_a_complete_frame(self) -> None:
        SPEC.check_raw(raw())

    def test_rejects_a_missing_required_column(self) -> None:
        with pytest.raises(ValueError, match='diseaseFromSourceMappedId'):
            SPEC.check_raw(raw().drop('diseaseFromSourceMappedId'))

    def test_rejects_a_missing_unique_field(self) -> None:
        spec = dataclasses.replace(SPEC, unique_fields=['studyLocusId'])
        with pytest.raises(ValueError, match='studyLocusId'):
            spec.check_raw(raw())

    def test_derived_unique_fields_need_not_be_raw(self) -> None:
        SPEC.check_raw(raw())

    def test_accepts_columns_outside_the_schema(self) -> None:
        SPEC.check_raw(raw(notInSchema=['x', 'y']))

    def test_postprocess_checks_the_raw_evidence(self) -> None:
        spec = dataclasses.replace(SPEC, unique_fields=['studyLocusId'])
        luts = ValidationLuts(
            disease=pl.DataFrame({'diseaseFromSourceMappedId': ['EFO_1'], 'diseaseId': ['EFO_1']}),
            target=pl.DataFrame({'targetFromSourceId': ['ENSG1'], 'targetId': ['ENSG1'], 'biotype': ['pc']}),
        )
        with pytest.raises(ValueError, match='studyLocusId'):
            spec.postprocess(raw(), luts)


class TestRecipeLiterature:
    def test_runs_without_a_publication_table_when_there_is_no_literature(self) -> None:
        luts = ValidationLuts(
            disease=pl.DataFrame({'diseaseFromSourceMappedId': ['EFO_1'], 'diseaseId': ['EFO_1']}),
            target=pl.DataFrame({'targetFromSourceId': ['ENSG1'], 'targetId': ['ENSG1'], 'biotype': ['pc']}),
        )
        assert SPEC.postprocess(raw(), luts).split([EvidenceQualityControl.INVALID_TARGET]).valid.collect().height == 1

    def test_refuses_literature_without_a_publication_table(self) -> None:
        luts = ValidationLuts(disease=pl.DataFrame(), target=pl.DataFrame())
        with pytest.raises(ValueError, match='no publication look-up table'):
            SPEC.postprocess(raw(literature=[['1'], None]), luts)


class TestRunEvidence:
    def test_writes_valid_and_failed_evidence(self, tmp_path: Path) -> None:
        dst = tmp_path / 'out'
        run_evidence(
            raw(),
            SPEC,
            model=EvidenceEva,
            disease=write_disease(tmp_path / 'disease', ['EFO_1']),
            target=write_target(tmp_path / 'target', ['ENSG1']),
            destination={'evidence': str(dst / 'valid'), 'failed_evidence': str(dst / 'failed')},
            settings=SETTINGS,
        )

        valid = pl.read_parquet(dst / 'valid')
        failed = pl.read_parquet(dst / 'failed')
        assert valid['targetId'].to_list() == ['ENSG1']
        assert failed['targetFromSourceId'].to_list() == ['NOT_A_TARGET']
        assert EvidenceQualityControl.INVALID_TARGET in failed[QC_COLUMN].item().to_list()

    def test_dates_evidence_from_literature(self, tmp_path: Path) -> None:
        dst = tmp_path / 'out'
        run_evidence(
            raw(literature=[['1'], ['2']]),
            SPEC,
            model=EvidenceEva,
            disease=write_disease(tmp_path / 'disease', ['EFO_1']),
            target=write_target(tmp_path / 'target', ['ENSG1']),
            literature=write_literature(tmp_path / 'literature', {'1': '2001-01-01'}),
            destination={'evidence': str(dst / 'valid'), 'failed_evidence': str(dst / 'failed')},
            settings=SETTINGS,
        )

        valid = pl.read_parquet(dst / 'valid')
        assert valid.select('publicationDate', 'evidenceDate').row(0) == ('2001-01-01', '2001-01-01')

    def test_needs_the_literature_export_for_evidence_with_literature(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match='no literature export'):
            run_evidence(
                raw(literature=[['1'], None]),
                SPEC,
                model=EvidenceEva,
                disease=str(tmp_path),
                target=str(tmp_path),
                destination={},
                settings=SETTINGS,
            )


def test_rerun_into_an_existing_destination_fails_and_names_it(tmp_path: Path) -> None:
    dst = {'evidence': str(tmp_path / 'out' / 'valid'), 'failed_evidence': str(tmp_path / 'out' / 'failed')}
    kwargs = {
        'disease': write_disease(tmp_path / 'disease', ['EFO_1']),
        'target': write_target(tmp_path / 'target', ['ENSG1']),
        'destination': dst,
        'settings': SETTINGS,
    }
    run_evidence(raw(), SPEC, model=EvidenceEva, **kwargs)
    with pytest.raises(ValueError, match=str(tmp_path / 'out' / 'valid')):
        run_evidence(raw(), SPEC, model=EvidenceEva, **kwargs)


def test_valid_and_failed_evidence_are_computed_in_one_pass(tmp_path: Path) -> None:
    batches: list[int] = []

    def count(s: pl.Series) -> pl.Series:
        batches.append(len(s))
        return s

    counted = raw().with_columns(pl.col('resourceScore').map_batches(count, return_dtype=pl.Float64))
    dst = tmp_path / 'out'
    run_evidence(
        counted,
        SPEC,
        model=EvidenceEva,
        disease=write_disease(tmp_path / 'disease', ['EFO_1']),
        target=write_target(tmp_path / 'target', ['ENSG1']),
        destination={'evidence': str(dst / 'valid'), 'failed_evidence': str(dst / 'failed')},
        settings=SETTINGS,
    )

    assert sum(batches) == 2
    assert pl.read_parquet(dst / 'valid')['targetId'].to_list() == ['ENSG1']
    assert pl.read_parquet(dst / 'failed')['targetFromSourceId'].to_list() == ['NOT_A_TARGET']


def test_an_existing_failed_destination_stops_both_writes(tmp_path: Path) -> None:
    (tmp_path / 'out' / 'failed').mkdir(parents=True)
    dst = {'evidence': str(tmp_path / 'out' / 'valid'), 'failed_evidence': str(tmp_path / 'out' / 'failed')}
    with pytest.raises(ValueError, match='failed'):
        run_evidence(
            raw(),
            SPEC,
            model=EvidenceEva,
            disease=write_disease(tmp_path / 'disease', ['EFO_1']),
            target=write_target(tmp_path / 'target', ['ENSG1']),
            destination=dst,
            settings=SETTINGS,
        )
    assert not (tmp_path / 'out' / 'valid').exists()


def test_evidence_without_a_date_is_published_with_the_flag(tmp_path: Path) -> None:
    dst = tmp_path / 'out'
    run_evidence(
        raw(studyStartDate=['2999-01-01', '2020-01-01']),
        SPEC,
        model=EvidenceEva,
        disease=write_disease(tmp_path / 'disease', ['EFO_1']),
        target=write_target(tmp_path / 'target', ['ENSG1']),
        destination={'evidence': str(dst / 'valid'), 'failed_evidence': str(dst / 'failed')},
        settings=SETTINGS,
    )
    valid = pl.read_parquet(dst / 'valid')
    undated = ('ENSG1', None, [EvidenceQualityControl.INVALID_DATE])
    assert valid.select('targetId', 'evidenceDate', QC_COLUMN).rows() == [undated]
    assert pl.read_parquet(dst / 'failed')['targetFromSourceId'].to_list() == ['NOT_A_TARGET']


@pytest.mark.parametrize('settings', [{}, {'invalid_qc_reasons': ['INVALID_TARGTE']}], ids=['missing', 'misspelt'])
def test_the_excluding_flags_must_be_given_by_name(settings: dict) -> None:
    with pytest.raises(ValidationError, match='invalid_qc_reasons'):
        EvidenceSettings.model_validate(settings)


def test_every_evidence_step_excludes_all_flags_but_the_date() -> None:
    steps = yaml.safe_load((Path(__file__).parents[2] / 'config.yaml').read_text())['steps']
    tasks = [t for ts in steps.values() for t in ts or [] if str(t.get('transformer')).startswith('evidence.')]
    assert len(tasks) >= 23
    excluding = set(EvidenceQualityControl) - {EvidenceQualityControl.INVALID_DATE}
    for task in tasks:
        settings = EvidenceSettings.model_validate(task.get('settings', {}))
        assert set(settings.invalid_qc_reasons) == excluding, task['name']
