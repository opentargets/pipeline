"""The literature_record transformer, on a small export in the shape of Europe PMC's."""

import datetime as dt
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from ot_datamodels.outputs.literature_work import LiteratureWork

from pts.schemas.dataset.validate import validate_dataset
from pts.schemas.literature_record import export_schema
from pts.transformers.literature_record import clean_text, literature_records
from pts.transformers.literature_work import literature_work


def _record(source: str, id_: str, **fields: Any) -> dict[str, Any]:
    return dict.fromkeys(export_schema) | {'source': source, 'id': id_} | fields


def _link(type_: str, source: str | None, id_: str | None, **fields: Any) -> dict[str, Any]:
    return {'id': id_, 'note': None, 'orderIn': 1, 'reference': None, 'source': source, 'type': type_} | fields


PUBLISHED = _record(
    'MED',
    '38160290',
    pmid='38160290',
    pmcid='PMC10906137',
    doiList=['10.1101/2023.10.10.561715', '10.1101/2023.10.10.561715'],
    manuscriptId='NIHMS1952178',
    title='PopGenAdapt: <i>Domain</i> Adaptation &amp; p &lt; 0.05',
    abstractText='  The lack of diversity &amp;lt;i&amp;gt;here&amp;lt;/i&amp;gt;.  ',  # noqa: RUF001
    authorList={
        'author': [
            {
                'authorId': {'type': 'ORCID', 'value': 'https://orcid.org/0000-0002-7946-7724'},
                'collectiveName': None,
                'firstName': 'Daniel',
                'fullName': 'Mas Montserrat D',
                'initials': 'D',
                'lastName': 'Mas Montserrat',
            },
            {
                'authorId': {'type': 'ORCID', 'value': 'ORCID'},
                'collectiveName': 'The Consortium',
                'firstName': None,
                'fullName': None,
                'initials': None,
                'lastName': None,
            },
        ]
    },
    keywordList={'keyword': ['Domain Adaptation', ' ']},
    pubTypeList={'pubType': ['research-article', 'Journal Article', 'Research Support, N.I.H., Extramural']},
    journalInfo={
        'issue': None,
        'journal': {
            'essn': '2335-6936',
            'isoabbreviation': 'Pac Symp Biocomput',
            'issn': '2335-6928',
            'nlmid': '9711271',
            'title': 'Pacific Symposium on Biocomputing',
        },
        'volume': '29',
    },
    pageInfo='327-340',
    firstPublicationDate='2024-01-01',
    pubYear='2024',
    firstIndexDate='2024-01-03',
    dateUpdated={'$date': '2026-10-21T21:54:23.837Z'},
    citedByCount=1,
    isOpenAccess='Y',
    inEPMC='Y',
    license='cc by-nc',
    fullTextUrlList={
        'fullTextUrl': [
            {
                'availabilityCode': 'OA',
                'documentStyle': 'html',
                'site': 'Europe_PMC',
                'url': 'https://europepmc.org/articles/PMC10906137',
            }
        ]
    },
    commentCorrectionList={
        'commentCorrection': [
            _link('Update of', 'MED', '37873492'),
            _link('Preprint in', 'PPR', 'PPR739643', note='Link created based on a title-first author match'),
            _link('Erratum in', 'MED', None, reference='Pac Symp Biocomput. 2024;29:999.'),
        ]
    },
)
NOTICE = _record(
    'MED',
    '40000001',
    pmid='40000001',
    pubTypeList={'pubType': ['Retraction of Publication', 'Journal Article']},
    commentCorrectionList={'commentCorrection': [_link('Retraction of', 'MED', '38160290')]},
)
PMC_CORRECTION = _record(
    'PMC',
    'PMC123',
    pmcid='PMC123',
    pubTypeList={'pubType': ['correction', 'Corrected and Republished Article']},
    commentCorrectionList={'commentCorrection': [_link('ExpressionOfConcernFor', 'MED', '40000002')]},
)
CONCERNED = _record('MED', '40000002', pmid='40000002', pubTypeList={'pubType': ['Journal Article']})
TRIAL = _record(
    'MED',
    '40000003',
    pmid='40000003',
    pubTypeList={'pubType': ['Journal Article', 'Randomized Controlled Trial, Veterinary', 'Systematic Review']},
)
PREPRINT = _record(
    'PPR',
    'PPR739643',
    doiList=['10.1101/2023.10.10.561715'],
    pubTypeList={'pubType': ['Preprint', 'Preprint-withdrawal']},
    bookOrReportDetails={'publisher': 'bioRxiv'},
    versionNumber=2,
    versionList={
        'version': [
            {'firstPublishDate': '2023-10-12', 'id': 'PPR739643', 'source': 'PPR', 'versionNumber': 2},
            {'firstPublishDate': '2023-10-10', 'id': 'PPR739000', 'source': 'PPR', 'versionNumber': 1},
        ]
    },
)
ARXIV = _record(
    'PPR',
    'PPR318789',
    manuscriptId='EMS123717',
    bookOrReportDetails={'publisher': 'arXiv'},
    fullTextUrlList={
        'fullTextUrl': [
            {
                'availabilityCode': 'F',
                'documentStyle': 'arxiv',
                'site': 'arXiv',
                'url': 'https://arxiv.org/abs/2012.07564v2',
            },
            {
                'availabilityCode': 'F',
                'documentStyle': 'arxiv',
                'site': 'arXiv',
                'url': 'https://arxiv.org/abs/10.48550/arXiv.2012.07564v2',
            },
            {
                'availabilityCode': 'F',
                'documentStyle': 'pdf',
                'site': 'arXiv',
                'url': 'https://arxiv.org/pdf/hep-th/9901001v1',
            },
            {
                'availabilityCode': 'OA',
                'documentStyle': 'html',
                'site': 'Europe_PMC',
                'url': 'https://europepmc.org/article/PPR/PPR318789',
            },
        ]
    },
)
PATENT = _record('PAT', 'EP1234567', pubTypeList={'pubType': ['Patent']})


def _export(*rows: dict[str, Any]) -> pl.LazyFrame:
    return pl.DataFrame(list(rows), schema=export_schema).lazy()


@pytest.fixture(scope='module')
def output() -> dict[str, dict[str, Any]]:
    frame = literature_records(
        _export(PUBLISHED, NOTICE, PMC_CORRECTION, CONCERNED, TRIAL, PREPRINT, ARXIV, PATENT)
    ).collect()
    return {f'{row["source"]}:{row["id"]}': row for row in frame.to_dicts()}


def test_keeps_only_the_cited_sources(output: dict[str, dict[str, Any]]) -> None:
    assert sorted(output) == [
        'MED:38160290',
        'MED:40000001',
        'MED:40000002',
        'MED:40000003',
        'PMC:PMC123',
        'PPR:PPR318789',
        'PPR:PPR739643',
    ]


def test_dbxrefs_hold_the_record_s_own_identifiers(output: dict[str, dict[str, Any]]) -> None:
    assert output['MED:38160290']['dbXrefs'] == [
        {'id': '38160290', 'source': 'pubmed'},
        {'id': 'PMC10906137', 'source': 'pmc'},
        {'id': '10.1101/2023.10.10.561715', 'source': 'doi'},
        {'id': 'NIHMS1952178', 'source': 'author_manuscript'},
    ]
    assert output['PPR:PPR739643']['dbXrefs'] == [
        {'id': 'PPR739643', 'source': 'europepmc'},
        {'id': '10.1101/2023.10.10.561715', 'source': 'doi'},
        {'id': '10.1101/2023.10.10.561715', 'source': 'biorxiv'},
    ]
    assert output['PPR:PPR318789']['dbXrefs'] == [
        {'id': 'PPR318789', 'source': 'europepmc'},
        {'id': '2012.07564v2', 'source': 'arxiv'},
        {'id': 'hep-th/9901001v1', 'source': 'arxiv'},
        {'id': 'EMS123717', 'source': 'author_manuscript'},
    ]


def test_title_and_abstract_lose_their_markup(output: dict[str, dict[str, Any]]) -> None:
    assert output['MED:38160290']['title'] == 'PopGenAdapt: Domain Adaptation & p < 0.05'
    assert output['MED:38160290']['abstract'] == 'The lack of diversity here .'


@pytest.mark.parametrize(
    ('text', 'expected'),
    [
        ('CO<sub>2</sub> levels', 'CO 2 levels'),
        ('<sec><title>Introduction</title>The postpartum</sec>', 'Introduction The postpartum'),
        ('p<0.05 and q>1', 'p<0.05 and q>1'),
        ('<mml:math><mml:mi>x</mml:mi></mml:math> &#x3b1;', 'x α'),  # noqa: RUF001
        ('   ', None),
    ],
)
def test_clean_text(text: str, expected: str | None) -> None:
    assert pl.select(clean_text(pl.lit(text))).item() == expected


def test_authors_keep_names_and_orcid(output: dict[str, dict[str, Any]]) -> None:
    assert output['MED:38160290']['authors'] == [
        {
            'fullName': 'Mas Montserrat D',
            'lastName': 'Mas Montserrat',
            'firstName': 'Daniel',
            'initials': 'D',
            'collectiveName': None,
            'orcid': '0000-0002-7946-7724',
        },
        {
            'fullName': None,
            'lastName': None,
            'firstName': None,
            'initials': None,
            'collectiveName': 'The Consortium',
            'orcid': None,
        },
    ]
    assert output['MED:38160290']['keywords'] == ['Domain Adaptation']


def test_publication_types_and_study_designs(output: dict[str, dict[str, Any]]) -> None:
    assert output['MED:38160290']['publicationTypes'] == ['ARTICLE']
    assert output['MED:38160290']['studyDesigns'] == []
    assert output['MED:40000003']['publicationTypes'] == ['ARTICLE', 'REVIEW']
    assert output['MED:40000003']['studyDesigns'] == ['RANDOMIZED_CONTROLLED_TRIAL', 'SYSTEMATIC_REVIEW', 'VETERINARY']
    assert output['PPR:PPR739643']['publicationTypes'] == ['PREPRINT', 'PREPRINT_WITHDRAWN']


def test_corrected_and_republished_is_an_erratum_on_pmc(output: dict[str, dict[str, Any]]) -> None:
    assert output['PMC:PMC123']['publicationTypes'] == ['ERRATUM']


def test_an_unmapped_publication_type_fails() -> None:
    with pytest.raises(pl.exceptions.InvalidOperationError):
        literature_records(_export(_record('MED', '1', pubTypeList={'pubType': ['Brand New Type']}))).collect()


def test_journal_dates_and_access(output: dict[str, dict[str, Any]]) -> None:
    published = output['MED:38160290']
    assert published['journal'] == {
        'title': 'Pacific Symposium on Biocomputing',
        'isoAbbreviation': 'Pac Symp Biocomput',
        'issn': '2335-6928',
        'eissn': '2335-6936',
        'nlmId': '9711271',
        'volume': '29',
        'issue': None,
        'pages': '327-340',
    }
    assert published['publicationDate'] == dt.date(2024, 1, 1)
    assert published['publicationYear'] == 2024
    assert published['lastUpdated'] == dt.date(2026, 10, 21)
    assert (published['isOpenAccess'], published['hasFullText'], published['license']) == (True, True, 'cc by-nc')
    assert output['MED:40000001']['isOpenAccess'] is False
    assert output['MED:40000001']['journal'] is None


def test_links_keep_provenance_and_normalise_spellings(output: dict[str, dict[str, Any]]) -> None:
    assert [link['type'] for link in output['MED:38160290']['links']] == ['Update of', 'Preprint in', 'Erratum in']
    assert output['MED:38160290']['links'][1]['note'] == 'Link created based on a title-first author match'
    assert output['PMC:PMC123']['links'][0]['type'] == 'Expression of concern for'


def test_other_versions(output: dict[str, dict[str, Any]]) -> None:
    preprint = output['PPR:PPR739643']
    assert preprint['versionNumber'] == 2
    assert preprint['versions'] == [
        {'id': 'PPR739000', 'source': 'PPR', 'versionNumber': 1, 'firstPublishDate': dt.date(2023, 10, 10)}
    ]
    assert output['MED:38160290']['versions'] == []


def test_quality_controls_come_from_own_and_pointing_signals(output: dict[str, dict[str, Any]]) -> None:
    assert output['MED:38160290']['qualityControls'] == ['retracted', 'has correction']
    assert output['MED:40000002']['qualityControls'] == ['expression of concern']
    assert output['PPR:PPR739643']['qualityControls'] == ['withdrawn']
    assert output['MED:40000001']['qualityControls'] == []


def test_the_written_works_are_valid(tmp_path: Path) -> None:
    source = tmp_path / 'export'
    source.mkdir()
    _export(PUBLISHED, NOTICE, PMC_CORRECTION, CONCERNED, TRIAL, PREPRINT, PATENT).collect().write_parquet(
        source / 'part-0.parquet'
    )
    destination = str(tmp_path / 'literature_work')

    literature_work(str(source), destination, {}, None)

    validate_dataset(LiteratureWork, destination)
    written = pl.read_parquet(destination)
    # the preprint copy of the published record is merged into it
    assert 'PPR:PPR739643' not in set(written.select(pl.concat_str('source', 'id', separator=':')).to_series())
    assert {'id': 'PPR739643', 'source': 'europepmc'} in written.filter(pl.col('id') == '38160290').row(
        0, named=True
    )['mergedDbXrefs']


def test_missing_lists_are_empty(output: dict[str, dict[str, Any]]) -> None:
    lists = [
        'dbXrefs',
        'authors',
        'keywords',
        'publicationTypes',
        'studyDesigns',
        'fullTextUrls',
        'links',
        'versions',
        'qualityControls',
    ]
    assert all(record[name] is not None for record in output.values() for name in lists)


def test_a_preprint_on_an_unknown_server_fails() -> None:
    export = _export(PREPRINT | {'bookOrReportDetails': {'publisher': 'Unknown Archive'}})
    with pytest.raises(pl.exceptions.InvalidOperationError):
        literature_records(export).collect()
