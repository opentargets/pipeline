"""Grouping literature records into works, on small frames in the shape of `literature_record`."""

from datetime import date
from typing import Any

import polars as pl

from pts.transformers.literature_work import (
    base_doi,
    components,
    edges,
    lost_ids,
    merged_works,
    single_works,
    works,
)

XREFS = pl.List(pl.Struct({'id': pl.String, 'source': pl.String}))
LINKS = pl.List(pl.Struct({'type': pl.String, 'source': pl.String, 'id': pl.String, 'note': pl.String}))
VERSIONS = pl.List(pl.Struct({'id': pl.String, 'source': pl.String}))
SCHEMA = {
    'source': pl.String,
    'id': pl.String,
    'dbXrefs': XREFS,
    'title': pl.String,
    'publicationTypes': pl.List(pl.String),
    'links': LINKS,
    'versions': VERSIONS,
    'versionNumber': pl.Int32,
    'publicationDate': pl.Date,
    'abstract': pl.String,
    'authors': pl.List(pl.String),
    'qualityControls': pl.List(pl.String),
}


def _record(source: str, id_: str, title: str, **fields: Any) -> dict[str, Any]:
    own = {'MED': 'pubmed', 'PMC': 'pmc', 'PPR': 'europepmc'}[source]
    dois = [{'id': doi, 'source': 'doi'} for doi in fields.pop('dois', [])]
    arxiv = [{'id': a, 'source': 'arxiv'} for a in fields.pop('arxiv', [])]
    return {
        'source': source,
        'id': id_,
        'dbXrefs': [{'id': id_, 'source': own}, *dois, *arxiv],
        'title': title,
        'publicationTypes': fields.pop('types', ['ARTICLE']),
        'links': [{'type': t, 'source': s, 'id': i, 'note': None} for t, s, i in fields.pop('links', [])],
        'versions': [{'id': v, 'source': 'PPR'} for v in fields.pop('versions', [])],
        'versionNumber': fields.pop('version', None),
        'publicationDate': fields.pop('date', None),
        'abstract': fields.pop('abstract', None),
        'authors': fields.pop('authors', []),
        'qualityControls': fields.pop('flags', []),
    }


TITLE = 'Domain adaptation for genotype to phenotype prediction'
RECORDS = [
    # a bioRxiv preprint and its PubMed copy: one work through the DOI
    _record('PPR', 'PPR1', TITLE, dois=['10.1101/x'], types=['PREPRINT']),
    _record('MED', '1', TITLE, dois=['10.1101/x'], types=['PREPRINT']),
    # two versions of a Research Square preprint, the second indexed by PubMed as well
    _record('PPR', 'PPR2', 'Gut microbes in mice', dois=['10.21203/a/v1'], types=['PREPRINT'], versions=['PPR3']),
    _record('PPR', 'PPR3', 'Microbiome of laboratory rodents', dois=['10.21203/a/v2'], types=['PREPRINT'],
            versions=['PPR2']),
    _record('MED', '2', 'Microbiome of laboratory rodents', dois=['10.21203/a/v2'], types=['PREPRINT']),
    # unrelated articles listing each other as versions (an F1000Research source error): their DOIs differ
    _record('PPR', 'PPR4', 'Malaria vaccine trial', dois=['10.12688/f1000research.1.1'], versions=['PPR5']),
    _record('PPR', 'PPR5', 'Kidney transplant outcomes', dois=['10.12688/f1000research.2.1'], versions=['PPR4']),
    # an F1000Research article, its PPR copy linked to the MED article
    _record('PPR', 'PPR6', 'Asthma registry', dois=['10.12688/f.3.1'], links=[('Preprint of', 'MED', '3')]),
    _record('MED', '3', 'Asthma registry', dois=['10.12688/f.3.1']),
    # a DOI on one PPR and two MED records: only the one typed Preprint is its copy
    _record('PPR', 'PPR7', 'Sleep and memory', dois=['10.1101/y'], types=['PREPRINT']),
    _record('MED', '4', 'Sleep and memory', dois=['10.1101/y'], types=['PREPRINT']),
    _record('MED', '5', 'Reply to sleep and memory', dois=['10.1101/y']),
    # a DOI on MED records only: different works
    _record('MED', '6', 'Letter', dois=['10.1000/journal']),
    _record('MED', '7', 'Reply', dois=['10.1000/journal']),
    # two versions of an arXiv preprint
    _record('PPR', 'PPR8', 'String theory', arxiv=['2012.07564v1'], types=['PREPRINT']),
    _record('PPR', 'PPR9', 'String theory', arxiv=['2012.07564v2'], types=['PREPRINT']),
    # a version that is not in the dataset
    _record('PPR', 'PPR10', 'Lonely', versions=['PPR404']),
]


def _records() -> pl.LazyFrame:
    return pl.LazyFrame(RECORDS, schema=SCHEMA, orient='row')


def _edges() -> dict[tuple[str, str, str], tuple[bool, str]]:
    return {(r['a'], r['b'], r['type']): (r['accepted'], r['reason']) for r in edges(_records()).to_dicts()}


def test_edges() -> None:
    assert _edges() == {
        ('MED:1', 'PPR:PPR1', 'ppr_med_doi'): (True, 'med_preprint'),
        ('PPR:PPR2', 'PPR:PPR3', 'version'): (True, 'version'),
        ('MED:2', 'PPR:PPR3', 'ppr_med_doi'): (True, 'med_preprint'),
        ('PPR:PPR4', 'PPR:PPR5', 'version'): (False, 'version_ids_differ'),
        ('MED:3', 'PPR:PPR6', 'ppr_med_doi'): (True, 'linked'),
        ('MED:3', 'PPR:PPR6', 'published_version'): (True, 'preprint_of'),
        ('MED:4', 'PPR:PPR7', 'ppr_med_doi'): (True, 'single_copy'),
        ('MED:5', 'PPR:PPR7', 'ppr_med_doi'): (False, 'not_the_copy'),
        ('PPR:PPR8', 'PPR:PPR9', 'arxiv_version'): (True, 'arxiv_version'),
        ('PPR:PPR10', 'PPR:PPR404', 'version'): (False, 'missing_record'),
    }


def test_an_unlinked_one_to_one_pair_is_one_work() -> None:
    records = pl.LazyFrame(
        [_record('PPR', 'PPR1', 'A', dois=['10.1/a']), _record('MED', '1', 'B', dois=['10.1/a'])],
        schema=SCHEMA,
        orient='row',
    )
    assert edges(records).select('accepted', 'reason').row(0) == (True, 'one_to_one')


def test_several_qualifying_copies_are_rejected() -> None:
    records = pl.LazyFrame(
        [
            _record('PPR', 'PPR1', 'A', dois=['10.1/a']),
            _record('MED', '1', 'A', dois=['10.1/a'], types=['PREPRINT']),
            _record('MED', '2', 'A', dois=['10.1/a'], types=['PREPRINT']),
        ],
        schema=SCHEMA,
        orient='row',
    )
    assert set(edges(records).get_column('reason')) == {'several_copies'}


def test_components() -> None:
    pairs = pl.DataFrame({'a': ['a', 'c', 'x'], 'b': ['b', 'b', 'y']})
    assert dict(components(pairs).iter_rows()) == {'a': 'a', 'b': 'a', 'c': 'a', 'x': 'x', 'y': 'x'}


def test_works() -> None:
    found = works(edges(_records()), _records())
    assert {(r['source'], r['id']): (r['workId'], r['workSize'], r['reason']) for r in found.to_dicts()} == {
        ('PPR', 'PPR1'): ('MED:1', 2, None),
        ('MED', '1'): ('MED:1', 2, None),
        ('PPR', 'PPR2'): ('MED:2', 3, None),
        ('PPR', 'PPR3'): ('MED:2', 3, None),
        ('MED', '2'): ('MED:2', 3, None),
        ('PPR', 'PPR6'): ('MED:3', 2, None),
        ('MED', '3'): ('MED:3', 2, None),
        ('PPR', 'PPR7'): ('MED:4', 2, None),
        ('MED', '4'): ('MED:4', 2, None),
        ('PPR', 'PPR8'): ('PPR:PPR8', 2, None),
        ('PPR', 'PPR9'): ('PPR:PPR8', 2, None),
    }


def test_base_doi() -> None:
    dois = {
        '10.20944/preprints202207.0399.v91': '10.20944/preprints202207.0399',
        '10.21203/rs.3.rs-10089387/v2': '10.21203/rs.3.rs-10089387',
        '10.26434/chemrxiv-2023-abc12-v2': '10.26434/chemrxiv-2023-abc12',
        '10.7287/peerj.preprints.1437v2': '10.7287/peerj.preprints.1437',
        '10.32388/onkxwc': '10.32388/onkxwc',
        '10.32388/onkxwc.2': '10.32388/onkxwc',
        '10.32388/5lr8v1': '10.32388/5lr8v1',
        '10.12688/f1000research.8182.2': '10.12688/f1000research.8182',
        '10.12688/f1000research.2-166.v2': '10.12688/f1000research.2-166',
        '10.12688/f1000research.4518': '10.12688/f1000research.4518',
        '10.3310/nihropenres.13678.2': '10.3310/nihropenres.13678',
        '10.1101/2023.10.10.561715': '10.1101/2023.10.10.561715',
    }
    found = pl.select(base=base_doi(pl.Series(list(dois)))).to_series().to_list()
    assert dict(zip(dois, found, strict=True)) == dois


def test_a_version_without_a_doi_is_rejected() -> None:
    records = pl.LazyFrame(
        [_record('PPR', 'PPR1', 'A', dois=['10.1/a.v1'], versions=['PPR2']), _record('PPR', 'PPR2', 'A')],
        schema=SCHEMA,
        orient='row',
    )
    assert edges(records).select('accepted', 'reason').row(0) == (False, 'no_version_id')


def test_published_versions_of_one_platform_article_are_one_work() -> None:
    records = pl.LazyFrame(
        [
            _record('PPR', 'PPR1', 'A', dois=['10.12688/f.5.1'], versions=['PPR2']),
            _record('PPR', 'PPR2', 'A', dois=['10.12688/f.5.2'], versions=['PPR1']),
            _record('MED', '1', 'A', dois=['10.12688/f.5.1']),
            _record('MED', '2', 'A', dois=['10.12688/f.5.2']),
        ],
        schema=SCHEMA,
        orient='row',
    )
    found = works(edges(records), records)
    assert found.get_column('reason').is_null().all()
    assert (found.get_column('workSize') == 4).all()


def test_a_work_with_two_unrelated_published_records_is_rejected() -> None:
    records = pl.LazyFrame(
        [
            _record('PPR', 'PPR1', 'A', dois=['10.12688/f.5.1'], versions=['PPR2']),
            _record('PPR', 'PPR2', 'A', dois=['10.12688/f.5.2', '10.9/z'], versions=['PPR1']),
            _record('MED', '1', 'A', dois=['10.12688/f.5.1']),
            _record('MED', '2', 'A', dois=['10.9/z']),
        ],
        schema=SCHEMA,
        orient='row',
    )
    found = works(edges(records), records)
    assert set(found.get_column('reason')) == {'several_published'}
    assert (found.get_column('workSize') == 1).all()


def _frame(*records: dict[str, Any]) -> pl.LazyFrame:
    return pl.LazyFrame(list(records), schema=SCHEMA, orient='row')


PUBLISHED = (
    # two versions of a preprint, the second linked to the article it was published as, which links it back
    _record('PPR', 'PPR1', 'A', dois=['10.21203/a/v1'], versions=['PPR2'], version=1, abstract='first draft',
            authors=['Kim', 'Lee'], date=date(2020, 1, 1)),
    _record('PPR', 'PPR2', 'A', dois=['10.21203/a/v2'], versions=['PPR1'], version=2, abstract='second draft',
            authors=['Kim', 'Lee', 'Park'], flags=['withdrawn'], date=date(2020, 3, 1),
            links=[('Preprint of', 'MED', '1'), ('Comment in', 'MED', '9')]),
    _record('MED', '1', 'A', dois=['10.1/a'], links=[('Preprint in', 'PPR', 'PPR2')], date=date(2019, 12, 1)),
    _record('MED', '9', 'Comment on A'),
)


def test_a_preprint_and_its_published_version_are_one_work() -> None:
    records = _frame(*PUBLISHED)
    found_edges = edges(records).filter(pl.col('type') == 'published_version')
    assert set(found_edges.select('a', 'b', 'accepted', 'reason', 'published').iter_rows()) == {
        ('MED:1', 'PPR:PPR2', True, 'preprint_of', 'MED:1'),
        ('MED:1', 'PPR:PPR2', True, 'preprint_in', 'MED:1'),
    }
    found = works(edges(records), records)
    assert {(r['id'], r['workId'], r['rank']) for r in found.to_dicts()} == {
        ('1', 'MED:1', 1),
        ('PPR2', 'MED:1', 2),
        ('PPR1', 'MED:1', 3),
    }


def test_a_preprint_of_several_published_works_is_shared_by_them() -> None:
    records = _frame(
        _record('PPR', 'PPR1', 'A', dois=['10.21203/a/v1'], versions=['PPR2'], links=[('Preprint of', 'MED', '1')],
                version=1, date=date(2020, 1, 1)),
        _record('PPR', 'PPR2', 'A', dois=['10.21203/a/v2'], versions=['PPR1'], links=[('Preprint of', 'MED', '2')],
                version=2, date=date(2020, 2, 1)),
        _record('MED', '1', 'A', date=date(2021, 1, 1)),
        _record('MED', '2', 'B', date=date(2022, 1, 1)),
    )
    found = edges(records)
    links = found.filter(pl.col('type') == 'published_version')
    assert links.get_column('accepted').all()
    assert links.get_column('shared').all()
    members = works(found, records)
    # the published works stay apart, each with both versions of the preprint
    assert {(r['id'], r['workId'], r['shared']) for r in members.to_dicts()} == {
        ('1', 'MED:1', False),
        ('PPR1', 'MED:1', True),
        ('PPR2', 'MED:1', True),
        ('2', 'MED:2', False),
        ('PPR1', 'MED:2', True),
        ('PPR2', 'MED:2', True),
    }
    merged = merged_works(records, members, lost_ids(records)).collect()
    assert {(r['id'], r['firstPreprintDate'], r['firstPublicationDate']) for r in merged.to_dicts()} == {
        ('1', date(2020, 1, 1), date(2021, 1, 1)),
        ('2', date(2020, 1, 1), date(2022, 1, 1)),
    }
    assert single_works(records, members, lost_ids(records)).collect().is_empty()


def test_a_preprint_link_to_a_notice_is_rejected() -> None:
    records = _frame(
        _record('PPR', 'PPR1', 'A', links=[('Preprint of', 'MED', '1'), ('Preprint of', 'MED', '2')]),
        _record('MED', '1', 'A'),
        _record('MED', '2', 'Correction: A', types=['ERRATUM']),
        _record('MED', '3', 'Research letter', types=['ARTICLE', 'LETTER']),
    )
    found = edges(records).filter(pl.col('type') == 'published_version')
    assert set(found.select('b', 'accepted', 'reason', 'shared').iter_rows()) == {
        ('PPR:PPR1', True, 'preprint_of', False),
        ('PPR:PPR1', False, 'target_is_notice', False),
    }


def test_single_works_are_dated_by_their_kind() -> None:
    records = _frame(
        _record('PPR', 'PPR1', 'A', date=date(2020, 1, 1)),
        _record('MED', '1', 'B', date=date(2021, 1, 1)),
    )
    members = works(edges(records), records)
    singles = single_works(records, members, lost_ids(records)).collect()
    assert {(r['id'], r['firstPreprintDate'], r['firstPublicationDate']) for r in singles.to_dicts()} == {
        ('PPR1', date(2020, 1, 1), None),
        ('1', None, date(2021, 1, 1)),
    }


def test_a_preprint_link_to_a_preprint_is_rejected() -> None:
    records = _frame(
        _record('PPR', 'PPR1', 'A', links=[('Preprint of', 'PPR', 'PPR2')]),
        _record('PPR', 'PPR2', 'A'),
    )
    assert edges(records).select('accepted', 'reason').row(0) == (False, 'target_is_preprint')


def test_merged_works() -> None:
    records = _frame(*PUBLISHED)
    members = works(edges(records), records)
    lost = lost_ids(records)
    (work,) = merged_works(records, members, lost).collect().to_dicts()
    assert work['source'] == 'MED'
    assert work['id'] == '1'
    # the published record's values first; what it lacks comes from the latest preprint version, lists whole
    assert work['publicationDate'] == date(2019, 12, 1)
    assert work['abstract'] == 'second draft'
    assert work['authors'] == ['Kim', 'Lee', 'Park']
    assert work['versions'] == [{'id': 'PPR1', 'source': 'PPR'}]
    # what the work is comes from the published record alone: the preprint's withdrawal is not the article's
    assert work['publicationTypes'] == ['ARTICLE']
    assert work['qualityControls'] == []
    # links within the work are dropped, links out of it kept
    assert [(link['type'], link['id']) for link in work['links']] == [('Comment in', '9')]
    assert work['dbXrefs'] == [{'id': '1', 'source': 'pubmed'}, {'id': '10.1/a', 'source': 'doi'}]
    assert work['firstPreprintDate'] == date(2020, 1, 1)
    assert work['firstPublicationDate'] == date(2019, 12, 1)
    assert work['mergedDbXrefs'] == [
        {'id': 'PPR2', 'source': 'europepmc'},
        {'id': '10.21203/a/v2', 'source': 'doi'},
        {'id': 'PPR1', 'source': 'europepmc'},
        {'id': '10.21203/a/v1', 'source': 'doi'},
    ]


def test_ids_of_missing_versions_are_kept() -> None:
    records = _frame(
        _record(
            'PPR', 'PPR1', 'A', types=['PREPRINT'], links=[('Preprint of', 'MED', '404'), ('Comment in', 'MED', '405')]
        ),
        _record('MED', '1', 'B', links=[('Preprint in', 'PPR', 'PPR404')]),
        _record('MED', '2', 'C', types=['PREPRINT'], links=[('Update in', 'PMC', 'PMC404'), ('Update in', 'AGR', '1')]),
    )
    members = works(edges(records), records)
    singles = single_works(records, members, lost_ids(records)).collect()
    assert {(r['id'], tuple((x['source'], x['id']) for x in r['mergedDbXrefs'])) for r in singles.to_dicts()} == {
        ('PPR1', (('pubmed', '404'),)),
        ('1', (('europepmc', 'PPR404'),)),
        ('2', (('pmc', 'PMC404'),)),
    }
