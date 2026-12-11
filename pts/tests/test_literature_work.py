"""Grouping literature records into works, on small frames in the shape of `literature_record`."""

from typing import Any

import polars as pl

from pts.transformers.literature_work import base_doi, components, edges, works

XREFS = pl.List(pl.Struct({'id': pl.String, 'source': pl.String}))
LINKS = pl.List(pl.Struct({'type': pl.String, 'source': pl.String, 'id': pl.String}))
VERSIONS = pl.List(pl.Struct({'id': pl.String, 'source': pl.String}))
SCHEMA = {
    'source': pl.String,
    'id': pl.String,
    'dbXrefs': XREFS,
    'title': pl.String,
    'publicationTypes': pl.List(pl.String),
    'links': LINKS,
    'versions': VERSIONS,
}


def _record(source: str, id_: str, title: str, **fields: Any) -> dict[str, Any]:
    dois = [{'id': doi, 'source': 'doi'} for doi in fields.pop('dois', [])]
    arxiv = [{'id': a, 'source': 'arxiv'} for a in fields.pop('arxiv', [])]
    return {
        'source': source,
        'id': id_,
        'dbXrefs': dois + arxiv,
        'title': title,
        'publicationTypes': fields.pop('types', ['ARTICLE']),
        'links': [{'type': t, 'source': s, 'id': i} for t, s, i in fields.pop('links', [])],
        'versions': [{'id': v, 'source': 'PPR'} for v in fields.pop('versions', [])],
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
