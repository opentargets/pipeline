"""Literature works: which records of `literature_record` are the same work (step 2, prototype).

A work is a publication; a record is one entry of the Europe PMC export. One work can be stored as several records:

* the versions of a preprint, each a PPR record of its own (`versions`);
* the versions of an arXiv preprint, which share the arXiv id without its `vN` suffix;
* a preprint indexed by both Europe PMC (PPR) and PubMed (MED), or an article of a publish-then-review platform
  (F1000Research and similar), stored as a PPR and a MED record sharing a DOI.

Each kind of evidence gives same-work edges between two records. Edges are checked one by one (`EDGE_REASONS`),
the accepted ones are grouped into connected components, and each component is checked as a whole
(`WORK_REASONS`). A record in no accepted component is a work on its own.

A DOI is same-work evidence only between a PPR and a MED record: DOIs shared by MED records alone belong to
different works (letters, errata, catch-all DOIs). A preprint and its published version are different works, linked
rather than merged; that link, the canonical id and the merged fields are step 3.

Not a pts step yet: no data model, the functions run on the `literature_record` output.
"""

from __future__ import annotations

import polars as pl
from loguru import logger

#: Link types that tie a PPR record and a MED record as preprint and published copy; lower-cased, letters only.
PREPRINT_LINKS = ('preprintof', 'preprintin')

#: Two versions whose titles share less than this (Jaccard index of their title words) are not the same work.
MIN_VERSION_TITLE_SIMILARITY = 0.1

#: The most records a work may have; a larger component is reported, not merged.
MAX_WORK_SIZE = 50

#: Why an edge is accepted or rejected.
EDGE_REASONS = {
    'version': 'the records list each other as versions',
    'arxiv_version': 'the records have the same arXiv id, versions aside',
    'med_preprint': 'a PPR and a MED record typed Preprint share a DOI',
    'linked': 'a PPR and a MED record share a DOI and link each other as preprint and published copy',
    'one_to_one': 'a PPR and a MED record are the only PPR and MED records of a DOI',
    'single_copy': 'of the MED records of a DOI, this one alone is typed Preprint, linked or has the same title',
    'version_titles_differ': 'rejected: versions whose titles share almost no words',
    'several_preprints': 'rejected: the DOI is on several PPR records',
    'several_copies': 'rejected: several MED records of the DOI qualify as the copy',
    'not_the_copy': 'rejected: another MED record of the DOI is the copy',
    'no_copy': 'rejected: no MED record of the DOI is typed Preprint, linked or has the same title',
    'missing_record': 'rejected: the other record is not in the dataset',
}

#: Why a component of accepted edges is not a work; its records are then works on their own.
WORK_REASONS = {
    'several_published': 'more than one MED record not typed Preprint',
    'too_large': f'more than {MAX_WORK_SIZE} records',
}


def record_key(source: pl.Expr, id_: pl.Expr) -> pl.Expr:
    """The key of a record, `source:id`."""
    return pl.concat_str(source.cast(pl.String), id_, separator=':')


def _pair(a: pl.Expr, b: pl.Expr) -> list[pl.Expr]:
    """An unordered pair of keys, as `a` the smaller and `b` the larger."""
    return [pl.min_horizontal(a, b).alias('a'), pl.max_horizontal(a, b).alias('b')]


def title_words(title: pl.Expr) -> pl.Expr:
    """The distinct words of a title, lower-cased, of three characters or more."""
    return (
        title
        .str.to_lowercase()
        .str.replace_all(r'[^\p{L}\p{N}]+', ' ')
        .str.strip_chars()
        .str.split(' ')
        .list.eval(pl.element().filter(pl.element().str.len_chars() >= 3))
        .list.unique()
    )


def nodes(records: pl.LazyFrame) -> pl.LazyFrame:
    """The facts about each record the edges and the work checks use."""
    return records.select(
        key=record_key(pl.col('source'), pl.col('id')),
        source=pl.col('source').cast(pl.String),
        preprint=pl.col('publicationTypes').cast(pl.List(pl.String)).list.contains('PREPRINT'),
        titleWords=title_words(pl.col('title')),
    )


def _xrefs(records: pl.LazyFrame, source: str) -> pl.LazyFrame:
    """`key`, `xref`: the `dbXrefs` ids of one source of each record."""
    xref = pl.element().struct
    return (
        records
        .select(
            'source',
            key=record_key(pl.col('source'), pl.col('id')),
            xref=pl.col('dbXrefs').list.eval(
                xref.field('id').filter(xref.field('source').cast(pl.String) == source)
            ),
        )
        .explode('xref')
        .drop_nulls('xref')
        .unique()
    )


def version_edges(records: pl.LazyFrame) -> pl.LazyFrame:
    """An edge between each preprint and each of its other versions."""
    version = pl.element().struct
    return (
        records
        .select(
            a=record_key(pl.col('source'), pl.col('id')),
            b=pl.col('versions').list.eval(record_key(version.field('source'), version.field('id'))),
        )
        .explode('b')
        .drop_nulls('b')
        .select(*_pair(pl.col('a'), pl.col('b')), type=pl.lit('version'))
        .unique()
    )


def arxiv_edges(records: pl.LazyFrame) -> pl.LazyFrame:
    """An edge from each arXiv preprint to the first record (by key) of the same arXiv id, versions aside."""
    ids = _xrefs(records, 'arxiv').select('key', arxiv=pl.col('xref').str.replace(r'v\d+$', ''))
    return (
        ids
        .with_columns(first=pl.col('key').min().over('arxiv'))
        .filter(pl.col('key') != pl.col('first'))
        .select(*_pair(pl.col('key'), pl.col('first')), type=pl.lit('arxiv_version'))
        .unique()
    )


def preprint_link_pairs(records: pl.LazyFrame) -> pl.LazyFrame:
    """The unordered pairs of records linked as preprint and published copy, in either direction."""
    link = pl.col('links').struct
    return (
        records
        .select(key=record_key(pl.col('source'), pl.col('id')), links='links')
        .explode('links')
        .filter(
            link.field('type').str.to_lowercase().str.replace_all('[^a-z]', '').is_in(PREPRINT_LINKS)
            & link.field('id').is_not_null()
        )
        .select(*_pair(pl.col('key'), record_key(link.field('source'), link.field('id'))))
        .unique()
    )


def doi_edges(records: pl.LazyFrame, facts: pl.LazyFrame) -> pl.LazyFrame:
    """Candidate edges between the PPR and the MED records sharing a DOI, each accepted or rejected with a reason.

    A DOI on exactly one PPR and one MED record makes them one work. Where the DOI is on several MED records, only
    the one typed Preprint, linked to the PPR record or with the same title is its copy; if several are, none is.
    """
    dois = _xrefs(records.filter(pl.col('source').cast(pl.String).is_in(['PPR', 'MED'])), 'doi')
    groups = (
        dois
        .group_by('xref')
        .agg(
            ppr=pl.col('key').filter(pl.col('source') == 'PPR'),
            med=pl.col('key').filter(pl.col('source') == 'MED'),
        )
        .filter((pl.col('ppr').list.len() > 0) & (pl.col('med').list.len() > 0))
        .with_columns(nPpr=pl.col('ppr').list.len(), nMed=pl.col('med').list.len())
        .explode('ppr')
        .explode('med')
    )
    linked = preprint_link_pairs(records).with_columns(linked=pl.lit(True))
    ppr = facts.select(ppr='key', pprWords='titleWords')
    med = facts.select(med='key', medPreprint='preprint', medWords='titleWords')
    candidates = (
        groups
        .join(ppr, on='ppr', how='left')
        .join(med, on='med', how='left')
        .with_columns(*_pair(pl.col('ppr'), pl.col('med')))
        .join(linked, on=['a', 'b'], how='left')
        .with_columns(
            linked=pl.col('linked').fill_null(False),
            sameTitle=(pl.col('pprWords').list.sort() == pl.col('medWords').list.sort()).fill_null(False),
        )
        .with_columns(qualifies=pl.col('medPreprint') | pl.col('linked') | pl.col('sameTitle'))
        .with_columns(nQualify=pl.col('qualifies').sum().over('xref'))
    )
    reason = (
        pl
        .when(pl.col('nPpr') > 1)
        .then(pl.lit('several_preprints'))
        .when(pl.col('nMed') == 1)
        .then(
            pl
            .when(pl.col('medPreprint'))
            .then(pl.lit('med_preprint'))
            .when(pl.col('linked'))
            .then(pl.lit('linked'))
            .otherwise(pl.lit('one_to_one'))
        )
        .when(pl.col('nQualify') == 0)
        .then(pl.lit('no_copy'))
        .when(pl.col('nQualify') > 1)
        .then(pl.lit('several_copies'))
        .when(pl.col('qualifies'))
        .then(pl.lit('single_copy'))
        .otherwise(pl.lit('not_the_copy'))
    )
    return candidates.select(
        'a',
        'b',
        type=pl.lit('ppr_med_doi'),
        accepted=~reason.is_in(['several_preprints', 'no_copy', 'several_copies', 'not_the_copy']),
        reason=reason,
        doi='xref',
    )


def title_similarity(a: pl.Expr, b: pl.Expr) -> pl.Expr:
    """The Jaccard index of two title word lists; null where either title has no words."""
    union = a.list.set_union(b).list.len()
    return pl.when(union > 0).then(a.list.set_intersection(b).list.len() / union)


def edges(records: pl.LazyFrame) -> pl.DataFrame:
    """Every same-work edge, accepted or rejected, with its reason and the title similarity of its records.

    An edge whose records are not both in `records` is rejected (`missing_record`); a version edge between records
    whose titles share almost no words is rejected (`version_titles_differ`). On a pair with several edges, each is
    kept.
    """
    facts = nodes(records).collect(engine='streaming')
    logger.info(f'collected the facts of {facts.height} records')
    plain = (
        pl
        .concat([version_edges(records), arxiv_edges(records)])
        .with_columns(accepted=pl.lit(True), reason='type', doi=pl.lit(None, dtype=pl.String))
    )
    candidates = pl.concat([plain, doi_edges(records, facts.lazy())]).collect(engine='streaming')
    logger.info(f'collected {candidates.height} candidate edges')
    words = facts.select('key', 'titleWords')
    checked = (
        candidates
        .join(words.rename({'key': 'a', 'titleWords': 'aWords'}), on='a', how='left')
        .join(words.rename({'key': 'b', 'titleWords': 'bWords'}), on='b', how='left')
        .join(facts.select(a='key', aFound=pl.lit(True)), on='a', how='left')
        .join(facts.select(b='key', bFound=pl.lit(True)), on='b', how='left')
        .with_columns(titleSimilarity=title_similarity(pl.col('aWords'), pl.col('bWords')))
    )
    missing = pl.col('aFound').is_null() | pl.col('bFound').is_null()
    titles_differ = (pl.col('type') == 'version') & (pl.col('titleSimilarity') < MIN_VERSION_TITLE_SIMILARITY)
    return checked.select(
        'a',
        'b',
        'type',
        accepted=pl.col('accepted') & ~missing & ~titles_differ.fill_null(False),
        reason=pl
        .when(missing)
        .then(pl.lit('missing_record'))
        .when(titles_differ.fill_null(False))
        .then(pl.lit('version_titles_differ'))
        .otherwise('reason'),
        doi='doi',
        titleSimilarity='titleSimilarity',
    )


def components(pairs: pl.DataFrame) -> pl.DataFrame:
    """`key`, `component`: the connected components of the edges `pairs` (`a`, `b`), each named by its first key.

    Label propagation: every key takes the smallest label among itself and its neighbours until nothing changes.
    """
    both = pl.concat([pairs.select(key='a', other='b'), pairs.select(key='b', other='a')]).unique()
    labels = both.select('key').unique().with_columns(component='key')
    for step in range(1, 1000):
        update = (
            both
            .join(labels.rename({'key': 'other', 'component': 'neighbour'}), on='other')
            .group_by('key')
            .agg(pl.col('neighbour').min())
        )
        new = labels.join(update, on='key').select('key', component=pl.min_horizontal('component', 'neighbour'))
        changed = new.join(labels, on='key', suffix='Old').filter(pl.col('component') != pl.col('componentOld')).height
        labels = new
        if not changed:
            logger.info(f'components settled after {step} steps')
            return labels
    raise RuntimeError('components did not settle')


def works(edges_: pl.DataFrame, records: pl.LazyFrame) -> pl.DataFrame:
    """The records of every work of more than one record, and of every component rejected as a work.

    Columns: `source`, `id`, `component` (the first key of the component), `workId` (the same for an accepted work,
    the record's own key where its component is rejected), `workSize`, `reason` (null, or a `WORK_REASONS` key).
    The `workId` is provisional: choosing the canonical id is step 3.
    """
    labels = components(edges_.filter('accepted').select('a', 'b'))
    facts = (
        records
        .select(
            'source',
            'id',
            key=record_key(pl.col('source'), pl.col('id')),
            published=(pl.col('source').cast(pl.String) == 'MED')
            & ~pl.col('publicationTypes').cast(pl.List(pl.String)).list.contains('PREPRINT'),
        )
        .join(labels.lazy(), on='key')
        .collect(engine='streaming')
    )
    checked = facts.with_columns(
        size=pl.len().over('component'), nPublished=pl.col('published').sum().over('component')
    ).with_columns(
        reason=pl
        .when(pl.col('nPublished') > 1)
        .then(pl.lit('several_published'))
        .when(pl.col('size') > MAX_WORK_SIZE)
        .then(pl.lit('too_large'))
    )
    rejected = pl.col('reason').is_not_null()
    return checked.select(
        pl.col('source').cast(pl.String),
        'id',
        'component',
        workId=pl.when(rejected).then(pl.col('key')).otherwise(pl.col('component')),
        workSize=pl.when(rejected).then(pl.lit(1, dtype=pl.UInt32)).otherwise(pl.col('size').cast(pl.UInt32)),
        reason='reason',
    ).sort('component', 'source', 'id')
