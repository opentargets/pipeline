"""Literature works: the publications of the Europe PMC literature export, one row per work (`LiteratureWork`).

The step reads the export, shapes its records (`literature_record`), finds which records are the same work and
merges them. The records themselves are not written.

A work is a publication; a record is one entry of the Europe PMC export. One work can be stored as several records:

* the versions of a preprint, each a PPR record of its own (`versions`);
* the versions of an arXiv preprint, which share the arXiv id without its `vN` suffix;
* a preprint indexed by both Europe PMC (PPR) and PubMed (MED), or an article of a publish-then-review platform
  (F1000Research and similar), stored as a PPR and a MED record sharing a DOI;
* a preprint and the article it was published as, linked by `Preprint of`, `Preprint in` or `Update in`. They are
  one work here: both can carry the same findings, and literature evidence must not count them twice. A preprint
  linking several published works is merged into each of them, and they stay apart.

Each kind of evidence gives same-work edges between two records. Edges are checked one by one (`EDGE_REASONS`),
the accepted ones are grouped into connected components, and each component is checked as a whole
(`WORK_REASONS`). A record in no accepted component is a work on its own.

A DOI is same-work evidence only between a PPR and a MED record: DOIs shared by MED records alone belong to
different works (letters, errata, catch-all DOIs).

The records of a work are ranked (`rank_order`) and merged into one row (`merged_works`): the top-ranked record
names the work and gives its values, the others only fill what it lacks; the ids of all of them are kept in
`mergedDbXrefs`.
"""

from __future__ import annotations

from typing import Any

import polars as pl
from loguru import logger
from ot_datamodels.outputs.literature_work import LiteratureWork
from otter.config.model import Config

from pts.schemas.dataset.conform import conform
from pts.task_outputs import writes
from pts.transformers.literature_record import literature_records
from pts.transformers.utils.dataset import scan_dataset, write_dataset

#: Link types that tie a PPR record and a MED record as preprint and published copy; lower-cased, letters only.
PREPRINT_LINKS = ('preprintof', 'preprintin')

#: The `dbXrefs` source of the id of a record of each source.
XREF_SOURCES = {'MED': 'pubmed', 'PMC': 'pmc', 'PPR': 'europepmc', 'NBK': 'ncbi_bookshelf'}

#: Record fields the merge takes from the top-ranked record only, never filled from the others: the identity of the
#: work, and what it is (types, integrity flags), which a preprint must not lend its published version: a preprint is
#: often flagged withdrawn because it was published.
WINNER_FIELDS = ('source', 'id', 'dbXrefs', 'publicationTypes', 'qualityControls', 'versionNumber')

#: A DOI of a platform that numbers versions after the article number, F1000Research and its family
#: (`10.12688/f1000research.8182.2`, `10.12688/f1000research.2-166.v2`, `10.3310/nihropenres.13678.2`).
PLATFORM_VERSION_DOI = r'^(10\.\d+/[a-z0-9]+\.[\d-]+)\.v?\d+$'

#: Why an edge is accepted or rejected.
EDGE_REASONS = {
    'version': 'the records list each other as versions',
    'arxiv_version': 'the records have the same arXiv id, versions aside',
    'med_preprint': 'a PPR and a MED record typed Preprint share a DOI',
    'linked': 'a PPR and a MED record share a DOI and link each other as preprint and published copy',
    'one_to_one': 'a PPR and a MED record are the only PPR and MED records of a DOI',
    'single_copy': 'of the MED records of a DOI, this one alone is typed Preprint, linked or has the same title',
    'version_ids_differ': 'rejected: versions whose DOIs (or arXiv ids), versions aside, differ',
    'no_version_id': 'rejected: versions of which one has no DOI or arXiv id to check the link by',
    'several_preprints': 'rejected: the DOI is on several PPR records',
    'several_copies': 'rejected: several MED records of the DOI qualify as the copy',
    'not_the_copy': 'rejected: another MED record of the DOI is the copy',
    'no_copy': 'rejected: no MED record of the DOI is typed Preprint, linked or has the same title',
    'preprint_of': 'a preprint lists the record as its published version (Preprint of)',
    'preprint_in': 'a published record lists the record as its preprint (Preprint in)',
    'update_in': 'a record typed Preprint lists the record as its update (Update in)',
    'not_a_preprint': 'rejected: the preprint end of a preprint link is not a preprint',
    'target_is_preprint': 'rejected: the published end of a preprint link is a preprint',
    'target_is_notice': 'rejected: the published end of a preprint link is a notice (erratum, comment, reply, ...)',
    'missing_record': 'rejected: the other record is not in the dataset',
}

#: Publication types of a notice about another document rather than a publication of its own; a record with one
#: of them and not typed `ARTICLE` cannot be the published version of a preprint.
NOTICE_TYPES = ('ERRATUM', 'COMMENT', 'LETTER', 'NEWS', 'EDITORIAL', 'RETRACTION_NOTICE', 'EXPRESSION_OF_CONCERN')

#: Why a component of accepted edges is not a work; its records are then works on their own.
WORK_REASONS = {
    'several_published': 'more than one published record, and not all versions of one article',
}


def record_key(source: pl.Expr, id_: pl.Expr) -> pl.Expr:
    """The key of a record, `source:id`."""
    return pl.concat_str(source.cast(pl.String), id_, separator=':')


def _pair(a: pl.Expr, b: pl.Expr) -> list[pl.Expr]:
    """An unordered pair of keys, as `a` the smaller and `b` the larger."""
    return [pl.min_horizontal(a, b).alias('a'), pl.max_horizontal(a, b).alias('b')]


def is_preprint(source: pl.Expr, types: pl.Expr) -> pl.Expr:
    """Whether a record is a preprint: a PPR record, or a record typed Preprint."""
    return (source.cast(pl.String) == 'PPR') | types.cast(pl.List(pl.String)).list.contains('PREPRINT')


def is_notice(types: pl.Expr) -> pl.Expr:
    """Whether a record is a notice about another document (`NOTICE_TYPES`), not also typed `ARTICLE`."""
    strings = types.cast(pl.List(pl.String))
    return (strings.list.set_intersection(pl.lit(list(NOTICE_TYPES))).list.len() > 0) & ~strings.list.contains(
        'ARTICLE'
    )


def rank_order() -> list[pl.Expr]:
    """The sort keys ranking the records of a work, first the one the work takes its id and values from.

    1. a published record (MED or PMC, not typed Preprint), the latest first (platform articles PubMed indexes once
       per version);
    2. a copy of a preprint indexed by PubMed (MED typed Preprint), the latest first;
    3. a preprint record of Europe PMC (PPR), the highest version first.

    Dates only break ties within a rank: they are unreliable across ranks (articles dated before their preprint,
    platform articles dated to the year).
    """
    preprint = is_preprint(pl.col('source'), pl.col('publicationTypes'))
    rank = pl.when(~preprint).then(1).when(pl.col('source').cast(pl.String) != 'PPR').then(2).otherwise(3)
    return [
        rank,
        -pl.col('versionNumber').fill_null(0),
        -pl.col('publicationDate').cast(pl.Int32).fill_null(-(2**30)),
        record_key(pl.col('source'), pl.col('id')),
    ]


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


def base_doi(doi: pl.Expr) -> pl.Expr:
    """A DOI without its version suffix: what the versions of one preprint or platform article share.

    Preprints.org `.v2`, Research Square and Authorea `/v2`, ChemRxiv `-v2` or `.v2`, PeerJ Preprints `1437v2`, Qeios
    `onkxwc.2` (the first version has no suffix), F1000Research and its family `8182.2`. Other DOIs are kept whole.
    """
    return (
        pl
        .when(doi.str.contains(PLATFORM_VERSION_DOI))
        .then(doi.str.extract(PLATFORM_VERSION_DOI, 1))
        .when(doi.str.starts_with('10.32388/'))
        .then(doi.str.replace(r'\.\d+$', ''))
        .when(doi.str.starts_with('10.7287/'))
        .then(doi.str.replace(r'v\d+$', ''))
        .otherwise(doi.str.replace(r'[./-]v\d+$', ''))
    )


def base_ids(xrefs: pl.Expr) -> pl.Expr:
    """The DOIs and arXiv ids of a record without their versions, as `doi:…` and `arxiv:…`."""
    xref = pl.element().struct
    source = xref.field('source').cast(pl.String)
    return pl.concat_list(
        xrefs.list.eval(pl.concat_str(pl.lit('doi:'), base_doi(xref.field('id'))).filter(source == 'doi')),
        xrefs.list.eval(
            pl.concat_str(pl.lit('arxiv:'), xref.field('id').str.replace(r'v\d+$', '')).filter(source == 'arxiv')
        ),
    ).list.unique()


def nodes(records: pl.LazyFrame) -> pl.LazyFrame:
    """The facts about each record the edges and the work checks use."""
    return records.select(
        key=record_key(pl.col('source'), pl.col('id')),
        source=pl.col('source').cast(pl.String),
        preprint=is_preprint(pl.col('source'), pl.col('publicationTypes')),
        notice=is_notice(pl.col('publicationTypes')),
        titleWords=title_words(pl.col('title')),
        baseIds=base_ids(pl.col('dbXrefs')),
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


def provenance(note: pl.Expr) -> pl.Expr:
    """How Europe PMC found a preprint link, from its note."""
    return (
        pl
        .when(note.str.contains('(?i)title'))
        .then(pl.lit('title+author match'))
        .when(note.str.contains('(?i)crossref'))
        .then(pl.lit('crossref'))
        .when(note.str.contains('(?i)version'))
        .then(pl.lit('via another version'))
        .when(note.is_null())
        .then(pl.lit('no note'))
        .otherwise(pl.lit('other'))
    )


def preprint_links(records: pl.LazyFrame) -> pl.LazyFrame:
    """Every link between a preprint and its published version, oriented: `preprint`, `published`, `reason`, `note`.

    `Preprint of` (from the preprint), `Preprint in` (from the published record), and `Update in` from a record typed
    Preprint. The other end need not be in the dataset.
    """
    link = pl.col('links').struct
    letters = link.field('type').str.to_lowercase().str.replace_all('[^a-z]', '')
    raw = (
        records
        .select(
            key=record_key(pl.col('source'), pl.col('id')),
            preprint=is_preprint(pl.col('source'), pl.col('publicationTypes')),
            links='links',
        )
        .explode('links')
        .filter(link.field('id').is_not_null())
        .select(
            'key',
            'preprint',
            type=letters,
            target=record_key(link.field('source'), link.field('id')),
            note=link.field('note'),
        )
    )
    return pl.concat([
        raw.filter(pl.col('type') == 'preprintof').select(
            'note', preprint='key', published='target', reason=pl.lit('preprint_of')
        ),
        raw.filter(pl.col('type') == 'preprintin').select(
            'note', preprint='target', published='key', reason=pl.lit('preprint_in')
        ),
        raw.filter((pl.col('type') == 'updatein') & pl.col('preprint')).select(
            'note', preprint='key', published='target', reason=pl.lit('update_in')
        ),
    ])


def published_edges(records: pl.LazyFrame) -> pl.LazyFrame:
    """An edge between each preprint and its published version, with the provenance of the link."""
    return preprint_links(records).select(
        *_pair(pl.col('preprint'), pl.col('published')),
        type=pl.lit('published_version'),
        accepted=pl.lit(True),
        reason='reason',
        doi=pl.lit(None, dtype=pl.String),
        published='published',
        provenance=provenance(pl.col('note')),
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

    An edge whose records are not both in `records` is rejected (`missing_record`). A version edge is accepted only
    where the server confirms it: the two records share a DOI or arXiv id once versions are set aside
    (`version_ids_differ`, `no_version_id`); titles are not compared, as authors retitle versions. A preprint link is
    accepted only from a preprint to a record that is neither a preprint nor a notice (`target_is_notice`). Where the
    preprint, with its versions and copies, links several published works, its links are `shared`: the preprint is
    attached to each of the published works, which stay apart. On a pair with several edges, each is kept.

    Columns: `a`, `b`, `type`, `accepted`, `reason`, `doi` (of a DOI edge), `published` (the published end of a
    preprint link), `provenance` (how Europe PMC found a preprint link), `shared`, `titleSimilarity`.
    """
    facts = nodes(records).collect(engine='streaming')
    logger.info(f'collected the facts of {facts.height} records')
    none = {'published': pl.lit(None, dtype=pl.String), 'provenance': pl.lit(None, dtype=pl.String)}
    plain = (
        pl
        .concat([version_edges(records), arxiv_edges(records)])
        .with_columns(accepted=pl.lit(True), reason='type', doi=pl.lit(None, dtype=pl.String), **none)
    )
    candidates = pl.concat(
        [plain, doi_edges(records, facts.lazy()).with_columns(**none), published_edges(records)]
    ).collect(engine='streaming')
    logger.info(f'collected {candidates.height} candidate edges')
    side = facts.select('key', 'preprint', 'notice', 'titleWords', 'baseIds', found=pl.lit(True))
    checked = candidates
    for end in ('a', 'b'):
        prefixed = side.rename(lambda column, end=end: f'{end}{column[0].upper()}{column[1:]}')
        checked = checked.join(prefixed, left_on=end, right_on=f'{end}Key', how='left')
    missing = pl.col('aFound').is_null() | pl.col('bFound').is_null()
    version = pl.col('type') == 'version'
    no_id = version & ((pl.col('aBaseIds').list.len() == 0) | (pl.col('bBaseIds').list.len() == 0))
    ids_differ = version & (pl.col('aBaseIds').list.set_intersection('bBaseIds').list.len() == 0)
    link = pl.col('type') == 'published_version'
    published_is_a = pl.col('published') == pl.col('a')
    preprint_end = pl.when(published_is_a).then(pl.col('bPreprint')).otherwise(pl.col('aPreprint'))
    published_end = pl.when(published_is_a).then(pl.col('aPreprint')).otherwise(pl.col('bPreprint'))
    published_notice = pl.when(published_is_a).then(pl.col('aNotice')).otherwise(pl.col('bNotice'))
    reason = (
        pl
        .when(missing)
        .then(pl.lit('missing_record'))
        .when(no_id)
        .then(pl.lit('no_version_id'))
        .when(ids_differ)
        .then(pl.lit('version_ids_differ'))
        .when(link & ~preprint_end)
        .then(pl.lit('not_a_preprint'))
        .when(link & published_end)
        .then(pl.lit('target_is_preprint'))
        .when(link & published_notice)
        .then(pl.lit('target_is_notice'))
        .otherwise('reason')
    )
    rejections = [
        'missing_record',
        'no_version_id',
        'version_ids_differ',
        'not_a_preprint',
        'target_is_preprint',
        'target_is_notice',
    ]
    result = checked.select(
        'a',
        'b',
        'type',
        accepted=pl.col('accepted') & ~reason.is_in(rejections),
        reason=reason,
        doi='doi',
        published='published',
        provenance='provenance',
        titleSimilarity=title_similarity(pl.col('aTitleWords'), pl.col('bTitleWords')),
    )
    return _mark_shared_preprints(result)


def _mark_shared_preprints(result: pl.DataFrame) -> pl.DataFrame:
    """Mark as `shared` the preprint links of a preprint work linking more than one published work.

    The preprint work is what the other accepted edges make of the preprint (its versions and copies); the published
    work is that of the published record, which can be several records itself (a platform article per version).
    """
    link = pl.col('type') == 'published_version'
    labels = components(result.filter(pl.col('accepted') & ~link).select('a', 'b'))
    links = (
        result
        .filter(pl.col('accepted') & link)
        .select('a', 'b', 'published', preprint=pl.when(pl.col('published') == pl.col('a')).then('b').otherwise('a'))
    )
    for end in ('preprint', 'published'):
        links = links.join(labels.rename({'key': end, 'component': f'{end}Work'}), on=end, how='left').with_columns(
            pl.col(f'{end}Work').fill_null(pl.col(end))
        )
    several = (
        links
        .with_columns(targets=pl.col('publishedWork').n_unique().over('preprintWork'))
        .filter(pl.col('targets') > 1)
        .select('a', 'b', several=pl.lit(True))
        .unique()
    )
    logger.info(f'{several.height} preprint links shared by several published works')
    return (
        result
        .join(several, on=['a', 'b'], how='left')
        .with_columns(shared=link & pl.col('accepted') & pl.col('several').fill_null(False))
        .drop('several')
        .select(*(column for column in result.columns if column != 'titleSimilarity'), 'shared', 'titleSimilarity')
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


def membership(edges_: pl.DataFrame, preprints: pl.DataFrame) -> pl.DataFrame:
    """`key`, `component`, `shared`: the component of each record in an accepted edge.

    Components are made of the accepted edges but the `shared` ones. A preprint work linking several published works
    is then attached to each of them: its preprint records (`preprints`, a frame of `key`) join each published
    component (`shared` true), and the preprint work is dissolved unless it holds a published record of its own.
    """
    accepted = edges_.filter('accepted')
    labels = components(accepted.filter(~pl.col('shared')).select('a', 'b'))
    links = accepted.filter('shared').select(
        'published', preprint=pl.when(pl.col('published') == pl.col('a')).then('b').otherwise('a')
    )
    for end in ('preprint', 'published'):
        links = links.join(labels.rename({'key': end, 'component': f'{end}Work'}), on=end, how='left').with_columns(
            pl.col(f'{end}Work').fill_null(pl.col(end))
        )
    targets = (
        links.select('preprintWork', 'publishedWork').unique().filter(pl.col('preprintWork') != pl.col('publishedWork'))
    )
    ends = pl.concat([links.select(key='preprint'), links.select(key='published')]).unique()
    alone = ends.join(labels, on='key', how='anti')
    plain = pl.concat([labels, alone.with_columns(component='key')]).with_columns(shared=pl.lit(False))
    is_preprint_record = pl.col('key').is_in(preprints.get_column('key').implode())
    attached = (
        plain
        .filter(is_preprint_record)
        .join(targets, left_on='component', right_on='preprintWork')
        .select('key', component='publishedWork', shared=pl.lit(True))
    )
    # a preprint work goes, unless it holds a published record (then the preprint records stay in it as well)
    keeps = plain.filter(~is_preprint_record).select('component').unique()
    dissolved = targets.select(component='preprintWork').unique().join(keeps, on='component', how='anti')
    logger.info(f'{dissolved.height} preprint works attached to several published works')
    return pl.concat([plain.join(dissolved, on='component', how='anti'), attached]).unique()


def works(edges_: pl.DataFrame, records: pl.LazyFrame) -> pl.DataFrame:
    """The records of every work of more than one record, and of every component rejected as a work.

    Columns: `source`, `id`, `component` (the first key of the component), `workId` (the key of the top-ranked
    record of an accepted work, the record's own key where its component is rejected), `workSize`, `rank` (the
    record's place in its work, 1 the top), `shared` (a preprint attached to several published works: its records
    are in each of them), `reason` (null, or a `WORK_REASONS` key).
    """
    facts = (
        records
        .select(
            'source',
            'id',
            key=record_key(pl.col('source'), pl.col('id')),
            published=~is_preprint(pl.col('source'), pl.col('publicationTypes')),
            baseIds=base_ids(pl.col('dbXrefs')),
            order=pl.struct(*(expression.alias(f'k{index}') for index, expression in enumerate(rank_order()))),
        )
        .join(
            pl.concat([edges_.select(key='a'), edges_.select(key='b')]).drop_nulls().unique().lazy(),
            on='key',
            how='semi',
        )
        .collect(engine='streaming')
        .unnest('order')
    )
    labels = membership(edges_, facts.filter(~pl.col('published')).select('key'))
    facts = facts.join(labels, on='key')
    # several published records are one work only as the versions of one platform article: all share a base DOI
    shared = (
        facts
        .filter('published')
        .explode('baseIds')
        .drop_nulls('baseIds')
        .group_by('component', 'baseIds')
        .agg(n=pl.len())
        .group_by('component')
        .agg(maxShared=pl.col('n').max())
    )
    sort_keys = [column for column in facts.columns if column.startswith('k') and column[1:].isdigit()]
    checked = (
        facts
        .sort(['component', *sort_keys])
        .with_columns(
            size=pl.len().over('component'),
            nPublished=pl.col('published').sum().over('component'),
            rank=pl.int_range(1, pl.len() + 1, dtype=pl.UInt32).over('component'),
            top=pl.col('key').first().over('component'),
        )
        .join(shared, on='component', how='left')
        .with_columns(
            reason=pl
            .when((pl.col('nPublished') > 1) & (pl.col('maxShared').fill_null(0) < pl.col('nPublished')))
            .then(pl.lit('several_published'))
        )
    )
    rejected = pl.col('reason').is_not_null()
    return checked.select(
        pl.col('source').cast(pl.String),
        'id',
        'component',
        workId=pl.when(rejected).then(pl.col('key')).otherwise(pl.col('top')),
        workSize=pl.when(rejected).then(pl.lit(1, dtype=pl.UInt32)).otherwise(pl.col('size').cast(pl.UInt32)),
        rank=pl.when(rejected).then(pl.lit(1, dtype=pl.UInt32)).otherwise(pl.col('rank')),
        shared='shared',
        reason='reason',
    ).sort('component', 'rank', 'source', 'id')


def lost_ids(records: pl.LazyFrame) -> pl.DataFrame:
    """`key`, `xref`: ids of missing records a record links as its preprint or published version.

    The ids are `dbXrefs` entries, so evidence citing them can be mapped to the work of the linking record.

    Only same-work links count: a missing comment or erratum is another document. Ids of sources with no `dbXrefs`
    source (Agricola) are dropped.
    """
    xrefs_type = records.collect_schema()['dbXrefs']
    assert isinstance(xrefs_type, pl.List)
    xref_type = xrefs_type.inner
    links = preprint_links(records)
    oriented = pl.concat([
        links.select(key='preprint', target='published'),
        links.select(key='published', target='preprint'),
    ])
    keys = records.select(target=record_key(pl.col('source'), pl.col('id')))
    parts = pl.col('target').str.split_exact(':', 1).struct
    return (
        oriented
        .join(keys.rename({'target': 'key'}), on='key', how='semi')
        .join(keys, on='target', how='anti')
        .select(
            'key',
            xref=pl.struct(
                id=parts.field('field_1'),
                source=parts.field('field_0').replace_strict(XREF_SOURCES, default=None),
            ),
        )
        .filter(pl.col('xref').struct.field('source').is_not_null())
        .unique()
        .collect(engine='streaming')
        .with_columns(pl.col('xref').cast(xref_type))
    )


def _with_lost_ids(works_: pl.LazyFrame, members: pl.DataFrame, lost: pl.DataFrame) -> pl.LazyFrame:
    """Add to `mergedDbXrefs` of each work the lost ids of its records (`lost_ids`)."""
    work_of = members.filter(pl.col('reason').is_null()).select(
        key=record_key(pl.col('source'), pl.col('id')), workId='workId'
    )
    by_work = (
        lost
        .join(work_of, on='key', how='left')
        .group_by(workKey=pl.col('workId').fill_null(pl.col('key')))
        .agg(lost='xref')
    )
    return (
        works_
        .join(by_work.lazy(), left_on=record_key(pl.col('source'), pl.col('id')), right_on='workKey', how='left')
        .with_columns(
            mergedDbXrefs=pl
            .when(pl.col('lost').is_not_null())
            .then(pl.concat_list('mergedDbXrefs', 'lost').list.unique(maintain_order=True))
            .otherwise('mergedDbXrefs')
        )
        .drop('lost', 'workKey', strict=False)
    )


def first_dates(preprint: pl.Expr) -> dict[str, pl.Expr]:
    """`firstPreprintDate` and `firstPublicationDate`: the earliest date of a work's preprint and published records.

    They date the work's first appearance as a preprint and as a peer-reviewed publication.
    """
    date = pl.col('publicationDate')
    return {'firstPreprintDate': date.filter(preprint).min(), 'firstPublicationDate': date.filter(~preprint).min()}


def single_works(records: pl.LazyFrame, members: pl.DataFrame, lost: pl.DataFrame) -> pl.LazyFrame:
    """The works of a single record: the record as it is, with the lost ids it links as `mergedDbXrefs`."""
    schema = records.collect_schema()
    grouped = members.filter(pl.col('reason').is_null() & (pl.col('workSize') > 1)).select(
        pl.col('source').cast(schema['source']), 'id'
    )
    preprint = is_preprint(pl.col('source'), pl.col('publicationTypes'))
    # a filter, not an anti-join: it streams past the records without holding them
    keys = grouped.select(key=record_key(pl.col('source'), pl.col('id'))).get_column('key').implode()
    singles = records.filter(~record_key(pl.col('source'), pl.col('id')).is_in(keys)).with_columns(
        mergedDbXrefs=pl.lit([], dtype=schema['dbXrefs']),
        firstPreprintDate=pl.when(preprint).then('publicationDate'),
        firstPublicationDate=pl.when(~preprint).then('publicationDate'),
    )
    return _with_lost_ids(singles, members, lost)


def merged_works(records: pl.LazyFrame, members: pl.DataFrame, lost: pl.DataFrame) -> pl.LazyFrame:
    """One row per work of more than one record: the record fields of the work, and `mergedDbXrefs`.

    The work takes the id, `dbXrefs` and the `WINNER_FIELDS` of its top-ranked record. Every other field is filled
    in rank order: a value comes from the first record that has one (a list, from the first with a non-empty one, and
    whole: two author lists are not mixed). `links` are the union of the records' links, less those within the work.
    `mergedDbXrefs` are the `dbXrefs` of the other records not already in the work's own, and their lost ids.
    """
    schema = records.collect_schema()
    accepted = members.filter(pl.col('reason').is_null() & (pl.col('workSize') > 1)).select(
        pl.col('source').cast(schema['source']), 'id', 'workId', 'rank'
    )
    # the grouped records are a few percent of the export: filter them out of the stream first, then join and sort
    keys = accepted.select(key=record_key(pl.col('source'), pl.col('id'))).get_column('key').unique().implode()
    grouped = records.filter(record_key(pl.col('source'), pl.col('id')).is_in(keys)).collect(engine='streaming')
    logger.info(f'collected the {grouped.height} records of the merged works')
    rows = grouped.join(accepted, on=['source', 'id']).sort('workId', 'rank').lazy()
    link = pl.col('links').list.explode(keep_nulls=False, empty_as_null=False)
    target = record_key(link.struct.field('source'), link.struct.field('id'))
    xrefs = pl.col('dbXrefs').list.explode(keep_nulls=False, empty_as_null=False)
    filled = []
    for column, dtype in schema.items():
        if column in WINNER_FIELDS:
            filled.append(pl.col(column).first())
        elif column == 'links':
            filled.append(link.filter(~target.is_in(pl.col('key').implode()).fill_null(True)).unique(maintain_order=True))
        elif isinstance(dtype, pl.List):
            non_empty = pl.col(column).filter(pl.col(column).list.len() > 0)
            filled.append(pl.coalesce(non_empty.first(), pl.col(column).first()))
        else:
            filled.append(pl.col(column).drop_nulls().first())
    merged = (
        rows
        .with_columns(key=record_key(pl.col('source'), pl.col('id')))
        .group_by('workId', maintain_order=True)
        .agg(
            *filled,
            mergedDbXrefs=xrefs.filter(~xrefs.is_in(pl.col('dbXrefs').first())).unique(maintain_order=True),
            **first_dates(is_preprint(pl.col('source'), pl.col('publicationTypes'))),
        )
        .drop('workId')
    )
    return _with_lost_ids(merged, members, lost)


@writes(LiteratureWork)
def literature_work(
    source: str,
    destination: str,
    settings: dict[str, Any],
    config: Config,
) -> None:
    logger.info(f'reading the literature export from {source}')
    records = literature_records(scan_dataset(source))
    found_edges = edges(records)
    summary = found_edges.group_by('type', 'reason', 'accepted', 'shared').agg(rows=pl.len()).sort('type', 'reason')
    logger.info(f'same-work edges:\n{summary}')
    members = works(found_edges, records)
    grouped = members.filter(pl.col('reason').is_null() & (pl.col('workSize') > 1))
    logger.info(
        f'{grouped.get_column("workId").n_unique()} works of more than one record, holding '
        f'{grouped.select("source", "id").n_unique()} records; '
        f'{members.filter(pl.col("reason").is_not_null()).height} records of rejected components'
    )
    lost = lost_ids(records)
    logger.info(f'{lost.height} ids of missing records kept')
    merged = merged_works(records, members, lost).collect(engine='streaming')
    logger.info(f'merged {merged.height} works; writing all works to {destination}')
    columns = list(LiteratureWork.model_fields)
    works_ = pl.concat([single_works(records, members, lost).select(columns), merged.lazy().select(columns)])
    write_dataset(conform(works_, LiteratureWork), destination)
