"""Literature records: one row per record of the Europe PMC literature export.

Reads the export (parquet converted from Europe PMC's MongoDB dump), keeps the sources Open Targets cites (MED, PMC,
PPR, NBK) and writes each record as it is, in the shape of `LiteratureRecord`:

* identifiers of the record collected into `dbXrefs`;
* title and abstract with their HTML markup removed;
* raw publication types mapped onto `publicationTypes` and `studyDesigns` (`RAW_PUBLICATION_TYPES`); a raw value
  the mapping lacks fails the step, so a new value is mapped deliberately;
* links to other records with their type spellings normalised, and the other versions of a preprint;
* `qualityControls` from the record's own publication types and links, and from the links of other records
  pointing at it (a retraction notice, an erratum, an expression of concern).

Records of the same work are not grouped or merged here.
"""

from __future__ import annotations

import html
from typing import Any, get_args

import polars as pl
from loguru import logger
from ot_datamodels.outputs.literature_record import (
    RAW_PREPRINT_SERVERS,
    RAW_PUBLICATION_TYPES,
    SOURCE_RAW_PUBLICATION_TYPES,
    LiteratureRecord,
)
from ot_datamodels.vocabularies import LiteratureQualityControl, LiteratureSource, PublicationType, StudyDesign
from otter.config.model import Config

from pts.schemas.dataset.conform import conform
from pts.task_outputs import writes
from pts.transformers.utils.dataset import scan_dataset, write_dataset

#: The export sources kept.
SOURCES: tuple[str, ...] = get_args(LiteratureSource)

#: The `dbXrefs` source of a record's own id, by record source.
OWN_ID_SOURCE = {'MED': 'pubmed', 'PMC': 'pmc', 'PPR': 'europepmc', 'NBK': 'ncbi_bookshelf'}

#: Variant spellings of link types, and the spelling kept.
LINK_TYPE_SPELLINGS = {
    'CommentOn': 'Comment on',
    'ErratumFor': 'Erratum for',
    'ExpressionOfConcernFor': 'Expression of concern for',
    'Retractedand republished in': 'Retracted and republished in',
    'Retractedand republished from': 'Retracted and republished from',
}

#: Link types on a record that flag the record itself, by flag; compared lower-cased, letters only.
OWN_LINK_FLAGS: dict[str, tuple[str, ...]] = {
    'retracted': ('retractionin', 'retractedandrepublishedin'),
    'has correction': ('erratumin',),
    'expression of concern': ('expressionofconcernin',),
}

#: Link types on a record that flag the record it points at, by flag; compared lower-cased, letters only.
REVERSE_LINK_FLAGS: dict[str, tuple[str, ...]] = {
    'retracted': ('retractionof', 'retractedandrepublishedfrom'),
    'has correction': ('erratumfor',),
    'expression of concern': ('expressionofconcernfor',),
}

#: Publication types that flag the record, by flag.
TYPE_FLAGS: dict[str, PublicationType] = {
    'retracted': 'RETRACTED',
    'withdrawn': 'PREPRINT_WITHDRAWN',
    'duplicate publication': 'DUPLICATE_PUBLICATION',
}

#: Markup tags removed from titles and abstracts. A whitelist, so a `<` or `>` in the text (`p < 0.05`) is kept.
MARKUP_TAG = (
    r'(?i)</?(?:i|b|u|em|strong|sub|sup|sc|span|p|br|div|small|big|italic|bold|underline|font|a|ul|ol|li|'
    r'h[1-6]|mml:[a-z]+|math|inline-formula|disp-formula|label|title|sec)(?:\s[^<>]*)?/?>'
)

#: An ORCID anywhere in an author id value (`0000-…`, `https://orcid.org/0000-…`); other values are dropped.
ORCID_IN_TEXT = r'(\d{4}-\d{4}-\d{4}-\d{3}[\dX])'

STRINGS = pl.List(pl.String)
XREF = pl.Struct({'id': pl.String, 'source': pl.String})

#: An arXiv id, with its version, in an arxiv.org URL: `abs/2012.07564v2`, `abs/10.48550/arXiv.2012.07564v2`,
#: `pdf/hep-th/9901001v1`.
ARXIV_ID_IN_URL = (
    r'arxiv\.org/(?:abs|pdf)/(?:10\.48550/arxiv\.)?((?:\d{4}\.\d{4,5}|[a-z\-]+(?:\.[a-z]{2})?/\d{7})(?:v\d+)?)'
)
TYPE_ENUM = pl.Enum(get_args(PublicationType))
DESIGN_ENUM = pl.Enum(get_args(StudyDesign))
FLAG_ENUM = pl.Enum(get_args(LiteratureQualityControl))


def nonblank(expr: pl.Expr) -> pl.Expr:
    """`expr` trimmed, null where it is empty or only whitespace."""
    trimmed = expr.str.strip_chars()
    return pl.when(trimmed.str.len_chars() > 0).then(trimmed)


def _unescape(series: pl.Series) -> pl.Series:
    """HTML entities decoded, twice, for text escaped twice (`&amp;lt;i&amp;gt;`)."""
    return pl.Series(
        [html.unescape(html.unescape(s)) if s is not None and '&' in s else s for s in series.to_list()],
        dtype=pl.String,
    )


def clean_text(expr: pl.Expr) -> pl.Expr:
    """Title or abstract text without markup: entities decoded, tags spaced out, whitespace collapsed.

    A whitelisted tag becomes a space, so a section heading does not run into the text after it.
    """
    decoded = expr.map_batches(_unescape, return_dtype=pl.String, is_elementwise=True)
    return nonblank(decoded.str.replace_all(MARKUP_TAG, ' ').str.replace_all(r'[\s\p{Z}]+', ' '))


def _mapping(source: LiteratureSource | None, part: int) -> dict[str, list[str]]:
    """The raw-type lookup of a source: the publication types (`part` 0) or study designs (1) of each raw value."""
    table = {**RAW_PUBLICATION_TYPES, **(SOURCE_RAW_PUBLICATION_TYPES.get(source, {}) if source else {})}
    return {raw: list(mapped[part]) for raw, mapped in table.items()}


def mapped_types(raw: pl.Expr, source: pl.Expr, part: int, enum: pl.Enum) -> pl.Expr:
    """The `publicationTypes` (`part` 0) or `studyDesigns` (1) of the raw publication types `raw`.

    Raises (when collected) on a raw value `RAW_PUBLICATION_TYPES` lacks.
    """

    def apply(lookup: dict[str, list[str]]) -> pl.Expr:
        return (
            raw
            .fill_null(pl.lit([], dtype=STRINGS))
            .list.eval(
                pl.element().str.strip_chars().str.to_lowercase().replace_strict(lookup, return_dtype=STRINGS).explode()
            )
            .list.drop_nulls()
            .cast(pl.List(enum))
            .list.unique()
            .list.sort()
        )

    result = apply(_mapping(None, part))
    for name in SOURCE_RAW_PUBLICATION_TYPES:
        result = pl.when(source == name).then(apply(_mapping(name, part))).otherwise(result)
    return result


def _letters(expr: pl.Expr) -> pl.Expr:
    """A link type compared spelling-insensitively: lower-cased, letters only."""
    return expr.str.to_lowercase().str.replace_all('[^a-z]', '')


def kept(export: pl.LazyFrame) -> pl.LazyFrame:
    """The export's records of the kept sources, `source` upper-cased and `id` trimmed."""
    source = pl.col('source')
    return export.with_columns(
        source=source.str.strip_chars().str.to_uppercase(), id=pl.col('id').str.strip_chars()
    ).filter(source.is_in(SOURCES))


def preprint_server(record_source: pl.Expr, publisher: pl.Expr) -> pl.Expr:
    """The `PreprintServer` of a preprint (null on other records), from its publisher.

    Raises (when collected) on a publisher `RAW_PREPRINT_SERVERS` lacks.
    """
    preprint_publisher = nonblank(pl.when(record_source == 'PPR').then(publisher)).str.to_lowercase()
    return preprint_publisher.replace_strict(RAW_PREPRINT_SERVERS, return_dtype=pl.String)


def server_xrefs(dois: pl.Expr, server: pl.Expr) -> pl.Expr:
    """An `{id, source}` cross-reference for each DOI in `dois` on `server`; empty where `server` is null.

    The server name is repeated once per DOI and appended to the DOIs, so each half of the list pairs up.
    """
    half = pl.len() // 2
    pairs = pl.concat_list(dois, server.repeat_by(dois.list.len())).list.eval(
        pl.struct(id=pl.element().head(half), source=pl.element().tail(half))
    )
    return pl.when(server.is_not_null()).then(pairs).otherwise(pl.lit([], dtype=pl.List(XREF)))


def arxiv_xrefs(urls: pl.Expr, server: pl.Expr) -> pl.Expr:
    """An `{id, source: arxiv}` cross-reference for each arXiv id in the full-text `urls` of an arXiv preprint.

    Europe PMC lists no DOI for arXiv preprints; their arXiv id is only in the full-text URL. Empty on other records.
    """
    ids = (
        urls.list
        .eval(nonblank(pl.element().struct.field('url')))
        .list.eval(pl.element().str.extract(f'(?i){ARXIV_ID_IN_URL}', 1))
        .list.drop_nulls()
        .list.unique(maintain_order=True)
        .list.eval(pl.struct(id=pl.element(), source=pl.lit('arxiv')))
    )
    return pl.when(server == 'arxiv').then(ids).otherwise(pl.lit([], dtype=pl.List(XREF)))


def records(export: pl.LazyFrame) -> pl.LazyFrame:
    """Every kept record, with every column but `versions` and `qualityControls`."""
    author = pl.element().struct
    author_id = author.field('authorId').struct
    url = pl.element().struct
    link = pl.element().struct
    journal = pl.col('journalInfo').struct
    title = journal.field('journal').struct
    source = pl.col('source')
    dois = (
        pl
        .col('doiList')
        .fill_null(pl.lit([], dtype=STRINGS))
        .list.eval(nonblank(pl.element()).str.to_lowercase())
        .list.drop_nulls()
        .list.unique(maintain_order=True)
    )
    server = preprint_server(source, pl.col('bookOrReportDetails').struct.field('publisher'))
    return kept(export).select(
        'source',
        'id',
        dbXrefs=pl
        .concat_list(
            pl.struct(id='id', source=source.replace_strict(OWN_ID_SOURCE)),
            pl.struct(id=nonblank(pl.col('pmid')), source=pl.lit('pubmed')),
            pl.struct(id=nonblank(pl.col('pmcid')).str.to_uppercase(), source=pl.lit('pmc')),
            dois.list.eval(pl.struct(id=pl.element(), source=pl.lit('doi'))),
            server_xrefs(dois, server),
            arxiv_xrefs(pl.col('fullTextUrlList').struct.field('fullTextUrl').fill_null([]), server),
            pl.struct(id=nonblank(pl.col('bookid')), source=pl.lit('ncbi_bookshelf')),
            pl.struct(id=nonblank(pl.col('manuscriptId')), source=pl.lit('author_manuscript')),
        )
        .list.eval(pl.element().filter(pl.element().struct.field('id').is_not_null()))
        .list.unique(maintain_order=True),
        title=clean_text(pl.col('title')),
        abstract=clean_text(pl.col('abstractText')),
        authors=pl
        .col('authorList')
        .struct.field('author')
        .list.eval(
            pl.struct(
                fullName=nonblank(author.field('fullName')),
                lastName=nonblank(author.field('lastName')),
                firstName=nonblank(author.field('firstName')),
                initials=nonblank(author.field('initials')),
                collectiveName=nonblank(author.field('collectiveName')),
                orcid=pl.when(author_id.field('type').str.to_uppercase() == 'ORCID').then(
                    author_id.field('value').str.to_uppercase().str.extract(ORCID_IN_TEXT, 1)
                ),
            )
        ),
        keywords=pl.col('keywordList').struct.field('keyword').list.eval(nonblank(pl.element())).list.drop_nulls(),
        publicationTypes=mapped_types(pl.col('pubTypeList').struct.field('pubType'), source, 0, TYPE_ENUM),
        studyDesigns=mapped_types(pl.col('pubTypeList').struct.field('pubType'), source, 1, DESIGN_ENUM),
        journal=pl.when(pl.col('journalInfo').is_not_null()).then(
            pl.struct(
                title=nonblank(title.field('title')),
                isoAbbreviation=nonblank(title.field('isoabbreviation')),
                issn=nonblank(title.field('issn')),
                eissn=nonblank(title.field('essn')),
                nlmId=nonblank(title.field('nlmid')),
                volume=nonblank(journal.field('volume')),
                issue=nonblank(journal.field('issue')),
                pages=nonblank(pl.col('pageInfo')),
            )
        ),
        publicationDate=_date(pl.col('firstPublicationDate')),
        publicationYear=nonblank(pl.col('pubYear')).cast(pl.Int32, strict=False),
        firstIndexDate=_date(pl.col('firstIndexDate')),
        lastUpdated=_date(pl.col('dateUpdated').struct.field('$date')),
        citedByCount='citedByCount',
        isOpenAccess=(pl.col('isOpenAccess').str.strip_chars() == 'Y').fill_null(False),
        hasFullText=(pl.col('inEPMC').str.strip_chars() == 'Y').fill_null(False),
        license=nonblank(pl.col('license')),
        fullTextUrls=pl
        .col('fullTextUrlList')
        .struct.field('fullTextUrl')
        .list.eval(
            pl.struct(
                url=nonblank(url.field('url')),
                site=nonblank(url.field('site')),
                availabilityCode=nonblank(url.field('availabilityCode')),
                documentStyle=nonblank(url.field('documentStyle')),
            ).filter(nonblank(url.field('url')).is_not_null())
        ),
        links=pl
        .col('commentCorrectionList')
        .struct.field('commentCorrection')
        .list.eval(
            pl.struct(
                type=nonblank(link.field('type')).replace(LINK_TYPE_SPELLINGS),
                source=nonblank(link.field('source')).str.to_uppercase(),
                id=nonblank(link.field('id')),
                note=nonblank(link.field('note')),
                reference=nonblank(link.field('reference')),
            ).filter(nonblank(link.field('type')).is_not_null())
        ),
        versionNumber=pl.col('versionNumber').cast(pl.Int32, strict=False),
    )


def _date(expr: pl.Expr) -> pl.Expr:
    """A date from a `yyyy-mm-dd` string, or the date part of an ISO timestamp; null where it does not parse."""
    return nonblank(expr).str.slice(0, 10).str.to_date('%Y-%m-%d', strict=False)


def other_versions(export: pl.LazyFrame) -> pl.LazyFrame:
    """`versions` of each preprint with any: its other versions, the record itself left out."""
    version = pl.col('versionList').struct
    return (
        kept(export)
        .select('source', 'id', versionList=pl.col('versionList').struct.field('version'))
        .filter(pl.col('versionList').list.len() > 0)
        .explode('versionList')
        .filter(nonblank(version.field('id')).is_not_null() & (version.field('id').str.strip_chars() != pl.col('id')))
        .group_by('source', 'id')
        .agg(
            versions=pl.struct(
                id=version.field('id').str.strip_chars(),
                source=nonblank(version.field('source')).str.to_uppercase().fill_null('PPR'),
                versionNumber=version.field('versionNumber').cast(pl.Int32, strict=False),
                firstPublishDate=_date(version.field('firstPublishDate')),
            ).sort_by(version.field('versionNumber'))
        )
    )


def link_flags(export: pl.LazyFrame) -> pl.LazyFrame:
    """The flags each record gets from links: its own, and those of other records pointing at it."""
    link = pl.col('links').struct
    links = (
        kept(export)
        .select('source', 'id', links=pl.col('commentCorrectionList').struct.field('commentCorrection'))
        .explode('links')
        .select(
            'source',
            'id',
            type=_letters(link.field('type')),
            targetSource=nonblank(link.field('source')).str.to_uppercase(),
            targetId=nonblank(link.field('id')),
        )
        .filter(pl.col('type').is_not_null())
    )

    def flag(types: dict[str, tuple[str, ...]]) -> pl.Expr:
        result = pl.lit(None, dtype=pl.String)
        for name, values in types.items():
            result = pl.when(pl.col('type').is_in(values)).then(pl.lit(name)).otherwise(result)
        return result

    own = links.select('source', 'id', flag=flag(OWN_LINK_FLAGS))
    reverse = links.filter(pl.col('targetId').is_not_null()).select(
        source='targetSource', id='targetId', flag=flag(REVERSE_LINK_FLAGS)
    )
    return (
        pl
        .concat([own, reverse])
        .filter(pl.col('flag').is_not_null())
        .unique()
        .group_by('source', 'id')
        .agg(linkFlags='flag')
    )


def quality_controls() -> pl.Expr:
    """`qualityControls`: the link flags joined in as `linkFlags`, and the flags of the publication types."""
    type_flags = [
        pl
        .when(pl.col('publicationTypes').list.contains(pl.lit(value, dtype=TYPE_ENUM)))
        .then(pl.lit([name], dtype=STRINGS))
        .otherwise(pl.lit([], dtype=STRINGS))
        for name, value in TYPE_FLAGS.items()
    ]
    return (
        pl
        .concat_list(pl.col('linkFlags').fill_null(pl.lit([], dtype=STRINGS)), *type_flags)
        .cast(pl.List(FLAG_ENUM))
        .list.unique()
        .list.sort()
    )


def literature_records(export: pl.LazyFrame) -> pl.LazyFrame:
    """The `literature_record` dataset from the export.

    The other versions and the link flags are small, so they are collected first, each from a scan of the few
    columns it needs; the records then stream past them. Joining tables derived from the same lazy records instead
    makes polars hold the whole export in memory.
    """
    versions = other_versions(export).collect(engine='streaming')
    logger.info(f'collected the other versions of {versions.height} preprints')
    flags = link_flags(export).collect(engine='streaming')
    logger.info(f'collected the link flags of {flags.height} records')
    columns = list(LiteratureRecord.model_fields)
    return (
        records(export)
        .join(versions.lazy(), on=['source', 'id'], how='left')
        .join(flags.lazy(), on=['source', 'id'], how='left')
        .with_columns(qualityControls=quality_controls())
        .select(columns)
        .pipe(empty_lists)
    )


def empty_lists(frame: pl.LazyFrame) -> pl.LazyFrame:
    """`frame` with every null list column value replaced by an empty list, so "none" has one spelling."""
    return frame.with_columns(
        pl.col(name).fill_null(pl.lit([], dtype=dtype))
        for name, dtype in frame.collect_schema().items()
        if isinstance(dtype, pl.List)
    )


@writes(LiteratureRecord)
def literature_record(
    source: str,
    destination: str,
    settings: dict[str, Any],
    config: Config,
) -> None:
    logger.info(f'reading the literature export from {source}')
    export = scan_dataset(source)
    logger.info(f'writing literature records to {destination}')
    write_dataset(conform(literature_records(export), LiteratureRecord), destination)
