"""Literature - works: the `literature_work` output (draft).

One row per work of the Europe PMC literature export, for the sources Open Targets cites (PubMed, PMC-only
articles, preprints, NCBI Bookshelf). A work is a publication; the export can hold it as several records: the
versions of a preprint, its copies in Europe PMC and PubMed, and the article it was published as. They are merged
into one row, keyed by the `(source, id)` of the top-ranked record (the published article where there is one), and
the ids of the others are kept in `mergedDbXrefs`, so evidence citing any of them resolves to the work. The Europe
PMC page of a work is `https://europepmc.org/article/{source}/{id}`.
"""

import datetime as dt
from typing import Annotated, ClassVar

import polars as pl
from pydantic import Field

from ot_datamodels import Bioregistry, DatasetModel, Note, PolarsDtype, PrimaryKey, RowCheck, StructModel
from ot_datamodels.vocabularies import (
    LiteratureQualityControl,
    LiteratureSource,
    LiteratureXrefSource,
    PreprintServer,
    PublicationType,
    StudyDesign,
)

#: Europe PMC record identifier: a PMID, or a PMC, PPR or NBK accession.
LITERATURE_RECORD_ID = r'^(\d+|PMC\d+|PPR\d+|NBK\d+)$'

#: ORCID identifier.
ORCID = r'^\d{4}-\d{4}-\d{4}-\d{3}[\dX]$'


# --------------------------------------------------------------------------------------------------------------
# Raw publication types -> `publicationTypes` and `studyDesigns`
# --------------------------------------------------------------------------------------------------------------

#: What a raw publication type sets: its publication types, and its study designs.
RawTypeMapping = tuple[tuple[PublicationType, ...], tuple[StudyDesign, ...]]

#: What each raw Europe PMC publication type (`pubTypeList.pubType`, lower-cased) sets: its publication types and
#: its study designs. A value setting neither is not a type (funding tags, `English Abstract`, MEDLINE subset codes).
#: Covers every value of the MED, PMC, PPR and NBK records of the 2026-11-30 export; a value missing here is a new
#: one, to be mapped before the step runs.
RAW_PUBLICATION_TYPES: dict[str, RawTypeMapping] = {
    # documents: articles
    'journal article': (('ARTICLE',), ()),
    'research-article': (('ARTICLE',), ()),
    'brief report': (('ARTICLE',), ()),
    'brief-report': (('ARTICLE',), ()),
    'rapid-communication': (('ARTICLE',), ()),
    'methods-article': (('ARTICLE',), ()),
    'report': (('ARTICLE',), ()),
    'technical report': (('ARTICLE',), ()),
    'introductory journal article': (('ARTICLE',), ()),
    'seminal article': (('ARTICLE',), ()),
    'classical article': (('ARTICLE',), ()),
    'clinical study': (('ARTICLE',), ()),
    # reviews
    'review': (('REVIEW',), ()),
    'review-article': (('REVIEW',), ()),
    'scoping review': (('REVIEW',), ()),
    'evidence synthesis': (('REVIEW',), ()),
    'systematic review': (('REVIEW',), ('SYSTEMATIC_REVIEW',)),
    'systematic-review': (('REVIEW',), ('SYSTEMATIC_REVIEW',)),
    'meta-analysis': (('REVIEW',), ('META_ANALYSIS',)),
    'network meta-analysis': (('REVIEW',), ('NETWORK_META_ANALYSIS',)),
    # other kinds of document
    'case reports': (('CASE_REPORT',), ()),
    'case-report': (('CASE_REPORT',), ()),
    'case-study': (('CASE_REPORT',), ()),
    'clinical trial protocol': (('CLINICAL_TRIAL_PROTOCOL',), ()),
    'protocol': (('CLINICAL_TRIAL_PROTOCOL',), ()),
    'practice guideline': (('GUIDELINE',), ()),
    'guideline': (('GUIDELINE',), ()),
    'consensus statement': (('GUIDELINE',), ()),
    'consensus development conference': (('GUIDELINE',), ()),
    'consensus development conference, nih': (('GUIDELINE',), ()),
    'data-paper': (('DATA_PAPER',), ()),
    'dataset': (('DATA_PAPER',), ()),
    'preprint': (('PREPRINT',), ()),
    'preprint-withdrawal': (('PREPRINT_WITHDRAWN',), ()),
    'preprint-removal': (('PREPRINT_WITHDRAWN',), ()),
    'letter': (('LETTER',), ()),
    'reply': (('LETTER',), ()),
    'author-comment': (('LETTER',), ()),
    'community-comment': (('LETTER',), ()),
    'comment': (('COMMENT',), ()),
    'article-commentary': (('COMMENT',), ()),
    'discussion': (('COMMENT',), ()),
    'editorial': (('EDITORIAL',), ()),
    'introduction': (('EDITORIAL',), ()),
    'news': (('NEWS',), ()),
    'newspaper article': (('NEWS',), ()),
    'interview': (('NEWS',), ()),
    'announcement': (('NEWS',), ()),
    'conference proceedings': (('CONFERENCE',), ()),
    'meeting report': (('CONFERENCE',), ()),
    'meeting-report': (('CONFERENCE',), ()),
    'abstract': (('CONFERENCE',), ()),
    'congress': (('CONFERENCE',), ()),
    'congresses': (('CONFERENCE',), ()),
    'clinical conference': (('CONFERENCE',), ()),
    'lecture': (('CONFERENCE',), ()),
    'address': (('CONFERENCE',), ()),
    'addresses': (('CONFERENCE',), ()),
    'oration': (('CONFERENCE',), ()),
    'poster': (('CONFERENCE',), ()),
    'webcast': (('CONFERENCE',), ()),
    'book': (('BOOK',), ()),
    'chapter-article': (('BOOK',), ()),
    # corrections and integrity
    'published erratum': (('ERRATUM',), ()),
    'correction': (('ERRATUM',), ()),
    'addendum': (('ERRATUM',), ()),
    'corrected and republished article': (('CORRECTED_REPUBLISHED',), ()),
    'retracted publication': (('RETRACTED',), ()),
    'retraction notice': (('RETRACTION_NOTICE',), ()),
    'retraction of publication': (('RETRACTION_NOTICE',), ()),
    'expression of concern': (('EXPRESSION_OF_CONCERN',), ()),
    'expression-of-concern': (('EXPRESSION_OF_CONCERN',), ()),
    'duplicate publication': (('DUPLICATE_PUBLICATION',), ()),
    # everything else
    **dict.fromkeys(
        (
            'biography',
            'autobiography',
            'obituary',
            'portrait',
            'personal narrative',
            'festschrift',
            'historical article',
            'bibliography',
            'book review',
            'book-review',
            'product review',
            'product-review',
            'reviewer-report',
            'editor-report',
            'books received',
            'books-received',
            'legal case',
            'legislation',
            'government publication',
            'directory',
            'dictionary',
            'patient education handout',
            'study guide',
            'interactive tutorial',
            'tutorial',
            'video-audio media',
            'index',
            'periodical index',
            'cover',
            'toc',
            'filler',
            'admin',
            'advert',
            'calendar',
            'collection',
            'in brief',
            'in-brief',
            'photograph',
            'study characteristics',
            'scientific integrity review',
            'other',
            'overall',
        ),
        (('OTHER',), ()),
    ),
    # study designs only: they come on top of a document type
    'randomized controlled trial': ((), ('RANDOMIZED_CONTROLLED_TRIAL',)),
    'randomized controlled trial, veterinary': ((), ('RANDOMIZED_CONTROLLED_TRIAL', 'VETERINARY')),
    'controlled clinical trial': ((), ('CONTROLLED_CLINICAL_TRIAL',)),
    'clinical trial': ((), ('CLINICAL_TRIAL',)),
    'clinical trial, veterinary': ((), ('CLINICAL_TRIAL', 'VETERINARY')),
    'clinical trial, phase i': ((), ('CLINICAL_TRIAL_PHASE_I',)),
    'clinical trial, phase ii': ((), ('CLINICAL_TRIAL_PHASE_II',)),
    'clinical trial, phase iii': ((), ('CLINICAL_TRIAL_PHASE_III',)),
    'clinical trial, phase iv': ((), ('CLINICAL_TRIAL_PHASE_IV',)),
    'pragmatic clinical trial': ((), ('PRAGMATIC_CLINICAL_TRIAL',)),
    'adaptive clinical trial': ((), ('ADAPTIVE_CLINICAL_TRIAL',)),
    'equivalence trial': ((), ('EQUIVALENCE_TRIAL',)),
    'observational study': ((), ('OBSERVATIONAL_STUDY',)),
    'observational study, veterinary': ((), ('OBSERVATIONAL_STUDY', 'VETERINARY')),
    'multicenter study': ((), ('MULTICENTER_STUDY',)),
    'comparative study': ((), ('COMPARATIVE_STUDY',)),
    'evaluation study': ((), ('EVALUATION_STUDY',)),
    'validation study': ((), ('VALIDATION_STUDY',)),
    'twin study': ((), ('TWIN_STUDY',)),
    # not types: funding, language, MEDLINE subset codes
    **dict.fromkeys(
        (
            'research support, american recovery and reinvestment act',
            'research support, n.i.h., extramural',
            'research support, n.i.h., intramural',
            "research support, non-u.s. gov't",
            "research support, u.s. gov't, non-p.h.s.",
            "research support, u.s. gov't, p.h.s.",
            'english abstract',
            'im',
            'aim',
        ),
        ((), ()),
    ),
}

#: Raw publication types that mean something else on one source, overriding `RAW_PUBLICATION_TYPES` there. On PMC
#: records `Corrected and Republished Article` is on the correction notices (the same count as PMC `correction`).
SOURCE_RAW_PUBLICATION_TYPES: dict[LiteratureSource, dict[str, RawTypeMapping]] = {
    'PMC': {'corrected and republished article': (('ERRATUM',), ())},
}


#: The preprint server of each Europe PMC `bookOrReportDetails.publisher` spelling, lower-cased and trimmed.
RAW_PREPRINT_SERVERS: dict[str, PreprintServer] = {
    'research square': 'research_square',
    'biorxiv': 'biorxiv',
    'preprints.org': 'preprints_org',
    'medrxiv': 'medrxiv',
    'psyarxiv': 'psyarxiv',
    'authorea preprints': 'authorea',
    'f1000res': 'f1000research',
    'ssrn': 'ssrn',
    'arxiv': 'arxiv',
    'chemrxiv': 'chemrxiv',
    'peerj preprints': 'peerj_preprints',
    'qeios': 'qeios',
    'wellcome open res': 'wellcome_open_research',
    'scielo preprints': 'scielo_preprints',
    'ecoevorxiv': 'ecoevorxiv',
    'scienceopen preprints': 'scienceopen_preprints',
    'open res europe': 'open_research_europe',
    'mededpublish': 'mededpublish',
    'access microbiology': 'access_microbiology',
    'metaarxiv': 'metaarxiv',
    'hrb open res': 'hrb_open_research',
    'arpha preprints': 'arpha_preprints',
    'verixiv': 'verixiv',
    'gates open res': 'gates_open_research',
    'beilstein archives': 'beilstein_archives',
    'nihr open res': 'nihr_open_research',
    'africarxiv': 'africarxiv',
    'agrirxiv': 'agrirxiv',
    'paleorxiv': 'paleorxiv',
    'open res africa': 'open_research_africa',
    'biohackrxiv': 'biohackrxiv',
    'aas open res': 'aas_open_research',
    'emerald open res': 'emerald_open_research',
    'aijr preprints': 'aijr_preprints',
    'healthopenres': 'health_open_research',
    'amrc open res': 'amrc_open_research',
    'zenodo': 'zenodo',
    'cold spring harbor laboratory press': 'cold_spring_harbor_laboratory_press',
    'osf preprints': 'osf_preprints',
}


class DbXrefs(StructModel):
    """`dbXrefs[]`."""

    id: str = Field(min_length=1, description='Identifier of the record in the cross-referenced source')
    source: Annotated[LiteratureXrefSource, PolarsDtype(pl.Enum)] = Field(
        description=(
            'Source of the identifier: its namespace (PubMed, PMC, Europe PMC, DOI, NCBI Bookshelf, author '
            'manuscript), or the preprint server a preprint DOI identifies the record on'
        )
    )


class Authors(StructModel):
    """`authors[]`."""

    fullName: str | None = Field(min_length=1, description='Full name of the author as given by the source')
    lastName: str | None = Field(min_length=1, description='Last name of the author')
    firstName: str | None = Field(min_length=1, description='First name of the author')
    initials: str | None = Field(min_length=1, description='Initials of the author')
    collectiveName: str | None = Field(
        min_length=1, description='Name of a consortium or organisation author; set instead of the person names'
    )
    orcid: Annotated[str, Bioregistry('orcid')] | None = Field(pattern=ORCID, description='ORCID of the author')


class Journal(StructModel):
    """`journal`."""

    title: str | None = Field(min_length=1, description='Title of the journal')
    isoAbbreviation: str | None = Field(min_length=1, description='ISO abbreviation of the journal title')
    issn: str | None = Field(min_length=1, description='Print ISSN of the journal')
    eissn: str | None = Field(min_length=1, description='Electronic ISSN of the journal')
    nlmId: Annotated[str, Bioregistry('nlm')] | None = Field(
        min_length=1, description='NLM catalogue identifier of the journal'
    )
    volume: str | None = Field(min_length=1, description='Volume of the journal issue')
    issue: str | None = Field(min_length=1, description='Issue of the journal')
    pages: str | None = Field(min_length=1, description='Pages of the record in the issue')


class FullTextUrls(StructModel):
    """`fullTextUrls[]`."""

    url: str = Field(min_length=1, description='URL of a full text or abstract of the record')
    site: str | None = Field(min_length=1, description='Site hosting the text (e.g. Europe_PMC, PubMedCentral, DOI)')
    availabilityCode: str | None = Field(
        min_length=1,
        description=(
            'Availability of the text: OA (open access), F (free), S (subscription), '
            'F4/F6/F12 (free after 4, 6 or 12 months)'
        ),
    )
    documentStyle: str | None = Field(min_length=1, description='Format of the text (e.g. html, pdf, doi, abs)')


class Links(StructModel):
    """`links[]`."""

    type: str = Field(
        min_length=1,
        description=(
            'Relation of the linked record to this one (e.g. Erratum in, Retraction in, Preprint of, Update in)'
        ),
    )
    source: str | None = Field(min_length=1, description='Europe PMC source of the linked record')
    id: str | None = Field(
        min_length=1, description='Identifier of the linked record; null where the source gives only a citation'
    )
    note: str | None = Field(min_length=1, description='How the link was made (e.g. a title and first-author match)')
    reference: str | None = Field(min_length=1, description='Citation text of the linked record')


class Versions(StructModel):
    """`versions[]`."""

    id: str = Field(pattern=r'^PPR\d+$', description='Europe PMC preprint identifier of the version')
    source: str = Field(min_length=1, description='Europe PMC source of the version')
    versionNumber: Annotated[int, PolarsDtype(pl.Int32)] | None = Field(ge=1, description='Number of the version')
    firstPublishDate: dt.date | None = Field(description='Date the version was first published')


class LiteratureWork(DatasetModel):
    """Literature - works."""

    dataset_name: ClassVar[str] = 'literature_work'
    dataset_title: ClassVar[str] = 'Literature - works'
    dataset_description: ClassVar[str] = (
        'Publications of the Europe PMC literature export cited by Open Targets (PubMed, PMC, preprints, NCBI '
        'Bookshelf): identifiers, cross-references, title, abstract, authors, publication types, study designs, '
        'dates, access, links to other works and integrity flags. One row per work: the records of one publication '
        '(preprint versions, Europe PMC and PubMed copies, the published article) are merged, and the ids of all of '
        'them are kept.'
    )
    dataset_tags: ClassVar[tuple[str, ...]] = ('Literature',)
    row_checks: ClassVar[tuple[RowCheck, ...]] = (
        RowCheck(
            'id_matches_source',
            'The shape of `id` matches `source`: digits (a PMID) for MED, `PMC…` for PMC, `PPR…` for PPR, '
            '`NBK…` for NBK.',
            pl
            .when(pl.col('source') == 'MED')
            .then(pl.col('id').str.contains(r'^\d+$'))
            .otherwise(pl.col('id').str.starts_with(pl.col('source').cast(pl.String))),
        ),
    )
    # PMID 38160290 in the 2026-11-30 export (abstract shortened): the published version of preprint PMID 37873492,
    # whose bioRxiv DOI it shares, merged with it and its Europe PMC copy PPR739643. The keywords, study designs,
    # links and flags are illustrative values, so the example exercises every nested rule.
    example: ClassVar[dict] = {
        'source': 'MED',
        'id': '38160290',
        'dbXrefs': [
            {'id': '38160290', 'source': 'pubmed'},
            {'id': 'PMC10906137', 'source': 'pmc'},
            {'id': '10.1101/2023.10.10.561715', 'source': 'doi'},
            {'id': 'NIHMS1952178', 'source': 'author_manuscript'},
        ],
        'title': (
            'PopGenAdapt: Semi-Supervised Domain Adaptation for Genotype-to-Phenotype Prediction in Underrepresented '
            'Populations.'
        ),
        'abstract': (
            'The lack of diversity in genomic datasets, currently skewed towards individuals of European ancestry, '
            'presents a challenge in developing inclusive biomedical models. …'
        ),
        'authors': [
            {
                'fullName': 'Comajoan Cara M',
                'lastName': 'Comajoan Cara',
                'firstName': 'Marçal',
                'initials': 'M',
                'collectiveName': None,
                'orcid': None,
            },
            {
                'fullName': 'Ioannidis AG',
                'lastName': 'Ioannidis',
                'firstName': 'Alexander G',
                'initials': 'AG',
                'collectiveName': None,
                'orcid': None,
            },
        ],
        'keywords': ['Domain Adaptation', 'Phenotype Prediction'],
        'publicationTypes': ['ARTICLE'],
        'studyDesigns': ['COMPARATIVE_STUDY'],
        'journal': {
            'title': 'Pacific Symposium on Biocomputing. Pacific Symposium on Biocomputing',
            'isoAbbreviation': 'Pac Symp Biocomput',
            'issn': '2335-6928',
            'eissn': '2335-6936',
            'nlmId': '9711271',
            'volume': '29',
            'issue': None,
            'pages': '327-340',
        },
        'publicationDate': dt.date(2024, 1, 1),
        'publicationYear': 2024,
        'firstIndexDate': dt.date(2024, 1, 3),
        'lastUpdated': dt.date(2026, 10, 21),
        'citedByCount': 1,
        'isOpenAccess': True,
        'hasFullText': True,
        'license': 'cc by-nc',
        'fullTextUrls': [
            {
                'url': 'https://europepmc.org/articles/PMC10906137',
                'site': 'Europe_PMC',
                'availabilityCode': 'OA',
                'documentStyle': 'html',
            }
        ],
        'links': [
            {
                'type': 'Erratum in',
                'source': 'MED',
                'id': '38500000',
                'note': None,
                'reference': 'Pac Symp Biocomput. 2024;29:999.',
            },
        ],
        'versionNumber': 2,
        'versions': [
            {'id': 'PPR739643', 'source': 'PPR', 'versionNumber': 1, 'firstPublishDate': dt.date(2023, 10, 12)}
        ],
        'qualityControls': ['has correction'],
        'mergedDbXrefs': [
            {'id': '37873492', 'source': 'pubmed'},
            {'id': 'PPR739643', 'source': 'europepmc'},
            {'id': '10.1101/2023.10.10.561715', 'source': 'biorxiv'},
        ],
        'firstPreprintDate': dt.date(2023, 10, 10),
        'firstPublicationDate': dt.date(2024, 1, 1),
    }

    source: Annotated[LiteratureSource, PolarsDtype(pl.Enum), PrimaryKey()] = Field(
        description="Europe PMC source of the work's top-ranked record (the published article where there is one): "
        'MED (PubMed), PMC (PMC article without a PMID), PPR (preprint), NBK (NCBI Bookshelf)'
    )
    id: Annotated[str, PrimaryKey()] = Field(
        pattern=LITERATURE_RECORD_ID,
        description='Identifier of the work: that of its top-ranked record in its source, a PMID for MED, else a '
        'PMC, PPR or NBK accession',
    )
    dbXrefs: list[DbXrefs] = Field(
        description="Identifiers of the work's top-ranked record, its own id included: PMID, PMCID, preprint id, "
        'DOIs, Bookshelf and author-manuscript ids. A DOI may be shared by several works'
    )
    title: str | None = Field(min_length=1, description='Title of the record, markup removed')
    abstract: str | None = Field(min_length=1, description='Abstract of the record, markup removed')
    authors: list[Authors] | None = Field(description='Authors of the record, in the order of the source')
    keywords: list[Annotated[str, Field(min_length=1)]] | None = Field(description='Author keywords of the record')
    publicationTypes: list[Annotated[PublicationType, PolarsDtype(pl.Enum)]] = Field(
        description='What the document is, condensed from the source publication types (a record may have several)'
    )
    studyDesigns: list[Annotated[StudyDesign, PolarsDtype(pl.Enum)]] = Field(
        description='How the study was done, from the study-design values of the source publication types; mostly '
        'set on PubMed records only'
    )
    journal: Journal | None = Field(description='Journal of the record')
    publicationDate: dt.date | None = Field(description='Earliest publication date of the record, electronic or print')
    publicationYear: Annotated[int, PolarsDtype(pl.Int32)] | None = Field(
        ge=0, le=65535, description='Publication year of the record as given by the source (the print issue year)'
    )
    firstIndexDate: dt.date | None = Field(description='Date the record was first indexed by Europe PMC')
    lastUpdated: dt.date | None = Field(description='Date the record was last changed in Europe PMC')
    citedByCount: Annotated[int | None, Note('a snapshot at export time; changes between releases')] = Field(
        ge=0, description='Number of records citing this one, per Europe PMC'
    )
    isOpenAccess: bool = Field(description='Whether the record is open access')
    hasFullText: bool = Field(description='Whether the full text of the record is in Europe PMC')
    license: str | None = Field(min_length=1, description='Licence of the record (e.g. cc by, cc by-nc)')
    fullTextUrls: list[FullTextUrls] | None = Field(description='Links to full texts and abstracts of the record')
    links: list[Links] | None = Field(
        description='Links to other records: comments, errata, retractions, expressions of concern, updates, '
        'preprint and published versions'
    )
    versionNumber: Annotated[int, PolarsDtype(pl.Int32)] | None = Field(
        ge=1, description='Version number of a preprint record'
    )
    versions: list[Versions] | None = Field(
        description='The other versions of a preprint record, each a record of its own'
    )
    qualityControls: list[Annotated[LiteratureQualityControl, PolarsDtype(pl.Enum)]] = Field(
        description="Integrity flags of the work's top-ranked record, from its own publication types and links and "
        "from links of other records pointing at it (e.g. a retraction notice); a preprint's flags do not reach "
        'its published article'
    )
    mergedDbXrefs: list[DbXrefs] = Field(
        description='Identifiers of the other records merged into the work (preprint versions, copies, the preprint '
        'of a published article) and of missing records linked as its preprint or published version. A preprint '
        'linking several published works is merged into each of them'
    )
    firstPreprintDate: dt.date | None = Field(
        description="Earliest publication date of the work's preprint records; null where it has none"
    )
    firstPublicationDate: dt.date | None = Field(
        description="Earliest publication date of the work's published (non-preprint) records; null for a preprint "
        'that is not published'
    )
