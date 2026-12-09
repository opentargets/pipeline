"""Schemas for the literature record step: the Europe PMC literature export it reads."""

import polars as pl

author_schema = pl.Struct({
    'authorId': pl.Struct({'type': pl.String(), 'value': pl.String()}),
    'collectiveName': pl.String(),
    'firstName': pl.String(),
    'fullName': pl.String(),
    'initials': pl.String(),
    'lastName': pl.String(),
})
"""An `authorList.author[]` entry, without the affiliations the step drops."""

comment_correction_schema = pl.Struct({
    'id': pl.String(),
    'note': pl.String(),
    'orderIn': pl.Int64(),
    'reference': pl.String(),
    'source': pl.String(),
    'type': pl.String(),
})
"""A `commentCorrectionList.commentCorrection[]` entry: a link to another record."""

version_schema = pl.Struct({
    'firstPublishDate': pl.String(),
    'id': pl.String(),
    'source': pl.String(),
    'versionNumber': pl.Int64(),
})
"""A `versionList.version[]` entry: a version of a preprint."""

export_schema = pl.Schema({
    'source': pl.String(),
    'id': pl.String(),
    'pmid': pl.String(),
    'pmcid': pl.String(),
    'doiList': pl.List(pl.String()),
    'bookid': pl.String(),
    'manuscriptId': pl.String(),
    'title': pl.String(),
    'abstractText': pl.String(),
    'authorList': pl.Struct({'author': pl.List(author_schema)}),
    'keywordList': pl.Struct({'keyword': pl.List(pl.String())}),
    'pubTypeList': pl.Struct({'pubType': pl.List(pl.String())}),
    'journalInfo': pl.Struct({
        'issue': pl.String(),
        'journal': pl.Struct({
            'essn': pl.String(),
            'isoabbreviation': pl.String(),
            'issn': pl.String(),
            'nlmid': pl.String(),
            'title': pl.String(),
        }),
        'volume': pl.String(),
    }),
    'pageInfo': pl.String(),
    'bookOrReportDetails': pl.Struct({'publisher': pl.String()}),
    'firstPublicationDate': pl.String(),
    'pubYear': pl.String(),
    'firstIndexDate': pl.String(),
    'dateUpdated': pl.Struct({'$date': pl.String()}),
    'citedByCount': pl.Int64(),
    'isOpenAccess': pl.String(),
    'inEPMC': pl.String(),
    'license': pl.String(),
    'fullTextUrlList': pl.Struct({
        'fullTextUrl': pl.List(
            pl.Struct({
                'availabilityCode': pl.String(),
                'documentStyle': pl.String(),
                'site': pl.String(),
                'url': pl.String(),
            })
        )
    }),
    'commentCorrectionList': pl.Struct({'commentCorrection': pl.List(comment_correction_schema)}),
    'versionNumber': pl.Int64(),
    'versionList': pl.Struct({'version': pl.List(version_schema)}),
})
"""The columns and struct fields of the export the step reads.

The export (`literature_export/<date>`, parquet converted from Europe PMC's MongoDB dump) has about 70 columns
and more struct fields than these; the step reads only these, so a test input needs only these.
"""
