"""Small disease, target and literature inputs for the evidence step tests."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from pts.schemas.ontoma_lut import ENTITY_LUT

#: The setting every evidence step has, as in config.yaml.
SETTINGS = {
    'invalid_qc_reasons': [
        'INVALID_DISEASE',
        'INVALID_TARGET',
        'INVALID_BIOTYPE',
        'DUPLICATED',
        'NO_VALID_SCORE',
        'NO_VALID_PHENOTYPE',
    ]
}

TARGET_SCHEMA = {
    'id': pl.String,
    'biotype': pl.String,
    'approvedSymbol': pl.String,
    'proteinIds': pl.List(pl.Struct({'id': pl.String, 'source': pl.String})),
    'hallmarks': pl.Struct({'attributes': pl.List(pl.Struct({'description': pl.String}))}),
}


def write_disease(path: Path, ids: list[str], obsolete: dict[str, list[str]] | None = None) -> str:
    obsolete = obsolete or {}
    path.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {'id': ids, 'obsoleteTerms': [obsolete.get(i, []) for i in ids]},
        schema={'id': pl.String, 'obsoleteTerms': pl.List(pl.String)},
    ).write_parquet(path / 'disease.parquet')
    return str(path)


def write_target(
    path: Path,
    ids: list[str],
    symbols: dict[str, str] | None = None,
    hallmarks: dict[str, list[str]] | None = None,
) -> str:
    symbols = symbols or {}
    hallmarks = hallmarks or {}
    path.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            'id': ids,
            'biotype': ['protein_coding'] * len(ids),
            'approvedSymbol': [symbols.get(i) for i in ids],
            'proteinIds': [[] for _ in ids],
            'hallmarks': [
                {'attributes': [{'description': d} for d in hallmarks[i]]} if i in hallmarks else None for i in ids
            ],
        },
        schema=TARGET_SCHEMA,
    ).write_parquet(path / 'target.parquet')
    return str(path)


def write_literature(path: Path, dates: dict[str, str]) -> str:
    path.mkdir(parents=True, exist_ok=True)
    rows = [{'source': 'MED', 'pmid': pmid, 'id': pmid, 'firstPublicationDate': date} for pmid, date in dates.items()]
    (path / 'part-00000.json').write_text('\n'.join(json.dumps(row) for row in rows) + '\n')
    return str(path)


VARIANT_SCHEMA = {
    'variantId': pl.String,
    # an Enum, as in the variant index
    'chromosome': pl.Enum([str(c) for c in range(1, 23)] + ['X', 'Y', 'MT']),
    'referenceAllele': pl.String,
    'alternateAllele': pl.String,
    'rsIds': pl.List(pl.String),
}


def write_variant(path: Path, ids: list[str], rs_ids: dict[str, list[str]] | None = None) -> str:
    """A variant index of `ids`, `chromosome_position_ref_alt`, with their `rs_ids`."""
    rs_ids = rs_ids or {}
    path.mkdir(parents=True, exist_ok=True)
    # a hashed `OTVAR_` id has no parts
    parts = [i.split('_') if not i.startswith('OTVAR') else [None] for i in ids]
    pl.DataFrame(
        {
            'variantId': ids,
            'chromosome': [p[0] for p in parts],
            'referenceAllele': [p[2] if len(p) == 4 else None for p in parts],
            'alternateAllele': [p[3] if len(p) == 4 else None for p in parts],
            'rsIds': [rs_ids.get(i, []) for i in ids],
        },
        schema=VARIANT_SCHEMA,
    ).write_parquet(path / 'variant.parquet')
    return str(path)


def write_ontoma_lut(path: Path, kind: str, label: str, entity_id: str, is_acronym: bool = False) -> str:
    """One-row OnToma disease look-up table: `label` is the already normalised key."""
    path.mkdir(parents=True)
    pl.DataFrame(
        [
            (
                kind,
                'DS',
                label,
                [
                    {
                        'entityId': entity_id,
                        'entitySource': 'name',
                        'isAcronym': is_acronym,
                        'isAllowlistedAcronym': False,
                    }
                ],
            )
        ],
        schema=ENTITY_LUT,
        orient='row',
    ).write_parquet(path / 'part-0.parquet')
    return str(path)
