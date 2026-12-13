"""Molecule records for the INN substances ChEMBL does not have.

An INN substance that matches no ChEMBL molecule by structure or by name becomes a
molecule of its own, with its UNII as id. A substance that might be in ChEMBL under a
form the matching does not reach (its structure is in ChEMBL, or one of its official
names or codes is a ChEMBL name) is left out: a wrong new record would duplicate a drug.
"""

import polars as pl

from pts.transformers.utils.unii import (
    CHEMBL_SOURCE,
    CODE,
    MIN_EVIDENCE_LENGTH,
    NCIT_SOURCE,
    OFFICIAL,
    UNII_SOURCE,
    _key,
    _labels,
    _structure_matches,
)
from pts.transformers.utils.unii_merge import _SALT

ANTIBODY_STEMS = r'(?:mab|mig|tug|bart)$'
"""INN stems of immunoglobulins: monoclonal antibodies (-mab, before 2022), multi-specific (-mig),
unmodified (-tug) and artificial (-bart) immunoglobulins."""

CELL_STEMS = r'cel$'
GENE_STEMS = r'(?:gene|vec)$'
"""INN stems of cell (-cel) and gene (-gene, -vec) therapies."""


def drug_type(substance_type: pl.Expr, inn: pl.Expr) -> pl.Expr:
    """The ChEMBL molecule type of a UNII substance, from its substance type and INN stem.

    A protein whose INN has a second word after an immunoglobulin stem (`tecotabart vedotin`)
    is an antibody-drug conjugate.
    """
    words = inn.str.to_lowercase().str.strip_chars().str.split(' ')
    first, last = words.list.first(), words.list.last()
    return (
        pl
        .when(substance_type == 'chemical')
        .then(pl.lit('Small molecule'))
        .when((substance_type == 'protein') & first.str.contains(ANTIBODY_STEMS) & (words.list.len() > 1))
        .then(pl.lit('Antibody drug conjugate'))
        .when((substance_type == 'protein') & last.str.contains(ANTIBODY_STEMS))
        .then(pl.lit('Antibody'))
        .when(substance_type == 'protein')
        .then(pl.lit('Protein'))
        .when(substance_type == 'nucleicAcid')
        .then(pl.lit('Oligonucleotide'))
        .when((substance_type == 'structurallyDiverse') & last.str.contains(CELL_STEMS))
        .then(pl.lit('Cell'))
        .when((substance_type == 'structurallyDiverse') & last.str.contains(GENE_STEMS))
        .then(pl.lit('Gene'))
        .otherwise(pl.lit('Unknown'))
    )


def _without_salt(key: pl.Expr) -> pl.Expr:
    """A name in :func:`_key` form without its leading and trailing salt, counter-ion and hydrate words."""
    words = f'(?:{_SALT})'
    return key.str.replace(rf'^(?:{words}\s+)+', '').str.replace(rf'(?:\s+{words})+$', '')


def new_records(
    molecules: pl.DataFrame,
    records: pl.DataFrame,
    names: pl.DataFrame,
    annotations: pl.DataFrame,
    links: pl.DataFrame,
) -> pl.DataFrame:
    """A molecule for each INN substance that ChEMBL does not have.

    A substance is left out when it matches a molecule by structure or by name
    (:func:`pts.transformers.utils.unii.name_links`), when ChEMBL has its InChIKey, or
    when its INN or one of its official names or codes (at least five characters) is a
    ChEMBL name or ChEMBL synonym of any molecule, with or without salt words.

    Args:
        molecules: ChEMBL molecules, before the UNII annotation, with id, name (ChEMBL's),
            inchiKey and synonyms (label, source) columns.
        records: The UNII records list.
        names: The UNII names list.
        annotations: As returned by :func:`pts.transformers.utils.unii.unii_annotations`.
        links: As returned by :func:`pts.transformers.utils.unii.name_links`.

    Returns:
        One row per new molecule: `id` (the UNII), `name` (the INN, uppercased),
        `drugType`, `inchiKey` and `canonicalSmiles` (a chemical's, from UNII), and
        `synonyms`, `tradeNames` and `crossReferences` as the annotation gives them.
    """
    matched = pl.concat([_structure_matches(molecules, annotations)['unii'], links['unii']]).unique()
    chembl_keys = (
        pl
        .concat([
            molecules.select(key=_key(pl.col('name'))),
            _labels(molecules, 'synonyms')
            .filter(pl.col('s').struct.field('source') == CHEMBL_SOURCE)
            .select(key=_key(pl.col('s').struct.field('label'))),
        ])
        .drop_nulls('key')
        .unique()
    )
    # ChEMBL may have only a salt of the substance (`pegaptanib sodium` for `pegaptanib`)
    chembl_keys = pl.concat([chembl_keys, chembl_keys.select(key=_without_salt(pl.col('key')))]).unique()
    substance_keys = pl.concat([
        names
        .filter(pl.col('TYPE').is_in([OFFICIAL, CODE]))
        .select(unii='UNII', key=_key(pl.col('NAME')))
        .filter(pl.col('key').str.len_chars() >= MIN_EVIDENCE_LENGTH),
        annotations.select('unii', key=_key(pl.col('inn'))),
    ])
    named = substance_keys.join(chembl_keys, on='key', how='semi').select('unii').unique()
    structures = molecules.get_column('inchiKey').drop_nulls().unique().implode()

    new = (
        annotations
        .filter(~pl.col('unii').is_in(matched.implode()))
        .filter(pl.col('inchiKey').is_null() | ~pl.col('inchiKey').is_in(structures))
        .join(named, on='unii', how='anti')
        .join(
            records.select(unii='UNII', substanceType='SUBSTANCE_TYPE', smiles='SMILES'),
            on='unii',
            how='left',
            validate='1:1',
        )
    )
    return new.select(
        id='unii',
        name=pl.col('inn').str.to_uppercase(),
        drugType=drug_type(pl.col('substanceType'), pl.col('inn')),
        inchiKey='inchiKey',
        canonicalSmiles=pl.when(pl.col('inchiKey').is_not_null()).then('smiles'),
        synonyms=pl.col('synonyms').list.eval(pl.struct(label=pl.element(), source=pl.lit(UNII_SOURCE))),
        tradeNames=pl.col('tradeNames').list.eval(pl.struct(label=pl.element(), source=pl.lit(UNII_SOURCE))),
        crossReferences=pl.concat_list(
            pl.struct(source=pl.lit(UNII_SOURCE), ids=pl.concat_list('unii')),
            pl.when(pl.col('ncit').is_not_null()).then(
                pl.struct(source=pl.lit(NCIT_SOURCE), ids=pl.concat_list('ncit'))
            ),
        ).list.drop_nulls(),
    ).sort('id')
