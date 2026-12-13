"""Merge duplicate ChEMBL molecules that are one FDA UNII substance.

ChEMBL sometimes registers one substance twice: a development-code record and an INN
record (CC-90009 and eragidomide), or two spellings (AZD-0156 and AZD 0156).
:func:`merge_plan` finds such duplicates from the names the two records carry and the
UNII lists; :func:`apply_merges` folds each into one surviving record.

Merges are automatic and the evidence is strict: anything ambiguous is left as it is.
"""

import polars as pl

from pts.transformers.utils.unii import (
    CHEMBL_SOURCE,
    CODE,
    MIN_EVIDENCE_LENGTH,
    OFFICIAL,
    _key,
    _labels,
    _norm,
    _strip_tags,
    _with_labels,
)

_ISOTOPE = (
    r'(?i)(\b(tc|in|lu|y|i|ga|zr|cu|f|c|ac|ra|sm|re|bi|pb|at)[ -]?\d{1,3}m?\b'
    r'|\b\d{1,3}m?[ -]?(tc|in|lu|y|i|ga|zr|cu|f|ac|ra|sm|re|bi|pb|at)\b'
    r'|technetium|indium|lutetium|yttrium|iodine'
    r'|^\s*\[\d{1,3}[a-z]{1,2}\])'
)
"""A radiolabelled molecule is a separate product: `lutetium Lu 177 ...`, `[3H]chloroquine`."""

_STEREO = r'^\s*\((r|s|\+|-|±)\)'
"""A single stereoisomer is not its racemate: `(R)-isradipine`."""

_SALT = (
    r'mesilate|mesylate|sodium|potassium|calcium|magnesium|hydrochloride|hydrobromide|dihydrochloride|'
    r'sulfate|sulphate|citrate|polistirex|maleate|fumarate|tartrate|bitartrate|acetate|phosphate|'
    r'succinate|besilate|besylate|tosilate|tosylate|bromide|chloride|iodide|nitrate|lactate|gluconate|'
    r'hydrate|monohydrate|dihydrate|trihydrate|hemihydrate|anhydrous|meglumine|trometamol|tromethamine|'
    r'lysine|arginine|zinc|aluminum|aluminium|disodium|dipotassium|edisylate|napsylate|pamoate|'
    r'stearate|oxalate|malate|decanoate|propionate|valerate|benzoate|salicylate|carbonate|hydroxide|oxide'
)
"""Salt, counter-ion and hydrate words: a name that only adds these is a form of the other."""

_BIOLOGIC_TYPES = ('Antibody', 'Antibody drug conjugate')


def merge_plan(
    molecules: pl.DataFrame, records: pl.DataFrame, names: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Find the ChEMBL molecule families that are one UNII substance.

    Evidence is a molecule's ChEMBL name or ChEMBL synonym equal to a UNII official name
    or code (at least five characters) that belongs to one UNII substance only. A family
    (a parent and its children) joins a substance's group through any of its molecules,
    and the families of a group merge when:

    1. each evidence molecule resolves to that substance and no other;
    2. its own ChEMBL name is not a name (of any type) of another UNII substance;
    3. its structure, if any, is not another UNII substance's;
    4. it is not radiolabelled and not a single stereoisomer;
    5. the group's molecules are not named by two different INN or USAN names;
    6. an antibody or antibody-drug conjugate does not join a chemical substance;
    7. the group holds at most one distinct structure.

    A molecule whose name is another group member's name plus salt or hydrate words is a
    form of that member: it becomes its child (a link) and takes no part in the merge.

    Args:
        molecules: Molecules with id, name (ChEMBL's, null when it has none), parentId,
            inchiKey, drugType and synonyms (label, source) columns.
        records: The UNII records list.
        names: The UNII names list.

    Returns:
        - merges: one row per family parent of a group: `id`, `survivor`, `unii` and
          `inn` (null when the substance has none). The survivor has a row too, to itself.
        - links: one row per form: `id` and the `parentId` it takes.
    """
    family = pl.coalesce('parentId', 'id')
    mols = molecules.select('id', 'name', 'inchiKey', 'drugType', family=family).unique('id')

    unii_names = names.select('UNII', 'TYPE', key=_key(pl.col('NAME'))).unique()
    evidence = (
        unii_names
        .filter(pl.col('TYPE').is_in([OFFICIAL, CODE]) & (pl.col('key').str.len_chars() >= MIN_EVIDENCE_LENGTH))
        .select('UNII', 'key')
        .unique()
    )
    one_substance = evidence.group_by('key').agg(pl.col('UNII').n_unique().alias('n')).filter(pl.col('n') == 1)
    evidence = evidence.join(one_substance.select('key'), on='key', how='semi')

    chembl_labels = pl.concat([
        mols.select('id', key=_key(pl.col('name'))).drop_nulls('key'),
        molecules
        .select('id', s='synonyms')
        .explode('s')
        .drop_nulls('s')
        .filter(pl.col('s').struct.field('source') == CHEMBL_SOURCE)
        .select('id', key=_key(pl.col('s').struct.field('label'))),
    ]).unique()

    hits = chembl_labels.join(evidence, on='key').select('id', 'UNII').unique()
    # 1. the molecule resolves to one substance
    single = hits.group_by('id').agg(pl.col('UNII').n_unique().alias('n')).filter(pl.col('n') == 1)
    hits = hits.join(single.select('id'), on='id', how='semi').join(mols, on='id')
    hits = hits.with_columns(own=_key(pl.col('name')))
    # 2. its own name is not another substance's
    elsewhere = (
        hits
        .select('id', 'UNII', 'own')
        .join(unii_names.select(other='UNII', own='key').unique(), on='own')
        .filter(pl.col('other') != pl.col('UNII'))
        .select('id')
        .unique()
    )
    hits = hits.join(elsewhere, on='id', how='anti')
    # 3. its structure is not another substance's
    structures = records.select(inchiKey='INCHIKEY', keyUNII='UNII').drop_nulls('inchiKey').unique('inchiKey')
    hits = hits.join(structures, on='inchiKey', how='left').filter(
        pl.col('keyUNII').is_null() | (pl.col('keyUNII') == pl.col('UNII'))
    )
    # 4. not radiolabelled, not a single stereoisomer
    label = pl.col('name').fill_null('')
    hits = hits.filter(~label.str.contains(_ISOTOPE) & ~label.str.contains(f'(?i){_STEREO}'))
    # 6. no antibody in a chemical substance
    types = records.select('UNII', 'SUBSTANCE_TYPE')
    hits = hits.join(types, on='UNII', how='left').filter(
        ~((pl.col('SUBSTANCE_TYPE') == 'chemical') & pl.col('drugType').is_in(_BIOLOGIC_TYPES))
    )
    # 5. no group named by two nonproprietary names
    nonproprietary = (
        names.filter(pl.col('NAME').str.contains(r'\[(INN|USAN)\]$')).select(own=_key(pl.col('NAME'))).unique()
    )
    two_names = (
        hits
        .join(nonproprietary, on='own', how='semi')
        .group_by('UNII')
        .agg(pl.col('own').n_unique().alias('n'))
        .filter(pl.col('n') > 1)
    )
    hits = hits.join(two_names.select('UNII'), on='UNII', how='anti')

    # forms: a member whose name is another member's name plus salt words
    named = hits.select('id', 'UNII', 'own', 'family').drop_nulls('own')
    forms = (
        named
        .join(named.select('UNII', base='own', baseFamily='family'), on='UNII')
        .filter(pl.col('own') != pl.col('base'))
        .filter(pl.col('own').str.starts_with(pl.col('base') + ' ') | pl.col('own').str.ends_with(' ' + pl.col('base')))
        .with_columns(rest=pl.col('own').str.replace(pl.col('base'), '', literal=True).str.strip_chars())
        .filter(pl.col('rest').str.contains(f'^(?:(?:{_SALT})\\s*)+$'))
        .filter(pl.col('family') != pl.col('baseFamily'))
        .sort('id', 'baseFamily')
        .unique('id', keep='first', maintain_order=True)
    )
    links = forms.select('id', parentId='baseFamily')
    hits = hits.join(forms.select('id'), on='id', how='anti')

    groups = hits.group_by('UNII').agg(
        families=pl.col('family').unique(),
        structures=pl.col('inchiKey').drop_nulls().n_unique(),
    )
    # 7. one structure at most, and two families at least
    groups = groups.filter((pl.col('structures') <= 1) & (pl.col('families').list.len() >= 2))
    # a family in two groups would be merged twice: neither group goes
    members = groups.select('UNII', id='families').explode('id')
    twice = members.group_by('id').agg(pl.len().alias('n')).filter(pl.col('n') > 1)
    members = members.join(members.join(twice.select('id'), on='id', how='semi').select('UNII'), on='UNII', how='anti')

    inn = (
        names
        .filter(pl.col('NAME').str.contains(r'\[INN\]'))
        .select('UNII', inn=_strip_tags(pl.col('NAME')).str.to_uppercase())
        .sort('UNII', 'inn')
        .unique('UNII', keep='first')
    )
    parents = molecules.select('id', 'name', 'inchiKey').unique('id')
    ranked = (
        members
        .join(parents, on='id', how='left')
        .join(inn, on='UNII', how='left')
        .with_columns(
            structure=pl.col('inchiKey').is_not_null(),
            isInn=pl.col('name').str.to_uppercase() == pl.col('inn'),
            number=pl.col('id').str.extract(r'(\d+)$').cast(pl.Int64),
        )
        .sort(['UNII', 'structure', 'isInn', 'number'], descending=[False, True, True, False], nulls_last=True)
    )
    survivors = ranked.group_by('UNII', maintain_order=True).agg(survivor=pl.col('id').first())
    merges = (
        ranked
        .join(survivors, on='UNII')
        .select('id', 'survivor', pl.col('UNII').alias('unii'), 'inn')
        .sort('survivor', 'id')
    )
    links = links.join(merges.select('id'), on='id', how='anti')
    return merges, links


def apply_merges(molecules: pl.DataFrame, merges: pl.DataFrame, links: pl.DataFrame) -> pl.DataFrame:
    """Fold each merged family into its survivor, and attach each form to its parent.

    A retired parent's record goes. The survivor keeps its own record and takes the
    INN as its name when the substance has one; the names, synonyms, trade names and
    cross-references of the retired parents join its own, the names as ChEMBL synonyms,
    and their ids go to its `obsoleteIds`. The retired parents' children become the
    survivor's. A form (see :func:`merge_plan`) and its children become its parent's
    children; `childChemblIds` follows `parentId`.

    Args:
        molecules: Molecules with id, name, parentId, synonyms, tradeNames,
            crossReferences and childChemblIds columns.
        merges: As returned by :func:`merge_plan`.
        links: As returned by :func:`merge_plan`.

    Returns:
        `molecules` without the retired parents, with an `obsoleteIds` column: the
        retired ids, sorted, on a survivor, and empty elsewhere.
    """
    columns = molecules.columns
    if merges.is_empty() and links.is_empty():
        return molecules.with_columns(obsoleteIds=pl.lit([], dtype=pl.List(pl.String)))
    retired = merges.filter(pl.col('id') != pl.col('survivor')).select('id', 'survivor')
    survivors = merges.filter(pl.col('id') == pl.col('survivor')).select('survivor', 'inn')
    group = pl.concat([retired, survivors.select(id='survivor', survivor='survivor')])

    # the form's parent may itself be retired
    links = links.join(retired.select(parentId='id', _to='survivor'), on='parentId', how='left').select(
        'id', parentId=pl.coalesce('_to', 'parentId')
    )
    new_parent = pl.concat([
        links,
        # a form's children follow it
        molecules.select('id', form='parentId').join(links.rename({'id': 'form'}), on='form').select('id', 'parentId'),
    ]).unique('id', keep='first', maintain_order=True)

    members = molecules.join(group, on='id')
    names = (
        members
        .join(survivors, on='survivor', how='left')
        .select(id='survivor', label='name', drop=(pl.col('id') == pl.col('survivor')) & pl.col('inn').is_null())
        .drop_nulls('label')
        .filter(~pl.col('drop'))
        .select('id', s=pl.struct('label', pl.lit(CHEMBL_SOURCE).alias('source')))
    )
    new_name = (
        members
        .filter(pl.col('id') == pl.col('survivor'))
        .join(survivors, on='survivor')
        .select('id', _name=pl.coalesce('inn', 'name'))
    )
    out = molecules.filter(pl.col('id').is_in(survivors['survivor'].implode()))
    for column in ('synonyms', 'tradeNames'):
        rows = _labels(members.select(id='survivor', s=column), 's').select('id', 's')
        if column == 'synonyms':
            rows = pl.concat([rows, names])
        rows = (
            rows
            .join(new_name, on='id')
            .with_columns(key=_norm(pl.col('s').struct.field('label')))
            .filter(pl.col('_name').is_null() | (pl.col('key') != _norm(pl.col('_name'))))
            .unique(['id', 'key'], keep='first', maintain_order=True)
            .select('id', 's')
        )
        out = _with_labels(out, column, rows)
    xrefs = (
        members
        .select(id='survivor', x='crossReferences')
        .explode('x')
        .drop_nulls('x')
        .select('id', source=pl.col('x').struct.field('source'), ids=pl.col('x').struct.field('ids'))
        .explode('ids')
        .group_by('id', 'source')
        .agg(pl.col('ids').drop_nulls().unique().sort())
        .sort('source')
        .group_by('id', maintain_order=True)
        .agg(_xrefs=pl.struct('source', 'ids'))
    )
    obsolete = retired.group_by('survivor').agg(pl.col('id').sort().alias('obsoleteIds')).rename({'survivor': 'id'})
    out = (
        out
        .join(new_name, on='id', how='left', validate='1:1')
        .join(xrefs, on='id', how='left', validate='1:1')
        .with_columns(name='_name', crossReferences=pl.col('_xrefs'))
        .drop('_name', '_xrefs')
    )

    rest = (
        molecules
        .join(group, on='id', how='anti')
        .join(new_parent.rename({'parentId': '_parent'}), on='id', how='left', validate='1:1')
        .join(retired.select(parentId='id', _to='survivor'), on='parentId', how='left', validate='m:1')
        .with_columns(parentId=pl.coalesce('_parent', '_to', 'parentId'))
        .drop('_parent', '_to')
    )
    merged = pl.concat([rest, out.select(rest.columns)])
    children = (
        merged
        .drop_nulls('parentId')
        .group_by('parentId')
        .agg(pl.col('id').unique().sort().alias('_children'))
        .rename({'parentId': 'id'})
    )
    touched = pl.concat([
        survivors.select(id='survivor'),
        new_parent.select(id='parentId'),
        links.select('id'),
        molecules.join(links, on='id', how='semi').select(id='parentId').drop_nulls(),
    ]).unique()
    return (
        merged
        .join(children, on='id', how='left', validate='1:1')
        .with_columns(
            childChemblIds=pl
            .when(pl.col('id').is_in(touched['id'].implode()))
            .then(pl.col('_children'))
            .otherwise(pl.col('childChemblIds'))
        )
        .join(obsolete, on='id', how='left', validate='1:1')
        .with_columns(pl.col('obsoleteIds').fill_null([]))
        .select(*columns, 'obsoleteIds')
    )
