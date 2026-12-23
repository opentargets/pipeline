"""Polars helpers shared by the IMPC evidence and mouse phenotype steps."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import polars as pl
from loguru import logger
from otter.storage.synchronous.handle import StorageHandle

from pts.schemas.impc import MGI_PUBMED_COLUMNS
from pts.transformers.utils.spark_csv import read_spark_csv

#: Working column: the model id.
MODEL_ID = 'model_id'

#: Java's `$` also matches before a final line terminator.
_MGI_MODEL_RE = r'^MGI:[0-9]+(?:\r\n|[\n\r\x{0085}\x{2028}\x{2029}])?$'


MP_ROOT = 'MP:0000001'

#: IAO `term replaced by`, on an obsolete ontology term.
_REPLACED_BY = 'http://purl.obolibrary.org/obo/IAO_0100001'


def biological_model_id(model_id: pl.Expr) -> pl.Expr:
    """The model id before its first `#`, if it is an MGI id; null otherwise."""
    cleaned = model_id.str.split('#').list.first()
    return pl.when(cleaned.str.contains(_MGI_MODEL_RE)).then(cleaned)


def explode_non_empty(lf: pl.LazyFrame, column: str) -> pl.LazyFrame:
    """Spark's `explode`: rows with a null or empty list are dropped."""
    return lf.filter(pl.col(column).list.len() > 0).explode(column)


def phenotype_ids(lf: pl.LazyFrame, column: str, prefix: str, id_column: str) -> pl.LazyFrame:
    """One row per `<prefix>:<digits>` id in `column`; rows without one are dropped."""
    return explode_non_empty(
        lf.with_columns(pl.col(column).str.extract_all(f'{prefix}:[0-9]+').alias(id_column)), id_column
    )


def ontology_terms(ontology: pl.LazyFrame, name: str) -> pl.LazyFrame:
    """The ids and terms of one ontology, as `<name>_id` and `<name>_term` in lower case."""
    prefix = name.lower()
    return ontology.filter(pl.col('ontology') == name).select(
        pl.col('phenotype_id').alias(f'{prefix}_id'), pl.col('phenotype_term').alias(f'{prefix}_term')
    )


def gene_mapping(mgi: pl.LazyFrame, mouse_to_human: pl.LazyFrame, hgnc: pl.LazyFrame) -> pl.LazyFrame:
    """MGI gene id to mouse symbol, mouse Ensembl id and human Ensembl id, through HGNC."""
    return (
        mgi
        .select(
            targetInModelMgiId=pl.col('1. MGI accession id'),
            targetInModel=pl.col('3. marker symbol'),
            targetInModelEnsemblId=pl.col('11. Ensembl gene id'),
        )
        .filter(pl.col('targetInModelEnsemblId').is_not_null())
        .join(
            mouse_to_human.select(targetInModelMgiId=pl.col('gene_id'), hgnc_gene_id=pl.col('hgnc_gene_id')),
            on='targetInModelMgiId',
            how='inner',
            maintain_order='left',
        )
        .join(
            hgnc.select(hgnc_gene_id=pl.col('hgnc_id'), targetFromSourceId=pl.col('ensembl_gene_id')),
            on='hgnc_gene_id',
            how='inner',
            maintain_order='left',
        )
        .filter(pl.col('targetFromSourceId').is_not_null())
        .select('targetInModelMgiId', 'targetInModel', 'targetInModelEnsemblId', 'targetFromSourceId')
    )


def literature(mgi_pubmed: pl.LazyFrame, summary: pl.LazyFrame, model_mouse: pl.LazyFrame) -> pl.LazyFrame:
    """Sorted distinct PMIDs per model and MGI gene, from the gene's references for the model's phenotypes."""
    references = mgi_pubmed.with_columns(pl.col('literature', 'targetInModelMgiId').str.split('|'))
    references = explode_non_empty(explode_non_empty(references, 'literature'), 'targetInModelMgiId')
    return (
        summary
        .select(MODEL_ID, 'targetInModelMgiId')
        .unique(maintain_order=True)
        .join(model_mouse, on=MODEL_ID, how='inner', maintain_order='left')
        .join(
            references.select('mp_id', 'literature', 'targetInModelMgiId').unique(maintain_order=True),
            on=['targetInModelMgiId', 'mp_id'],
            how='inner',
            maintain_order='left',
        )
        .group_by(MODEL_ID, 'targetInModelMgiId')
        .agg(pl.col('literature').unique().sort())
    )


def read_impc_csv(path: str, **options: Any) -> pl.LazyFrame:
    """A CSV read as Spark reads it, returned as a LazyFrame; `options` go to `read_spark_csv`."""
    return read_spark_csv(path, **options).lazy()


def read_gene_mapping(source: dict[str, str]) -> pl.LazyFrame:
    """`gene_mapping` of the `mouse_gene_mappings`, `solr_gene_gene` and `hgnc_gene_mappings` sources."""
    return gene_mapping(
        read_impc_csv(source['mouse_gene_mappings'], separator='\t', null_values=['null']),
        read_impc_csv(source['solr_gene_gene']),
        read_impc_csv(source['hgnc_gene_mappings'], separator='\t', null_values=['null']),
    )


def read_mgi_pubmed(path: str) -> pl.LazyFrame:
    """The headerless MGI PubMed references, named by `MGI_PUBMED_COLUMNS`."""
    return read_impc_csv(
        path,
        separator='\t',
        has_header=False,
        new_columns=MGI_PUBMED_COLUMNS,
        null_values=['null'],
    )


def normalise_ontology_id(iri: str) -> str:
    """Turn an ontology IRI into its short id: `.../obo/MP_0000001` becomes `MP:0000001`."""
    if iri.startswith('MP:'):
        return iri
    if '/' not in iri:
        return iri
    last = iri.rsplit('/', maxsplit=1)[-1].split('#', maxsplit=1)[0]
    if last.startswith('MP_'):
        return last.replace('MP_', 'MP:', 1)
    return last


def read_mp_ontology(path: str) -> dict[str, Any]:
    """The MP ontology, OBO graphs JSON."""
    blob, _ = StorageHandle(path).read()
    return json.loads(blob)


def mp_replacements(ontology: dict[str, Any]) -> dict[str, str]:
    """Each obsolete MP term with one replacement, and the term it leads to, following chains."""
    direct: dict[str, str] = {}
    for node in ontology['graphs'][0]['nodes']:
        meta = node.get('meta', {})
        if not meta.get('deprecated'):
            continue
        replaced_by = {
            normalise_ontology_id(p['val']) for p in meta.get('basicPropertyValues', []) if p['pred'] == _REPLACED_BY
        }
        if len(replaced_by) == 1:
            direct[normalise_ontology_id(node['id'])] = replaced_by.pop()

    replacements = {}
    for term, replacement in direct.items():
        seen = {term}
        while replacement in direct and replacement not in seen:
            seen.add(replacement)
            replacement = direct[replacement]
        replacements[term] = replacement
    return replacements


def mp_classes(ontology: dict) -> pl.DataFrame:
    """Map every MP term to each of the direct children of the root that it descends from, itself included."""
    graph = ontology['graphs'][0]

    children: dict[str, set[str]] = {}
    for edge in graph['edges']:
        if edge.get('pred') == 'is_a':
            children.setdefault(normalise_ontology_id(edge['obj']), set()).add(normalise_ontology_id(edge['sub']))

    labels: dict[str, str | None] = {}
    for node in graph['nodes']:
        term = normalise_ontology_id(node['id'])
        if term not in labels or (not labels[term] and node.get('lbl')):
            labels[term] = node.get('lbl', '')

    if MP_ROOT not in labels:
        raise ValueError(f'Could not find root node {MP_ROOT} in ontology')

    rows = []
    for cls in children.get(MP_ROOT, set()) - {MP_ROOT}:
        label = labels.get(cls, cls)
        seen: set[str] = set()
        stack = [cls]
        while stack:
            term = stack.pop()
            if term not in seen:
                seen.add(term)
                stack.extend(children.get(term, ()))
        rows.extend((term, cls, label) for term in seen)

    return pl.DataFrame(
        rows,
        schema={
            'modelPhenotypeId': pl.String,
            'modelPhenotypeClassId': pl.String,
            'modelPhenotypeClassLabel': pl.String,
        },
        orient='row',
    ).sort('modelPhenotypeId', 'modelPhenotypeClassId')


@dataclass(frozen=True)
class MpTerms:
    """The MP terms the IMPC steps publish: the phenotype `classes` of each, and the `replacements` of obsolete ones."""

    classes: pl.DataFrame
    replacements: dict[str, str]

    def replace_obsolete(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        """`lf` with each obsolete `mp_id` replaced. Every input joined on `mp_id` goes through it."""
        return lf.with_columns(pl.col('mp_id').replace(self.replacements))


def read_mp_terms(path: str) -> MpTerms:
    """The MP terms of the ontology JSON."""
    ontology = read_mp_ontology(path)
    return MpTerms(classes=mp_classes(ontology), replacements=mp_replacements(ontology))


def model_mouse_phenotypes(path: str, mp: MpTerms) -> pl.LazyFrame:
    """One row per model and `MP` phenotype id of the mouse model file, as `MODEL_ID` and `mp_id`.

    An obsolete id takes its replacement. An id that then has no phenotype class is dropped and logged, so
    `evidence_impc` and `mouse_phenotype` hold the same terms.
    """
    named = phenotype_ids(read_impc_csv(path), 'model_phenotypes', 'MP', 'mp_id').select(MODEL_ID, 'mp_id')
    phenotypes = (
        mp
        .replace_obsolete(named)
        # a model can name both an obsolete term and its replacement
        .unique(maintain_order=True)
        .collect()
    )
    known = mp.classes.select(mp_id='modelPhenotypeId').unique()
    dropped = phenotypes.join(known, on='mp_id', how='anti')
    terms = dropped['mp_id'].unique().sort()
    summary = f'{dropped.height} phenotypes of the mouse models dropped, {terms.len()} terms not in the MP classes'
    logger.info(f'{summary}, e.g. {", ".join(terms.head(10))}' if terms.len() else summary)
    return phenotypes.join(known, on='mp_id', how='semi', maintain_order='left').lazy()
