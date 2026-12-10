"""The L2G effector gene list: trusted disease-target pairs that label the training set.

Ported from gentropy `EffectorGeneListStep` (v4.0.0-rc.3). The list is the distinct
`(diseaseId, targetId)` pairs of four sources, each optional:

1. rare-variant evidence with `score` at least `rare_variant_score_threshold`;
2. clinical precedence evidence at a stage in `approved_clinical_phases`;
3. the legacy OTG gold standard curation at a confidence in `gold_standard_confidence`;
4. the PEG lists of the public PEGASUS studies of the PEG Data Registry: every gene of a study's
   PEG list, the genes its authors prioritised, for the study's MONDO disease.
"""

from collections.abc import Sequence
from typing import Any

import polars as pl
from loguru import logger
from otter.config.model import Config

from pts.schemas.dataset.conform import without_enums
from pts.schemas.l2g import effector_gene_list_schema, otg_gold_standard_schema, pegasus_study_schema
from pts.transformers.utils.dataset import scan_dataset, write_dataset
from pts.transformers.utils.lists import explode

RARE_VARIANT_SCORE_THRESHOLD = 0.75
"""Default minimum rare-variant evidence score, as in gentropy."""

APPROVED_CLINICAL_PHASES = ('PHASE_4', 'APPROVAL', 'PHASE_3', 'PREAPPROVAL')
"""Default clinical stages kept from the clinical precedence evidence, as in gentropy."""

GOLD_STANDARD_CONFIDENCE = ('High', 'Medium')
"""Default confidence levels kept from the legacy OTG gold standard curation, as in gentropy."""


def _names(value: str | Sequence[str]) -> list[str]:
    """A list of names; a single name is a list of one, not a list of characters."""
    return [value] if isinstance(value, str) else list(value)


def rare_variant_pairs(evidence: pl.LazyFrame, threshold: float) -> pl.LazyFrame:
    """The pairs of one rare-variant evidence dataset with `score` at least `threshold`."""
    return evidence.filter(pl.col('score') >= threshold).select('diseaseId', 'targetId')


def clinical_pairs(evidence: pl.LazyFrame, phases: str | Sequence[str]) -> pl.LazyFrame:
    """The pairs of the clinical precedence evidence at one of the `phases`."""
    return (
        without_enums(evidence.select('diseaseId', 'targetId', 'clinicalStage'))
        .filter(pl.col('clinicalStage').is_in(_names(phases)))
        .select('diseaseId', 'targetId')
    )


def gold_standard_pairs(curation: pl.LazyFrame, confidence: str | Sequence[str]) -> pl.LazyFrame:
    """The pairs of the legacy gold standard at one of the `confidence` levels, one per curated disease."""
    pairs = curation.filter(
        pl.col('gold_standard_info').struct.field('highest_confidence').is_in(_names(confidence))
    ).select(
        pl.col('trait_info').struct.field('ontology').alias('diseaseId'),
        pl.col('gold_standard_info').struct.field('gene_id').alias('targetId'),
    )
    return explode(pairs, 'diseaseId').select('diseaseId', 'targetId')


def pegasus_pairs(path: str) -> pl.LazyFrame | None:
    """The pairs of the PEG lists of the PEGASUS studies saved under `path`, or None without one.

    A study needs a `mondo_id` and both a PEG list and a PEG matrix; others are skipped. The PEG
    list names genes by symbol only, so each row takes the `GeneID` of the matrix row with the same
    `PrimaryVariantID` and `GeneSymbol`, both mandatory columns of the PEGASUS standard.
    """
    studies = scan_dataset(f'{path}/studies.jsonl', format='ndjson', schema=pegasus_study_schema).collect()
    pairs: list[pl.LazyFrame] = []
    for accession, metadata, files in studies.iter_rows():
        mondo_id = (metadata or {}).get('mondo_id')
        file_types = {f['file_type'] for f in files or []}
        if not mondo_id or not {'peg_list', 'peg_matrix'} <= file_types:
            logger.warning(f'skipping PEGASUS study {accession}: no mondo_id, PEG list or PEG matrix')
            continue
        keys = ['PrimaryVariantID', 'GeneSymbol']
        peg_list = scan_dataset(f'{path}/{accession}/peg_list.tsv', format='tsv', infer_schema=False)
        matrix = scan_dataset(f'{path}/{accession}/peg_matrix.tsv', format='tsv', infer_schema=False)
        genes = peg_list.select(keys).join(matrix.select(*keys, 'GeneID').unique(), on=keys, how='left').collect()
        if missing := genes['GeneID'].null_count():
            logger.warning(f'PEGASUS study {accession}: {missing} PEG list rows have no PEG matrix row, skipped')
        pairs.append(
            genes
            .lazy()
            .drop_nulls('GeneID')
            .select(
                pl.lit(mondo_id.strip().replace(':', '_')).alias('diseaseId'),
                # drop a version suffix: ENSG00000004487.11
                pl.col('GeneID').str.strip_chars().str.replace(r'\.\d+$', '').alias('targetId'),
            )
        )
    logger.info(f'PEGASUS: {len(pairs)} of {studies.height} studies used')
    return pl.concat(pairs) if pairs else None


def build(sources: Sequence[pl.LazyFrame]) -> pl.LazyFrame:
    """The distinct pairs of all `sources`, sorted.

    Raises:
        ValueError: if there is no source.
    """
    if not sources:
        msg = (
            'the effector gene list needs at least one of rare_variant_evidence, clinical_precedence, '
            'gold_standard, pegasus'
        )
        raise ValueError(msg)
    return pl.concat(sources).unique().sort('diseaseId', 'targetId').cast(effector_gene_list_schema)


def effector_gene_list(
    source: dict[str, Any],
    destination: str,
    settings: dict[str, Any],
    config: Config,
) -> None:
    """Build the effector gene list from the sources given and write it.

    Args:
        source: any of `rare_variant_evidence` (a list of evidence datasets), `clinical_precedence`,
            `gold_standard` (the OTG curation, JSON lines) and `pegasus` (the folder pis `pegasus`
            fetches).
        destination: the effector gene list.
        settings: all optional: `rare_variant_score_threshold` (default `RARE_VARIANT_SCORE_THRESHOLD`),
            `approved_clinical_phases` (default `APPROVED_CLINICAL_PHASES`) and `gold_standard_confidence`
            (default `GOLD_STANDARD_CONFIDENCE`).
        config: otter config; unused, accepted for interface compatibility.
    """
    sources: list[pl.LazyFrame] = []
    if paths := source.get('rare_variant_evidence'):
        threshold = float(settings.get('rare_variant_score_threshold', RARE_VARIANT_SCORE_THRESHOLD))
        sources += [rare_variant_pairs(scan_dataset(path), threshold) for path in paths]
    if path := source.get('clinical_precedence'):
        phases = settings.get('approved_clinical_phases', APPROVED_CLINICAL_PHASES)
        sources.append(clinical_pairs(scan_dataset(path), phases))
    if path := source.get('gold_standard'):
        confidence = settings.get('gold_standard_confidence', GOLD_STANDARD_CONFIDENCE)
        curation = scan_dataset(path, format='ndjson', schema=otg_gold_standard_schema)
        sources.append(gold_standard_pairs(curation, confidence))
    if (path := source.get('pegasus')) and (pairs := pegasus_pairs(path)) is not None:
        sources.append(pairs)

    pairs = build(sources).collect()
    logger.info(f'effector gene list: {pairs.height} pairs')
    write_dataset(pairs, destination)
