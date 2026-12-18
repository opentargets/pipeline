"""Release transformer: the cell surface call of each target by source, and the evidence behind each call.

It writes ``target_surface_accessibility``, one row per target and source with data, and
``target_surface_accessibility_evidence``, the rows behind them, as ``interaction`` writes ``interaction`` and
``interaction_evidence``. The sources are:

* uniprot and hpa: every location in the target's ``subcellularLocations``; a location counts as the surface by
  the rules :py:mod:`pts.transformers.surfaceome.candidates` selects candidates with.
* go: every cellular component annotation in the target's ``go``, with its evidence code and reference.
* deliverome: the verdict of the Deliverome accessible surfaceome triage, from its Zenodo release, with the
  deep dive tier where Deliverome made one.
* evidence_extraction: the staged snapshot of the ``surfaceome_staging`` DAG. The release calls no model: pis
  copies the snapshot pinned in ``pis/config.yaml``, and this step checks its tag against the model and effort in
  its settings. Staging reads the target dataset of an earlier release, so a gene id retired since then is dropped.

A source that says nothing about a target has no row for it, so not_surface always means the source locates the
protein somewhere else.
"""

from __future__ import annotations

from typing import Any, Literal

import polars as pl
from loguru import logger
from ot_datamodels.outputs.target_surface_accessibility import REASONS_BY_CALL, TargetSurfaceAccessibility
from ot_datamodels.outputs.target_surface_accessibility_evidence import TargetSurfaceAccessibilityEvidence
from otter.config.model import Config
from pydantic import BaseModel, ConfigDict

from pts.schemas.dataset.conform import conform, without_enums
from pts.task_outputs import writes
from pts.transformers.surfaceome import candidates as cand
from pts.transformers.surfaceome import references as refs
from pts.transformers.surfaceome import staging
from pts.transformers.utils.dataset import scan_dataset, write_dataset

CALL_COLUMNS = list(TargetSurfaceAccessibility.model_fields)
"""The columns of ``target_surface_accessibility``, in order."""
EVIDENCE_COLUMNS = list(TargetSurfaceAccessibilityEvidence.model_fields)
"""The columns of ``target_surface_accessibility_evidence``, in order."""
CALL_OF_VERDICT = {
    'yes': 'surface',
    'contextual': 'contextual',
    'no': 'not_surface',
    'insufficient_evidence': 'unclear',
}
"""The call of each verdict of Deliverome and the evidence extraction."""
DELIVEROME_CONFIDENCE = {'high': 'high', 'medium': 'moderate', 'low': 'low'}
"""Deliverome triage confidence as the dataset's confidence."""
DELIVEROME_RESCUED = ('yes', 'contextual')
"""The verdicts of the PubMed pass that replace an NCBI pass no; the Deliverome catalogue combines the passes so."""


class TargetSurfaceAccessibilitySettings(BaseModel):
    """Settings for the target_surface_accessibility transformer: the model and effort the pinned snapshot is of."""

    model_config = ConfigDict(extra='forbid')

    model: Literal['claude-haiku-5-5', 'claude-sonnet-5-5', 'claude-opus-5-5']
    effort: Literal['low', 'medium', 'high']


def _complete(frame: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
    """``frame`` with each missing column of ``columns`` added as nulls, in that order."""
    return frame.with_columns(pl.lit(None).alias(c) for c in columns if c not in frame.columns).select(columns)


def _concat(frames: list[pl.DataFrame], columns: list[str]) -> pl.DataFrame:
    return pl.concat([_complete(f, columns) for f in frames], how='diagonal_relaxed').select(columns)


def is_generic_membrane(location: pl.Expr) -> pl.Expr:
    """Whether a UniProt location is a membrane with no compartment: its first part, before ``;``, is Membrane."""
    return location.str.split(';').list.first().str.strip_chars().str.to_lowercase() == 'membrane'


def annotation_evidence(
    targets: pl.DataFrame,
    uniprot_slterms: pl.DataFrame,
    go_labels: pl.DataFrame,
    uniprot_evidence: pl.DataFrame | None = None,
    hpa_reliability: pl.DataFrame | None = None,
    terms: dict[str, Any] | None = None,
) -> pl.DataFrame:
    """The uniprot, hpa and go evidence rows: every location and cellular component annotation, surface or not.

    A UniProt location has one row per evidence UniProt gives it (an ECO code and its source), one row when it
    gives none; an HPA main or additional location carries its reliability.

    Args:
        targets: The target dataset, at least ``id``, ``proteinIds``, ``subcellularLocations`` and ``go``.
        uniprot_slterms: The UniProt location vocabulary.
        go_labels: The go dataset, at least ``id`` and ``label``; a term it lacks keeps its id as the location.
        uniprot_evidence: :py:func:`references.uniprot_location_evidence`; none added when ``None``.
        hpa_reliability: :py:func:`references.hpa_reliability`; none added when ``None``.
        terms: The surface terms, :py:func:`candidates.load_surface_terms` when ``None``.
    """
    terms = terms or cand.load_surface_terms()
    targets = without_enums(targets.select('id', 'proteinIds', 'subcellularLocations', 'go'))
    if uniprot_evidence is None:
        uniprot_evidence = pl.DataFrame(schema=refs.UNIPROT_EVIDENCE_SCHEMA)
    if hpa_reliability is None:
        hpa_reliability = pl.DataFrame(
            schema=dict.fromkeys(['targetId', 'locationSource', 'location', 'reliability'], pl.String)
        )
    accessions = (
        targets
        .select(targetId='id', protein='proteinIds')
        .explode('protein', empty_as_null=False, keep_nulls=False)
        .unnest('protein')
        # the target step labels every accession of some current entries uniprot_obsolete, so take them all
        .filter(pl.col('source').str.starts_with('uniprot'))
        .select('targetId', uniprotId='id')
        .unique()
    )
    by_target = (
        uniprot_evidence
        .join(accessions, on='uniprotId')
        .select('targetId', 'isoform', 'locationKey', evidenceCode='evidenceCode', reference='reference')
        .unique()
    )
    sl_terms = sorted({t for root in terms['uniprot_roots'] for t in cand.surface_sl_terms(uniprot_slterms, root)})
    source = pl.col('source')
    locations = (
        targets
        .select(targetId='id', loc='subcellularLocations')
        .explode('loc', empty_as_null=False, keep_nulls=False)
        .unnest('loc')
        .filter((source == 'uniprot') | source.str.starts_with('HPA'))
        .select(
            'targetId',
            datasourceId=pl.when(source == 'uniprot').then(pl.lit('uniprot')).otherwise(pl.lit('hpa')),
            atSurface=(
                pl.col('termSL').is_in(sl_terms) & ((source == 'uniprot') | source.is_in(terms['hpa_sources']))
            ).fill_null(False),
            location='location',
            locationId='termSL',
            locationSource='source',
            isoform='targetModifier',
        )
        .with_columns(locationKey=refs.location_key(pl.col('location')))
    )
    uniprot = locations.filter(pl.col('datasourceId') == 'uniprot').join(
        by_target, on=['targetId', 'isoform', 'locationKey'], how='left', nulls_equal=True
    )
    hpa = locations.filter(pl.col('datasourceId') == 'hpa').join(
        hpa_reliability, on=['targetId', 'locationSource', 'location'], how='left'
    )
    locations = pl.concat([uniprot, hpa], how='diagonal_relaxed').drop('locationKey')
    go = (
        targets
        .select(targetId='id', annotation='go')
        .explode('annotation', empty_as_null=False, keep_nulls=False)
        .unnest('annotation')
        .filter(pl.col('aspect') == 'C')
        .join(go_labels.select('id', 'label'), on='id', how='left')
        .select(
            'targetId',
            datasourceId=pl.lit('go'),
            atSurface=pl.col('id').is_in(list(terms['go_terms'])),
            location=pl.coalesce('label', 'id'),
            locationId='id',
            isoform=pl.when(pl.col('geneProduct').str.contains(cand.UNIPROT_ISOFORM)).then(pl.col('geneProduct')),
            evidenceCode='evidence',
            reference='source',
        )
    )
    return (
        _concat([locations, go], EVIDENCE_COLUMNS)
        .unique()
        .sort(
            'targetId',
            'datasourceId',
            'atSurface',
            'locationId',
            'location',
            'isoform',
            'reference',
            nulls_last=False,
            descending=[False, False, True, False, False, False, False],
        )
    )


def annotation_calls(evidence: pl.DataFrame) -> pl.DataFrame:
    """The uniprot, hpa and go rows of ``target_surface_accessibility`` from their evidence rows.

    surface when any location is at the surface, for HPA a main one; unclear when none is but, for UniProt, one is
    a membrane with no compartment or, for HPA, an additional location is at the surface; otherwise not_surface.
    """
    additional = pl.col('locationSource') == 'HPA_additional'
    generic = ((pl.col('datasourceId') == 'uniprot') & is_generic_membrane(pl.col('location'))) | (
        pl.col('atSurface') & additional
    )
    return (
        evidence
        .filter(pl.col('datasourceId').is_in(('uniprot', 'hpa', 'go')))
        .group_by('targetId', 'datasourceId')
        .agg(
            surface=(pl.col('atSurface') & ~additional.fill_null(False)).any(),
            generic=generic.fill_null(False).any(),
            evidenceCount=pl.len(),
        )
        .with_columns(
            call=pl
            .when('surface')
            .then(pl.lit('surface'))
            .when('generic')
            .then(pl.lit('unclear'))
            .otherwise(pl.lit('not_surface')),
            restrictions=pl.lit([], pl.List(pl.Null)),
            risks=pl.lit([], pl.List(pl.Null)),
        )
    )


def deliverome_rows(triage: pl.DataFrame, tiers: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The deliverome calls and evidence rows, one each per gene.

    A gene's verdict is its NCBI pass verdict, unless that is no and a PubMed pass says yes or contextual, as the
    Deliverome catalogue combines them. A gene without an Ensembl gene is dropped, and a reason that does not fit
    the call (a triage answer Deliverome logged as a schema error) is dropped.

    Args:
        triage: ``triage-runs-genome-with-reasoning.tsv``, read as strings.
        tiers: ``deep-dive-preset-membership.tsv``, read as strings.
    """
    answer = ['ensembl_gene', 'predicted_verdict', 'predicted_reason', 'predicted_confidence', 'verdict_reasoning']
    passes = triage.filter(pl.col('predicted_verdict') != '')
    ncbi = passes.filter(pl.col('triage_pass') == 'ncbi').select('hgnc_id', *answer)
    pubmed = (
        passes
        .filter(pl.col('triage_pass') == 'pubmed')
        .sort(pl.col('predicted_verdict').is_in(DELIVEROME_RESCUED), descending=True, maintain_order=True)
        .unique('hgnc_id', keep='first', maintain_order=True)
        .select('hgnc_id', *answer[1:])
    )
    rescued = (pl.col('predicted_verdict') == 'no') & pl.col('predicted_verdict_pubmed').is_in(DELIVEROME_RESCUED)
    genes = ncbi.join(pubmed, on='hgnc_id', how='left', suffix='_pubmed').select(
        'hgnc_id',
        targetId='ensembl_gene',
        triagePass=pl.when(rescued).then(pl.lit('pubmed')).otherwise(pl.lit('ncbi')),
        **{c: pl.when(rescued).then(pl.col(f'{c}_pubmed')).otherwise(pl.col(c)) for c in answer[1:]},
    )
    if unmapped := genes.filter(pl.col('targetId') == '').height:
        logger.warning(f'{unmapped} Deliverome genes have no Ensembl gene and are dropped')
    genes = genes.filter(pl.col('targetId') != '')
    if (duplicated := genes.filter(pl.col('targetId').is_duplicated())).height:
        raise ValueError(f'Deliverome gives more than one gene for {duplicated["targetId"].unique().sort().to_list()}')
    call = pl.col('predicted_verdict').replace_strict(CALL_OF_VERDICT)
    fits = pl.lit(False)
    for name, reasons in REASONS_BY_CALL.items():
        fits = fits | ((call == name) & pl.col('predicted_reason').is_in(reasons))
    if unfit := genes.filter(~fits).height:
        logger.warning(f'{unfit} Deliverome reasons do not fit their verdict and are dropped')
    genes = genes.join(
        tiers.select('hgnc_id', tier='deep_dive_tier', evidenceGrade='evidence_grade'), on='hgnc_id', how='left'
    )
    calls = genes.select(
        'targetId',
        datasourceId=pl.lit('deliverome'),
        call=call,
        reason=pl.when(fits).then(pl.col('predicted_reason')),
        confidence=pl.col('predicted_confidence').replace_strict(DELIVEROME_CONFIDENCE),
        restrictions=pl.lit([], pl.List(pl.Null)),
        risks=pl.lit([], pl.List(pl.Null)),
        tier='tier',
        evidenceGrade='evidenceGrade',
        evidenceCount=pl.lit(1, pl.Int32),
    )
    evidence = genes.select(
        'targetId', datasourceId=pl.lit('deliverome'), text='verdict_reasoning', triagePass='triagePass'
    )
    return calls, evidence


def extraction_rows(snapshot: pl.DataFrame, claims: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The evidence_extraction calls and evidence rows: targets that had sentences, and the sentences claimed.

    Args:
        snapshot: The snapshot's ``data.parquet``.
        claims: The snapshot's ``claims.parquet``; only its valid claims are published.
    """
    read = snapshot.filter(pl.col('sentences') > 0)
    calls = read.select(
        'targetId',
        datasourceId=pl.lit('evidence_extraction'),
        call=pl.col('verdict').cast(pl.String).replace_strict(CALL_OF_VERDICT),
        reason='reason',
        confidence='confidence',
        topology='topology',
        restrictions='restrictions',
        risks='risks',
        sentences=pl.col('sentences').cast(pl.Int32),
        evidenceCount=pl.col('claims').list.len().cast(pl.Int32),
    )
    evidence = (
        claims
        .filter('valid')
        .join(read.select('targetId'), on='targetId', how='semi')
        .sort('targetId', 'claimIdx')
        .select(
            'targetId',
            datasourceId=pl.lit('evidence_extraction'),
            text='sentence',
            pmid='pmid',
            pmcid='pmcid',
            section='section',
            year='year',
            claimType='claimType',
            direction='direction',
            evidenceType='evidenceType',
        )
    )
    return calls, evidence


def release_rows(
    targets: pl.DataFrame,
    uniprot_slterms: pl.DataFrame,
    go_labels: pl.DataFrame,
    deliverome: tuple[pl.DataFrame, pl.DataFrame],
    snapshot: pl.DataFrame,
    claims: pl.DataFrame,
    uniprot_evidence: pl.DataFrame | None = None,
    hpa_reliability: pl.DataFrame | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Both datasets: the calls of every source, and the evidence behind them, for the targets in ``targets``.

    Args:
        targets: The release's target dataset.
        uniprot_slterms: The UniProt location vocabulary.
        go_labels: The release's go dataset.
        deliverome: The Deliverome triage and deep dive tier tables, read as strings.
        snapshot: The evidence extraction snapshot's ``data.parquet``.
        claims: The evidence extraction snapshot's ``claims.parquet``.
        uniprot_evidence: :py:func:`references.uniprot_location_evidence` of the release's UniProt file.
        hpa_reliability: :py:func:`references.hpa_reliability` of the release's HPA subcellular location file.
    """
    annotations = annotation_evidence(targets, uniprot_slterms, go_labels, uniprot_evidence, hpa_reliability)
    deliverome_calls, deliverome_evidence = deliverome_rows(*deliverome)
    extraction_calls, extraction_evidence = extraction_rows(snapshot, claims)
    ids = targets.select(targetId='id')
    for name, frame in (('Deliverome', deliverome_calls), ('evidence extraction', extraction_calls)):
        if dropped := frame.join(ids, on='targetId', how='anti').height:
            logger.warning(f'{dropped} targets of the {name} are not in the target dataset and are dropped')
    calls = (
        _concat([annotation_calls(annotations), deliverome_calls, extraction_calls], CALL_COLUMNS)
        .join(ids, on='targetId', how='semi')
        .with_columns(pl.col('evidenceCount').cast(pl.Int32))
        .sort('targetId', 'datasourceId')
    )
    evidence = (
        _concat([annotations, deliverome_evidence, extraction_evidence], EVIDENCE_COLUMNS)
        .join(calls.select('targetId', 'datasourceId'), on=['targetId', 'datasourceId'], how='semi')
        .with_columns(pl.col('year').cast(pl.Int32))
    )
    return calls, evidence


@writes(
    target_surface_accessibility=TargetSurfaceAccessibility,
    target_surface_accessibility_evidence=TargetSurfaceAccessibilityEvidence,
)
def target_surface_accessibility(
    source: dict[str, str],
    destination: dict[str, str],
    settings: dict[str, Any],
    config: Config | None,
) -> None:
    """Write the cell surface calls of the release's targets by source, and their evidence.

    Args:
        source: ``target`` and ``go``, the release's datasets; ``uniprot_slterms``, the UniProt location
            vocabulary TSV; ``deliverome_triage`` and ``deliverome_tiers``, the Deliverome triage and deep dive
            preset membership TSVs; ``surfaceome``, the copied snapshot directory (``data.parquet`` and
            ``metadata.json``), and ``surfaceome_claims``, its ``claims.parquet``; ``uniprot`` and ``hpa``, the
            UniProt flat file and HPA subcellular location zip the target step reads.
        destination: Paths keyed by ``target_surface_accessibility`` and ``target_surface_accessibility_evidence``.
        settings: See :py:class:`TargetSurfaceAccessibilitySettings`.
        config: Unused.
    """
    s = TargetSurfaceAccessibilitySettings.model_validate(settings)
    snapshot = staging.surfaceome_output(s.model, s.effort).read(str(source['surfaceome']))
    claims = scan_dataset(source['surfaceome_claims']).collect()
    targets = scan_dataset(source['target']).select('id', 'proteinIds', 'subcellularLocations', 'go').collect()
    go_labels = scan_dataset(source['go']).select('id', 'label').collect()

    def tsv(key: str) -> pl.DataFrame:
        return scan_dataset(source[key], format='tsv', infer_schema=False).collect()

    calls, evidence = release_rows(
        targets,
        tsv('uniprot_slterms'),
        go_labels,
        (tsv('deliverome_triage'), tsv('deliverome_tiers')),
        snapshot,
        claims,
        refs.read_uniprot_location_evidence(source['uniprot']),
        refs.hpa_reliability(refs.read_hpa(source['hpa'])),
    )
    logger.info(f'writing {calls.height} surface calls and {evidence.height} evidence rows')
    write_dataset(conform(calls, TargetSurfaceAccessibility), destination['target_surface_accessibility'])
    write_dataset(
        conform(evidence, TargetSurfaceAccessibilityEvidence), destination['target_surface_accessibility_evidence']
    )
