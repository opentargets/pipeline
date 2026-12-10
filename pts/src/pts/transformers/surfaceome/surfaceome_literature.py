"""Transformer that stages, for each candidate gene, whether the literature places its protein at the cell surface.

Not part of a release: it runs in the ``surfaceome_staging`` DAG. The candidates are the targets UniProt, HPA
or GO place at the cell surface in the target dataset of a published release; their sentences come from
that release's literature match. Each gene is a record in the store, keyed by its selected sentences, so a
gene whose selection did not change is not sent again, and a changed selection without a new strong
sentence carries the previous answer forward. Every answer, computed or carried, has its quotes checked
against the gene's current sentences before it is published as a write-once snapshot beneath the release
it was read from. A candidate with no selected sentence is not sent and is published as
``insufficient_evidence`` with no claims.
"""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any, Literal

import polars as pl
from loguru import logger
from pydantic import BaseModel, ConfigDict

from pts.schemas.surfaceome import STATUS_SCHEMA
from pts.transformers.clinical_mira.moa.literature import read_parquet_dir
from pts.transformers.clinical_mira.record_store import map_texts, new_run_id, publish_snapshot, read_records, write_run
from pts.transformers.clinical_mira.staging_errors import ComputeTooLarge
from pts.transformers.surfaceome import candidates as cand
from pts.transformers.surfaceome import grounding, staging, storage
from pts.transformers.surfaceome import keywords as kw
from pts.transformers.surfaceome import sentences as st
from pts.transformers.surfaceome.request import literature_count
from pts.transformers.surfaceome.schemas import SurfaceExtraction
from pts.transformers.utils.dataset import scan_dataset

if TYPE_CHECKING:
    from otter.config.model import Config


class SurfaceomeLiteratureSettings(BaseModel):
    """Settings for the surfaceome_literature transformer."""

    model_config = ConfigDict(extra='forbid')

    store_uri: str
    """Root of the record stores, an absolute URI, outside the release directory so a gene seen in an earlier
        release is not sent again."""
    input_release: str
    """The release the literature match and target dataset are read from. Prefixes the run ids, names the
        batch state file and the snapshot directory."""
    model: Literal['claude-haiku-5-5', 'claude-sonnet-5-5', 'claude-opus-5-5'] = 'claude-haiku-5-5'
    """The extraction model. Haiku tests the pipeline and makes the full run; Sonnet and Opus stay possible."""
    effort: Literal['low', 'medium', 'high'] = 'medium'
    """The Claude effort level."""
    target_ids: list[str] | None = None
    """Only these genes, for a test run; every candidate when unset."""
    sample_size: int | None = None
    """Then at most this many genes, chosen by a fixed hash of their id; all when unset."""
    workers: int = 8
    """Match files reduced concurrently by the sentence pass."""
    shard_size: int = 1000
    """Genes per shard. Each shard is written to the store as it finishes."""
    max_attempts: int = 3
    """Attempts per gene, within a run and across runs, before it is left out."""
    max_compute: int | None = None
    """The most genes the run may send to Claude, or None for no limit. More aborts the run before any batch."""
    workspace_id_env: str = 'ANTHROPIC_GOOGLE_CLOUD_WORKSPACE_ID'
    """Name of the environment variable holding the Claude workspace id."""


def _metadata(output: Any, input_release: str, genes: int) -> dict[str, Any]:
    return {
        'kind': output.name,
        'model': output.model,
        'tag': output.tag(),
        'model_revisions': {output.model: output.tag()},
        'input_release': input_release,
        'genes': genes,
    }


def _scratch_digest(target_ids: list[str]) -> str:
    """The first 8 hex of the sha256 of the genes and the selection limits, so a scratch belongs to one set."""
    document = json.dumps(
        {
            'targets': target_ids,
            'keywords': kw.keywords_sha256(),
            'papers_per_category': st.PAPERS_PER_CATEGORY,
            'per_pub': st.PER_PUB,
        },
        sort_keys=True,
    )
    return hashlib.sha256(document.encode('utf-8')).hexdigest()[:8]


def _scope_suffix(settings: SurfaceomeLiteratureSettings, ids: list[str]) -> str:
    """The snapshot path suffix: empty for every candidate, else ``-n<genes>-<sha8 of the ids>``.

    A test run so never takes the write-once snapshot path of the full run.
    """
    if settings.target_ids is None and settings.sample_size is None:
        return ''
    return f'-n{len(ids)}-{hashlib.sha256(json.dumps(ids).encode("utf-8")).hexdigest()[:8]}'


def stage_surfaceome_literature(
    match: str,
    target: str,
    uniprot_slterms: str,
    destination: str,
    settings: SurfaceomeLiteratureSettings,
    config: Config,
    client: Any = None,
) -> dict[str, Any]:
    """Stage each candidate gene's surface answer and publish it as a snapshot.

    Args:
        match: The directory of literature match parquet files of ``input_release``.
        target: The directory of target parquet files of ``input_release``.
        uniprot_slterms: The UniProt location vocabulary TSV of the run that built ``input_release``.
        destination: The directory holding one directory per input release, which receives the snapshot
            ``{input_release}/surfaceome_literature/{tag}``, suffixed for a scoped run (see
            :py:func:`_scope_suffix`): ``data.parquet`` (one row per gene),
            ``claims.parquet`` (every claim, valid or not) and ``genes.parquet`` (every gene sent).
        settings: The validated settings.
        config: The otter config.
        client: The Anthropic client, ``AnthropicGoogleCloud()`` when ``None``.

    Returns:
        dict[str, Any]: Counts of candidates, genes in scope, sentences, requests, carried, computed and
        failed records, genes published, claims kept and dropped, verdicts demoted, and whether a snapshot
        was published.

    Raises:
        ComputeTooLarge: If more genes than ``max_compute`` have no ``ok`` record after carry-forward.
        ComputeAborted: If there are genes to compute, no client is given and the workspace id variable is unset.
    """
    output = staging.surfaceome_output(settings.model, settings.effort)
    tag = output.tag()

    targets = read_parquet_dir(target, cand.TARGET_COLUMNS)
    slterms = scan_dataset(uniprot_slterms, format='tsv', infer_schema=False).collect()
    candidates = cand.candidates(targets, slterms)
    in_scope = staging.scope(candidates, settings.target_ids, settings.sample_size)
    ids = in_scope['targetId'].to_list()
    logger.info(f'{candidates.height} candidate genes, {len(ids)} in scope')

    keywords = kw.load_keywords()
    scratch = config.work_path / staging.NAME / settings.input_release / _scratch_digest(ids)
    sentence_dir = st.sentence_pass(match, ids, keywords, settings.workers, scratch)
    kept = read_parquet_dir(str(sentence_dir), st.ROW_COLUMNS)
    picked = st.select_sentences(kept)
    strong = max(kw.category_weights(keywords).values())
    requests = staging.requests(picked, in_scope, strong)
    logger.info(f'{kept.height} sentences kept, {picked.height} picked, {requests.height} genes with sentences')

    store_uri = f'{settings.store_uri.rstrip("/")}/{staging.NAME}'
    run_id = new_run_id(settings.input_release)
    records = read_records(store_uri, config, pl.String())

    done = set(records.filter((pl.col('status') == 'ok') & (pl.col('model_revision') == tag))['text'].to_list())
    carried_records = staging.carry_forward(requests, records, output, f'{run_id}-carry')
    if carried_records.height:
        write_run(carried_records, store_uri, f'{run_id}-carry', config, pl.String())
    done |= set(carried_records['text'].to_list())

    if settings.max_compute is not None:
        pending = len(set(requests['content_key'].to_list()) - done)
        if pending > settings.max_compute:
            raise ComputeTooLarge(f'{pending} genes to compute, more than max_compute {settings.max_compute}')

    compute = staging.surfaceome_compute(
        requests, output, f'{store_uri}/batches/{settings.input_release}-{tag}.json', scratch, client=client
    )
    mapped = map_texts(
        requests['content_key'],
        compute if client is not None else storage.guarded(compute, settings.workspace_id_env),
        store_uri,
        staging.NAME,
        tag,
        run_id,
        config,
        max_attempts=settings.max_attempts,
        output_dtype=pl.String(),
        allow_failures=True,
        shard_size=settings.shard_size,
    )
    outputs = {key: staging.parse_output(out) for key, out in mapped.frame.select('text', 'output').iter_rows()}

    genes = {row['targetId']: row for row in in_scope.to_dicts()}
    gene_rows, claim_rows, status_rows = [], [], []
    for row in requests.to_dicts():
        sentences = json.loads(row['sentences'])
        found = outputs.get(row['content_key'])
        carried = bool(found and found['carried_from'])
        status_rows.append({
            'targetId': row['targetId'],
            'approvedSymbol': row['approvedSymbol'],
            'sentences': len(sentences),
            'status': 'extracted' if found else 'failed',
            'carried': carried,
        })
        if not found:
            continue
        extraction = SurfaceExtraction.model_validate(found['extraction'])
        claims = grounding.check_claims(row['targetId'], extraction, sentences)
        claim_rows += claims
        gene_rows.append(
            grounding.gene_row(genes[row['targetId']], extraction, claims, literature_count(sentences), carried)
        )

    asked = set(requests['targetId'].to_list())
    unasked = in_scope.filter(~pl.col('targetId').is_in(asked)).sort('targetId').to_dicts()
    for gene in unasked:
        status_rows.append({
            'targetId': gene['targetId'],
            'approvedSymbol': gene['approvedSymbol'],
            'sentences': 0,
            'status': 'no_sentences',
            'carried': False,
        })
        gene_rows.append(grounding.no_sentence_row(gene))

    data = grounding.gene_frame(gene_rows)
    claims_df = grounding.claim_frame(claim_rows)
    uri = f'{destination.rstrip("/")}/{settings.input_release}/{staging.NAME}/{tag}{_scope_suffix(settings, ids)}'
    published = publish_snapshot(data, uri, _metadata(output, settings.input_release, data.height), config)
    if published or not storage.exists(f'{uri}/genes.parquet', config):
        storage.write_parquet(claims_df, f'{uri}/claims.parquet', config)
        storage.write_parquet(pl.DataFrame(status_rows, schema=STATUS_SCHEMA), f'{uri}/genes.parquet', config)

    return {
        'candidates': candidates.height,
        'in_scope': len(ids),
        'sentences': kept.height,
        'requests': requests.height,
        'no_sentences': len(unasked),
        'carried': carried_records.height,
        'computed': mapped.computed,
        'failed': mapped.failed,
        'published_genes': data.height,
        'claims_kept': claims_df.filter(pl.col('valid')).height,
        'claims_dropped': claims_df.filter(~pl.col('valid')).height,
        'demoted': data.filter(pl.col('verdict') != pl.col('modelVerdict')).height,
        'published': published,
    }


def surfaceome_literature(
    source: dict[str, str], destination: dict[str, str], settings: dict[str, Any], config: Config
) -> None:
    """Stage each candidate gene's cell surface answer from the literature of a published release.

    Args:
        source: Keys ``match`` (literature match directory), ``target`` (target directory) and
            ``uniprot_slterms`` (UniProt location vocabulary TSV), all of the input release.
        destination: Key ``surfaceome``, the directory the snapshot is published beneath.
        settings: See :py:class:`SurfaceomeLiteratureSettings`.
        config: The otter config.
    """
    s = SurfaceomeLiteratureSettings.model_validate(settings)
    stats = stage_surfaceome_literature(
        source['match'], source['target'], source['uniprot_slterms'], destination['surfaceome'], s, config
    )
    logger.info(f'surfaceome literature staged: {stats}')
