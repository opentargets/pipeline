"""Transformer that stages, for each candidate gene, whether the literature places its protein at the cell surface.

Not part of a release: it runs in the ``surfaceome_staging`` DAG. The candidates are the targets UniProt, HPA
or GO place at the cell surface in the target dataset of a published release; their sentences come from
that release's literature match. Each gene is a record in the store, keyed by its selected sentences, so a
gene whose selection did not change is not sent again, and a changed selection without a new strong
sentence carries the previous answer forward. Every answer, computed or carried, has its cited sentences checked
against the gene's current sentences before it is published as a write-once snapshot beneath the release
it was read from. A candidate with no selected sentence is not sent and is published as
``insufficient_evidence`` with no claims.

With ``triage`` on, every protein-coding gene no database places at the surface is first triaged from its
target record alone (``triage``); those answered ``yes`` or ``contextual`` join the candidates. The triage
answers are written beside the snapshot as ``triage.parquet`` and never published in a release.

A gene the extraction model still refuses after ``max_attempts`` is asked once more on ``fallback_model``. With
``recheck_model`` set, every answer whose confidence is in ``recheck_confidence`` is asked again on that model,
whose answer replaces it; ``genes.parquet`` names the model that answered each gene. With ``knowledge`` on,
every gene with no sentence gets an answer from its target record alone, as the triage gives (a triage gene
keeps its triage answer), written beside the snapshot as ``knowledge.parquet`` and never published.

The triage, knowledge and judge answers are cached in the store (``caches/``), as the extraction records are,
so a new run sends only what changed. What each run paid, from the token usage of the answers it received, is
logged, returned and written to ``costs/<run id>.json`` in the store.

With ``judge`` on, every answer still ``contextual`` with reason ``dual_localization`` after the sentence check
and the post-check rules goes to a second model (``outward_judge``); one it finds with no outward pool shown
becomes ``insufficient_evidence``. Its answers are written beside the snapshot as ``judge.parquet``.
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Literal

import polars as pl
from loguru import logger
from pydantic import BaseModel, ConfigDict

from pts.schemas.surfaceome import STATUS_SCHEMA
from pts.transformers.clinical_mira.moa.literature import read_parquet_dir
from pts.transformers.clinical_mira.record_store import (
    ComputeAborted,
    map_texts,
    new_run_id,
    publish_snapshot,
    read_records,
    write_run,
)
from pts.transformers.clinical_mira.staging_errors import ComputeTooLarge
from pts.transformers.surfaceome import candidates as cand
from pts.transformers.surfaceome import cost, grounding, staging, storage
from pts.transformers.surfaceome import keywords as kw
from pts.transformers.surfaceome import outward_judge as oj
from pts.transformers.surfaceome import sentences as st
from pts.transformers.surfaceome import triage as tr
from pts.transformers.surfaceome.request import literature_count
from pts.transformers.surfaceome.schemas import SurfaceExtraction, ruleset_sha256
from pts.transformers.utils.dataset import scan_dataset

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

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
    triage: bool = False
    """Triage the protein-coding genes no database places at the surface, and read those that pass."""
    triage_model: Literal['claude-haiku-5-5', 'claude-sonnet-5-5', 'claude-opus-5-5'] = 'claude-haiku-5-5'
    """The triage model."""
    triage_effort: Literal['low', 'medium', 'high'] = 'medium'
    """The triage effort level."""
    max_triage: int | None = None
    """The most genes the run may triage, or None for no limit. More aborts the run before any batch."""
    judge: bool = False
    """Judge the ``contextual`` answers with reason ``dual_localization`` left after the post-check rules."""
    judge_model: Literal['claude-haiku-5-5', 'claude-sonnet-5-5', 'claude-opus-5-5'] = 'claude-opus-5-5'
    """The judge model."""
    judge_effort: Literal['low', 'medium', 'high'] = 'medium'
    """The judge effort level."""
    max_judge: int | None = None
    """The most genes the run may judge, or None for no limit. More aborts the run before any batch."""
    fallback_model: Literal['claude-sonnet-5-5', 'claude-opus-5-5', 'claude-opus-4-8'] | None = None
    """Genes the extraction model leaves unanswered after ``max_attempts`` (mostly refusals) are asked on this
        model; none when unset."""
    recheck_model: Literal['claude-sonnet-5-5', 'claude-opus-5-5'] | None = None
    """Answers whose confidence is in ``recheck_confidence`` are asked again on this model, whose answer replaces
        them; none when unset."""
    recheck_confidence: list[Literal['low', 'moderate', 'high']] = ['low']
    """The confidences ``recheck_model`` re-asks."""
    max_recheck: int | None = None
    """The most genes the run may re-ask, or None for no limit. More aborts the run before the recheck batch."""
    knowledge: bool = False
    """Answer each gene with no sentence from its target record alone, beside the snapshot, never published."""
    workspace_id_env: str = 'ANTHROPIC_GOOGLE_CLOUD_WORKSPACE_ID'
    """Name of the environment variable holding the Claude workspace id."""


def _metadata(output: Any, settings: SurfaceomeLiteratureSettings, genes: int) -> dict[str, Any]:
    triage = (
        {'model': settings.triage_model, 'effort': settings.triage_effort, 'ruleset': _triage_ruleset()}
        if settings.triage
        else None
    )
    judge = (
        {'model': settings.judge_model, 'effort': settings.judge_effort, 'ruleset': ruleset_sha256('outward')[:8]}
        if settings.judge
        else None
    )
    return {
        'kind': output.name,
        'model': output.model,
        'tag': output.tag(),
        'model_revisions': {output.model: output.tag()},
        'input_release': settings.input_release,
        'genes': genes,
        'triage': triage,
        'judge': judge,
        **_extras(settings),
    }


def _extras(settings: SurfaceomeLiteratureSettings) -> dict[str, Any]:
    """The metadata of the fallback, recheck and knowledge settings, only those that are on.

    Left out when off, so a snapshot without them keeps the metadata it was published with.
    """
    extras: dict[str, Any] = {}
    if settings.fallback_model:
        extras['fallback'] = {'model': settings.fallback_model}
    if settings.recheck_model:
        extras['recheck'] = {'model': settings.recheck_model, 'confidence': sorted(settings.recheck_confidence)}
    if settings.knowledge:
        extras['knowledge'] = {
            'model': settings.triage_model,
            'effort': settings.triage_effort,
            'ruleset': ruleset_sha256('knowledge')[:8],
        }
    return extras


def _variant_suffix(settings: SurfaceomeLiteratureSettings, metadata: dict[str, Any]) -> str:
    """The snapshot path suffix of the fallback, recheck and knowledge settings; empty when none is on.

    It is ``-x`` and the first 8 hex of the triage, judge, fallback, recheck and knowledge metadata.

    The tag names only the extraction model and request, so a run that also changes these would otherwise
    take the write-once path of a snapshot published without them.
    """
    if not _extras(settings):
        return ''
    keys = ('triage', 'judge', 'fallback', 'recheck', 'knowledge')
    document = json.dumps({k: metadata.get(k) for k in keys}, sort_keys=True)
    return f'-x{hashlib.sha256(document.encode("utf-8")).hexdigest()[:8]}'


@contextmanager
def _cached_batches(
    kind: str, store_uri: str, scratch: Path, config: Config, costs: dict[str, float], model: str
) -> Generator[None]:
    """One cached batch run, which adds what its answers cost to ``costs[kind]``.

    The store's cache ``caches/<kind>_cache.jsonl`` is pulled before and pushed after.
    """
    path = scratch / f'{kind}_cache.jsonl'
    uri = f'{store_uri}/caches/{kind}_cache.jsonl'
    storage.pull_cache(uri, path, config)
    mark = cost.lines(path)
    try:
        yield
    finally:
        costs[kind] = costs.get(kind, 0.0) + cost.dollars(cost.usage_since(path, mark), model)
        storage.push_cache(path, uri, config)


def _triage_ruleset() -> str:
    """The first 8 hex of the triage prompt and schema digest."""
    return ruleset_sha256('triage')[:8]


def _universe(targets: pl.DataFrame, slterms: pl.DataFrame, settings: SurfaceomeLiteratureSettings) -> pl.DataFrame:
    """The database candidates, and with ``triage`` also every protein-coding target (``sources`` null)."""
    if not settings.triage:
        return cand.candidates(targets, slterms)
    coding = targets.filter(pl.col('biotype') == 'protein_coding')['id'].to_list()
    every = cand.candidates(targets, slterms, all_targets=True)
    return every.filter(pl.col('sources').is_not_null() | pl.col('targetId').is_in(coding))


def _triage(
    scoped: pl.DataFrame,
    targets: pl.DataFrame,
    settings: SurfaceomeLiteratureSettings,
    store_uri: str,
    scratch: Path,
    client: Any,
    config: Config,
    costs: dict[str, float],
) -> pl.DataFrame | None:
    """Triage the scoped genes no database places at the surface; None when ``triage`` is off.

    Raises:
        ComputeTooLarge: If more genes than ``max_triage`` are to be triaged.
        ComputeAborted: If genes are to be triaged, no client is given and the workspace id variable is unset.
    """
    if not settings.triage:
        return None
    genes = tr.pool(scoped, targets)
    if settings.max_triage is not None and genes.height > settings.max_triage:
        raise ComputeTooLarge(f'{genes.height} genes to triage, more than max_triage {settings.max_triage}')
    if genes.height and client is None and not os.environ.get(settings.workspace_id_env):
        msg = f'{settings.workspace_id_env} is not set, so {genes.height} genes cannot be triaged'
        raise ComputeAborted(msg)
    state = f'{store_uri}/batches/{settings.input_release}-triage-{settings.triage_model}-{_triage_ruleset()}.json'
    with _cached_batches('triage', store_uri, scratch, config, costs, settings.triage_model):
        return tr.run_triage(
            genes,
            model=settings.triage_model,
            effort=settings.triage_effort,
            scratch=scratch,
            state_uri=state,
            client=client,
        )


def _knowledge(
    unasked: pl.DataFrame,
    triaged: pl.DataFrame | None,
    targets: pl.DataFrame,
    settings: SurfaceomeLiteratureSettings,
    store_uri: str,
    scratch: Path,
    client: Any,
    config: Config,
    costs: dict[str, float],
) -> pl.DataFrame | None:
    """An answer from the target record alone for each gene with no sentence; None when ``knowledge`` is off.

    A gene the triage added keeps its triage answer (``source`` ``triage``); a database candidate is asked
    with the ``knowledge`` prompt (``source`` ``knowledge``).

    Raises:
        ComputeAborted: If genes are to be asked, no client is given and the workspace id variable is unset.
    """
    if not settings.knowledge:
        return None
    ids = unasked['targetId'].to_list()
    known = (
        triaged.filter(pl.col('targetId').is_in(ids)).with_columns(source=pl.lit('triage'))
        if triaged is not None
        else pl.DataFrame(schema={**tr.TRIAGE_SCHEMA, 'source': pl.String})
    )
    asked = tr.with_names(unasked.filter(~pl.col('targetId').is_in(known['targetId'].to_list())), targets)
    if asked.height and client is None and not os.environ.get(settings.workspace_id_env):
        msg = f'{settings.workspace_id_env} is not set, so {asked.height} genes cannot be asked'
        raise ComputeAborted(msg)
    ruleset = ruleset_sha256('knowledge')[:8]
    state = f'{store_uri}/batches/{settings.input_release}-knowledge-{settings.triage_model}-{ruleset}.json'
    if asked.height:
        with _cached_batches('knowledge', store_uri, scratch, config, costs, settings.triage_model):
            answered = tr.run_triage(
                asked,
                model=settings.triage_model,
                effort=settings.triage_effort,
                scratch=scratch,
                state_uri=state,
                client=client,
                prompt='knowledge',
            ).with_columns(source=pl.lit('knowledge'))
    else:
        answered = known.clear()
    return pl.concat([known, answered]).sort('targetId')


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


def _judge(
    rows: list[dict[str, Any]],
    inputs: dict[str, tuple[str, SurfaceExtraction]],
    settings: SurfaceomeLiteratureSettings,
    store_uri: str,
    scratch: Path,
    client: Any,
    config: Config,
    costs: dict[str, float],
) -> pl.DataFrame | None:
    """Judge the rows :py:func:`outward_judge.judged` picks; None when ``judge`` is off.

    Raises:
        ComputeTooLarge: If more genes than ``max_judge`` are to be judged.
        ComputeAborted: If genes are to be judged, no client is given and the workspace id variable is unset.
    """
    if not settings.judge:
        return None
    asked = [(row, *inputs[row['targetId']]) for row in rows if oj.judged(row)]
    if settings.max_judge is not None and len(asked) > settings.max_judge:
        raise ComputeTooLarge(f'{len(asked)} genes to judge, more than max_judge {settings.max_judge}')
    if asked and client is None and not os.environ.get(settings.workspace_id_env):
        msg = f'{settings.workspace_id_env} is not set, so {len(asked)} genes cannot be judged'
        raise ComputeAborted(msg)
    ruleset = ruleset_sha256('outward')[:8]
    with _cached_batches('outward', store_uri, scratch, config, costs, settings.judge_model):
        return oj.run_judge(
            asked,
            model=settings.judge_model,
            effort=settings.judge_effort,
            scratch=scratch,
            state_uri=f'{store_uri}/batches/{settings.input_release}-judge-{settings.judge_model}-{ruleset}.json',
            client=client,
        )


def _ask_again(
    requests: pl.DataFrame,
    keys: list[str],
    model: str,
    kind: str,
    settings: SurfaceomeLiteratureSettings,
    store_uri: str,
    scratch: Path,
    run_id: str,
    config: Config,
    client: Any,
    costs: dict[str, float],
) -> dict[str, dict[str, Any]]:
    """The answers of ``model`` to the extraction requests ``keys`` (content keys), stored as its own records.

    A key keeps its record across runs, as the extraction model's do, so a gene is asked again only when its
    sentences change. Unanswered keys are left out.
    """
    if not keys:
        return {}
    output = staging.surfaceome_output(model, settings.effort)
    tag = output.tag()
    cache_name = f'{staging.NAME}_{kind}_{model}_cache.jsonl'
    mark = cost.lines(scratch / cache_name)
    compute = staging.surfaceome_compute(
        requests.filter(pl.col('content_key').is_in(keys)),
        output,
        f'{store_uri}/batches/{settings.input_release}-{kind}-{tag}.json',
        scratch,
        client=client,
        cache_name=cache_name,
    )
    mapped = map_texts(
        pl.Series(keys, dtype=pl.String),
        compute if client is not None else storage.guarded(compute, settings.workspace_id_env),
        store_uri,
        staging.NAME,
        tag,
        f'{run_id}-{kind}',
        config,
        max_attempts=settings.max_attempts,
        output_dtype=pl.String(),
        allow_failures=True,
        shard_size=settings.shard_size,
    )
    costs[kind] = costs.get(kind, 0.0) + cost.dollars(cost.usage_since(scratch / cache_name, mark), model)
    logger.info(f'{kind} on {model}: {mapped.frame.height} of {len(keys)} genes answered')
    return {key: staging.parse_output(out) for key, out in mapped.frame.select('text', 'output').iter_rows()}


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
            ``claims.parquet`` (every claim, valid or not), ``genes.parquet`` (every gene sent) and, with
            ``triage`` on, ``triage.parquet`` (every triage answer) and, with ``judge`` on, ``judge.parquet``.
        settings: The validated settings.
        config: The otter config.
        client: The Anthropic client, ``AnthropicGoogleCloud()`` when ``None``.

    Returns:
        dict[str, Any]: Counts of candidates, genes in scope, sentences, requests, carried, computed and
        failed records, genes published, claims kept and dropped, verdicts demoted, and whether a snapshot
        was published.

    Raises:
        ComputeTooLarge: If more genes than ``max_compute`` have no ``ok`` record after carry-forward, or more
            than ``max_triage`` are to be triaged, or more than ``max_judge`` judged.
        ComputeAborted: If there are genes to compute, no client is given and the workspace id variable is unset.
    """
    output = staging.surfaceome_output(settings.model, settings.effort)
    tag = output.tag()

    names = settings.triage or settings.knowledge
    columns = list(dict.fromkeys([*cand.TARGET_COLUMNS, *(tr.TRIAGE_COLUMNS if names else [])]))
    targets = read_parquet_dir(target, columns)
    slterms = scan_dataset(uniprot_slterms, format='tsv', infer_schema=False).collect()
    universe = _universe(targets, slterms, settings)
    scoped = staging.scope(universe, settings.target_ids, settings.sample_size)
    store_uri = f'{settings.store_uri.rstrip("/")}/{staging.NAME}'
    triage_scratch = config.work_path / staging.NAME / settings.input_release / 'triage'
    costs: dict[str, float] = {}
    triaged = _triage(scoped, targets, settings, store_uri, triage_scratch, client, config, costs)
    added = tr.passing(triaged) if triaged is not None else []
    in_scope = scoped.filter(pl.col('sources').is_not_null() | pl.col('targetId').is_in(added))
    ids = in_scope['targetId'].to_list()
    candidates = universe.filter(pl.col('sources').is_not_null())
    logger.info(f'{candidates.height} candidate genes, {len(added)} added by triage, {len(ids)} in scope')

    keywords = kw.load_keywords()
    scratch = config.work_path / staging.NAME / settings.input_release / _scratch_digest(ids)
    sentence_dir = st.sentence_pass(match, ids, keywords, settings.workers, scratch)
    kept = read_parquet_dir(str(sentence_dir), st.ROW_COLUMNS)
    picked = st.select_sentences(kept)
    strong = max(kw.category_weights(keywords).values())
    requests = staging.requests(picked, in_scope, strong)
    logger.info(f'{kept.height} sentences kept, {picked.height} picked, {requests.height} genes with sentences')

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
    mark = cost.lines(scratch / f'{staging.NAME}_cache.jsonl')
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
    costs['extraction'] = cost.dollars(cost.usage_since(scratch / f'{staging.NAME}_cache.jsonl', mark), settings.model)
    answered_by: dict[str, str] = dict.fromkeys(outputs, settings.model)

    keys = requests['content_key'].to_list()
    if settings.fallback_model:
        unanswered = [key for key in keys if key not in outputs]
        again = _ask_again(
            requests,
            unanswered,
            settings.fallback_model,
            'fallback',
            settings,
            store_uri,
            scratch,
            run_id,
            config,
            client,
            costs,
        )
        outputs |= again
        answered_by |= dict.fromkeys(again, settings.fallback_model)
    if settings.recheck_model:
        uncertain = [
            key
            for key in keys
            if answered_by.get(key) == settings.model
            and outputs[key]['extraction'].get('confidence') in settings.recheck_confidence
        ]
        if settings.max_recheck is not None and len(uncertain) > settings.max_recheck:
            raise ComputeTooLarge(f'{len(uncertain)} genes to re-ask, more than max_recheck {settings.max_recheck}')
        again = _ask_again(
            requests,
            uncertain,
            settings.recheck_model,
            'recheck',
            settings,
            store_uri,
            scratch,
            run_id,
            config,
            client,
            costs,
        )
        outputs |= again
        answered_by |= dict.fromkeys(again, settings.recheck_model)

    genes = {row['targetId']: row for row in in_scope.to_dicts()}
    gene_rows, claim_rows, status_rows = [], [], []
    judge_inputs: dict[str, tuple[str, SurfaceExtraction]] = {}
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
            'model': answered_by.get(row['content_key']),
        })
        if not found:
            continue
        extraction = SurfaceExtraction.model_validate(found['extraction'])
        judge_inputs[row['targetId']] = (row['request'], extraction)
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
            'model': None,
        })
        gene_rows.append(grounding.no_sentence_row(gene))

    knowledge = _knowledge(
        in_scope.filter(pl.col('targetId').is_in([g['targetId'] for g in unasked])),
        triaged,
        targets,
        settings,
        store_uri,
        triage_scratch,
        client,
        config,
        costs,
    )
    judgements = _judge(gene_rows, judge_inputs, settings, store_uri, scratch, client, config, costs)
    if judgements is not None:
        gene_rows = oj.apply(gene_rows, judgements)

    data = grounding.gene_frame(gene_rows)
    claims_df = grounding.claim_frame(claim_rows)
    metadata = _metadata(output, settings, data.height)
    suffix = _variant_suffix(settings, metadata) + _scope_suffix(settings, ids)
    uri = f'{destination.rstrip("/")}/{settings.input_release}/{staging.NAME}/{tag}{suffix}'
    published = publish_snapshot(data, uri, metadata, config)
    if published or not storage.exists(f'{uri}/genes.parquet', config):
        storage.write_parquet(claims_df, f'{uri}/claims.parquet', config)
        storage.write_parquet(pl.DataFrame(status_rows, schema=STATUS_SCHEMA), f'{uri}/genes.parquet', config)
        if triaged is not None:
            storage.write_parquet(triaged, f'{uri}/triage.parquet', config)
        if judgements is not None:
            storage.write_parquet(judgements, f'{uri}/judge.parquet', config)
        if knowledge is not None:
            storage.write_parquet(knowledge, f'{uri}/knowledge.parquet', config)
    costs = {kind: round(dollars, 2) for kind, dollars in costs.items()}
    costs['total'] = round(sum(costs.values()), 2)
    storage.write_json(costs, f'{store_uri}/costs/{run_id}.json', config)
    logger.info(f'cost of this run, dollars at batch list prices: {costs}')

    return {
        'candidates': candidates.height,
        'triaged': triaged.height if triaged is not None else 0,
        'triage_failed': triaged.filter(pl.col('error').is_not_null()).height if triaged is not None else 0,
        'added_by_triage': len(added),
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
        'judged': judgements.height if judgements is not None else 0,
        'judge_failed': judgements.filter(pl.col('error').is_not_null()).height if judgements is not None else 0,
        'post_checks': dict(data.drop_nulls('postCheck')['postCheck'].value_counts().iter_rows()),
        'models': dict(collections.Counter(answered_by.values())),
        'knowledge': knowledge.height if knowledge is not None else 0,
        'cost_usd': costs,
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
