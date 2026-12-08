"""Load one OpenSearch index: create it with refresh off, bulk-load its JSON lines, then restore refresh and refresh it.

`load_index` reads the index's mappings file once: the index is created from it with `refresh_interval` -1, and the
file's own `refresh_interval` (none: the server default) is put back once every document is in.
"""

import json
from collections.abc import Generator, Sequence
from itertools import chain
from pathlib import Path
from typing import Any

from loguru import logger
from opensearchpy import OpenSearchException, RequestError, helpers
from otter.util.errors import OtterError

from pos.opensearch_indices import Index
from pos.utils import WIPE_DISKS

ALREADY_EXISTS = 'resource_already_exists_exception'
#: Failed documents logged one by one; the rest are only counted.
LOGGED_FAILURES = 10


class OpenSearchLoadError(OtterError):
    """An index did not load."""


def refresh_interval(mappings: dict[str, Any]) -> Any:
    """The index's served refresh_interval in its mappings and settings, or None (the server default)."""
    settings = mappings.get('settings', {})
    if 'index.refresh_interval' in settings:
        return settings['index.refresh_interval']
    return settings.get('index', {}).get('refresh_interval', settings.get('refresh_interval'))


def create_body(mappings: dict[str, Any]) -> dict[str, Any]:
    """The index's mappings and settings, with refresh off for the load."""
    body = json.loads(json.dumps(mappings))
    settings = body.setdefault('settings', {})
    settings.pop('index.refresh_interval', None)
    settings.pop('refresh_interval', None)
    settings.setdefault('index', {})['refresh_interval'] = -1
    return body


def documents(index: Index, json_file: Path) -> Generator[dict[str, Any]] | Generator[str]:
    """The bulk actions of one JSON-lines file: each line, under the index's fixed `_id` if it has one."""
    with open(json_file) as rows:
        if index.document_id:
            logger.info(f'Using {index.document_id} as the document id')
            for row in rows:
                yield {'_source': row, '_id': index.document_id}
        else:
            yield from rows


def _failure(info: dict[str, Any]) -> str:
    """One failed bulk item as `<_id>: <error type>: <reason>`."""
    (item,) = info.values()
    error = item.get('error', {})
    if isinstance(error, dict):
        error = f'{error.get("type")}: {error.get("reason")}'
    return f'{item.get("_id")}: {error} (HTTP {item.get("status")})'


def load_index(client: Any, index: Index, prefix: str, files: Sequence[Path]) -> None:
    """Create `index` in the release namespaced `prefix`, load `files` into it, then restore refresh and refresh.

    `client` is an `opensearchpy.OpenSearch` or a stand-in. Every file is loaded before a failed document fails the
    load, so the error counts them all; the first `LOGGED_FAILURES` are logged with the server's reason. A failed load
    leaves the index with refresh off.

    Raises:
        OpenSearchLoadError: if there are no files, the index exists, a document fails to index, or a bulk request
            fails.
    """
    name = index.prefixed(prefix)
    if not files:
        raise OpenSearchLoadError(f'no .json files for index {name}')
    mappings = json.loads(index.mappings.read_text())
    try:
        client.indices.create(index=name, body=create_body(mappings))
    except RequestError as e:
        if e.error != ALREADY_EXISTS:
            raise
        raise OpenSearchLoadError(f'index {name} already exists. {WIPE_DISKS}') from e
    logger.info(f'index {name} created')
    logger.debug(f'loading data into index {name}')
    failed, first = 0, ''
    try:
        # raise_on_error=False: a failed document comes back with its reason (not its source) to be counted
        for success, info in helpers.parallel_bulk(
            client,
            index=name,
            actions=chain.from_iterable(documents(index, f) for f in files),
            thread_count=4,
            chunk_size=2000,
            queue_size=-1,
            raise_on_error=False,
        ):
            if success:
                continue
            failed += 1
            reason = _failure(info)
            first = first or reason
            if failed <= LOGGED_FAILURES:
                logger.error(f'failed to index a document into {name}: {reason}')
    except OpenSearchException as e:
        raise OpenSearchLoadError(f'bulk load into {name} failed: {e}') from e
    if failed:
        raise OpenSearchLoadError(f'{failed} documents failed to index into {name}; the first: {first}')
    interval = refresh_interval(mappings)
    client.indices.put_settings(index=name, body={'index': {'refresh_interval': interval}})
    client.indices.refresh(index=name)
    logger.info(f'index {name} loaded, refresh_interval {interval or "default"}')
