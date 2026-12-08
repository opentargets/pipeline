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
from opensearchpy import RequestError, helpers
from otter.util.errors import OtterError

from pos.opensearch_indices import Index
from pos.utils import WIPE_DISKS

ALREADY_EXISTS = 'resource_already_exists_exception'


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


def load_index(client: Any, index: Index, prefix: str, files: Sequence[Path]) -> None:
    """Create `index` in the release namespaced `prefix`, load `files` into it, then restore refresh and refresh.

    `client` is an `opensearchpy.OpenSearch` or a stand-in.

    Raises:
        OpenSearchLoadError: if there are no files, the index exists, or a document fails to index.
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
    failed = 0
    for success, info in helpers.parallel_bulk(
        client,
        index=name,
        actions=chain.from_iterable(documents(index, f) for f in files),
        thread_count=4,
        chunk_size=2000,
        queue_size=-1,
    ):
        if not success:
            failed += 1
            logger.error(f'Failed to index document into {name}: {info}')
    if failed:
        raise OpenSearchLoadError(f'{failed} documents failed to index into {name}')
    interval = refresh_interval(mappings)
    client.indices.put_settings(index=name, body={'index': {'refresh_interval': interval}})
    client.indices.refresh(index=name)
    logger.info(f'index {name} loaded, refresh_interval {interval or "default"}')
