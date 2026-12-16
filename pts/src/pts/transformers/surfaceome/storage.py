"""Small file and compute helpers, copied from the clinical MoA code so surfaceome does not import its private names.

``guarded``, ``exists`` and ``write_parquet`` are ``_guarded``, ``_exists`` and ``_write_parquet`` of
``clinical_mira/aact_moa.py``; ``atomic_write`` and ``parquet_files`` are ``_atomic_write`` and
``_parquet_files`` of ``clinical_mira/moa/literature.py``.
"""

from __future__ import annotations

import io
import json
import os
from typing import TYPE_CHECKING

from otter.storage.synchronous.handle import StorageHandle
from otter.util.errors import NotFoundError

from pts.transformers.clinical_mira.record_store import ComputeAborted

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import polars as pl
    from otter.config.model import Config


def guarded(
    compute: Callable[[list[str]], list[tuple[str | None, str | None]]], workspace_id_env: str
) -> Callable[[list[str]], list[tuple[str | None, str | None]]]:
    """Wrap ``compute`` so it aborts the run when the workspace id variable is unset."""

    def run(keys: list[str]) -> list[tuple[str | None, str | None]]:
        if not os.environ.get(workspace_id_env):
            msg = f'{workspace_id_env} is not set, so {len(keys)} genes cannot be sent to Claude'
            raise ComputeAborted(msg)
        return compute(keys)

    return run


def exists(uri: str, config: Config) -> bool:
    """Whether ``uri`` exists."""
    try:
        StorageHandle(uri, config=config).stat()
    except NotFoundError:
        return False
    return True


def write_parquet(df: pl.DataFrame, uri: str, config: Config) -> None:
    """Write ``df`` as zstd parquet to ``uri``, local or remote."""
    buffer = io.BytesIO()
    df.write_parquet(buffer, compression='zstd')
    StorageHandle(uri, config=config).write(buffer.getvalue())


def atomic_write(df: pl.DataFrame, path: Path) -> None:
    """Write ``df`` to a local ``path`` through a temporary file, so a torn write leaves no ``path``."""
    tmp = path.with_suffix('.tmp')
    df.write_parquet(tmp)
    tmp.rename(path)


def parquet_files(uri: str) -> list[str]:
    """The sorted ``*.parquet`` files directly under ``uri``.

    Raises:
        ValueError: If ``uri`` holds no parquet files.
    """
    files = sorted(StorageHandle(uri).glob('*.parquet'))
    if not files:
        raise ValueError(f'no parquet files found under {uri}')
    return files


def pull_cache(uri: str, path: Path, config: Config) -> None:
    """Add the lines of the cache stored at ``uri`` to the local cache ``path``, so a new run reuses them.

    A local cache left by an interrupted run keeps its lines; a key found twice is read once.
    """
    try:
        text, _ = StorageHandle(uri, config=config).read_text()
    except NotFoundError:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    local = path.read_text(encoding='utf-8') if path.exists() else ''
    stored = text if text.endswith('\n') or not text else text + '\n'
    path.write_text(stored + local, encoding='utf-8')


def push_cache(path: Path, uri: str, config: Config) -> None:
    """Store the local cache ``path`` at ``uri``, when there is one."""
    if path.exists():
        StorageHandle(uri, config=config).write(path.read_bytes())


def write_json(document: dict, uri: str, config: Config) -> None:
    """Write ``document`` as indented JSON to ``uri``, local or remote."""
    StorageHandle(uri, config=config).write_text(json.dumps(document, indent=2, sort_keys=True) + '\n')
