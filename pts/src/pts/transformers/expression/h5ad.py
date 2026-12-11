"""Streaming HDF5 reader for AnnData (.h5ad) files without loading scanpy or full /X."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Generator, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import h5py
import numpy as np
from loguru import logger
from otter.storage.synchronous.filesystem import FilesystemStorage
from otter.storage.synchronous.handle import StorageHandle
from scipy import sparse

_COPY_CHUNK_BYTES = 16 * 1024 * 1024


@contextmanager
def open_local_h5ad(path: str) -> Generator[str]:
    """Yield a local filesystem path to ``path``, staging remote URIs in a temp directory."""
    handle = StorageHandle(path)
    if isinstance(handle.storage, FilesystemStorage):
        yield handle._resolved
        return

    with tempfile.TemporaryDirectory(prefix='pts_h5ad_') as tmpdir:
        local_path = str(Path(tmpdir) / 'input.h5ad')
        logger.info(f'Staging remote h5ad {path} to {local_path}')
        with handle.open('rb') as src, open(local_path, 'wb') as dst:
            shutil.copyfileobj(src, dst, length=_COPY_CHUNK_BYTES)
        yield local_path


def _decode_attr(value: object) -> str:
    if isinstance(value, bytes | np.bytes_):
        return value.decode('utf-8')
    return str(value)


def _read_dataset(ds: h5py.Dataset) -> np.ndarray:
    if h5py.check_string_dtype(ds.dtype) is not None:
        return ds.asstr()[...].astype(object)
    arr = ds[...]
    if arr.dtype.kind == 'S':
        return np.char.decode(arr, 'utf-8').astype(object)
    if arr.dtype == object:
        return np.array([v.decode('utf-8') if isinstance(v, bytes | np.bytes_) else v for v in arr], dtype=object)
    return arr


def _read_obs_node(node: h5py.Dataset | h5py.Group) -> np.ndarray:
    if isinstance(node, h5py.Dataset):
        return _read_dataset(node)

    enc = _decode_attr(node.attrs.get('encoding-type', ''))
    if enc == 'categorical' or ('categories' in node and 'codes' in node):
        cats = _read_dataset(node['categories'])
        codes = node['codes'][...]
        out = np.empty(len(codes), dtype=object)
        valid = codes >= 0
        out[valid] = cats[codes[valid]]
        out[~valid] = None
        return out

    if 'values' in node and 'mask' in node:
        vals = _read_dataset(node['values']).astype(object)
        mask = node['mask'][...].astype(bool)
        if mask.any():
            vals[mask] = None
        return vals

    raise ValueError(f'Unsupported HDF5 obs column encoding: {enc!r}')


def read_obs_columns(h5file: h5py.File, columns: Sequence[str]) -> dict[str, np.ndarray | None]:
    """Read only the requested ``/obs`` columns; missing columns map to ``None``."""
    obs = h5file['obs']
    result: dict[str, np.ndarray | None] = {}
    for col in columns:
        if col in obs:
            result[col] = _read_obs_node(obs[col])
        else:
            result[col] = None
    return result


def make_unique(names: Sequence[str]) -> list[str]:
    """Make names unique by appending ``-1``, ``-2``, ... matching AnnData's ``var_names_make_unique``."""
    seen: set[str] = set()
    counts: dict[str, int] = {}
    unique_names: list[str] = []
    for name in names:
        if name not in seen:
            seen.add(name)
            unique_names.append(name)
            continue
        idx = counts.get(name, 1)
        candidate = f'{name}-{idx}'
        while candidate in seen:
            idx += 1
            candidate = f'{name}-{idx}'
        counts[name] = idx + 1
        seen.add(candidate)
        unique_names.append(candidate)
    return unique_names


def read_var_names(h5file: h5py.File) -> np.ndarray:
    """Read unique ``/var`` gene identifiers from an open ``.h5ad`` file."""
    var = h5file['var']
    idx_key = _decode_attr(var.attrs.get('_index', '_index'))
    if idx_key not in var:
        if 'index' in var:
            idx_key = 'index'
        else:
            raise KeyError(f'No var index dataset found in /var (tried {idx_key!r} and "index")')
    raw = [str(v) for v in _read_dataset(var[idx_key])]
    return np.asarray(make_unique(raw), dtype=object)


def get_x_info(h5file: h5py.File) -> tuple[str, tuple[int, int]]:
    """Return ``(encoding_type, (n_obs, n_vars))`` for ``/X``."""
    x = h5file['X']
    if isinstance(x, h5py.Dataset):
        return 'array', (int(x.shape[0]), int(x.shape[1]))
    enc = _decode_attr(x.attrs.get('encoding-type', 'csr_matrix'))
    shape = tuple(int(s) for s in x.attrs['shape'])
    return enc, (shape[0], shape[1])


def iter_x_chunks(
    h5file: h5py.File,
    chunk_size: int = 50_000,
) -> Iterator[tuple[int, int, sparse.csr_matrix | np.ndarray]]:
    """Stream ``/X`` in row chunks of at most ``chunk_size`` cells."""
    enc, (n_obs, n_vars) = get_x_info(h5file)
    x = h5file['X']

    if enc == 'csr_matrix':
        indptr = x['indptr'][...]
        indices_ds = x['indices']
        data_ds = x['data']
        for start in range(0, n_obs, chunk_size):
            end = min(start + chunk_size, n_obs)
            p0 = int(indptr[start])
            p1 = int(indptr[end])
            local_indptr = indptr[start : end + 1] - p0
            indices = indices_ds[p0:p1]
            data = data_ds[p0:p1]
            yield start, end, sparse.csr_matrix((data, indices, local_indptr), shape=(end - start, n_vars))
        return

    if enc == 'array':
        for start in range(0, n_obs, chunk_size):
            end = min(start + chunk_size, n_obs)
            yield start, end, np.asarray(x[start:end])
        return

    if enc == 'csc_matrix':
        csc = sparse.csc_matrix((x['data'][...], x['indices'][...], x['indptr'][...]), shape=(n_obs, n_vars))
        csr = csc.tocsr()
        for start in range(0, n_obs, chunk_size):
            end = min(start + chunk_size, n_obs)
            yield start, end, csr[start:end]
        return

    raise ValueError(f'Unsupported /X encoding-type: {enc!r}')
