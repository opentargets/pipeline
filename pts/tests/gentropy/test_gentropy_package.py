"""src/gentropy holds methods only: pts reads and writes, gentropy computes on frames in memory."""

import ast
import sys
import tomllib
from collections.abc import Iterator
from importlib.metadata import packages_distributions
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

import gentropy

PTS = Path(__file__).resolve().parents[2]
SOURCE = PTS / 'src' / 'gentropy'
PUBLISHED = SOURCE / 'pyproject.toml'

# the pipeline's own packages, engines and storage: pts owns them
BANNED_IMPORTS = {'pts', 'ot_datamodels', 'otter', 'pyspark', 'hail', 'google', 'gcsfs', 'fsspec', 'pyarrow'}
# polars readers and writers (pl.read_parquet, lf.sink_parquet, ...)
IO_PREFIXES = ('read_', 'scan_', 'write_', 'sink_')


def _nodes() -> Iterator[tuple[Path, ast.AST]]:
    for path in SOURCE.rglob('*.py'):
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            yield path.relative_to(PTS), node


def _imported_roots() -> set[str]:
    roots = set()
    for _, node in _nodes():
        if isinstance(node, ast.Import):
            roots.update(alias.name.partition('.')[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.partition('.')[0])
    return roots - set(sys.stdlib_module_names) - {'gentropy', '__future__'}


def _declared() -> set[str]:
    dependencies = tomllib.loads(PUBLISHED.read_text())['project']['dependencies']
    return {canonicalize_name(Requirement(d).name) for d in dependencies}


def test_pts_imports_gentropy_from_its_source():
    assert Path(gentropy.__file__).resolve().parent == SOURCE


def test_gentropy_imports_no_pipeline_engine_or_storage_package():
    assert not _imported_roots() & BANNED_IMPORTS


def test_gentropy_reads_and_writes_no_files():
    io = set()
    for path, node in _nodes():
        if isinstance(node, ast.Attribute) and node.attr.startswith(IO_PREFIXES):
            io.add(f'{path}:{node.lineno} {node.attr}')
        elif isinstance(node, ast.ImportFrom) and node.module == 'polars':
            io.update(f'{path}:{node.lineno} {a.name}' for a in node.names if a.name.startswith(IO_PREFIXES))
    assert not io, f'pts reads and writes; take and return frames instead: {sorted(io)}'


def test_the_published_gentropy_declares_every_import():
    distributions = packages_distributions()
    undeclared = {
        module
        for module in _imported_roots()
        if not {canonicalize_name(d) for d in distributions.get(module, [module])} & _declared()
    }
    assert not undeclared, f'add to {PUBLISHED.relative_to(PTS)} dependencies: {sorted(undeclared)}'
