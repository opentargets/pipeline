"""The runners a pep's steps run on, and the files each adds to a scaffold: `pep scaffold <name> --runs-on <runner>`.

A runner adds a working example of one step to the pep: the command line writes a small
dataset, its test reads it back, and the DAG's setup and step run it.

- `dataproc`: Spark on a Dataproc cluster. The pep ships `install.sh`, the cluster's init
  action; setup copies it and the job's main file from GitHub at `pep_ref`.
- `batch` and `vm`: polars in the pep's image, on Batch or on a VM. The pep ships a
  `Dockerfile`; setup builds the image at `pep_ref`.

>>> files = runner_files(PepName.of('ukb_ppp'), (Runner.DATAPROC, Runner.VM))
>>> sorted(files)
['.dockerignore', 'Dockerfile', 'install.sh', 'src/pep_ukb_ppp/__main__.py', 'tests/test_pep_ukb_ppp.py']
"""

from collections.abc import Iterable
from enum import StrEnum

from pep_tools.names import PepName

REGISTRY = 'europe-west1-docker.pkg.dev/open-targets-genetics-dev/pep'
"""The Artifact Registry repository of pep images."""


class Runner(StrEnum):
    """Where a step of a pep runs.

    >>> Runner('batch').engine
    'polars'
    """

    DATAPROC = 'dataproc'
    BATCH = 'batch'
    VM = 'vm'

    @property
    def engine(self) -> str:
        """The library the runner's example step writes with: Spark on Dataproc, polars in an image."""
        return 'spark' if self is Runner.DATAPROC else 'polars'

    @property
    def builds_image(self) -> bool:
        """Whether the runner runs the pep's image, built by the DAG's setup."""
        return self is not Runner.DATAPROC


DEPENDENCY = {'spark': 'pyspark>=4.1,<4.2', 'polars': 'polars>=1.30'}
"""The dependency of the pep each engine adds."""

MAIN = '''"""Write the example dataset of __FOLDER__: `python -m __MODULE__ <engine> --output <path>`.

Each engine is an example step to replace with the pep's own: __ENGINES__.
"""

import argparse
from collections.abc import Callable

__IMPORTS__

GENES = {
    'targetId': ['ENSG00000141510', 'ENSG00000012048', 'ENSG00000139618'],
    'approvedSymbol': ['TP53', 'BRCA1', 'BRCA2'],
}
"""The columns of the dataset: Ensembl gene id and approved symbol."""
__WRITERS__

WRITERS: dict[str, Callable[[str], None]] = {__TABLE__}
"""The writer of each engine, by name."""


def main(argv: list[str] | None = None) -> None:
    """Write the dataset to `--output` with the engine named first."""
    parser = argparse.ArgumentParser(prog='__MODULE__', description=__doc__)
    parser.add_argument('engine', choices=WRITERS, help='the engine to write with')
    parser.add_argument('--output', required=True, help='where to write the parquet dataset')
    args = parser.parse_args(argv)
    WRITERS[args.engine](args.output)


if __name__ == '__main__':
    main()
'''

IMPORTS = {'spark': 'from pyspark.sql import SparkSession', 'polars': 'import polars as pl'}
"""The import of each engine in the command line."""

WRITER = {
    'spark': '''

def write_spark(output: str) -> None:
    """Write the dataset as parquet to the folder `output`, with Spark: the Dataproc step."""
    spark = SparkSession.builder.appName('__MODULE__').getOrCreate()
    rows = list(zip(*GENES.values(), strict=True))
    spark.createDataFrame(rows, list(GENES)).write.mode('overwrite').parquet(output)
''',
    'polars': '''

def write_polars(output: str) -> None:
    """Write the dataset as a parquet file to `output`, a local path or a `gs://` URI, with polars: the image step."""
    pl.DataFrame(GENES).write_parquet(output)
''',
}
"""The writer function of each engine."""

TEST = '''"""Tests of __MODULE__."""

from pathlib import Path

__IMPORTS__

from __MODULE__.__main__ import GENES, main
__TESTS__'''

TEST_IMPORTS = {'spark': 'import pytest\nfrom pyspark.sql import SparkSession', 'polars': 'import polars as pl'}
"""The imports of each engine's test."""

TEST_CASE = {
    'spark': """

@pytest.fixture(scope='session')
def spark() -> SparkSession:
    return SparkSession.builder.master('local[1]').appName('test').getOrCreate()


def test_spark_writes_the_dataset_as_parquet(spark: SparkSession, tmp_path: Path) -> None:
    main(['spark', '--output', str(tmp_path / 'dataset')])
    written = spark.read.parquet(str(tmp_path / 'dataset'))
    assert sorted(tuple(row) for row in written.collect()) == sorted(zip(*GENES.values(), strict=True))
""",
    'polars': """

def test_polars_writes_the_dataset_as_parquet(tmp_path: Path) -> None:
    main(['polars', '--output', str(tmp_path / 'dataset.parquet')])
    assert pl.read_parquet(tmp_path / 'dataset.parquet').to_dict(as_series=False) == GENES
""",
}
"""The test of each engine's writer."""

INSTALL = """\
#!/usr/bin/env bash
# Dataproc init action of the pep __FOLDER__: installs the pep, at the git ref in the
# cluster metadata key PEP_REF (a full commit SHA or a release tag), into the Python that
# PySpark jobs run under. pyspark and py4j come from the image's Spark.
set -euxo pipefail

readonly REPO_URI=https://github.com/opentargets/pipeline
readonly FOLDER=pep/pipelines/__FOLDER__
readonly UV_VERSION=__UV__

function retry() {
    for attempt in 1 2 3 4 5; do
        "$@" && return 0
        sleep $((attempt * 10))
    done
    return 1
}

ref=$(/usr/share/google/get_metadata_value attributes/PEP_REF)
# shellcheck disable=SC1091
set +u && source /etc/profile.d/effective-python.sh && set -u
python=${PYSPARK_PYTHON}
retry "${python}" -m pip install "uv==${UV_VERSION}"

# a GitHub HTTP/2 defect fails some unauthenticated fetches
git config --system http.version HTTP/1.1
src=$(mktemp -d)
git -C "${src}" init -q
git -C "${src}" remote add origin "${REPO_URI}.git"
git -C "${src}" sparse-checkout set "${FOLDER}"
retry git -C "${src}" fetch -q --depth 1 --filter=blob:none origin "${ref}"
retry git -C "${src}" checkout -q FETCH_HEAD

"${python}" -m uv export --quiet --project "${src}/${FOLDER}" --frozen --no-dev --no-editable \\
    --format pylock.toml --no-emit-package pyspark --no-emit-package py4j --output-file "${src}/pylock.toml"
retry "${python}" -m uv pip install --python "${python}" --no-break-system-packages \\
    --preview-features pylock -r "${src}/pylock.toml"
"${python}" -c 'import __MODULE__, pyspark; print("__MODULE__ on pyspark", pyspark.__version__)'
"""

DOCKERFILE = """\
# The image of the pep __FOLDER__, built by the DAG's setup from this folder at a ref.
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:__UV__ /uv /uvx /bin/
WORKDIR /app
COPY . /app
RUN uv sync --frozen --no-dev
ENV PATH="/app/.venv/bin:$PATH"
"""

DOCKERIGNORE = """\
.venv/
.pytest_cache/
.ruff_cache/
**/__pycache__/
"""

RAW = 'https://raw.githubusercontent.com/opentargets/pipeline/{{pep_ref}}/pep/pipelines/__FOLDER__'
"""The pep folder on GitHub at the run's ref, which setup copies the Dataproc files from."""

CONFIG = """\
---
description: ''
env: test

environments:
  prod:
    input: {}
    output: ''
    scratchpad:
      pep_ref: '' # the release tag prod runs, __DISTRIBUTION__@v<date>__PROD_IMAGE__
  test:
    input: {}
    output: ''
    scratchpad:
      pep_ref: '' # the full commit SHA of the branch under test__TEST_IMAGE__

setup:__SETUP__

infrastructure:
  clusters:__CLUSTERS__

steps:__STEPS__
"""

IMAGE = {
    'prod': "\n      image: '' # __REGISTRY__/__DISTRIBUTION__:<date version of the release tag>",
    'test': "\n      image: '' # __REGISTRY__/__DISTRIBUTION__:<short SHA>",
}
"""The image of each environment, built by setup, with the form of its tag."""

COPIES = f"""
  - from: {RAW}/install.sh
    to: '{{{{output}}}}/bin/install.sh'
  - from: {RAW}/src/__MODULE__/__main__.py
    to: '{{{{output}}}}/bin/__FOLDER__.py'"""
"""The setup copies of the Dataproc files."""

BUILD = """
  - build:
      ref: '{{pep_ref}}'
      folder: pep/pipelines/__FOLDER__
      image: '{{image}}'"""
"""The setup build of the pep's image."""

CLUSTER = """
    __DISTRIBUTION__:
      # Spark 4.1 and Python 3.12, as the pep
      image_version: '3.0.3-debian13'
      master_machine_type: n2d-standard-4
      master_disk_size: 64
      num_workers: 2
      worker_machine_type: n2d-standard-4
      worker_disk_size: 64
      idle_delete_ttl: 1800
      metadata: {PEP_REF: '{{pep_ref}}'}
      init_actions_uris: ['{{output}}/bin/install.sh']"""
"""The Dataproc cluster, which installs the pep at `pep_ref`."""

STEP = {
    Runner.DATAPROC: """
  dataproc:
    kind: dataproc
    definition:
      cluster: __DISTRIBUTION__
      main: '{{output}}/bin/__FOLDER__.py'
      args: [spark, --output, '{{output}}/output/dataproc']""",
    Runner.BATCH: """
  batch:
    kind: batch
    definition:
      job:
        job:
          task_group:
            parallelism: 1
            task_environments: {environments: []}
            task_config:
              instance_resource_spec: {cpu_milli: 2000, memory_mib: 4096, boot_disk_mib: 20000}
              max_run_duration: 1200s
              runnable_spec:
                image_uri: '{{image}}'
                inline_commands: [-c, 'python -m __MODULE__ polars --output {{output}}/output/batch.parquet']
          allocation: {instance: {machine_type: n2-standard-2, provisioning_model: STANDARD}}
          logs: {}""",
    Runner.VM: """
  vm:
    kind: vm
    definition:
      image: '{{image}}'
      machine_type: e2-standard-2
      command: python -m __MODULE__ polars --output {{output}}/output/vm.parquet""",
}
"""The example step of each runner, named after it."""


def runner_files(pep: PepName, runners: tuple[Runner, ...], uv: str = '0.13.13') -> dict[str, str]:
    """The files the runners add to the pep, by path in its folder, with their text.

    `uv` is the uv version the install script and the image install the pep with.
    """
    engines = _engines(runners)
    files = {
        f'src/{pep.module}/__main__.py': MAIN
        .replace('__IMPORTS__', _imports(IMPORTS[e] for e in engines))
        .replace('__WRITERS__', ''.join(WRITER[e] for e in engines))
        .replace('__TABLE__', ', '.join(f"'{e}': write_{e}" for e in engines))
        .replace('__ENGINES__', ', '.join(f'`{e}` on {_runs(e, runners)}' for e in engines)),
        f'tests/test_{pep.module}.py': TEST.replace('__IMPORTS__', _imports(TEST_IMPORTS[e] for e in engines)).replace(
            '__TESTS__', ''.join(TEST_CASE[e] for e in engines)
        ),
    }
    if Runner.DATAPROC in runners:
        files['install.sh'] = INSTALL
    if any(r.builds_image for r in runners):
        files['Dockerfile'] = DOCKERFILE
        files['.dockerignore'] = DOCKERIGNORE
    return {path: _fill(text, pep, uv) for path, text in files.items()}


def dependencies(runners: tuple[Runner, ...]) -> list[str]:
    """The dependencies the runners add to the pep.

    >>> dependencies((Runner.VM, Runner.BATCH))
    ['polars>=1.30']
    """
    return [DEPENDENCY[e] for e in _engines(runners)]


def dag_config(pep: PepName, runners: tuple[Runner, ...]) -> str:
    """The DAG config of a pep whose steps run on `runners`, with its refs, images and outputs empty."""
    image = any(r.builds_image for r in runners)
    dataproc = Runner.DATAPROC in runners
    config = (
        CONFIG
        .replace('__PROD_IMAGE__', IMAGE['prod'] if image else '')
        .replace('__TEST_IMAGE__', IMAGE['test'] if image else '')
        .replace('__SETUP__', (COPIES if dataproc else '') + (BUILD if image else '') or ' []')
        .replace('__CLUSTERS__', CLUSTER if dataproc else ' {}')
        .replace('__STEPS__', ''.join(STEP[r] for r in runners) or ' {}')
    )
    return _fill(config, pep, uv='')


def _engines(runners: tuple[Runner, ...]) -> list[str]:
    """The engines of the runners, Spark first, each once.

    >>> _engines((Runner.VM, Runner.DATAPROC, Runner.BATCH))
    ['spark', 'polars']
    """
    return [e for e in ('spark', 'polars') if any(r.engine == e for r in runners)]


def _imports(blocks: Iterable[str]) -> str:
    r"""The import lines of `blocks` in isort order: `import` lines, then `from` lines, each by module.

    >>> print(_imports(['import pytest\nfrom pyspark.sql import SparkSession', 'import polars as pl']))
    import polars as pl
    import pytest
    from pyspark.sql import SparkSession
    """
    lines = {line for block in blocks for line in block.splitlines()}
    return '\n'.join(sorted(lines, key=lambda line: (line.startswith('from '), line.split()[1])))


def _runs(engine: str, runners: tuple[Runner, ...]) -> str:
    """The runners of an engine, in words.

    >>> _runs('polars', (Runner.BATCH, Runner.VM))
    'batch and vm'
    """
    return ' and '.join(r.value for r in runners if r.engine == engine)


def _fill(text: str, pep: PepName, uv: str) -> str:
    """The template `text` with the names of the pep, the registry and the uv version filled in.

    >>> _fill('__MODULE__ in __FOLDER__, uv __UV__', PepName.of('ukb_ppp'), '0.13.13')
    'pep_ukb_ppp in ukb_ppp, uv 0.13.13'
    """
    for placeholder, value in (
        ('__MODULE__', pep.module),
        ('__FOLDER__', pep.folder),
        ('__DISTRIBUTION__', pep.distribution),
        ('__REGISTRY__', REGISTRY),
        ('__UV__', uv),
    ):
        text = text.replace(placeholder, value)
    return text
