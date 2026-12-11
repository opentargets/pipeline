"""Run one pts task with the paths given, as a Dataproc PySpark job of a staging DAG.

Usage: dataproc_pts_task_run.py <transformer|pyspark> <name> <spec>

`name` is the module of the task in `pts.transformers` or `pts.pyspark`, as in pts' `config.yaml`.
`spec` is a JSON object with the `source` and `destination` of the task, and optionally its
`settings` and, for a pyspark task, its Spark `properties`. Unlike `dataproc_pts_run.py`, no pts
config is read: the staging DAG gives every path.
"""

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from pts.tasks.pyspark import Pyspark
from pts.tasks.transform import Transform


def main() -> None:
    kind, name, spec = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
    settings = spec.get('settings', {})
    if kind == 'pyspark':
        Pyspark.load_pyspark(name)(spec['source'], spec['destination'], settings, spec.get('properties', {}))
    elif kind == 'transformer':
        # a transformer reads only `work_path` from the pts config
        config = SimpleNamespace(work_path=Path(tempfile.mkdtemp(prefix='pts_')))
        Transform.load_transformer(name)(spec['source'], spec['destination'], settings, config)
    else:
        raise ValueError(f'unknown task kind {kind!r}, expected transformer or pyspark')


if __name__ == '__main__':
    main()
