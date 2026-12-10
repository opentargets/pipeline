"""Orchestration keeps copies of rules that pps owns, because it cannot import pps; these tests pin them equal.

Each test runs the pps function under the standard library only (`pps.workspace` needs
nothing else) and compares it with the orchestration copy, on the real workspace and on
fixed inputs. `pps.workspace.dockerfile_stages` maps every stage to its text, the part
before the first named stage under an empty name; the rule compared is the named stages.
"""

import json
import os
import subprocess
import sys
from typing import Any

import pytest

from orchestration.models.staging_dag.pps_checks import (
    PPS_ROOT,
    canonical_name,
    dockerfile_stages,
    member_has_stage,
    workspace_dependencies,
)

DOCKERFILES = [
    pytest.param((PPS_ROOT / 'Dockerfile').read_text(), id='workspace'),
    pytest.param('FROM python:3.11-slim AS base\nfrom base as Smoke_Polars\nFROM base\n', id='case'),
    pytest.param('# syntax=docker/dockerfile:1\nFROM --platform=linux/amd64 python:3.11 AS base\n', id='platform'),
    pytest.param('FROM python:3.11\nRUN echo no stage\n', id='unnamed'),
]
NAMES = ['smoke_spark', 'pps-smoke-spark', 'Smoke.Spark', 'pps_Smoke--Spark', 'gwas_catalog']


def _pps(code: str) -> Any:
    """The JSON that `code` prints, run with `pps/src` on the path and the standard library only."""
    env = {**os.environ, 'PYTHONPATH': str(PPS_ROOT / 'src')}
    result = subprocess.run([sys.executable, '-S', '-c', code], env=env, capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


@pytest.mark.parametrize('dockerfile', DOCKERFILES)
def test_dockerfile_stages_match_pps(dockerfile: str) -> None:
    code = (
        'import json; from pps.workspace import dockerfile_stages; '
        f'print(json.dumps(sorted(s for s in dockerfile_stages({dockerfile!r}) if s)))'
    )

    assert sorted(dockerfile_stages(dockerfile)) == _pps(code)


def test_every_member_with_a_stage_has_an_image_by_both_rules() -> None:
    code = 'import json; from pps.workspace import members; print(json.dumps([m.name for m in members() if m.name]))'
    dockerfile = (PPS_ROOT / 'Dockerfile').read_text()
    stages = _pps(
        'import json; from pps.workspace import ROOT, dockerfile_stages; '
        "print(json.dumps(sorted(s for s in dockerfile_stages((ROOT / 'Dockerfile').read_text()) if s)))"
    )

    assert {f for f in _pps(code) if member_has_stage(dockerfile, f)} == set(stages) - {'base'}


def test_canonical_names_match_pps() -> None:
    code = (
        'import json; from pps.workspace import canonical_name; '
        f'print(json.dumps([canonical_name(n) for n in {NAMES!r}]))'
    )

    assert [canonical_name(n) for n in NAMES] == _pps(code)


def test_workspace_dependencies_match_pps() -> None:
    code = (
        'import json; from pps.workspace import members; '
        'print(json.dumps({m.package: sorted(m.workspace_dependencies) for m in members() if m.name}))'
    )
    expected = _pps(code)

    assert {p: sorted(workspace_dependencies(p) or ()) for p in expected} == expected
