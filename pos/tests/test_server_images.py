"""The servers pos is tested against are the ones the release deploys.

`orchestration`'s `release.yaml` names the deployed OpenSearch and ClickHouse images; CI (`check.yaml`) and the pos
docs must name the same, so a bump of one place fails here until every place moves. Renovate bumps them together.
"""

import re
from pathlib import Path

import pytest
import yaml


def _repo_root() -> Path:
    return next(p for p in Path(__file__).resolve().parents if (p / 'pis/config.yaml').is_file())


ROOT = _repo_root()
RELEASE = yaml.safe_load((ROOT / 'orchestration/src/orchestration/dags/config/release.yaml').read_text())
SERVERS = {'opensearch_image': 'opensearchproject/opensearch', 'clickhouse_image': 'clickhouse/clickhouse-server'}
PINNED_IN = ['.github/workflows/check.yaml', 'pos/AGENTS.md', 'orchestration/tests/test_gce_backend.py']
#: The version Renovate's regex manager reads after the image name (`.github/renovate.json5`).
VERSION = r'\d+(?:\.\d+)+'


@pytest.mark.parametrize('key', sorted(SERVERS))
def test_release_names_a_pinned_image(key):
    assert re.fullmatch(rf'{re.escape(SERVERS[key])}:{VERSION}', RELEASE[key]), RELEASE[key]


@pytest.mark.parametrize('path', PINNED_IN)
@pytest.mark.parametrize('key', sorted(SERVERS))
def test_every_pin_is_the_deployed_image(key, path):
    text = (ROOT / path).read_text()
    pins = set(re.findall(rf'{re.escape(SERVERS[key])}:{VERSION}', text))
    assert pins == {RELEASE[key]}, f'{path} names {sorted(pins)}, release.yaml deploys {RELEASE[key]}'
    # a tag Renovate cannot read (`:latest`, `:3.5.0-alpine`) would stay behind on a bump
    tags = set(re.findall(rf'{re.escape(SERVERS[key])}:[\w.-]*\w', text))
    assert tags == pins, f'{path} names {sorted(tags - pins)}, which Renovate does not bump'
