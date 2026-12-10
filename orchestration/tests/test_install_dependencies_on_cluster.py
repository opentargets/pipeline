"""The metadata keys of the two cluster init scripts stay apart: pts clusters read `PTS_REF`, pps clusters `PPS_*`."""

from __future__ import annotations

import re
from pathlib import Path

ASSETS = Path(__file__).parents[1] / 'src/orchestration/assets'
PTS_SCRIPT = ASSETS / 'install_dependencies_on_cluster.sh'
PPS_SCRIPT = ASSETS / 'install_pps_on_cluster.sh'


def test_the_pts_init_script_reads_pts_ref_and_no_pps_key() -> None:
    text = PTS_SCRIPT.read_text()
    assert 'get_metadata_value attributes/PTS_REF' in text
    assert re.findall(r'\bPPS_\w+', text) == []


def test_the_pps_init_script_reads_no_pts_key() -> None:
    text = PPS_SCRIPT.read_text()
    assert re.findall(r'\bPTS_\w+', text) == []
    assert {'PPS_PACKAGE_REF', 'PPS_MEMBER'} <= set(re.findall(r'\bPPS_\w+', text))
