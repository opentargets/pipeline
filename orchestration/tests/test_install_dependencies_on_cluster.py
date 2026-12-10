"""The pts cluster init script stays as on `origin/main`: pps clusters run their own, `install_pps_on_cluster.sh`."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
SCRIPT = 'orchestration/src/orchestration/assets/install_dependencies_on_cluster.sh'


def test_the_pts_init_script_matches_origin_main() -> None:
    main = subprocess.run(['git', '-C', str(ROOT), 'show', f'origin/main:{SCRIPT}'], capture_output=True, check=False)
    if main.returncode != 0:
        pytest.skip(f'no origin/main:{SCRIPT} in this checkout: {main.stderr.decode().strip()}')
    assert (ROOT / SCRIPT).read_bytes() == main.stdout
