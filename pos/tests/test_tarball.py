"""tarball streams tar | pigz | rclone rcat, keeps the member layout and fails on any stage."""

import os
import shutil
import subprocess
import tarfile
import threading
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from pos.rclone import STATS_FLAGS as STATS
from pos.rclone import RcloneError
from pos.tasks.tarball import Tarball, TarballError, TarballSpec, tarball_commands

ROOT = Path(__file__).parents[1]

# stand-ins on PATH: pigz is gzip, or kills itself with PIGZ_SIGNAL; rclone (after `--config <file>`) runs rcat
# (stdin to its argument), moveto and deletefile on local paths, each failing with <COMMAND>_EXIT
FAKE_PIGZ = """#!/bin/sh
echo "$@" > "$FAKE_LOG/pigz.args"
[ -n "$PIGZ_EXIT" ] && exit "$PIGZ_EXIT"
[ -n "$PIGZ_SIGNAL" ] && kill -"$PIGZ_SIGNAL" $$
exec gzip -c
"""
FAKE_RCLONE = """#!/bin/sh
echo "$@" >> "$FAKE_LOG/rclone.calls"
shift 2
command=$1
shift
code=$(eval echo "\\$$(echo "$command" | tr a-z A-Z)_EXIT")
if [ -n "$code" ]; then echo "ERROR : $command refused" >&2; exit "$code"; fi
case $command in
  rcat) mkdir -p "$(dirname "$1")"; cat > "$1" ;;
  moveto) mv "$1" "$2" ;;
  deletefile) rm "$1" ;;
  *) exit 9 ;;
esac
"""


@pytest.fixture
def disk(tmp_path) -> Path:
    # the ClickHouse disk root layout standalone mounts from
    root = tmp_path / 'clickhouse'
    (root / 'users.d').mkdir(parents=True)
    (root / 'users.d' / 'users.xml').write_text('<clickhouse/>\n')
    (root / 'config.d').mkdir()
    (root / 'config.d' / 'config.xml').write_text('<clickhouse/>\n')
    (root / 'data' / 'ot' / 'part').mkdir(parents=True)
    (root / 'data' / 'ot' / 'part' / 'data.bin').write_bytes(bytes(range(256)) * 64)
    return root


@pytest.fixture
def fakes(tmp_path, monkeypatch) -> Path:
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    for name, script in (('pigz', FAKE_PIGZ), ('rclone', FAKE_RCLONE)):
        (bin_dir / name).write_text(script)
        (bin_dir / name).chmod(0o755)
    log = tmp_path / 'log'
    log.mkdir()
    monkeypatch.setenv('PATH', f'{bin_dir}:{Path("/usr/bin")}:{Path("/bin")}')
    monkeypatch.setenv('FAKE_LOG', str(log))
    for env in ('PIGZ_EXIT', 'PIGZ_SIGNAL', 'RCAT_EXIT', 'MOVETO_EXIT', 'DELETEFILE_EXIT'):
        monkeypatch.delenv(env, raising=False)
    return log


def _calls(log: Path) -> list[list[str]]:
    """The rclone subcommands run and their arguments, without the config flags."""
    return [line.split()[2:] for line in (log / 'rclone.calls').read_text().splitlines()]


def _task(tmp_path, source: Path, release_uri: str | None) -> Tarball:
    config = MagicMock(work_path=tmp_path / 'work', release_uri=release_uri)
    destination = Path('disk_images/clickhouse.tgz')
    spec = TarballSpec(name='tarball clickhouse', source=source, destination=destination, threads=3)
    return Tarball(spec, MagicMock(config=config))


def _run(task: Tarball) -> Tarball:
    return Tarball.run.__wrapped__(task)  # ty: ignore[missing-attribute]


def _members(tgz: Path) -> list[str]:
    with tarfile.open(tgz) as t:
        return sorted(t.getnames())


def test_commands():
    assert tarball_commands('/mnt/clickhouse', 'gs://b/platform-2612-3/disk_images/clickhouse.tgz', 8) == [
        ['tar', '-C', '/mnt/clickhouse', '-cf', '-', '.'],
        ['pigz', '-p', '8'],
        ['rclone', '--config', 'config/rclone.conf', 'rcat', 'gcs:b/platform-2612-3/disk_images/clickhouse.tgz'],
    ]


def test_streams_with_the_old_layout(tmp_path, disk, fakes):
    release = tmp_path / 'platform-2612-3'
    task = _run(_task(tmp_path, disk, str(release)))
    tgz = release / 'disk_images' / 'clickhouse.tgz'
    old = tmp_path / 'old.tgz'
    subprocess.run(['tar', '-czf', str(old), '-C', str(disk), '.'], check=True)
    assert _members(tgz) == _members(old)
    assert {'./users.d/users.xml', './config.d/config.xml', './data/ot/part/data.bin'} <= set(_members(tgz))
    with tarfile.open(tgz) as t:
        member = t.extractfile('./data/ot/part/data.bin')
        assert member
        assert member.read() == bytes(range(256)) * 64
    assert (fakes / 'pigz.args').read_text().split() == ['-p', '3']
    partial = f'{tgz}.partial'
    assert _calls(fakes) == [['rcat', partial], ['moveto', partial, str(tgz), *STATS]]
    assert not Path(partial).exists()
    assert not (tmp_path / 'work' / 'disk_images' / 'clickhouse.tgz').exists()
    assert task.artifacts
    assert task.artifacts[0].destination == str(tgz)


def test_no_release_uri_writes_the_work_dir(tmp_path, disk, fakes):
    _run(_task(tmp_path, disk, None))
    tgz = tmp_path / 'work' / 'disk_images' / 'clickhouse.tgz'
    assert './users.d/users.xml' in _members(tgz)


@pytest.mark.parametrize(('stage', 'env'), [('pigz', 'PIGZ_EXIT'), ('rclone', 'RCAT_EXIT')])
def test_any_failing_stage_fails(tmp_path, disk, fakes, monkeypatch, stage, env):
    monkeypatch.setenv(env, '3')
    with pytest.raises(TarballError, match=f'{stage} exited 3'):
        _run(_task(tmp_path, disk, str(tmp_path / 'platform-2612-3')))


def test_rclone_stderr_in_the_error(tmp_path, disk, fakes, monkeypatch):
    monkeypatch.setenv('RCAT_EXIT', '1')
    with pytest.raises(TarballError, match='rcat refused'):
        _run(_task(tmp_path, disk, str(tmp_path / 'platform-2612-3')))


def test_tar_error_reported(tmp_path, disk, fakes, monkeypatch):
    from pos.tasks import tarball

    real = tarball.tarball_commands

    def broken(source, destination, threads):
        commands = real(source, destination, threads)
        commands[0] = ['tar', '-C', str(tmp_path / 'nowhere'), '-cf', '-', '.']
        return commands

    monkeypatch.setattr(tarball, 'tarball_commands', broken)
    with pytest.raises(TarballError, match='tar exited'):
        _run(_task(tmp_path, disk, str(tmp_path / 'platform-2612-3')))


GOOD = b'an earlier archive'


def _release_with_archive(tmp_path) -> tuple[str, Path]:
    release = tmp_path / 'platform-2612-3'
    tgz = release / 'disk_images' / 'clickhouse.tgz'
    tgz.parent.mkdir(parents=True)
    tgz.write_bytes(GOOD)
    return str(release), tgz


def test_success_replaces_the_earlier_archive(tmp_path, disk, fakes):
    release, tgz = _release_with_archive(tmp_path)
    _run(_task(tmp_path, disk, release))
    assert './users.d/users.xml' in _members(tgz)
    assert [p.name for p in tgz.parent.iterdir()] == ['clickhouse.tgz']


@pytest.mark.parametrize('env', ['PIGZ_EXIT', 'RCAT_EXIT', 'MOVETO_EXIT'])
def test_a_failure_keeps_the_earlier_archive_and_no_partial(tmp_path, disk, fakes, monkeypatch, env):
    monkeypatch.setenv(env, '3')
    release, tgz = _release_with_archive(tmp_path)
    with pytest.raises((TarballError, RcloneError), match='exited 3'):
        _run(_task(tmp_path, disk, release))
    assert tgz.read_bytes() == GOOD
    assert [p.name for p in tgz.parent.iterdir()] == ['clickhouse.tgz']
    assert _calls(fakes)[-1] == ['deletefile', f'{tgz}.partial']


def test_a_failed_delete_keeps_the_stage_error(tmp_path, disk, fakes, monkeypatch):
    monkeypatch.setenv('PIGZ_EXIT', '3')
    monkeypatch.setenv('DELETEFILE_EXIT', '4')
    release, tgz = _release_with_archive(tmp_path)
    with pytest.raises(TarballError, match='pigz exited 3'):
        _run(_task(tmp_path, disk, release))
    assert tgz.read_bytes() == GOOD


def test_a_stage_killed_by_a_signal_fails(tmp_path, disk, fakes, monkeypatch):
    # an OOM kill: the next stage sees an ordinary EOF and exits 0
    monkeypatch.setenv('PIGZ_SIGNAL', '9')
    release, tgz = _release_with_archive(tmp_path)
    with pytest.raises(TarballError, match='pigz exited -9'):
        _run(_task(tmp_path, disk, release))
    assert tgz.read_bytes() == GOOD
    assert [p.name for p in tgz.parent.iterdir()] == ['clickhouse.tgz']


def test_a_dead_uploader_stops_the_writers(tmp_path, fakes, monkeypatch):
    """With the parent still holding a pipe's read end, pigz would block on the full pipe forever."""
    source = tmp_path / 'big'
    source.mkdir()
    (source / 'random.bin').write_bytes(os.urandom(8 * 2**20))  # incompressible, far over a pipe buffer
    monkeypatch.setenv('RCAT_EXIT', '3')
    errors: list[Exception] = []

    def archive():
        try:
            _run(_task(tmp_path, source, str(tmp_path / 'platform-2612-3')))
        except Exception as e:
            errors.append(e)

    thread = threading.Thread(target=archive, daemon=True)
    thread.start()
    thread.join(60)
    assert not thread.is_alive(), 'the pipe hung after rclone exited'
    (error,) = errors
    assert 'rclone exited 3' in str(error)


@pytest.mark.skipif(not (shutil.which('rclone') and shutil.which('pigz')), reason='needs rclone and pigz')
def test_real_rclone_local_destination(tmp_path, disk, monkeypatch):
    monkeypatch.chdir(ROOT)
    release = tmp_path / 'platform-2612-3'
    _run(_task(tmp_path, disk, str(release)))
    assert './users.d/users.xml' in _members(release / 'disk_images' / 'clickhouse.tgz')
