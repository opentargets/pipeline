"""The rclone command lines pos runs, at pos.rclone's interface."""

import configparser
import subprocess
from pathlib import Path

import pytest
from loguru import logger

from pos import rclone
from pos.rclone import RcloneError

ROOT = Path(__file__).parents[1]
BASE = ['rclone', '--config', 'config/rclone.conf']
STATS = ['--stats', '1m', '--stats-one-line', '--stats-log-level', 'NOTICE']


@pytest.fixture
def run(mocker):
    return mocker.patch('subprocess.run', return_value=subprocess.CompletedProcess([], 0, '', ''))


def _argv(run) -> list[str]:
    return run.call_args.args[0]


@pytest.mark.parametrize(
    ('uri', 'expected'),
    [
        ('gs://a/b/', 'gcs:a/b/'),
        ('gs://a/b', 'gcs:a/b'),
        ('s3://c/d/manifest.json', 'aws:c/d/manifest.json'),
        ('release_data/output', 'release_data/output'),
        (Path('/w/release_data/view'), '/w/release_data/view'),
    ],
)
def test_path(uri, expected):
    assert rclone.path(uri) == expected


def test_remotes_are_in_the_config():
    conf = configparser.ConfigParser()
    conf.read(ROOT / rclone.CONFIG)
    assert set(rclone.REMOTES.values()) <= set(conf.sections())


def test_gcs_remote_sets_no_acl_or_class():
    """A predefined ACL fails on UBLA buckets and overrides the default ACL on the others."""
    conf = configparser.ConfigParser()
    conf.read(ROOT / rclone.CONFIG)
    gcs = conf['gcs']
    assert gcs.getboolean('bucket_policy_only')
    assert not {'object_acl', 'bucket_acl', 'storage_class', 'location'} & set(gcs)


def test_copy(run, tmp_path):
    rclone.copy('gs://a/r/view', tmp_path / 'view', transfers=7)
    assert _argv(run) == [
        *BASE, 'copy', 'gcs:a/r/view', str(tmp_path / 'view'), '--transfers', '7', '--checkers', '7', *STATS,
    ]  # fmt: skip
    assert run.call_args.kwargs['capture_output'] is True


def test_copy_excludes_anchor_at_the_root(run):
    rclone.copy('gs://a/r/', 'gs://b/26.12/', transfers=8, exclude=['view/', '/excluded'])
    assert _argv(run) == [
        *BASE, 'copy', 'gcs:a/r/', 'gcs:b/26.12/', '--transfers', '8', '--checkers', '8',
        '--exclude', '/view/**', '--exclude', '/excluded/**', *STATS,
    ]  # fmt: skip


def test_copy_deletes_nothing(run):
    rclone.copy('gs://a/r/', 'gs://b/26.12/', transfers=8)
    assert not any(a == 'sync' or a.startswith('--delete') for a in _argv(run))
    assert '--exclude' not in _argv(run)


def test_sync(run):
    rclone.sync('gs://a/r', 's3://b/platform/26.12', transfers=8, include_from='config/aws_sync.txt')
    assert _argv(run) == [
        *BASE, 'sync', 'gcs:a/r', 'aws:b/platform/26.12', '--transfers', '8', '--checkers', '8',
        '--include-from', 'config/aws_sync.txt', *STATS,
    ]  # fmt: skip


def test_sync_excludes_partials_and_caps_deletes(run):
    rclone.sync('gs://a/r/', 'gs://b/26.12/', transfers=8, exclude=['view/'], max_delete=5000)
    assert _argv(run) == [
        *BASE, 'sync', 'gcs:a/r/', 'gcs:b/26.12/', '--transfers', '8', '--checkers', '8', '--max-delete', '5000',
        '--exclude', '/view/**', '--exclude', '*.partial', *STATS,
    ]  # fmt: skip


def test_sync_refuses_an_include_list_with_excludes(run):
    with pytest.raises(ValueError, match='not both'):
        rclone.sync('gs://a/r/', 'gs://b/26.12/', transfers=8, include_from='config/aws_sync.txt', exclude=['view/'])
    run.assert_not_called()


def test_copyto(run):
    rclone.copyto('gs://a/b/manifest.json', 's3://c/d/manifest.json')
    assert _argv(run) == [*BASE, 'copyto', 'gcs:a/b/manifest.json', 'aws:c/d/manifest.json', *STATS]


def test_moveto(run):
    rclone.moveto('gs://b/r/disk_images/x.tgz.partial', 'gs://b/r/disk_images/x.tgz')
    assert _argv(run) == [*BASE, 'moveto', 'gcs:b/r/disk_images/x.tgz.partial', 'gcs:b/r/disk_images/x.tgz', *STATS]


def test_deletefile(run):
    rclone.deletefile('gs://b/r/disk_images/x.tgz.partial')
    assert _argv(run) == [*BASE, 'deletefile', 'gcs:b/r/disk_images/x.tgz.partial']


def test_partial():
    assert rclone.partial('gs://b/r/disk_images/x.tgz') == 'gs://b/r/disk_images/x.tgz.partial'


def test_rcat_command():
    assert rclone.rcat_command('gs://b/r/disk_images/clickhouse.tgz') == [
        *BASE, 'rcat', 'gcs:b/r/disk_images/clickhouse.tgz',
    ]  # fmt: skip
    assert rclone.rcat_command('/tmp/x.tgz') == [*BASE, 'rcat', '/tmp/x.tgz']


@pytest.fixture
def messages():
    seen: list[str] = []
    sink = logger.add(lambda m: seen.append(m.record['message']), level='INFO')
    yield seen
    logger.remove(sink)


def test_logs_a_summary(mocker, messages):
    stats = 'NOTICE: 1.2 GiB / 1.2 GiB, 100%, 50 MiB/s, ETA 0s'
    mocker.patch('subprocess.run', return_value=subprocess.CompletedProcess([], 0, '', f'NOTICE: earlier\n{stats}\n'))
    rclone.copy('gs://a/r/', 'gs://b/26.12/', transfers=8)
    (summary,) = [m for m in messages if m.startswith('rclone copy')]
    assert summary.endswith(stats)
    assert 'gs://a/r/' in summary


def test_raises_with_exit_code_and_stderr_tail(mocker):
    stderr = '\n'.join(f'ERROR : line {i}' for i in range(80))
    mocker.patch('subprocess.run', return_value=subprocess.CompletedProcess([], 3, '', stderr))
    with pytest.raises(RcloneError, match=r'rclone sync .* exited 3') as e:
        rclone.sync('gs://a/r', 's3://b/26.12', transfers=8, include_from='config/aws_sync.txt')
    message = str(e.value)
    assert 'ERROR : line 79' in message
    assert 'ERROR : line 30' in message
    assert 'ERROR : line 29' not in message


def test_killed_by_a_signal_raises(mocker):
    mocker.patch('subprocess.run', return_value=subprocess.CompletedProcess([], -9, '', ''))
    with pytest.raises(RcloneError, match='exited -9'):
        rclone.copyto('gs://a/b/manifest.json', 'gs://c/d/manifest.json')
