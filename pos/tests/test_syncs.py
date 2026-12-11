"""The rclone tasks' wiring, the sync scopes and the packaged FTP script."""

import re
from importlib.resources import files
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from otter.task.model import Spec

from pos.run import for_product
from pos.tasks.rclone_copyto import RcloneCopyto, RcloneCopytoSpec
from pos.tasks.rclone_sync import RcloneSync, RcloneSyncSpec
from pos.tasks.sync_bucket import SyncBucket, SyncBucketSpec

ROOT = Path(__file__).parents[1]
CONFIG = yaml.safe_load((ROOT / 'config' / 'config.yaml').read_text())


def _run(task):
    task.run.__wrapped__(task)


def test_sync_bucket_to_the_work_dir(tmp_path, mocker):
    copy = mocker.patch('pos.rclone.copy')
    context = SimpleNamespace(config=SimpleNamespace(work_path=tmp_path, pool_size=7))
    spec = SyncBucketSpec(name='sync_bucket x', source='gs://b/x/output', destination='release_data/output')
    _run(SyncBucket(spec, context))  # ty: ignore[invalid-argument-type]
    copy.assert_called_once_with('gs://b/x/output', tmp_path / 'release_data/output', transfers=7, exclude=[])
    assert (tmp_path / 'release_data/output').is_dir()


@pytest.mark.parametrize('destination', ['gs://b/26.12/', 's3://b/26.12/'])
def test_sync_bucket_refuses_a_bucket(destination):
    with pytest.raises(ValueError, match='use rclone_sync'):
        SyncBucketSpec(name='sync_bucket x', source='gs://a/r/', destination=destination)


def test_rclone_sync_task(mocker):
    sync = mocker.patch('pos.rclone.sync')
    context = SimpleNamespace(config=SimpleNamespace(pool_size=7))
    spec = RcloneSyncSpec(
        name='rclone_sync x', source='gs://a/r', destination='s3://b/26.12', include='config/aws_sync.txt'
    )
    _run(RcloneSync(spec, context))  # ty: ignore[invalid-argument-type]
    sync.assert_called_once_with(
        'gs://a/r', 's3://b/26.12', transfers=7, include_from='config/aws_sync.txt', exclude=[], max_delete=None
    )


def test_rclone_sync_task_excludes_and_caps(mocker):
    sync = mocker.patch('pos.rclone.sync')
    context = SimpleNamespace(config=SimpleNamespace(pool_size=7))
    spec = RcloneSyncSpec(
        name='rclone_sync x', source='gs://a/r/', destination='gs://b/26.12/', exclude=['view/'], max_delete=9
    )
    _run(RcloneSync(spec, context))  # ty: ignore[invalid-argument-type]
    sync.assert_called_once_with(
        'gs://a/r/', 'gs://b/26.12/', transfers=7, include_from=None, exclude=['view/'], max_delete=9
    )


def test_rclone_copyto_task(mocker):
    copyto = mocker.patch('pos.rclone.copyto')
    spec = RcloneCopytoSpec(
        name='rclone_copyto x', source='gs://a/b/manifest.json', destination='s3://c/d/manifest.json'
    )
    _run(RcloneCopyto(spec, SimpleNamespace()))  # ty: ignore[invalid-argument-type]
    copyto.assert_called_once_with('gs://a/b/manifest.json', 's3://c/d/manifest.json')


def test_config_passes_uris_not_rclone_remotes():
    text = (ROOT / 'config' / 'config.yaml').read_text()
    assert not re.search(r':\s*(gcs|aws):', text)


def test_gcs_sync_excludes_view():
    (task,) = CONFIG['steps']['gcs_sync']
    assert task['exclude'] == ['view/']


def _ftp_exclude():
    script = files('pos.scripts').joinpath('ftp_sync.sh').read_text()
    (line,) = [ln for ln in script.splitlines() if 'gcloud storage rsync' in ln]
    assert line.count(' -x ') == 1  # gcloud keeps only the last -x
    (pattern,) = re.findall(r" -x '([^']+)'", line)
    return re.compile(pattern)


@pytest.mark.parametrize(
    'path',
    [
        'view/x',
        'view/a/b.parquet',
        'excluded/x',
        'excluded/evidence/part-0.parquet',
    ],
)
def test_ftp_script_excludes(path):
    assert _ftp_exclude().search(path)


@pytest.mark.parametrize(
    'path',
    ['output/x/p', 'viewer/x', 'output/x/view/f', 'output/excluded/x', 'input/openfda/x', 'manifest.json'],
)
def test_ftp_script_keeps(path):
    assert not _ftp_exclude().search(path)


AWS_INCLUDE = ['/croissant.json', '/output/**', '/manifest.json', '/release_data_integrity*']


def _aws_includes(path: str) -> bool:
    """Whether an rclone include list of root-anchored globs keeps a path relative to the source."""
    lines = (ROOT / 'config' / 'aws_sync.txt').read_text().splitlines()
    for line in lines:
        pattern = re.escape(line.removeprefix('/')).replace(r'\*\*', '.*').replace(r'\*', '[^/]*')
        if re.fullmatch(pattern, path):
            return True
    return False


def test_aws_include_list():
    (task,) = CONFIG['steps']['aws_sync']
    assert RcloneSyncSpec.model_validate(task).include == 'config/aws_sync.txt'
    assert (ROOT / 'config' / 'aws_sync.txt').read_text().splitlines() == AWS_INCLUDE


@pytest.mark.parametrize(
    'path',
    ['croissant.json', 'manifest.json', 'output/target/part-0.parquet', 'release_data_integrity.json'],
)
def test_aws_sync_keeps(path):
    assert _aws_includes(path)


@pytest.mark.parametrize(
    'path',
    [
        'search/target/part-0.json',
        'disk_images/clickhouse.tgz',
        'view/target_view/part-0.parquet',
        'excluded/evidence/part-0.parquet',
        'input/x',
        'search/croissant.json',
    ],
)
def test_aws_sync_leaves_out(path):
    assert not _aws_includes(path)


def test_ftp_script_packaged():
    assert files('pos.scripts').joinpath('ftp_sync.sh').is_file()


def test_aws_sync_refuses_ppp():
    specs = [Spec.model_validate(t) for t in CONFIG['steps']['aws_sync']]
    with pytest.raises(ValueError, match='step aws_sync does not run for ppp'):
        for_product(specs, 'ppp', 'aws_sync')
