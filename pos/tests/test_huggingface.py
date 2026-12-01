"""huggingface_publish and huggingface_release against an in-memory Hub."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import httpx2
import pytest
import yaml
from huggingface_hub.errors import HfHubHTTPError
from huggingface_hub.hf_api import RepoFile
from otter.util.errors import TaskValidationError

from pos.huggingface import Digest, Hub, HuggingfaceError, ModelAsset, Plan, matches, next_version, workdir
from pos.tasks.huggingface_publish import HuggingfacePublish, HuggingfacePublishSpec
from pos.tasks.huggingface_release import HuggingfaceRelease, HuggingfaceReleaseSpec

ROOT = Path(__file__).parents[1]
ASSET = ROOT / 'config' / 'huggingface' / 'locus_to_gene'
REPO = 'opentargets/locus_to_gene'
LFS = ('.skops', '.parquet')
FEATURES = ['distanceTssMean', 'vepMaximum']
SCORES = {'areaUnderROC': 0.9, 'averagePrecision': 0.7, 'topOneAccuracy': 0.6, 'f1': 0.8}


def _error(status: int) -> HfHubHTTPError:
    request = httpx2.Request('GET', 'https://huggingface.co')
    return HfHubHTTPError(f'HTTP {status}', response=httpx2.Response(status, request=request))


class FakeHub:
    """The HfApi calls publishing makes, on one repo held in memory, recording every write."""

    def __init__(self, files: dict[str, bytes] | None = None) -> None:
        self.commits: dict[str, tuple[str | None, dict[str, bytes]]] = {}
        self.branches: dict[str, str] = {}
        self.tags: dict[str, str] = {}
        self.writes: list[str] = []
        self.branches['main'] = self._new(None, {'.gitattributes': b'*.skops lfs\n', **(files or {})})

    def _new(self, parent: str | None, files: dict[str, bytes]) -> str:
        sha = hashlib.sha1(f'{len(self.commits)}'.encode(), usedforsecurity=False).hexdigest()
        self.commits[sha] = (parent, files)
        return sha

    def resolve(self, revision: str) -> str:
        return self.branches.get(revision) or self.tags.get(revision) or revision

    def files(self, revision: str) -> dict[str, bytes]:
        return self.commits[self.resolve(revision)][1]

    def whoami(self) -> dict:
        return {'name': 'opentargets-bot'}

    def list_repo_refs(self, repo_id: str) -> SimpleNamespace:
        def refs(named: dict[str, str]) -> list[SimpleNamespace]:
            return [SimpleNamespace(name=n, target_commit=c) for n, c in named.items()]

        return SimpleNamespace(branches=refs(self.branches), tags=refs(self.tags))

    def list_repo_commits(self, repo_id: str, revision: str) -> list[SimpleNamespace]:
        return [SimpleNamespace(commit_id=self.resolve(revision))]

    def list_repo_tree(self, repo_id: str, revision: str) -> list[RepoFile]:
        out = []
        for path, data in self.files(revision).items():
            d = Digest.of(data)
            lfs = {'size': len(data), 'oid': d.sha256, 'pointerSize': 130} if path.endswith(LFS) else None
            out.append(RepoFile(path=path, size=len(data), oid=d.blob_id if lfs is None else 'pointer', lfs=lfs))
        return out

    def create_branch(self, repo_id: str, branch: str, revision: str) -> None:
        assert branch not in self.branches
        self.writes.append(f'branch {branch}')
        self.branches[branch] = self.resolve(revision)

    def delete_branch(self, repo_id: str, branch: str) -> None:
        self.writes.append(f'delete {branch}')
        del self.branches[branch]

    def create_commit(self, repo_id, operations, commit_message, commit_description, revision, parent_commit):
        if self.branches[revision] != parent_commit:
            raise _error(412)
        files = dict(self.files(revision))
        for op in operations:
            if hasattr(op, 'path_or_fileobj'):
                files[op.path_in_repo] = Path(op.path_or_fileobj).read_bytes()
            else:
                del files[op.path_in_repo]
        self.writes.append(f'commit {revision}')
        self.branches[revision] = self._new(parent_commit, files)
        return SimpleNamespace(oid=self.branches[revision])

    def create_tag(self, repo_id: str, tag: str, revision: str, tag_message: str) -> None:
        assert tag not in self.tags
        self.writes.append(f'tag {tag}')
        self.tags[tag] = self.resolve(revision)


@pytest.fixture
def run(tmp_path: Path) -> Path:
    """A pipeline run holding the L2G model files."""
    root = tmp_path / 'do' / 'platform-2612-3'
    model = root / 'etc' / 'model' / 'locus_to_gene_model'
    model.mkdir(parents=True)
    (model / 'classifier.skops').write_bytes(b'model')
    (model / 'shap_background.parquet').write_bytes(b'background')
    metrics = {
        'features': FEATURES,
        'featureMissingness': dict.fromkeys(FEATURES, 0.25),
        'heldOut': SCORES, 'heldOutUnitWeighted': SCORES, 'heldOutPerAssociation': SCORES,
        'split': {'n_train': 1000, 'n_test': 200, 'train': {'n_positive': 50}, 'test': {'n_positive': 10}},
    }  # fmt: skip
    (model / 'metrics.json').write_text(json.dumps(metrics))
    for split in ('train', 'test'):
        (root / 'intermediate' / f'l2g_{split}_split').mkdir(parents=True)
        (root / 'intermediate' / f'l2g_{split}_split' / '00000000.parquet').write_bytes(split.encode())
    return root


def _fields(run: Path, **overrides) -> dict:
    return {
        'product': 'platform',
        'release': '26.12',
        'repos': {'platform': REPO, 'ppp': 'opentargets/locus_to_gene_ppp'},
        'scratch_repos': {
            'platform': 'opentargets/locus_to_gene_scratch',
            'ppp': 'opentargets/locus_to_gene_ppp_scratch',
        },
        **overrides,
    }


def _tasks(run: Path, tmp_path: Path, fake: FakeHub, **overrides):
    context = SimpleNamespace(config=SimpleNamespace(work_path=tmp_path / 'work'))
    hub = Hub(fake, sleep=lambda _: None)  # ty: ignore[invalid-argument-type]
    publish = HuggingfacePublish(
        HuggingfacePublishSpec(
            name='huggingface_publish l2g model',
            source=str(run),
            asset=str(ASSET),
            files=_step()['files'],
            **_fields(run, **overrides),
        ),
        context,  # ty: ignore[invalid-argument-type]
        hub,
    )
    release = HuggingfaceRelease(
        HuggingfaceReleaseSpec(name='huggingface_release l2g model', **_fields(run, **overrides)),
        context,  # ty: ignore[invalid-argument-type]
        hub,
    )
    return publish, release


def _step() -> dict:
    step = yaml.safe_load((ROOT / 'config' / 'config.yaml').read_text())['steps']['huggingface']
    return step[0]


def _do(task, phase: str):
    return getattr(task, phase).__wrapped__(task)


def _publish_and_release(publish, release) -> None:
    for task in (publish, release):
        _do(task, 'run')
        _do(task, 'validate')


def test_first_publish_lands_on_main_with_the_bare_release_tag(run, tmp_path):
    fake = FakeHub()
    publish, release = _tasks(run, tmp_path, fake)
    _publish_and_release(publish, release)
    assert fake.writes == ['branch 26.12', 'commit 26.12', 'commit main', 'delete 26.12', 'tag 26.12']
    assert fake.tags['26.12'] == fake.branches['main']
    assert set(fake.branches) == {'main'}
    files = fake.files('main')
    assert {'README.md', 'config.json', 'requirements.txt', 'classifier.skops', 'train.parquet'} <= set(files)
    assert files['train.parquet'] == b'train'
    assert b'release 26.12' in files['README.md']


def test_a_republish_takes_the_next_patch(run, tmp_path):
    fake = FakeHub()
    _publish_and_release(*_tasks(run, tmp_path, fake))
    (run / 'etc/model/locus_to_gene_model/classifier.skops').write_bytes(b'model, retrained')
    _publish_and_release(*_tasks(run, tmp_path, fake))
    assert set(fake.tags) == {'26.12', '26.12.1'}
    assert fake.files('26.12.1')['classifier.skops'] == b'model, retrained'
    assert fake.files('26.12')['classifier.skops'] == b'model'


def test_versions_count_only_the_release_s_own_tags():
    assert next_version('26.12', []) == '26.12'
    assert next_version('26.12', ['26.12']) == '26.12.1'
    assert next_version('26.12', ['26.12', '26.12.1', '26.12.7']) == '26.12.8'
    assert next_version('26.12', ['26.1', '26.120', '26.12-rc.1', '26.09.4']) == '26.12'
    assert next_version('26.1', ['26.12', '26.12.3']) == '26.1'


def test_leftover_branches_of_the_release_are_purged_and_others_kept(run, tmp_path):
    fake = FakeHub()
    for branch in ('26.12', '26.12.4', '26.1', 'dev'):
        fake.branches[branch] = fake.branches['main']
    publish, release = _tasks(run, tmp_path, fake)
    _publish_and_release(publish, release)
    assert set(fake.branches) == {'main', '26.1', 'dev'}
    assert fake.tags == {'26.12': fake.branches['main']}


def test_identical_files_on_main_are_tagged_without_a_commit(run, tmp_path):
    fake = FakeHub()
    _publish_and_release(*_tasks(run, tmp_path, fake))
    del fake.tags['26.12']
    fake.writes.clear()
    _publish_and_release(*_tasks(run, tmp_path, fake))
    assert fake.writes == ['tag 26.12']


def test_a_rerun_of_a_published_release_changes_nothing(run, tmp_path):
    fake = FakeHub()
    _publish_and_release(*_tasks(run, tmp_path, fake))
    fake.writes.clear()
    _publish_and_release(*_tasks(run, tmp_path, fake))
    assert fake.writes == []


def test_files_main_no_longer_needs_are_removed(run, tmp_path):
    fake = FakeHub({'training_data.parquet': b'old'})
    _publish_and_release(*_tasks(run, tmp_path, fake))
    assert 'training_data.parquet' not in fake.files('main')
    assert '.gitattributes' in fake.files('main')


def test_main_moving_before_the_release_stops_it_and_keeps_the_branch(run, tmp_path):
    fake = FakeHub()
    publish, release = _tasks(run, tmp_path, fake)
    _do(publish, 'run')
    _do(publish, 'validate')
    fake.branches['main'] = fake._new(fake.branches['main'], {'README.md': b'someone else'})
    with pytest.raises(HuggingfaceError, match='moved'):
        _do(release, 'run')
    assert '26.12' in fake.branches
    assert fake.tags == {}


def test_a_branch_that_does_not_hold_the_built_files_fails_validation(run, tmp_path):
    fake = FakeHub()
    publish, _ = _tasks(run, tmp_path, fake)
    _do(publish, 'run')
    head = fake.branches['26.12']
    fake.commits[head][1]['classifier.skops'] = b'tampered'
    with pytest.raises(TaskValidationError):
        _do(publish, 'validate')


def test_a_missing_run_file_fails_before_any_hub_write(run, tmp_path):
    fake = FakeHub()
    (run / 'etc/model/locus_to_gene_model/classifier.skops').unlink()
    publish, _ = _tasks(run, tmp_path, fake)
    with pytest.raises(Exception, match=r'classifier\.skops'):
        _do(publish, 'run')
    assert fake.writes == []


def test_a_split_with_two_parquet_files_fails_before_any_hub_write(run, tmp_path):
    fake = FakeHub()
    (run / 'intermediate/l2g_train_split/00000001.parquet').write_bytes(b'more')
    publish, _ = _tasks(run, tmp_path, fake)
    with pytest.raises(HuggingfaceError, match='expected one parquet file'):
        _do(publish, 'run')
    assert fake.writes == []


def test_an_existing_tag_stops_the_release(run, tmp_path):
    fake = FakeHub()
    publish, release = _tasks(run, tmp_path, fake)
    _do(publish, 'run')
    fake.tags['26.12'] = fake.branches['main']
    with pytest.raises(HuggingfaceError, match='already has tag'):
        _do(release, 'run')


def test_scratch_mode_publishes_to_the_scratch_repo(run, tmp_path, monkeypatch):
    monkeypatch.setenv('POS_SCRATCH', '1')
    publish, _ = _tasks(run, tmp_path, FakeHub())
    assert publish.spec.repo_id() == 'opentargets/locus_to_gene_scratch'
    _do(publish, 'run')
    assert (workdir(tmp_path / 'work', 'opentargets/locus_to_gene_scratch', '26.12') / 'plan.json').exists()


def test_ppp_publishes_to_the_ppp_repo(run, tmp_path):
    publish, _ = _tasks(run, tmp_path, FakeHub(), product='ppp')
    assert publish.spec.repo_id() == 'opentargets/locus_to_gene_ppp'


def test_the_release_task_needs_the_publish_plan(run, tmp_path):
    _, release = _tasks(run, tmp_path, FakeHub())
    with pytest.raises(HuggingfaceError, match=r'plan\.json'):
        _do(release, 'run')


def test_hub_calls_retry_server_errors_only():
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise _error(503)
        return 'ok'

    assert Hub(object(), sleep=lambda _: None)._call('x', flaky) == 'ok'  # ty: ignore[invalid-argument-type]
    assert len(calls) == 3

    def missing():
        raise _error(404)

    with pytest.raises(HfHubHTTPError):
        Hub(object(), sleep=lambda _: None)._call('x', missing)  # ty: ignore[invalid-argument-type]


def test_lfs_files_match_by_sha256_and_others_by_blob_id():
    data = Digest.of(b'x')
    lfs = Digest(sha256=data.sha256, blob_id='pointer')
    assert matches({'a.parquet': lfs, '.gitattributes': None}, {'a.parquet': data})
    assert matches({'README.md': Digest(sha256='', blob_id=data.blob_id)}, {'README.md': data})
    assert not matches({'README.md': Digest(sha256='', blob_id='other')}, {'README.md': data})
    assert not matches({'README.md': Digest(sha256='', blob_id=data.blob_id), 'extra': None}, {'README.md': data})


def test_the_asset_loads_and_the_template_exists():
    asset = ModelAsset.load(ASSET)
    assert (ASSET / asset.card_template).exists()
    assert asset.model_index_metrics <= len(asset.metrics)


def test_the_rendered_card_and_config_carry_no_template_leftovers(run, tmp_path):
    fake = FakeHub()
    publish, _ = _tasks(run, tmp_path, fake)
    _do(publish, 'run')
    files = fake.files('26.12')
    assert b'{{' not in files['README.md'] and b'{%' not in files['README.md']
    config = json.loads(files['config.json'])
    assert config['features'] == FEATURES
    assert config['source']['run'] == str(run)
    assert Plan.load(workdir(tmp_path / 'work', REPO, '26.12')).action == 'publish'
