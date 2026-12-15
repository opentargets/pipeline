"""huggingface_publish against an in-memory Hub that answers like the real one."""

import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import httpx2
import pytest
import yaml
from huggingface_hub.errors import HfHubHTTPError, RevisionNotFoundError
from huggingface_hub.hf_api import RepoFile, RepoFolder
from otter.util.errors import NotFoundError, TaskValidationError

from pos.huggingface import Bundle, HfHubApi, HuggingfaceError, Planner
from pos.huggingface.api import transient
from pos.huggingface.bundle import Asset
from pos.huggingface.ops import Commit, CreateBranch, DeleteBranch, Tag
from pos.huggingface.release import next_version
from pos.huggingface.renderers import RenderContext
from pos.huggingface.renderers.l2g import L2GFacts, render
from pos.huggingface.tree import Digest, RepoTree
from pos.retry import Transient
from pos.run import parse_release_uri
from pos.tasks.huggingface_publish import HuggingfacePublish, HuggingfacePublishSpec

ROOT = Path(__file__).parents[1]
ASSET = ROOT / 'config' / 'huggingface' / 'locus_to_gene'
REPO = 'opentargets/locus_to_gene'
LFS = ('.skops', '.parquet')
FEATURES = ['distanceTssMean', 'vepMaximum']
SCORES = {'areaUnderROC': 0.9, 'averagePrecision': 0.7, 'topOneAccuracy': 0.6, 'f1': 0.8}


def _error(status: int, headers: dict[str, str] | None = None) -> HfHubHTTPError:
    request = httpx2.Request('GET', 'https://huggingface.co')
    response = httpx2.Response(status, request=request, headers=headers)
    kind = RevisionNotFoundError if status == 404 else HfHubHTTPError
    return kind(f'HTTP {status}', response=response)


def _raise(error: BaseException) -> Callable[[], None]:
    def hook() -> None:
        raise error

    return hook


class FakeHub:
    """The HfApi calls publishing makes, on one repo held in memory.

    Answers like the Hub: 409 on an existing branch or tag, 412 when a commit's parent is not the
    branch head, 404 on a missing branch, and honours `exist_ok`; commits are listed newest first.
    `before[name]` runs ahead of a call (and `before['after commit <branch>']` right after a commit),
    to change the repo under the step. Any repo but `repo` answers 404. `faults[name]` makes the
    next calls fail with a 502: `fail` before the call takes effect, `lost` after it (a reply lost on
    the way back). Every write is recorded.
    """

    def __init__(self, files: dict[str, bytes] | None = None, repo: str = REPO) -> None:
        self.repo = repo
        self.commits: dict[str, tuple[str | None, dict[str, bytes]]] = {}
        self.branches: dict[str, str] = {}
        self.tags: dict[str, str] = {}
        self.writes: list[str] = []
        self.before: dict[str, Callable[[], None]] = {}
        self.faults: dict[str, list[str]] = {}
        self.branches['main'] = self.new_commit(None, {'.gitattributes': b'*.skops lfs\n', **(files or {})})

    def new_commit(self, parent: str | None, files: dict[str, bytes]) -> str:
        sha = hashlib.sha1(f'{len(self.commits)}'.encode(), usedforsecurity=False).hexdigest()
        self.commits[sha] = (parent, files)
        return sha

    def _repo(self, repo_id: str) -> None:
        if repo_id != self.repo:
            raise _error(404)

    def _hook(self, name: str) -> None:
        if hook := self.before.pop(name, None):
            hook()

    def _fault(self, name: str) -> str | None:
        pending = self.faults.get(name)
        mode = pending.pop(0) if pending else None
        if mode == 'fail':
            raise _error(502)
        return mode

    def _reply(self, mode: str | None) -> None:
        if mode == 'lost':
            raise _error(502)

    def resolve(self, revision: str) -> str:
        sha = self.branches.get(revision) or self.tags.get(revision) or revision
        if sha not in self.commits:
            raise _error(404)
        return sha

    def files(self, revision: str) -> dict[str, bytes]:
        return self.commits[self.resolve(revision)][1]

    def whoami(self) -> dict:
        return {'name': 'OpenTargetsBot'}

    def list_repo_refs(self, repo_id: str) -> SimpleNamespace:
        self._repo(repo_id)
        self._fault('list_repo_refs')

        def refs(named: dict[str, str]) -> list[SimpleNamespace]:
            return [SimpleNamespace(name=n, target_commit=c) for n, c in named.items()]

        return SimpleNamespace(branches=refs(self.branches), tags=refs(self.tags))

    def list_repo_commits(self, repo_id: str, revision: str) -> list[SimpleNamespace]:
        self._repo(repo_id)
        history, sha = [], self.resolve(revision)
        while sha is not None:
            history.append(SimpleNamespace(commit_id=sha))
            sha = self.commits[sha][0]
        return history

    def list_repo_tree(self, repo_id: str, revision: str, recursive: bool = False) -> list[RepoFile | RepoFolder]:
        self._repo(repo_id)
        out: list[RepoFile | RepoFolder] = []
        folders: set[str] = set()
        for path, data in self.files(revision).items():
            if '/' in path and not recursive:
                folders.add(path.split('/', 1)[0])
                continue
            d = Digest.of(data)
            lfs = {'size': len(data), 'oid': d.sha256, 'pointerSize': 130} if path.endswith(LFS) else None
            out.append(RepoFile(path=path, size=len(data), oid=d.blob_id if lfs is None else 'pointer', lfs=lfs))
        return out + [RepoFolder(path=f, oid='tree') for f in sorted(folders)]

    def create_branch(self, repo_id: str, branch: str, revision: str, exist_ok: bool = False) -> None:
        self._repo(repo_id)
        self._hook('create_branch')
        mode = self._fault('create_branch')
        if branch in self.branches:
            if exist_ok:
                return
            raise _error(409)
        self.writes.append(f'branch {branch}')
        self.branches[branch] = self.resolve(revision)
        self._reply(mode)

    def delete_branch(self, repo_id: str, branch: str) -> None:
        self._repo(repo_id)
        self._hook('delete_branch')
        mode = self._fault('delete_branch')
        if branch not in self.branches:
            raise _error(404)
        self.writes.append(f'delete {branch}')
        del self.branches[branch]
        self._reply(mode)

    def create_commit(self, repo_id, operations, commit_message, commit_description, revision, parent_commit):
        self._repo(repo_id)
        self._hook(f'commit {revision}')
        mode = self._fault(f'commit {revision}')
        if self.branches.get(revision) != parent_commit:
            raise _error(412)
        files = dict(self.files(revision))
        for op in operations:
            files[op.path_in_repo] = Path(op.path_or_fileobj).read_bytes()
        self.writes.append(f'commit {revision}')
        self.branches[revision] = self.new_commit(parent_commit, files)
        self._hook(f'after commit {revision}')
        self._reply(mode)
        return SimpleNamespace(oid=self.branches[revision])

    def create_tag(self, repo_id: str, tag: str, revision: str, tag_message: str, exist_ok: bool = False) -> None:
        self._repo(repo_id)
        self._hook('create_tag')
        mode = self._fault('create_tag')
        if tag in self.tags:
            if exist_ok:
                return
            raise _error(409)
        self.writes.append(f'tag {tag}')
        self.tags[tag] = self.resolve(revision)
        self._reply(mode)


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


def _step() -> dict:
    return yaml.safe_load((ROOT / 'config' / 'config.yaml').read_text())['steps']['huggingface'][0]


def _task(run: Path, tmp_path: Path, fake: FakeHub, **overrides) -> HuggingfacePublish:
    step = _step()
    fields = {
        'name': 'huggingface_publish l2g model',
        'release': '26.12',
        'source': str(run),
        'asset': str(ASSET),
        'files': step['files'],
        'repo': REPO,
        'base_branch': 'main',
        **overrides,
    }
    context = SimpleNamespace(config=SimpleNamespace(work_path=tmp_path / 'work'))
    api = HfHubApi(api=fake, sleep=lambda _: None)  # ty: ignore[invalid-argument-type]
    return HuggingfacePublish(HuggingfacePublishSpec(**fields), context, api)  # ty: ignore[invalid-argument-type]


def _do(task: HuggingfacePublish, phase: str) -> HuggingfacePublish:
    return getattr(task, phase).__wrapped__(task)


def _publish(run: Path, tmp_path: Path, fake: FakeHub, **overrides) -> HuggingfacePublish:
    task = _task(run, tmp_path, fake, **overrides)
    _do(task, 'run')
    _do(task, 'validate')
    return task


def _retrain(run: Path) -> None:
    (run / 'etc/model/locus_to_gene_model/classifier.skops').write_bytes(b'model, retrained')


# the plan: reads the repo, writes nothing


def _bundle(tmp_path: Path, files: dict[str, bytes]) -> Bundle:
    paths = {}
    for name, data in files.items():
        paths[name] = tmp_path / 'bundle' / name
        paths[name].parent.mkdir(parents=True, exist_ok=True)
        paths[name].write_bytes(data)
    return Bundle(paths, {}, RepoTree.read(paths), 'L2G model', '26.12', 'gs://runs/do/platform-2612-3')


FILES = {'classifier.skops': b'model', 'README.md': b'card'}


def _plan(tmp_path: Path, fake: FakeHub):
    plan = Planner(HfHubApi(api=fake), REPO, 'main').plan(_bundle(tmp_path, FILES))  # ty: ignore[invalid-argument-type]
    assert fake.writes == []
    return plan


def _kinds(ops) -> list[str]:
    return [type(op).__name__ for op in ops]


PUBLISH = ['CreateBranch', 'Commit', 'Verify', 'Commit', 'Verify', 'Tag']


def test_the_plan_publishes_a_release_main_does_not_hold(tmp_path):
    fake = FakeHub()
    plan = _plan(tmp_path, fake)
    assert (plan.version, plan.base) == ('26.12', fake.branches['main'])
    assert _kinds(plan.ops) == PUBLISH
    create, to_branch, _, to_main, _, tag = plan.ops
    assert create == CreateBranch(REPO, '26.12', plan.base)
    assert isinstance(to_branch, Commit) and (to_branch.branch, to_branch.parent) == ('26.12', plan.base)
    assert isinstance(to_main, Commit) and (to_main.branch, to_main.parent) == ('main', plan.base)
    assert isinstance(tag, Tag) and tag.revision is None  # the commit onto main, known once it is made
    assert plan.teardown == (DeleteBranch(REPO, '26.12'),)


def test_the_plan_takes_the_next_patch_after_the_release_s_tags(tmp_path):
    fake = FakeHub()
    fake.tags = {'26.12': fake.branches['main'], '26.12.3': fake.branches['main']}
    assert _plan(tmp_path, fake).version == '26.12.4'


def test_the_plan_tags_main_when_it_holds_the_files_untagged(tmp_path):
    fake = FakeHub(FILES)
    plan = _plan(tmp_path, fake)
    assert plan.ops == (Tag(REPO, '26.12', '26.12: L2G model from do/platform-2612-3', fake.branches['main']),)
    assert plan.teardown == ()


def test_the_plan_does_nothing_when_a_release_tag_points_at_main(tmp_path):
    fake = FakeHub(FILES)
    fake.tags = {'26.12': fake.new_commit(None, {}), '26.12.1': fake.branches['main']}
    plan = _plan(tmp_path, fake)
    assert (plan.version, plan.ops, plan.teardown) == ('26.12.1', (), ())


def test_the_plan_purges_the_release_s_leftover_branches_first_on_every_plan(tmp_path):
    for fake, rest in ((FakeHub(), PUBLISH), (FakeHub(FILES), ['Tag'])):
        for branch in ('26.12', '26.12.4', '26.1', '26.120', 'dev'):
            fake.branches[branch] = fake.branches['main']
        plan = _plan(tmp_path, fake)
        assert plan.ops[:2] == (DeleteBranch(REPO, '26.12'), DeleteBranch(REPO, '26.12.4'))
        assert _kinds(plan.ops[2:]) == rest


def test_other_files_on_main_pass_through_the_comparison():
    expected = RepoTree({'classifier.skops': Digest.of(b'model'), 'README.md': Digest.of(b'card')})
    assert RepoTree({**expected.files, 'LICENSE': Digest.of(b'mit')}).holds(expected)
    assert not RepoTree({'README.md': Digest.of(b'old card')}).holds(expected)


def test_the_plan_reads_as_its_operations(tmp_path):
    plan = _plan(tmp_path, FakeHub())
    base = plan.base[:8]
    assert str(plan) == (
        f'26.12 from {base}: create branch 26.12 at {base}, commit 2 files to 26.12 on {base}, '
        f'verify the last commit, commit 2 files to main on {base}, verify the last commit, '
        'tag 26.12 on the last commit; then delete branch 26.12'
    )


def test_versions_count_only_the_release_s_own_tags():
    assert next_version('26.12', []) == '26.12'
    assert next_version('26.12', ['26.12']) == '26.12.1'
    assert next_version('26.12', ['26.12', '26.12.1', '26.12.7']) == '26.12.8'
    assert next_version('26.12', ['26.1', '26.120', '26.12-rc.1', '26.09.4']) == '26.12'
    assert next_version('26.1', ['26.12', '26.12.3']) == '26.1'


# the step against the fake Hub


def test_a_first_publish_lands_on_main_with_the_bare_release_tag(run, tmp_path):
    fake = FakeHub()
    task = _publish(run, tmp_path, fake)
    assert fake.writes == ['branch 26.12', 'commit 26.12', 'commit main', 'tag 26.12', 'delete 26.12']
    assert set(fake.branches) == {'main'}
    assert fake.tags == {'26.12': fake.branches['main']} == {'26.12': task.tagged_commit}
    files = fake.files('main')
    assert files['train.parquet'] == b'train'
    assert b'release 26.12' in files['README.md']


def test_a_republish_takes_the_next_patch_and_keeps_earlier_tags(run, tmp_path):
    fake = FakeHub()
    _publish(run, tmp_path, fake)
    _retrain(run)
    _publish(run, tmp_path, fake)
    assert set(fake.tags) == {'26.12', '26.12.1'}
    assert fake.files('26.12.1')['classifier.skops'] == b'model, retrained'
    assert fake.files('26.12')['classifier.skops'] == b'model'


def test_a_rerun_of_a_published_release_writes_nothing(run, tmp_path):
    fake = FakeHub()
    _publish(run, tmp_path, fake)
    fake.writes.clear()
    _publish(run, tmp_path, fake)
    assert fake.writes == []


def test_a_crash_after_the_replay_is_recovered_by_tagging_and_purging(run, tmp_path):
    fake = FakeHub()
    _publish(run, tmp_path, fake)
    # main holds the files untagged and the version branch survived, as when the VM dies before tagging
    del fake.tags['26.12']
    fake.branches['26.12'] = fake.branches['main']
    fake.writes.clear()
    _publish(run, tmp_path, fake)
    assert fake.writes == ['delete 26.12', 'tag 26.12']
    assert set(fake.branches) == {'main'}
    assert fake.tags['26.12'] == fake.branches['main']


def test_files_main_holds_besides_the_release_pass_through(run, tmp_path):
    fake = FakeHub({'LICENSE': b'mit', 'images/scores.png': b'png'})
    _publish(run, tmp_path, fake)
    assert fake.files('main')['LICENSE'] == b'mit'
    assert fake.files('main')['images/scores.png'] == b'png'


def test_a_branch_that_does_not_hold_the_files_is_torn_down_and_nothing_lands(run, tmp_path):
    fake = FakeHub()
    main = fake.branches['main']

    def tamper():
        parent, files = fake.commits[fake.branches['26.12']]
        fake.commits[fake.branches['26.12']] = (parent, {**files, 'classifier.skops': b'tampered'})

    fake.before['after commit 26.12'] = tamper
    with pytest.raises(HuggingfaceError, match='does not hold'):
        _do(_task(run, tmp_path, fake), 'run')
    assert fake.branches == {'main': main}
    assert fake.tags == {}


def test_main_moving_before_the_replay_fails_and_tears_the_branch_down(run, tmp_path):
    fake = FakeHub()
    fake.before['commit main'] = lambda: fake.branches.__setitem__(
        'main', fake.new_commit(fake.branches['main'], {'README.md': b'someone else'})
    )
    with pytest.raises(HuggingfaceError, match='not this commit'):
        _do(_task(run, tmp_path, fake), 'run')
    assert set(fake.branches) == {'main'}
    assert fake.tags == {}
    assert fake.files('main') == {'README.md': b'someone else'}


def test_a_failed_teardown_does_not_hide_the_step_s_error(run, tmp_path):
    fake = FakeHub()
    fake.before['create_tag'] = _raise(_error(403))
    fake.before['delete_branch'] = _raise(_error(401))
    with pytest.raises(HfHubHTTPError) as raised:
        _do(_task(run, tmp_path, fake), 'run')
    assert raised.value.response.status_code == 403
    assert '26.12' in fake.branches  # left for the next run's purge


def test_a_missing_run_file_fails_before_any_hub_write(run, tmp_path):
    fake = FakeHub()
    (run / 'etc/model/locus_to_gene_model/classifier.skops').unlink()
    with pytest.raises(NotFoundError, match=r'classifier\.skops'):
        _do(_task(run, tmp_path, fake), 'run')
    assert fake.writes == []


def test_a_split_with_two_parquet_files_fails_before_any_hub_write(run, tmp_path):
    fake = FakeHub()
    (run / 'intermediate/l2g_train_split/00000001.parquet').write_bytes(b'more')
    with pytest.raises(HuggingfaceError, match='expected one parquet file'):
        _do(_task(run, tmp_path, fake), 'run')
    assert fake.writes == []


def test_a_repo_without_the_base_branch_fails_before_any_write(run, tmp_path):
    fake = FakeHub()
    fake.branches = {'trunk': fake.branches.pop('main')}
    with pytest.raises(HuggingfaceError, match='no branch main'):
        _do(_task(run, tmp_path, fake), 'run')
    assert fake.writes == []


def test_validate_fails_when_the_tag_points_elsewhere(run, tmp_path):
    fake = FakeHub()
    task = _task(run, tmp_path, fake)
    _do(task, 'run')
    fake.tags['26.12'] = next(iter(fake.commits))
    with pytest.raises(TaskValidationError, match='points at'):
        _do(task, 'validate')


def test_validate_fails_when_run_tagged_nothing(run, tmp_path):
    with pytest.raises(TaskValidationError, match='tagged nothing'):
        _do(_task(run, tmp_path, FakeHub()), 'validate')


def test_the_step_takes_the_repo_and_base_branch_from_the_products_values():
    step = _step()
    assert (step['repo'], step['base_branch']) == ('${huggingface_repo}', '${huggingface_base_branch}')
    run = parse_release_uri('gs://open-targets-pipeline-runs/do/platform-2612-3')
    assert run.scratchpad()['huggingface_repo'] == REPO
    assert run.scratchpad(scratch=True)['huggingface_repo'] == 'opentargets/locus_to_gene_scratch'
    assert run.scratchpad(scratch=True)['huggingface_base_branch'] == 'main'


def test_a_release_file_in_a_folder_is_published_and_checked(run, tmp_path):
    fake = FakeHub({'docs/notes.md': b'hand-written'})
    files = {**_step()['files'], 'splits/train.parquet': 'intermediate/l2g_train_split'}
    _publish(run, tmp_path, fake, files=files)
    assert fake.files('main')['splits/train.parquet'] == b'train'
    assert fake.files('main')['docs/notes.md'] == b'hand-written'


def test_a_bug_in_the_teardown_is_raised(run, tmp_path):
    fake = FakeHub()
    fake.before['delete_branch'] = _raise(TypeError('a bug'))
    with pytest.raises(TypeError, match='a bug'):
        _do(_task(run, tmp_path, fake), 'run')


def test_the_step_does_not_run_for_ppp():
    from otter.task.model import Spec

    from pos.run import for_product

    step = yaml.safe_load((ROOT / 'config' / 'config.yaml').read_text())['steps']['huggingface']
    specs = [Spec.model_validate(s) for s in step]
    assert [s.name for s in for_product(specs, 'platform', 'huggingface')] == ['huggingface_publish l2g model']
    with pytest.raises(ValueError, match='does not run for ppp'):
        for_product(specs, 'ppp', 'huggingface')


def test_the_asset_names_its_renderer_and_its_facts_load():
    asset = Asset.load(ASSET)
    assert (asset.renderer, asset.name) == ('l2g', 'L2G model')
    facts = L2GFacts.load(ASSET)
    assert (ASSET / facts.card_template).exists()
    assert any(m.model_index for m in facts.metrics)


def test_an_unknown_renderer_is_refused_when_the_asset_loads(tmp_path):
    (tmp_path / 'model.yaml').write_text('renderer: l3g\nname: Something\n')
    with pytest.raises(HuggingfaceError, match="unknown renderer 'l3g'"):
        Asset.load(tmp_path)


def test_a_renderer_may_not_overwrite_a_file_copied_from_the_run(run, tmp_path):
    fake = FakeHub()
    step = _step()
    files = {**step['files'], 'config.json': 'etc/model/locus_to_gene_model/metrics.json'}
    with pytest.raises(HuggingfaceError, match=r'would overwrite config\.json'):
        _do(_task(run, tmp_path, fake, files=files), 'run')
    assert fake.writes == []


def test_the_rendered_card_and_config_carry_no_template_leftovers(run, tmp_path):
    fake = FakeHub()
    _publish(run, tmp_path, fake)
    files = fake.files('main')
    assert b'{{' not in files['README.md'] and b'{%' not in files['README.md']
    config = json.loads(files['config.json'])
    assert config['features'] == FEATURES
    assert config['source']['run'] == str(run)


@pytest.mark.parametrize('status', [408, 429, 500, 502, 503, 504])
def test_the_hub_classifier_retries_rate_limits_and_server_errors(status: int):
    assert transient(_error(status)) == Transient()


@pytest.mark.parametrize('status', [400, 401, 403, 404, 409, 412])
def test_the_hub_classifier_never_retries_client_errors(status: int):
    assert transient(_error(status)) is None


def test_the_hub_classifier_reads_a_retry_after_in_seconds():
    assert transient(_error(429, {'Retry-After': '30'})) == Transient(wait=30)
    assert transient(_error(503, {'Retry-After': 'Wed, 02 Dec 2026 15:00:00 GMT'})) == Transient()


@pytest.mark.parametrize(
    'error',
    [httpx2.ConnectError('reset'), httpx2.ReadTimeout('slow'), httpx2.RemoteProtocolError('closed')],
)
def test_the_hub_classifier_retries_dropped_connections_and_timeouts(error: Exception):
    assert transient(error) == Transient()


# writes whose reply is lost, and calls that fail first


EXPECTED_WRITES = ['branch 26.12', 'commit 26.12', 'commit main', 'tag 26.12', 'delete 26.12']


@pytest.mark.parametrize('call', ['create_branch', 'commit 26.12', 'commit main', 'create_tag', 'delete_branch'])
def test_a_write_whose_reply_is_lost_counts_once(run, tmp_path, call: str):
    fake = FakeHub()
    fake.faults[call] = ['lost']
    task = _publish(run, tmp_path, fake)
    assert fake.writes == EXPECTED_WRITES
    assert set(fake.branches) == {'main'}
    assert fake.tags == {'26.12': fake.branches['main']} == {'26.12': task.tagged_commit}


@pytest.mark.parametrize('call', ['list_repo_refs', 'create_branch', 'commit main', 'create_tag', 'delete_branch'])
def test_a_call_that_fails_first_is_retried(run, tmp_path, call: str):
    fake = FakeHub()
    fake.faults[call] = ['fail', 'fail']
    _publish(run, tmp_path, fake)
    assert fake.writes == EXPECTED_WRITES


def test_a_tag_someone_else_created_first_fails_validation(run, tmp_path):
    fake = FakeHub()
    stranger = fake.branches['main']
    fake.before['create_tag'] = lambda: fake.tags.__setitem__('26.12', stranger)
    task = _task(run, tmp_path, fake)
    _do(task, 'run')
    with pytest.raises(TaskValidationError, match='points at'):
        _do(task, 'validate')


def test_a_branch_someone_else_created_first_is_refused(run, tmp_path):
    fake = FakeHub()
    stranger = fake.new_commit(fake.branches['main'], {'README.md': b'not ours'})
    fake.before['create_branch'] = lambda: fake.branches.__setitem__('26.12', stranger)
    with pytest.raises(HuggingfaceError, match='not this commit'):
        _do(_task(run, tmp_path, fake), 'run')
    assert fake.tags == {}


def test_a_purge_whose_reply_is_lost_carries_on(run, tmp_path):
    fake = FakeHub()
    fake.branches['26.12'] = fake.branches['main']  # leftover from a crashed run
    fake.faults['delete_branch'] = ['lost']  # the purge deletes it, the reply is lost, the retry gets 404
    _publish(run, tmp_path, fake)
    assert set(fake.branches) == {'main'}
    assert '26.12' in fake.tags


# the l2g facts


def _asset(tmp_path: Path, **changes) -> Path:
    """A copy of the L2G asset directory with `changes` applied to its model.yaml."""
    asset = tmp_path / 'asset'
    shutil.copytree(ASSET, asset)
    facts = yaml.safe_load((asset / 'model.yaml').read_text(encoding='utf-8'))
    (asset / 'model.yaml').write_text(yaml.safe_dump({**facts, **changes}), encoding='utf-8')
    return asset


def _render(run: Path, asset: Path = ASSET, repo: str = REPO) -> str:
    model = run / 'etc/model/locus_to_gene_model'
    files = {n: model / n for n in ('classifier.skops', 'metrics.json')}
    context = RenderContext(
        repo_id=repo, release='26.12', source=str(run), sources={n: str(p) for n, p in files.items()}, asset_dir=asset
    )
    return render(files, context)['README.md'].decode()


def _model_index(card: str) -> list[str]:
    front = yaml.safe_load(card.split('---')[1])
    return [m['name'] for m in front['model-index'][0]['results'][0]['metrics']]


def test_the_model_index_takes_the_flagged_metrics_in_any_order(run, tmp_path):
    assert _model_index(_render(run)) == ['AUROC', 'Average precision', 'Top-1 accuracy']
    metrics = L2GFacts.load(ASSET).model_dump()['metrics']
    reordered = [{**m, 'model_index': m['key'] == 'f1'} for m in reversed(metrics)]
    card = _render(run, _asset(tmp_path, metrics=reordered))
    assert _model_index(card) == ['F1 (weighted)']
    assert '| F1 (weighted) |' in card and '| AUROC |' in card


def test_every_library_needs_an_exact_version():
    facts = L2GFacts.load(ASSET).model_dump()
    with pytest.raises(ValueError, match='requirements'):
        L2GFacts.model_validate({**facts, 'requirements': {**facts['requirements'], 'polars': None}})


def test_the_pinned_libraries_match_the_pts_lockfile():
    import tomllib

    lock = tomllib.loads((ROOT.parent / 'pts' / 'uv.lock').read_text())
    locked: dict[str, set[str]] = {}
    for package in lock['package']:
        locked.setdefault(package['name'], set()).add(package['version'])
    facts = L2GFacts.load(ASSET)
    drift = [
        f'{name}: model.yaml {version}, pts/uv.lock {sorted(locked.get(name, set())) or "absent"}'
        for name, version in facts.requirements.items()
        if locked.get(name) != {version}
    ]
    assert not drift, drift


# the usage snippet


@pytest.mark.parametrize('repo', [REPO, 'opentargets/locus_to_gene_scratch'])
def test_the_card_carries_the_usage_snippet_for_the_repo_published_to(run, repo):
    card = _render(run, repo=repo)
    snippet = (ASSET / 'usage.py').read_text().replace(f"REPO_ID = '{REPO}'", f"REPO_ID = '{repo}'")
    assert f'```python\n{snippet.rstrip()}\n```' in card


def test_a_usage_snippet_without_one_repo_id_line_is_refused(run, tmp_path):
    asset = _asset(tmp_path)
    (asset / 'usage.py').write_text("print('no repo id here')\n", encoding='utf-8')
    with pytest.raises(HuggingfaceError, match='exactly one line'):
        _render(run, asset)
