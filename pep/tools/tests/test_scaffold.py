"""Tests for scaffolding a pep: `pep scaffold <name> [--add-pts]`."""

import re
import subprocess
import tomllib
from pathlib import Path

import pytest

from pep_tools.cli import main
from pep_tools.errors import InvalidPepNameError, LockError, PepExistsError
from pep_tools.repository import DAGS
from pep_tools.runners import Runner
from pep_tools.scaffold import scaffold
from pep_tools.status import check

TOOLS_PYPROJECT = """\
[project]
name = "pep-tools"
version = "27.3.0rc0"
dependencies = []

[dependency-groups]
dev = ["ruff==0.17.6", "ty==0.0.115"]
test = ["pytest>=9.0.3"]

[build-system]
requires = ["uv_build>=0.13.13,<0.14.0"]
build-backend = "uv_build"
"""

WORKSPACE = """\
// pipeline.code-workspace
{
\t"folders": [
\t\t{
\t\t\t"name": "pts",
\t\t\t"path": "pts"
\t\t},
\t\t{
\t\t\t"name": "pipeline (root)",
\t\t\t"path": "."
\t\t}
\t],
\t"settings": {
\t\t"files.exclude": {
\t\t\t"pep": true,
\t\t}
\t}
}
"""


SKELETON = {
    'facts.md',
    'decisions.md',
    'status.toml',
    'readme.md',
    'Makefile',
    'pyproject.toml',
    'ruff.toml',
    'uv.lock',
    'src/pep_ukb_ppp/__init__.py',
    'docs/.gitkeep',
    'assets/.gitkeep',
    'data/.gitkeep',
}
"""The files of a member scaffolded without runners, its test aside."""

RUFF_RULES = "line-length = 120\n\n[format]\nquote-style = 'single'\n"


def git(repo: Path, *args: str) -> str:
    return subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True, check=True).stdout


def fake_lock(folder: Path) -> None:
    """Lock as `uv lock` does, without the network: a lockfile next to the pyproject."""
    (folder / 'uv.lock').write_text('version = 1\nrevision = 5\n')


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repository with pep-tools, the VS Code workspace and pts release tags."""
    git(tmp_path, 'init', '-q', '-b', 'main')
    git(tmp_path, 'config', 'user.email', 'pep@opentargets.org')
    git(tmp_path, 'config', 'user.name', 'pep')
    (tmp_path / 'pep' / 'tools').mkdir(parents=True)
    (tmp_path / 'pep' / 'tools' / 'pyproject.toml').write_text(TOOLS_PYPROJECT)
    (tmp_path / 'pipeline.code-workspace').write_text(WORKSPACE)
    (tmp_path / 'ruff.toml').write_text(RUFF_RULES)
    (tmp_path / DAGS).mkdir(parents=True)
    git(tmp_path, 'add', '-A')
    git(tmp_path, 'commit', '-q', '-m', 'repository')
    for tag in ('pts@v27.3.0rc9', 'pts@v27.3.0rc10', 'pts@v27.3.0rc11.dev1.feat-x.abc1234'):
        git(tmp_path, 'tag', tag)
    return tmp_path


def test_a_scaffold_writes_the_member_layout(repo: Path) -> None:
    created = scaffold(repo, 'ukb_ppp', lock=fake_lock).files
    module = repo / 'pep' / 'pipelines' / 'ukb_ppp'
    assert {p.relative_to(module).as_posix() for p in created} == {*SKELETON, 'test/test_pep_ukb_ppp.py'}
    assert not (repo / DAGS / 'ukb_ppp').exists()
    pyproject = tomllib.loads((module / 'pyproject.toml').read_text())
    assert pyproject['project']['name'] == 'pep-ukb-ppp'
    assert pyproject['project']['dependencies'] == []
    assert pyproject['dependency-groups'] == {'dev': ['ruff==0.17.6', 'ty==0.0.115'], 'test': ['pytest>=9.0.3']}
    assert pyproject['build-system']['requires'] == ['uv_build>=0.13.13,<0.14.0']
    assert 'ruff' not in pyproject['tool']
    assert (module / 'ruff.toml').read_text() == RUFF_RULES
    assert check(repo).problems == ()


def test_the_member_starts_at_due_diligence_with_a_makefile_for_ci(repo: Path) -> None:
    scaffold(repo, 'ukb_ppp', lock=fake_lock)
    module = repo / 'pep' / 'pipelines' / 'ukb_ppp'
    assert 'phase = "due-diligence"' in (module / 'status.toml').read_text()
    targets = re.findall(r'(?m)^([a-z]+):', (module / 'Makefile').read_text())
    assert targets == ['dev', 'test', 'lint']
    assert '## Data' in (module / 'facts.md').read_text()
    assert 'data/' in (module / 'facts.md').read_text()


def test_the_dag_config_of_a_runner_has_its_environments_empty(repo: Path) -> None:
    scaffold(repo, 'ukb_ppp', runs_on=(Runner.VM,), lock=fake_lock)
    config = (repo / DAGS / 'ukb_ppp' / 'config.yaml').read_text()
    for line in ("description: ''", 'env: test', '  prod:', '  test:', "      pep_ref: ''", "    output: ''"):
        assert f'\n{line}' in config
    assert 'build_staging_dag(config)' in (repo / DAGS / 'ukb_ppp' / '__init__.py').read_text()


def test_airflow_skips_the_dag_folder_until_its_config_is_filled_in(repo: Path) -> None:
    scaffold(repo, 'ukb_ppp', runs_on=(Runner.BATCH,), lock=fake_lock)
    ignore = (repo / DAGS / 'ukb_ppp' / '.airflowignore').read_text()
    assert ignore.splitlines()[-1] == '*'


def test_add_pts_depends_on_the_latest_pts_release_from_its_tag(repo: Path) -> None:
    scaffold(repo, 'ukb_ppp', add_pts=True, lock=fake_lock)
    pyproject = tomllib.loads((repo / 'pep' / 'pipelines' / 'ukb_ppp' / 'pyproject.toml').read_text())
    assert pyproject['project']['dependencies'] == [
        'pts @ git+https://github.com/opentargets/pipeline@pts%40v27.3.0rc10#subdirectory=pts'
    ]


def test_the_pep_is_added_to_the_vs_code_workspace_before_the_root(repo: Path) -> None:
    scaffold(repo, 'ukb_ppp', lock=fake_lock)
    workspace = (repo / 'pipeline.code-workspace').read_text()
    assert workspace == WORKSPACE.replace(
        '\t\t{\n\t\t\t"name": "pipeline (root)"',
        '\t\t{\n\t\t\t"name": "pep: ukb_ppp",\n\t\t\t"path": "pep/pipelines/ukb_ppp"\n\t\t},\n'
        '\t\t{\n\t\t\t"name": "pipeline (root)"',
    )


def test_a_workspace_without_the_root_folder_is_left_alone(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (repo / 'pipeline.code-workspace').write_text('{"folders": []}\n')
    assert main(['scaffold', 'ukb_ppp', '--repo', str(repo)], lock=fake_lock) == 0
    assert (repo / 'pipeline.code-workspace').read_text() == '{"folders": []}\n'
    assert '"path": "pep/pipelines/ukb_ppp"' in capsys.readouterr().out


def test_an_existing_pep_is_not_overwritten(repo: Path) -> None:
    scaffold(repo, 'ukb_ppp', lock=fake_lock)
    with pytest.raises(PepExistsError, match='pep/pipelines/ukb_ppp exists'):
        scaffold(repo, 'ukb_ppp', lock=fake_lock)


def test_a_failed_lock_leaves_no_partial_pep(repo: Path) -> None:
    def failing_lock(folder: Path) -> None:
        raise LockError(f'uv lock failed in {folder}: No solution found')

    before = git(repo, 'status', '--porcelain', '--untracked-files=all')
    with pytest.raises(LockError):
        scaffold(repo, 'ukb_ppp', lock=failing_lock)
    assert git(repo, 'status', '--porcelain', '--untracked-files=all') == before
    assert not (repo / 'pep' / 'pipelines').exists()


def test_the_command_line_rejects_a_name_that_is_not_snake_case(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(['scaffold', 'UkbPpp', '--repo', str(repo)], lock=fake_lock) == 1
    assert capsys.readouterr().err == "pep: 'UkbPpp' is not a snake_case name, e.g. ukb_ppp\n"


def test_the_dag_config_has_one_space_before_a_comment_as_yamlfmt_writes(repo: Path) -> None:
    scaffold(repo, 'ukb_ppp', runs_on=tuple(Runner), lock=fake_lock)
    assert not re.search(r'\S  +#', (repo / DAGS / 'ukb_ppp' / 'config.yaml').read_text())


def test_a_failed_workspace_edit_leaves_no_partial_pep(repo: Path) -> None:
    workspace = repo / 'pipeline.code-workspace'
    workspace.chmod(0o444)
    try:
        with pytest.raises(PermissionError):
            scaffold(repo, 'ukb_ppp', lock=fake_lock)
    finally:
        workspace.chmod(0o644)
    assert not (repo / 'pep' / 'pipelines').exists()
    assert not (repo / DAGS / 'ukb_ppp').exists()
    assert workspace.read_text() == WORKSPACE


def test_a_rollback_keeps_folders_that_existed_before(repo: Path) -> None:
    (repo / 'pep' / 'docs').mkdir(parents=True)

    def failing_lock(folder: Path) -> None:
        raise LockError(f'uv lock failed in {folder}')

    with pytest.raises(LockError):
        scaffold(repo, 'ukb_ppp', lock=failing_lock)
    assert (repo / 'pep' / 'docs').is_dir()
    assert not (repo / 'pep' / 'docs' / 'ukb_ppp').exists()


def test_a_name_that_is_already_a_dag_id_is_rejected(repo: Path) -> None:
    (repo / DAGS / 'release.py').write_text("with DAG(dag_id='release') as dag:\n    pass\n")
    (repo / DAGS / 'clinical.py').write_text("DAG(dag_id='clinical_staging')\n")
    with pytest.raises(PepExistsError, match=f'{DAGS}/release.py defines the DAG release'):
        scaffold(repo, 'release', lock=fake_lock)
    with pytest.raises(PepExistsError, match=f'{DAGS}/clinical.py defines the DAG clinical_staging'):
        scaffold(repo, 'clinical_staging', lock=fake_lock)


def test_a_repository_without_pep_tools_is_reported(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (repo / 'pep' / 'tools' / 'pyproject.toml').unlink()
    assert main(['scaffold', 'ukb_ppp', '--repo', str(repo)], lock=fake_lock) == 1
    assert 'has no pep/tools/pyproject.toml to copy the tool pins from' in capsys.readouterr().err


def test_a_final_pts_release_is_newer_than_its_candidates(repo: Path) -> None:
    git(repo, 'tag', 'pts@v27.3.0')
    scaffold(repo, 'ukb_ppp', add_pts=True, lock=fake_lock)
    pyproject = (repo / 'pep' / 'pipelines' / 'ukb_ppp' / 'pyproject.toml').read_text()
    assert 'pipeline@pts%40v27.3.0#subdirectory=pts' in pyproject


def test_a_name_longer_than_forty_characters_is_rejected(repo: Path) -> None:
    with pytest.raises(InvalidPepNameError, match='longer than 40 characters'):
        scaffold(repo, 'a' * 41, lock=fake_lock)


def test_the_workspace_keeps_its_line_endings_indent_and_comments(repo: Path) -> None:
    text = (
        '{\r\n  "folders": [\r\n    // "name": "pipeline (root)" in a comment\r\n'
        '    {\r\n      "name" : "pipeline (root)",\r\n      "path": "."\r\n    }\r\n  ]\r\n}\r\n'
    )
    (repo / 'pipeline.code-workspace').write_bytes(text.encode())
    scaffold(repo, 'ukb_ppp', lock=fake_lock)
    written = (repo / 'pipeline.code-workspace').read_bytes().decode()
    assert written == text.replace(
        '    {\r\n      "name" : "pipeline (root)"',
        '    {\r\n      "name": "pep: ukb_ppp",\r\n      "path": "pep/pipelines/ukb_ppp"\r\n    },\r\n'
        '    {\r\n      "name" : "pipeline (root)"',
    )


def test_an_existing_workspace_entry_with_other_spacing_is_kept(repo: Path) -> None:
    text = WORKSPACE.replace(
        '"name": "pts",\n\t\t\t"path": "pts"', '"name": "x",\n\t\t\t"path":"pep/pipelines/ukb_ppp"'
    )
    (repo / 'pipeline.code-workspace').write_text(text)
    scaffold(repo, 'ukb_ppp', lock=fake_lock)
    assert (repo / 'pipeline.code-workspace').read_text() == text


def test_the_name_of_pep_tools_is_reserved(repo: Path) -> None:
    with pytest.raises(InvalidPepNameError, match="'tools' is reserved"):
        scaffold(repo, 'tools', lock=fake_lock)


@pytest.mark.parametrize(
    ('runners', 'files', 'dependencies'),
    [
        (('dataproc',), {'install.sh'}, ['pyspark>=4.1,<4.2']),
        (('batch',), {'Dockerfile', '.dockerignore'}, ['polars>=1.30']),
        (('vm', 'batch'), {'Dockerfile', '.dockerignore'}, ['polars>=1.30']),
        (('vm', 'dataproc'), {'install.sh', 'Dockerfile', '.dockerignore'}, ['pyspark>=4.1,<4.2', 'polars>=1.30']),
    ],
)
def test_each_runner_adds_its_files_and_dependencies(
    repo: Path, runners: tuple[str, ...], files: set[str], dependencies: list[str]
) -> None:
    scaffold(repo, 'ukb_ppp', runs_on=tuple(Runner(r) for r in runners), lock=fake_lock)
    module = repo / 'pep' / 'pipelines' / 'ukb_ppp'
    written = {p.relative_to(module).as_posix() for p in module.rglob('*') if p.is_file()}
    assert written - SKELETON == {'src/pep_ukb_ppp/__main__.py', 'test/test_pep_ukb_ppp.py', *files}
    assert (repo / DAGS / 'ukb_ppp' / 'config.yaml').exists()
    assert tomllib.loads((module / 'pyproject.toml').read_text())['project']['dependencies'] == dependencies


def test_the_dag_config_runs_a_step_on_each_runner(repo: Path) -> None:
    argv = [
        'scaffold',
        'ukb_ppp',
        '--runs-on',
        'vm',
        '--runs-on',
        'dataproc',
        '--runs-on',
        'batch',
        '--repo',
        str(repo),
    ]
    assert main(argv, lock=fake_lock) == 0
    config = (repo / DAGS / 'ukb_ppp' / 'config.yaml').read_text()
    steps = config.split('\nsteps:\n')[1]
    assert [line.strip() for line in steps.splitlines() if line.startswith('    kind:')] == [
        'kind: dataproc',
        'kind: batch',
        'kind: vm',
    ]
    raw = 'https://raw.githubusercontent.com/opentargets/pipeline/{{pep_ref}}/pep/pipelines/ukb_ppp'
    for line in (
        f'  - from: {raw}/install.sh',
        f'  - from: {raw}/src/pep_ukb_ppp/__main__.py',
        '      folder: pep/pipelines/ukb_ppp',
        "      metadata: {PEP_REF: '{{pep_ref}}'}",
        '      command: python -m pep_ukb_ppp polars --output {{output}}/output/vm.parquet',
    ):
        assert f'\n{line}\n' in config
    assert config.count("      image: '' # europe-west1-docker.pkg.dev/open-targets-genetics-dev/pep/pep-ukb-ppp:") == 2


def test_a_dataproc_pep_builds_no_image(repo: Path) -> None:
    scaffold(repo, 'ukb_ppp', runs_on=(Runner.DATAPROC,), lock=fake_lock)
    config = (repo / DAGS / 'ukb_ppp' / 'config.yaml').read_text()
    assert 'image' not in config.replace('image_version', '')
    assert '- build:' not in config


def test_the_command_line_rejects_an_unknown_runner(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(['scaffold', 'ukb_ppp', '--runs-on', 'lambda', '--repo', str(repo)], lock=fake_lock)
    assert "invalid Runner value: 'lambda'" in capsys.readouterr().err
