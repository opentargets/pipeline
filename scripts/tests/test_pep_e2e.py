"""scripts/pep_e2e.py with fake stages and a fake shell: sequencing, teardown and the prerequisite checks.

The stages themselves, act and the stubbed DAG run are exercised by `make pep-e2e`.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pep_e2e
from pep_e2e import CommandError, Run, Stage, main, missing_expectations, prerequisites

SNAPSHOT = """\
1:entry:A pep runs as `python -m pep_<name>`.:.agents/skills/pep-run/SKILL.md
3:phases:The phases are verifying, approved, tested, production, integrated.:pep/AGENTS.md
4:approval:Each step ends with an approval PR.:pep/AGENTS.md
"""


class FakeShell:
    """Answers every command as the tools would on a ready machine, and fails the commands named in `failing`."""

    def __init__(self, failing: Sequence[str] = (), act: str = f'act version {pep_e2e.ACT_VERSION}') -> None:
        self.failing = failing
        self.act = act
        self.commands: list[str] = []

    def __call__(self, command: Sequence[str], cwd: Path, env: dict[str, str]) -> str:
        line = ' '.join(command)
        self.commands.append(line)
        if any(line.startswith(f) for f in self.failing):
            raise CommandError(command, f'{line} failed\nthe last line of its output')
        return self.act if line == 'act --version' else ''


@pytest.fixture
def source(tmp_path: Path) -> Path:
    """A repository holding the snapshot of the core points."""
    (tmp_path / 'source' / 'pep').mkdir(parents=True)
    (tmp_path / 'source' / 'pep' / 'EXPECTATIONS').write_text(SNAPSHOT)
    return tmp_path / 'source'


@pytest.fixture(autouse=True)
def token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('GITHUB_TOKEN', 'gho_test')


def stage(name: str, *expectations: str, command: str = 'true') -> Stage:
    """A stage that runs one command."""
    return Stage(name, expectations, lambda run: run.sh(*command.split()) and None)


def every_tool(tool: str) -> str:
    return f'/opt/homebrew/bin/{tool}'


def runs(root: Path) -> list[Path]:
    return sorted(root.glob('run-*')) if root.exists() else []


def test_the_stages_run_in_order_and_a_success_leaves_nothing(source: Path, tmp_path: Path) -> None:
    shell = FakeShell()
    stages = [stage('setup', command='git init'), stage('verify', 'phases', command='pep scaffold e2e_demo')]
    assert main([], stages, tmp_path / 'runs', shell, every_tool, source) == 0
    assert shell.commands[-2:] == ['git init', 'pep scaffold e2e_demo']
    assert runs(tmp_path / 'runs') == []


def test_keep_leaves_the_run_after_a_success(source: Path, tmp_path: Path) -> None:
    assert main(['--keep'], [stage('setup')], tmp_path / 'runs', FakeShell(), every_tool, source) == 0
    [kept] = runs(tmp_path / 'runs')
    assert (kept / 'commands.log').read_text() == 'true\n'


def test_a_failed_command_stops_the_run_and_keeps_it(
    source: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shell = FakeShell(failing=['act pull_request'])
    stages = [stage('setup'), stage('verify', command='act pull_request --job check-pep'), stage('develop and test')]
    assert main([], stages, tmp_path / 'runs', shell, every_tool, source) == 1
    [kept] = runs(tmp_path / 'runs')
    err = capsys.readouterr().err
    assert 'pep e2e failed in stage verify' in err
    assert 'command: act pull_request --job check-pep' in err
    assert f'kept: {kept}' in err
    assert 'the last line of its output' in err
    assert shell.commands.count('true') == 1


def test_an_interrupt_keeps_the_run(source: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def interrupted(run: Run) -> None:
        run.sh('make', 'dev-pep')
        raise KeyboardInterrupt

    assert main([], [Stage('setup', (), interrupted)], tmp_path / 'runs', FakeShell(), every_tool, source) == 130
    assert len(runs(tmp_path / 'runs')) == 1
    assert 'command: make dev-pep' in capsys.readouterr().err


def test_clean_removes_the_kept_runs(source: Path, tmp_path: Path) -> None:
    main(['--keep'], [stage('setup')], tmp_path / 'runs', FakeShell(), every_tool, source)
    assert main(['--clean'], [], tmp_path / 'runs', FakeShell(), every_tool, source) == 0
    assert runs(tmp_path / 'runs') == []


def test_a_stage_naming_a_core_point_missing_from_the_snapshot_fails_before_any_stage(
    source: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shell = FakeShell()
    stages = [stage('setup'), stage('production', 'approval', 'pin')]
    assert main([], stages, tmp_path / 'runs', shell, every_tool, source) == 1
    assert 'production: pin' in capsys.readouterr().err
    assert 'true' not in shell.commands
    assert runs(tmp_path / 'runs') == []


def test_the_real_stages_name_only_core_points_of_the_snapshot() -> None:
    assert missing_expectations(pep_e2e.STAGES, pep_e2e.SOURCE / 'pep' / 'EXPECTATIONS') == []


@pytest.mark.parametrize(
    ('missing', 'problem'),
    [('act', 'act is not installed'), ('gh', 'gh is not installed'), ('docker', 'docker is not installed')],
)
def test_a_missing_tool_fails_fast(
    source: Path, tmp_path: Path, missing: str, problem: str, capsys: pytest.CaptureFixture[str]
) -> None:
    def which(tool: str) -> str | None:
        return None if tool == missing else every_tool(tool)

    assert main([], [stage('setup')], tmp_path / 'runs', FakeShell(), which, source) == 1
    assert problem in capsys.readouterr().err
    assert runs(tmp_path / 'runs') == []


def test_another_act_version_docker_down_and_no_token_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('GITHUB_TOKEN')
    problems = prerequisites(every_tool, FakeShell(failing=['docker info'], act='act version 0.2.80'))
    assert problems == [
        f'act is act version 0.2.80, the run is tested with {pep_e2e.ACT_VERSION}',
        'Docker is not running: start Docker Desktop or colima',
        'GITHUB_TOKEN is unset: run make pep-e2e, which takes it from gh auth token',
    ]


def test_every_package_is_tagged_at_its_version(tmp_path: Path) -> None:
    for folder, version in [*((f, '26.12.0rc3') for f in pep_e2e.PACKAGES), ('pep/tools', '27.3.0rc0')]:
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / 'pyproject.toml').write_text(f'[project]\nname = "x"\nversion = "{version}"\n')
    assert pep_e2e.release_tags(tmp_path) == [
        *(f'{p}@v26.12.0rc3' for p in pep_e2e.PACKAGES),
        'pep-tools@v27.3.0rc0',
    ]


def test_a_cut_that_pushes_no_release_of_today_fails_the_stage(
    source: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cut = Stage('development', (), lambda run: run.cut() and None)
    assert main([], [cut], tmp_path / 'runs', FakeShell(), every_tool, source) == 1
    err = capsys.readouterr().err
    assert 'command: pep release cut e2e_demo' in err
    assert f'not pep-e2e-demo@v{pep_e2e._today()}' in err


def test_a_tag_check_that_accepts_a_bad_tag_fails_the_stage(
    source: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    refuses = Stage('test', (), lambda run: run.refuses('pep-e2e-demo@v2026.1.01', 'is not pep-<kebab>'))
    shell = FakeShell()
    assert main([], [refuses], tmp_path / 'runs', shell, every_tool, source) == 1
    assert 'accepted pep-e2e-demo@v2026.1.01' in capsys.readouterr().err
    assert shell.commands[-1] == 'git tag -d pep-e2e-demo@v2026.1.01'
