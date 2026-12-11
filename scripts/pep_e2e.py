#!/usr/bin/env python3
# ruff: noqa: T201
"""The pep e2e: walk one throwaway pep through the pep process, with no cloud.

    make pep-e2e [KEEP=1]     # GITHUB_TOKEN from gh, then this script
    make pep-e2e-clean        # remove the repositories a failed run kept

The run copies HEAD into a temporary repository with its own history and a local bare
origin, installs pep-tools and orchestration in development mode, and walks the pep
`e2e_demo` through the stages of the ingestion process in `pep/AGENTS.md`:

1. verify: scaffold on every runner, a decision record, `approved`;
2. develop and test: the DAG filled at the branch's commit, the stubbed `dag.test()` on
   test, `tested`;
3. production: prod pinned to the release of step 2, the stubbed `dag.test()` on prod,
   `production`;
4. hand-off: `integrated`, in the status file only;
5. rerun: a change and a refreshed lock, the stubbed `dag.test()` on test, `tested`.

Each stage is a branch merged with `--no-ff` into `main`, as a person approves a PR. After
each merge act runs the pep jobs of `.github/workflows/check.yaml` on the merge, and
`scripts/pr.py` releases what changed, as CI does on main. Each stage names the core
points of `pep/EXPECTATIONS` it exercises; a missing one fails the run before it starts.

A run that succeeds leaves nothing, unless `--keep`. A failed or interrupted run keeps the
repository and prints the stage and the command that failed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]
"""The repository the run copies."""
ROOT = Path(tempfile.gettempdir()) / 'pep-e2e'
"""The folder of the runs, each a temporary repository and its origin."""
ACT_VERSION = '0.2.99'
"""The act release the run is tested with."""
RUNNER_IMAGE = 'catthehacker/ubuntu:act-latest'
"""The image act runs `ubuntu-latest` jobs in."""
ACT_JOBS = ('check-pep', 'test-pep-gate')
"""The pep jobs of the check workflow; act also runs the jobs they need."""
WORKFLOW = '.github/workflows/check.yaml'
"""The workflow of the PR checks."""
PEP = 'e2e_demo'
"""The throwaway pep."""
DISTRIBUTION = 'pep-e2e-demo'
"""The distribution of the throwaway pep, and the prefix of its release tags."""
DAG = Path('orchestration/src/orchestration/dags') / PEP
"""The DAG folder of the throwaway pep."""
CONFIG = DAG / 'config.yaml'
"""The DAG config of the throwaway pep."""
MODULE = Path('pep/pipelines') / PEP
"""The folder of the throwaway pep."""
REGISTRY = 'europe-west1-docker.pkg.dev/open-targets-genetics-dev/pep'
"""The Artifact Registry repository of pep images."""
OUTPUT = 'gs://ot_orchestration/test/pep_e2e_demo/{env}/{stamp}'
"""The output folder of each environment of the throwaway pep."""
PACKAGES = {'orchestration': 'orchestration', 'pis': 'pis', 'pts': 'pts', 'pos': 'pos', 'datamodels': 'datamodels'}
"""The packages released with rc versions, by folder; pep-tools is added by `setup`."""

Shell = Callable[[Sequence[str], Path, dict[str, str]], str]
"""Runs a command in a folder with extra environment variables, and returns its output."""


class CommandError(Exception):
    """A command of the run that failed, with its output."""

    def __init__(self, command: Sequence[str], output: str) -> None:
        super().__init__(' '.join(command))
        self.command = list(command)
        self.output = output


def shell(command: Sequence[str], cwd: Path, env: dict[str, str]) -> str:
    """Run `command` in `cwd`, and return its output, standard error included.

    Raises:
        CommandError: If the command exits with a non-zero code.
    """
    done = subprocess.run(
        list(command), cwd=cwd, env={**os.environ, **env}, capture_output=True, text=True, check=False
    )
    output = done.stdout + done.stderr
    if done.returncode != 0:
        raise CommandError(command, output)
    return output


@dataclass
class Run:
    """A run of the e2e: its temporary repository, the origin it pushes to, and the PRs so far."""

    folder: Path
    """The folder of the run: the repository, its origin, the event files and the act logs."""
    source: Path = SOURCE
    """The repository the run copies."""
    run_command: Shell = shell
    """Runs each command of the run."""
    prs: int = 0
    """The number of the last PR."""
    releases: list[str] = field(default_factory=list)
    """The release tags of the pep, in the order they were cut."""
    last: list[str] = field(default_factory=list)
    """The last command the run started."""

    @property
    def repo(self) -> Path:
        """The temporary repository."""
        return self.folder / 'repo'

    @property
    def origin(self) -> Path:
        """The local bare origin of the temporary repository."""
        return self.folder / 'origin.git'

    def sh(self, *command: str, cwd: Path | None = None, **env: str) -> str:
        """Run a command in the repository, or in `cwd`, and log it."""
        self.last = list(command)
        with (self.folder / 'commands.log').open('a') as log:
            log.write(' '.join(command) + '\n')
        return self.run_command(command, cwd or self.repo, env)

    def pep(self, *args: str) -> str:
        """Run a pep-tools command in the repository."""
        return self.sh('uv', 'run', '--frozen', '--project', 'pep/tools', 'pep', *args)

    def branch(self, name: str) -> None:
        """Start the branch `name` from `main`."""
        self.sh('git', 'checkout', '-q', '-b', name, 'main')

    def approve(self, branch: str, title: str, releases: bool) -> None:
        """Commit the branch, merge it into `main` as the approval of PR `prs`, check it with act, and release.

        `releases` states whether the merge changes the pep's folder, and so releases it.

        Raises:
            CommandError: If the merge released the pep when it should not, or the reverse.
        """
        self.sh('git', 'add', '-A')
        self.sh('git', 'commit', '-q', '-m', title)
        self.sh('git', 'checkout', '-q', 'main')
        self.sh('git', 'merge', '-q', '--no-ff', branch, '-m', f'Merge pull request #{self.prs} from {branch}')
        self.act(branch)
        if bool(new := self.release()) != releases:
            found = ', '.join(new) or 'no release'
            raise CommandError(['scripts/pr.py'], f'the merge of {branch} cut {found} of {DISTRIBUTION}')

    def next_pr(self) -> int:
        """The number of the next PR."""
        self.prs += 1
        return self.prs

    def act(self, branch: str) -> None:
        """Run the pep jobs of the check workflow on the merge, as on its PR."""
        event = self.folder / f'event-{self.prs}.json'
        event.write_text(
            json.dumps({'number': self.prs, 'pull_request': {'base': {'ref': 'main'}, 'head': {'ref': branch}}})
        )
        for job in ACT_JOBS:
            output = self.sh(
                'act', 'pull_request', '--workflows', WORKFLOW, '--job', job, '--eventpath', str(event),
                '--platform', f'ubuntu-latest={RUNNER_IMAGE}', '--pull=false', '--secret', 'GITHUB_TOKEN',
            )  # fmt: skip
            (self.folder / f'act-{self.prs}-{job}.log').write_text(output)

    def release(self) -> list[str]:
        """Release what the merge changed, as CI does on `main`, and return the pep's new release tags."""
        before = set(self.tags())
        self.sh('uv', 'run', '--script', 'scripts/pr.py')
        new = sorted(set(self.tags()) - before)
        self.releases += new
        return new

    def tags(self) -> list[str]:
        """The release tags of the pep."""
        return self.sh('git', 'tag', '--list', f'{DISTRIBUTION}@v*').split()

    def head(self) -> str:
        """The commit of the branch checked out."""
        return self.sh('git', 'rev-parse', 'HEAD').strip()

    def stubbed_dag_test(self, env: str) -> None:
        """Run the pep's DAG through the stubbed `dag.test()` in `env`, with the orchestration test's assertions."""
        self.sh(
            'uv', 'run', '--frozen', 'pytest', '-q', 'tests/test_stubbed_run.py',
            cwd=self.repo / 'orchestration', STUBBED_DAG_FOLDER=str(self.repo / DAG), STUBBED_DAG_ENV=env,
        )  # fmt: skip

    def set_environment(self, env: str, **values: str) -> None:
        """Set the values of the environment `env` in the pep's DAG config, as one-line YAML scalars."""
        path = self.repo / CONFIG
        lines = path.read_text().splitlines(keepends=True)
        start = lines.index(f'  {env}:\n') + 1
        end = next((i for i in range(start, len(lines)) if re.match(r'\s{0,2}\S', lines[i])), len(lines))
        for key, value in values.items():
            found = [i for i in range(start, end) if re.match(rf'\s+{key}:', lines[i])]
            if not found:
                raise CommandError(['set', env, key], f'{CONFIG} has no {key} in {env}')
            lines[found[0]] = re.sub(rf'({key}:) .*', rf'\g<1> {value}', lines[found[0]])
        path.write_text(''.join(lines))


@dataclass(frozen=True)
class Stage:
    """A stage of the run: what it does to the repository, and the core points it exercises."""

    name: str
    """The name of the stage, as the run reports it."""
    expectations: tuple[str, ...]
    """The ids of the core points of `pep/EXPECTATIONS` the stage exercises."""
    steps: Callable[[Run], None]
    """The steps of the stage."""


def setup(run: Run) -> None:
    """Copy HEAD into the repository with its own history, tag every package at its version, and push to origin.

    Every package and pep of the copy is released already, so the release script releases
    only what the stages change.
    """
    run.repo.mkdir(parents=True)
    archive = run.folder / 'head.tar'
    run.sh('git', 'archive', '--output', str(archive), 'HEAD', cwd=run.source)
    run.sh('tar', '-xf', str(archive), '-C', str(run.repo), cwd=run.folder)
    archive.unlink()
    run.sh('git', 'init', '-q', '-b', 'main')
    for key, value in (('user.name', 'pep e2e'), ('user.email', 'e2e@pep.invalid'), ('commit.gpgsign', 'false')):
        run.sh('git', 'config', key, value)
    run.sh('git', 'add', '-A')
    run.sh('git', 'commit', '-q', '-m', 'The pipeline at the HEAD the e2e copied')
    for tag in release_tags(run.repo):
        run.sh('git', 'tag', tag)
    run.sh('git', 'init', '-q', '--bare', str(run.origin), cwd=run.folder)
    run.sh('git', 'remote', 'add', 'origin', str(run.origin))
    run.sh('git', 'push', '-q', 'origin', 'main', '--tags')
    run.sh('git', 'fetch', '-q', 'origin')
    run.sh('make', 'dev-pep', 'dev-orchestration')


def verify(run: Run) -> None:
    """Step 1: scaffold the pep on every runner, record a decision, and move it to `approved`."""
    run.branch('verify')
    run.pep('scaffold', PEP, '--runs-on', 'dataproc', '--runs-on', 'batch', '--runs-on', 'vm')
    run.pep('decisions', 'new', PEP, 'Ingest the demo release of the example source')
    run.pep('status', 'advance', PEP, '--pr', str(run.next_pr()))
    run.approve('verify', f'{PEP}: verify the example source', releases=True)


def develop(run: Run) -> None:
    """Step 2: write the pep, fill the DAG at the branch's commit, run it stubbed on test, and move it to `tested`."""
    run.branch('develop')
    pyproject = run.repo / MODULE / 'pyproject.toml'
    pyproject.write_text(pyproject.read_text().replace('description = ""', 'description = "The pep of the pep e2e"'))
    (run.repo / DAG / '.airflowignore').unlink()
    stamp = dt.datetime.now(dt.UTC).strftime('%Y%m%dT%H%M%S')
    run.set_environment('prod', output=OUTPUT.format(env='prod', stamp=stamp))
    run.sh('git', 'add', '-A')
    run.sh('git', 'commit', '-q', '-m', f'{PEP}: write the pep and wire its DAG')
    test_on(run, stamp)
    run.pep('status', 'advance', PEP, '--pr', str(run.next_pr()))
    run.approve('develop', f'{PEP}: develop and test', releases=True)


def production(run: Run) -> None:
    """Step 3: pin prod to the latest release, run it stubbed on prod, and move the pep to `production`."""
    run.branch('production')
    pin = run.releases[-1]
    run.set_environment('prod', pep_ref=pin, image=f'{REGISTRY}/{DISTRIBUTION}:{pin.split("@v")[1]}')
    run.stubbed_dag_test('prod')
    run.pep('status', 'advance', PEP, '--pr', str(run.next_pr()), '--pin', pin)
    run.approve('production', f'{PEP}: run on prod at {pin}', releases=False)


def hand_off(run: Run) -> None:
    """Step 4: move the pep to `integrated`; the throwaway pep feeds no pis or pts input."""
    run.branch('hand-off')
    run.pep('status', 'advance', PEP, '--pr', str(run.next_pr()))
    run.approve('hand-off', f'{PEP}: hand off the outputs', releases=False)


def rerun(run: Run) -> None:
    """A rerun: refresh the lock, change the pep, run it stubbed on test, and move it back to `tested`."""
    run.branch('rerun')
    run.sh('uvx', 'uv@0.13.13', 'lock', '--upgrade', cwd=run.repo / MODULE)
    main = run.repo / MODULE / 'src' / f'pep_{PEP}' / '__main__.py'
    main.write_text(main.read_text().replace("'TP53', 'BRCA1', 'BRCA2']", "'TP53', 'BRCA1', 'BRCA2', 'EGFR']"))
    main.write_text(main.read_text().replace("'ENSG00000139618']", "'ENSG00000139618', 'ENSG00000146648']"))
    run.sh('git', 'add', '-A')
    run.sh('git', 'commit', '-q', '-m', f'{PEP}: add EGFR to the dataset')
    test_on(run, dt.datetime.now(dt.UTC).strftime('%Y%m%dT%H%M%S'))
    run.pep('status', 'advance', PEP, '--pr', str(run.next_pr()))
    run.approve('rerun', f'{PEP}: rerun with EGFR', releases=True)


def test_on(run: Run, stamp: str) -> None:
    """Point the test environment at the branch's commit and a new output folder, and run the DAG stubbed on test."""
    commit = run.head()
    run.set_environment(
        'test',
        output=OUTPUT.format(env='test', stamp=stamp),
        pep_ref=f"'{commit}'",
        image=f'{REGISTRY}/{DISTRIBUTION}:{commit[:7]}',
    )
    run.stubbed_dag_test('test')


STAGES = (
    Stage('setup', (), setup),
    Stage('verify', ('pep', 'phases', 'approval', 'records', 'release', 'runners'), verify),
    Stage('develop and test', ('entry', 'refs', 'images', 'test-run', 'approval', 'release'), develop),
    Stage('production', ('pin', 'refs', 'images', 'approval'), production),
    Stage('hand-off', ('phases', 'approval'), hand_off),
    Stage('rerun', ('rerun', 'release', 'phases'), rerun),
)
"""The stages of a run, in order."""


def release_tags(repo: Path) -> list[str]:
    """A release tag of every package and pep of `repo`, at its current version, so none of them is new."""
    packages = {**PACKAGES, 'pep-tools': 'pep/tools'}
    tags = [f'{p}@v{_version(repo / f / "pyproject.toml")}' for p, f in packages.items()]
    peps = sorted(p.parent.name for p in (repo / 'pep' / 'pipelines').glob('*/pyproject.toml'))
    return tags + [f'pep-{name.replace("_", "-")}@v2000.1.1' for name in peps]


def prerequisites(which: Callable[[str], str | None] = shutil.which, run_command: Shell = shell) -> list[str]:
    """What the run is missing: gh, act at its pinned version, a running Docker and a GitHub token."""
    problems = [
        f'{tool} is not installed: {hint}'
        for tool, hint in (
            ('gh', 'brew install gh, then gh auth login'),
            ('act', f'brew install act (tested with {ACT_VERSION})'),
            ('docker', 'install Docker Desktop or colima'),
        )
        if not which(tool)
    ]
    if problems:
        return problems
    if ACT_VERSION not in (found := run_command(['act', '--version'], Path.cwd(), {})):
        problems.append(f'act is {found.strip()}, the run is tested with {ACT_VERSION}')
    try:
        run_command(['docker', 'info'], Path.cwd(), {})
    except CommandError:
        problems.append('Docker is not running: start Docker Desktop or colima')
    if not os.environ.get('GITHUB_TOKEN'):
        problems.append('GITHUB_TOKEN is unset: run make pep-e2e, which takes it from gh auth token')
    return problems


def missing_expectations(stages: Sequence[Stage], snapshot: Path) -> list[str]:
    """The core point ids the stages name that `snapshot` lacks, as `<stage>: <id>`."""
    ids = {line.split(':', 2)[1] for line in snapshot.read_text().splitlines() if line.count(':') >= 3}
    return [f'{s.name}: {e}' for s in stages for e in s.expectations if e not in ids]


def main(
    argv: Sequence[str] | None = None,
    stages: Sequence[Stage] = STAGES,
    root: Path = ROOT,
    run_command: Shell = shell,
    which: Callable[[str], str | None] = shutil.which,
    source: Path = SOURCE,
) -> int:
    """Run the e2e, or remove the runs `root` kept; return the exit code."""
    parser = argparse.ArgumentParser(prog='pep_e2e', description=__doc__.split('\n\n')[0])
    parser.add_argument('--keep', action='store_true', help='keep the temporary repository after a success')
    parser.add_argument('--clean', action='store_true', help=f'remove the runs kept in {root}')
    args = parser.parse_args(argv)
    if args.clean:
        shutil.rmtree(root, ignore_errors=True)
        print(f'removed {root}')
        return 0
    if problems := prerequisites(which, run_command):
        print('pep e2e cannot start:', *problems, sep='\n  ', file=sys.stderr)
        return 1
    if missing := missing_expectations(stages, source / 'pep' / 'EXPECTATIONS'):
        print('pep e2e stages name core points missing from pep/EXPECTATIONS:', *missing, sep='\n  ', file=sys.stderr)
        return 1
    root.mkdir(parents=True, exist_ok=True)
    run = Run(Path(tempfile.mkdtemp(prefix='run-', dir=root)), source, run_command)
    stage = stages[0]
    try:
        for stage in stages:
            print(f'pep e2e: {stage.name}', flush=True)
            stage.steps(run)
    except CommandError as error:
        _report(run, stage, error.command, error.output)
        return 1
    except KeyboardInterrupt:
        _report(run, stage, run.last, 'interrupted')
        return 130
    print(f'pep e2e: every stage passed; releases {", ".join(run.releases)}')
    if args.keep:
        print(f'kept {run.folder}')
    else:
        shutil.rmtree(run.folder)
    return 0


def _report(run: Run, stage: Stage, command: Sequence[str], output: str) -> None:
    """Report a failed or interrupted run, which keeps its folder."""
    tail = '\n'.join(output.strip().splitlines()[-40:])
    print(
        f'pep e2e failed in stage {stage.name}\n  command: {" ".join(command)}\n  kept: {run.folder}\n'
        f'  clean up: make pep-e2e-clean\n{tail}',
        file=sys.stderr,
    )


def _version(pyproject: Path) -> str:
    """The version in `pyproject`."""
    return tomllib.loads(pyproject.read_text())['project']['version']


if __name__ == '__main__':
    sys.exit(main())
