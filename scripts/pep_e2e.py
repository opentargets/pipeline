#!/usr/bin/env python3
# ruff: noqa: T201
"""The pep e2e: walk one throwaway member through the pep process, with no cloud.

    make pep-e2e [KEEP=1]     # GITHUB_TOKEN from gh, then this script
    make pep-e2e-clean        # remove the repositories a failed run kept

The run copies HEAD into a temporary repository with its own history and a local bare
origin, installs pep-tools and orchestration in development mode, and walks the member
`e2e_demo` through the phases of `pep/AGENTS.md`:

1. due-diligence: the scaffold, with its facts, decisions and status;
2. development: the member written from `scripts/tests/fixtures/e2e_demo` (a step on
   Dataproc, Batch and a VM), then `pep release cut` tags main;
3. test: the DAG written from `scripts/tests/fixtures/e2e_demo_dag`, at the latest
   release, loaded in the test environment;
4. prod: the same release, loaded in the prod environment;
5. return: back to development for a change and a refreshed lock, a `.1` release, and
   forward again through test and prod at it.

Each move is a branch merged with `--no-ff` into `main`, as a person approves a PR. After
each merge, act runs the pep jobs of `.github/workflows/check.yaml` on the merge, and
`scripts/pr.py` bumps the packages that changed, as CI does on main. The run also shows
`pep release check` refusing a malformed tag, a tag off main and a tag where the member
is not at development. Each stage names the core points of `pep/EXPECTATIONS` it
exercises; a missing one fails the run before it starts.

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
"""The folder of the throwaway member."""
MEMBER_FIXTURE = Path('scripts/tests/fixtures') / PEP
"""The code the e2e writes in development: a command line on Spark and polars, its test, and its runner files."""
DEPENDENCIES = ('pyspark>=4.1,<4.2', 'polars>=1.30')
"""The dependencies of that code."""
DAG_FIXTURE = Path('scripts/tests/fixtures/e2e_demo_dag')
"""The DAG the e2e writes in test: a step on Dataproc, Batch and a VM."""
REGISTRY = 'europe-west1-docker.pkg.dev/open-targets-genetics-dev/pep'
"""The Artifact Registry repository of pep images."""
OUTPUT = 'gs://ot_orchestration/test/pep_e2e_demo/{env}/{stamp}'
"""The output folder of each environment of the throwaway pep."""
PACKAGES = {'orchestration': 'orchestration', 'pis': 'pis', 'pts': 'pts', 'pos': 'pos', 'datamodels': 'datamodels'}
"""The packages released with rc versions, by folder; `release_tags` adds pep-tools."""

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
    """The release tags of the member, in the order they were cut."""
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

    def approve(self, branch: str, title: str) -> None:
        """Commit the branch, merge and push it to `main` as the approval of PR `prs`, check it with act, bump."""
        self.sh('git', 'add', '-A')
        self.sh('git', 'commit', '-q', '-m', title)
        self.sh('git', 'checkout', '-q', 'main')
        self.sh('git', 'merge', '-q', '--no-ff', branch, '-m', f'Merge pull request #{self.prs} from {branch}')
        self.sh('git', 'push', '-q', 'origin', 'main')
        self.act(branch)
        self.sh('uv', 'run', '--script', 'scripts/pr.py')

    def move(self, branch: str, phase: str, title: str, change: Callable[[Run], None] | None = None) -> None:
        """Move the member to `phase` on the branch `branch`, after `change`, and approve it."""
        self.branch(branch)
        if change is not None:
            change(self)
        self.pep('status', 'advance', PEP, phase, '--pr', str(self.next_pr()))
        self.approve(branch, title)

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

    def cut(self) -> str:
        """Cut the member's next release as its agent does, and return the tag.

        Raises:
            CommandError: If the tag is not the next one of today.
        """
        found = re.search(r'^pushed (\S+) to ', self.pep('release', 'cut', PEP), re.MULTILINE)
        tag = found[1] if found else ''
        same_day = [t for t in self.releases if t.split('@v')[1].split('.')[:3] == _today().split('.')]
        expected = f'{DISTRIBUTION}@v{_today()}' + (f'.{len(same_day)}' if same_day else '')
        if tag != expected:
            raise CommandError(['pep', 'release', 'cut', PEP], f'cut {tag}, not {expected}')
        self.releases.append(tag)
        return tag

    def refuses(self, tag: str, reason: str, target: str = 'main') -> None:
        """Check that `pep release check` refuses `tag` on `target` for `reason`, then delete the tag.

        Raises:
            CommandError: If the check accepts the tag, or refuses it for another reason.
        """
        self.sh('git', 'tag', tag, target)
        try:
            self.pep('release', 'check', tag)
        except CommandError as refused:
            if reason not in refused.output:
                raise CommandError(['pep', 'release', 'check', tag], f'refused, but not for {reason!r}') from refused
        else:
            raise CommandError(['pep', 'release', 'check', tag], f'accepted {tag}, which is {reason}')
        finally:
            self.sh('git', 'tag', '-d', tag)

    def head(self) -> str:
        """The commit of the branch checked out."""
        return self.sh('git', 'rev-parse', 'HEAD').strip()

    def dag_loads(self, env: str) -> None:
        """Select `env` in the member's DAG config and check every DAG loads, as the orchestration tests do."""
        config = self.repo / CONFIG
        config.write_text(re.sub(r'(?m)^env: .*$', f'env: {env}', config.read_text()))
        self.sh(
            'uv', 'run', '--frozen', 'pytest', '-q', 'tests/test_dag_validation.py', cwd=self.repo / 'orchestration'
        )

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

    Every package of the copy is released already, so the release script releases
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


def due_diligence(run: Run) -> None:
    """Due diligence: scaffold the member, with its facts, decisions and status."""
    run.branch('due-diligence')
    run.pep('scaffold', PEP)
    facts = run.repo / MODULE / 'facts.md'
    facts.write_text(facts.read_text() + '\nThe example source of the pep e2e: three genes and their symbols.\n')
    run.next_pr()
    run.approve('due-diligence', f'{PEP}: due diligence on the example source')


def development(run: Run) -> None:
    """Development: write the member, merge, and cut its first release from main."""

    def write(run: Run) -> None:
        shutil.copytree(run.repo / MEMBER_FIXTURE, run.repo / MODULE, dirs_exist_ok=True)
        run.sh('uvx', f'uv@{_uv_pin(run.repo)}', 'add', '--quiet', *DEPENDENCIES, cwd=run.repo / MODULE)
        pyproject = run.repo / MODULE / 'pyproject.toml'
        pyproject.write_text(pyproject.read_text().replace('description = ""', 'description = "The pep e2e member"'))
        decisions = run.repo / MODULE / 'decisions.md'
        decisions.write_text(decisions.read_text() + f'\n## {_today_iso()} Write the dataset as parquet\n')

    run.move('development', 'development', f'{PEP}: write the member', write)
    run.cut()


def on_test(run: Run) -> None:
    """Test: write the DAG at the latest release and load it on test; then show the tag check refusing."""

    def wire(run: Run) -> None:
        shutil.copytree(run.repo / DAG_FIXTURE, run.repo / DAG)
        stamp = dt.datetime.now(dt.UTC).strftime('%Y%m%dT%H%M%S')
        run.set_environment('prod', output=OUTPUT.format(env='prod', stamp=stamp))
        at_release(run, 'test', stamp)

    run.move('test', 'test', f'{PEP}: run on test at {run.releases[-1]}', wire)
    run.refuses(f'{DISTRIBUTION}@v{_today()}.9', f'where {PEP} is at test')
    run.refuses(f'{DISTRIBUTION}@v2026.1.01', 'is not pep-<kebab>@v<YYYY.M.D>[.N]')
    run.branch('off-main')
    run.sh('git', 'commit', '-q', '--allow-empty', '-m', 'a commit no PR merged')
    run.sh('git', 'checkout', '-q', 'main')
    run.refuses(f'{DISTRIBUTION}@v{_today()}.8', 'which is not on origin/main', target='off-main')


def on_prod(run: Run) -> None:
    """Prod: switch the prod environment to the latest release and load it on prod."""
    run.move('prod', 'prod', f'{PEP}: run on prod at {run.releases[-1]}', lambda run: at_release(run, 'prod'))


def return_(run: Run) -> None:
    """Return from prod: change the member and refresh its lock, cut a `.1` release, and go forward to prod at it."""

    def change(run: Run) -> None:
        run.sh('uvx', f'uv@{_uv_pin(run.repo)}', 'lock', '--upgrade', cwd=run.repo / MODULE)
        main = run.repo / MODULE / 'src' / f'pep_{PEP}' / '__main__.py'
        main.write_text(main.read_text().replace("'TP53', 'BRCA1', 'BRCA2']", "'TP53', 'BRCA1', 'BRCA2', 'EGFR']"))
        main.write_text(main.read_text().replace("'ENSG00000139618']", "'ENSG00000139618', 'ENSG00000146648']"))

    run.move('return', 'development', f'{PEP}: add EGFR to the dataset', change)
    run.cut()
    run.move('retest', 'test', f'{PEP}: run on test at {run.releases[-1]}', lambda run: at_release(run, 'test'))
    run.move('reprod', 'prod', f'{PEP}: run on prod at {run.releases[-1]}', lambda run: at_release(run, 'prod'))


def at_release(run: Run, env: str, stamp: str | None = None) -> None:
    """Point `env` at the member's latest release, and a new output folder when `stamp` is given; load the DAG."""
    tag = run.releases[-1]
    values = {'pep_ref': tag, 'image': f'{REGISTRY}/{DISTRIBUTION}:{tag.split("@v")[1]}'}
    if stamp is not None:
        values['output'] = OUTPUT.format(env=env, stamp=stamp)
    run.set_environment(env, **values)
    run.dag_loads(env)


STAGES = (
    Stage('setup', (), setup),
    Stage('due-diligence', ('files', 'phases'), due_diligence),
    Stage('development', ('makefile', 'release', 'phases'), development),
    Stage('test', ('member', 'release', 'phases'), on_test),
    Stage('prod', ('member', 'phases'), on_prod),
    Stage('return', ('phases', 'release'), return_),
)
"""The stages of a run, in order."""


def release_tags(repo: Path) -> list[str]:
    """A release tag of every package of `repo` at its current version, so the bump script finds none new."""
    packages = {**PACKAGES, 'pep-tools': 'pep/tools'}
    return [f'{p}@v{_version(repo / f / "pyproject.toml")}' for p, f in packages.items()]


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


def _uv_pin(repo: Path) -> str:
    """The uv version the repository pins, as `pep scaffold` reads it: the lower bound of pep-tools' `uv_build`."""
    requires = tomllib.loads((repo / 'pep' / 'tools' / 'pyproject.toml').read_text())['build-system']['requires']
    return next(re.search(r'>=\s*([0-9.]+)', r)[1] for r in requires if r.startswith('uv_build'))  # type: ignore[index]


def _today() -> str:
    """Today in UTC as a date version, as `pep release cut` writes it."""
    day = dt.datetime.now(dt.UTC).date()
    return f'{day.year}.{day.month}.{day.day}'


def _today_iso() -> str:
    """Today in UTC as an ISO date."""
    return dt.datetime.now(dt.UTC).date().isoformat()


def _version(pyproject: Path) -> str:
    """The version in `pyproject`."""
    return tomllib.loads(pyproject.read_text())['project']['version']


if __name__ == '__main__':
    sys.exit(main())
