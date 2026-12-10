"""Tests for the agent guidance: `AGENTS.md` and the skills of the pps workspace.

Every backticked `pps …` or `make …` command in them must name an existing `pps`
subcommand and options, or an existing makefile target. A `make` command runs from the
repository root; `make -C pps …` runs the pps makefile. Every repository path, module and
relative link they name must exist, and every `uvx uv@<version>` must be the uv of the
pps Dockerfile. `pps schema` and step runs need a member's environment, so no document
runs them, or every `pps` command, in core's (`uv run … pps schema`, `uv run … pps …`).
"""

from __future__ import annotations

import re
import shlex
import subprocess
import sys
from functools import cache
from pathlib import Path

import pytest

from pps.core import TOOLS
from pps.local import ENV_OPTION
from pps.workspace import DOCKERFILE, ROOT

REPO = ROOT.parent
AGENTS = ROOT / 'AGENTS.md'
SKILLS = ROOT / '.agents' / 'skills'
SKILL_NAMES = ('pps-members', 'pps-dag-config', 'pps-dag-run', 'pps-tooling')
DOCS = (AGENTS, *(SKILLS / name / 'SKILL.md' for name in SKILL_NAMES))
REPORT = ('files changed', 'commands run', 'PR opened')

CODE = re.compile(r'```[^\n]*\n(.*?)```|`([^`\n]+)`', re.DOTALL)
COMMAND = re.compile(r'^(?:uv run(?: --\S+)* )?(pps|make)(?= |$)(.*)$')
PLACEHOLDER = re.compile(r'<[^>]*>|…')
PATH_TOKEN = re.compile(r'[\w.-]*/[\w./-]*')
MODULE_TOKEN = re.compile(r'(?:orchestration|pps|pps_[a-z0-9_]+)(?:\.[A-Za-z_]\w*)+')
FILE_SUFFIXES = ('.py', '.yaml', '.json', '.md', '.toml', '.lock', '.txt', '.parquet')
LINK = re.compile(r'\]\(([^)\s]+)\)')
UVX = re.compile(r'uvx uv@(\S+)')
CORE_ENV_RUN = re.compile(r'uv run(?: --\S+)* pps (?:schema|-c|--config|-s|--step|…)(?![\w-])')
"""A `pps` command in core's environment that needs a member's: a schema, a step run, or any command."""
UV_IMAGE = re.compile(r'ghcr\.io/astral-sh/uv:([^\s@]+)')
PATH_BASES = (REPO, ROOT, REPO / 'orchestration', REPO / 'orchestration/src/orchestration/dags')
"""The folders a path in the guidance is relative to: the repository, pps, orchestration and its DAG folders."""


def code_tokens(path: Path) -> list[str]:
    """The whitespace-separated tokens of the inline code spans and fenced blocks of a document."""
    return [tok for block, inline in CODE.findall(path.read_text()) for tok in (block or inline).split()]


def missing_paths(path: Path) -> list[str]:
    """The repository paths a document names that exist under none of `PATH_BASES`.

    A path holds a `/`; one with a placeholder, a URI or a remote branch (`origin/…`) is skipped.
    """
    tokens = {m[0].rstrip('.') for tok in code_tokens(path) if (m := PATH_TOKEN.fullmatch(tok.strip('"\'(),:')))}
    return sorted(
        tok
        for tok in tokens
        if not PLACEHOLDER.search(tok)
        and '//' not in tok
        and not tok.startswith('origin/')
        and not any((base / tok).exists() for base in PATH_BASES)
    )


def module_file(module: str) -> Path | None:
    """The source file of a module of orchestration, pps core or a pps member, or None."""
    top, *rest = module.split('.')
    if top == 'orchestration':
        src = REPO / 'orchestration' / 'src'
    elif top == 'pps':
        src = ROOT / 'src'
    else:
        src = ROOT / 'sources' / top.removeprefix('pps_') / 'src'
    base = src / top / Path(*rest) if rest else src / top
    return next((f for f in (base.with_suffix('.py'), base / '__init__.py') if f.is_file()), None)


def missing_modules(path: Path) -> list[str]:
    """The dotted names a document gives that are neither a module nor an attribute defined in one."""
    missing = []
    for tok in {t.strip('"\'(),.:`') for t in code_tokens(path)}:
        if not MODULE_TOKEN.fullmatch(tok) or tok.endswith(FILE_SUFFIXES):
            continue
        if module_file(tok):
            continue
        parent, _, name = tok.rpartition('.')
        source = module_file(parent)
        if not (source and re.search(rf'^(?:class |def )?{re.escape(name)}\b', source.read_text(), re.MULTILINE)):
            missing.append(tok)
    return sorted(missing)


def commands(path: Path) -> list[tuple[str, list[str]]]:
    """The `pps` and `make` commands of a document, as the program and its arguments.

    Each inline code span, and each line of a fenced block, is one candidate. A placeholder
    (`<name>`, `…`) is one argument; `[…]` marks optional arguments, kept; `a|b` keeps `a`.
    """
    found = []
    for block, inline in CODE.findall(path.read_text()):
        for line in block.splitlines() if block else [inline]:
            if not (m := COMMAND.match(line.strip())):
                continue
            text = PLACEHOLDER.sub('PLACEHOLDER', m[2]).replace('[', ' ').replace(']', ' ')
            found.append((m[1], [arg.split('|')[0] for arg in shlex.split(text, comments=True)]))
    return found


@cache
def pps_help(*words: str) -> tuple[int, str]:
    """The exit code and help of `pps <words> -h`."""
    cmd = [sys.executable, '-c', 'from pps.core import main; main()', *words, '-h']
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    return result.returncode, result.stdout + result.stderr


def pps_problem(args: list[str]) -> str | None:
    """Why `pps <args>` names no existing subcommand or option, or None."""
    words = []
    for arg in args:
        if arg.startswith('-') or arg == 'PLACEHOLDER':
            break
        words.append(arg)
    if words and words[0] not in TOOLS:
        return f'`pps {words[0]}` is no tooling subcommand ({", ".join(TOOLS)}), and an Otter run starts with an option'
    code, help_text = pps_help(*words)
    if code != 0:
        return f'`pps {" ".join(words)}` is no command: {help_text.strip().splitlines()[-1]}'
    options = {arg.split('=')[0] for arg in args if arg.startswith('-')} - {ENV_OPTION}
    if missing := sorted(o for o in options if not re.search(rf'(?<![\w-]){re.escape(o)}(?![\w-])', help_text)):
        return f'`pps {" ".join(words)}` has no option {", ".join(missing)}'
    return None


def make_problem(args: list[str]) -> str | None:
    """Why `make <args>` names no existing target, or None. Recursive makes run dry as well."""
    directory = REPO
    if args[:1] == ['-C']:
        directory, args = REPO / args[1], args[2:]
    args = [a.replace('PLACEHOLDER', 'smoke_polars') for a in args]
    result = subprocess.run(['make', '-n', *args], cwd=directory, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        return f'`make {" ".join(args)}` in {directory.relative_to(REPO)} fails: {result.stderr.strip()}'
    return None


def test_the_guidance_documents_exist():
    assert [d for d in DOCS if not d.is_file()] == []


def test_the_claude_skills_folder_links_to_the_agents_skills_folder():
    link = ROOT / '.claude' / 'skills'

    assert link.is_symlink()
    assert link.readlink() == Path('../.agents/skills')


def links(path: Path) -> list[Path]:
    """The targets of the relative Markdown links of a document, resolved from its folder."""
    targets = [target for target in LINK.findall(path.read_text()) if '://' not in target]
    return [(path.parent / target.split('#')[0]).resolve() for target in targets]


@pytest.mark.parametrize('name', SKILL_NAMES)
def test_each_skill_links_to_the_process_and_ends_with_the_report(name: str):
    path = SKILLS / name / 'SKILL.md'
    last_section = ' '.join(path.read_text().rsplit('\n## ', 1)[-1].split())

    assert AGENTS.resolve() in links(path), 'the skill links to pps/AGENTS.md for the process'
    assert last_section.startswith('Report')
    assert all(item in last_section for item in REPORT)


@pytest.mark.parametrize('path', DOCS, ids=lambda p: str(p.relative_to(ROOT)))
def test_every_command_exists(path: Path):
    problems = [
        problem
        for program, args in commands(path)
        if (problem := (pps_problem(args) if program == 'pps' else make_problem(args)))
    ]

    assert problems == []


@pytest.mark.parametrize('path', DOCS, ids=lambda p: str(p.relative_to(ROOT)))
def test_every_link_path_and_module_exists(path: Path):
    assert [link for link in links(path) if not link.exists()] == []
    assert missing_paths(path) == []
    assert missing_modules(path) == []


@pytest.mark.parametrize('path', DOCS, ids=lambda p: str(p.relative_to(ROOT)))
def test_every_uvx_uv_is_the_uv_of_the_dockerfile(path: Path):
    pin = UV_IMAGE.search((ROOT / DOCKERFILE).read_text())

    assert pin is not None
    assert set(UVX.findall(path.read_text())) <= {pin[1]}


def core_env_runs(path: Path) -> list[str]:
    """The code of a document running `pps schema`, a step, or every `pps` command in core's environment."""
    return [
        m[0]
        for block, inline in CODE.findall(path.read_text())
        for line in (block.splitlines() if block else [inline])
        if (m := CORE_ENV_RUN.search(line))
    ]


@pytest.mark.parametrize('path', DOCS, ids=lambda p: str(p.relative_to(ROOT)))
def test_no_schema_or_step_run_in_the_environment_of_core(path: Path):
    assert core_env_runs(path) == []


def test_a_schema_or_step_run_in_the_environment_of_core_is_caught(tmp_path: Path):
    doc = tmp_path / 'doc.md'
    doc.write_text(
        'Run `uv run --frozen pps schema --package pps-x`, `uv run pps -c x.yaml -s s`, '
        '`uv run --frozen pps …`, `uv run --frozen pps adr check`, `pps -c x.yaml -s s`, '
        '`make -C pps schema MEMBER=x`.\n'
    )

    assert core_env_runs(doc) == ['uv run --frozen pps schema', 'uv run pps -c', 'uv run --frozen pps …']


def test_a_command_naming_no_subcommand_or_target_is_caught(tmp_path: Path):
    doc = tmp_path / 'doc.md'
    doc.write_text(
        'Run `pps adr frobnicate`, `pps frobnicate`, `pps scafold x`, `pps schema --bogus`, '
        '`make -C pps nothing`, `pps -c x.yaml -s step`, `make test-pps`.\n'
    )

    problems = [pps_problem(a) if p == 'pps' else make_problem(a) for p, a in commands(doc)]

    assert [problem is not None for problem in problems] == [True, True, True, True, True, False, False]


def test_a_missing_path_module_or_link_is_caught(tmp_path: Path):
    doc = tmp_path / 'doc.md'
    doc.write_text(
        'See [x](nowhere.md), `orchestration/tests/test_nothing.py`, `orchestration.utils.nothing`, '
        '`pps_polars.session.Nothing`, `orchestration/tests/test_dag_validation.py`, '
        '`orchestration.utils.pps_pins`, `pps_polars.session.Session`.\n'
    )

    assert [link.name for link in links(doc) if not link.exists()] == ['nowhere.md']
    assert missing_paths(doc) == ['orchestration/tests/test_nothing.py']
    assert missing_modules(doc) == ['orchestration.utils.nothing', 'pps_polars.session.Nothing']
