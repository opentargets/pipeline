"""Tests that the core points of the pep documents agree with pep-tools, by id."""

import re
import shlex
from pathlib import Path

import pytest

from pep_tools.cli import parser
from pep_tools.expectations import DOCUMENTS, check, extract
from pep_tools.runners import Runner
from pep_tools.status import Phase

REPO = Path(__file__).resolve().parents[3]
"""The repository these tests run in."""
SKILL = '.agents/skills/pep-run/SKILL.md'
"""The skill for building a member, whose commands are checked too."""
COMMAND = re.compile(r'(?:^|(?<=\s)|(?<=`))(?<!-C )pep[ \t]+(?P<args>[a-z][^`#\n]*)')
"""A `pep` command written in a document, outside `make -C pep …`, up to a closing backtick or a comment."""
PLACEHOLDER = re.compile(r'<[^>]+>')
"""A placeholder of a documented command, e.g. `<name>` or `<PR base>`."""
ALTERNATIVE = re.compile(r'\s*\|\s*[^\s\]]+')
"""An alternative after the first of a documented command, e.g. ` | --write` of `[--check | --write]`."""
EXAMPLES = {'<n>': '1', '<runner>': 'vm', '<phase>': 'development', '<tag>': 'pep-demo@v2026.12.11'}
"""The value a placeholder takes in a parsed command, `demo` when unlisted."""


def core(step_id: str) -> str:
    """The text of the core point `step_id` of the pep documents."""
    [text] = [p.text for p in extract(REPO) if p.step_id == step_id]
    return text


def documented_commands() -> list[str]:
    """Every `pep` command the pep documents write, in code spans and code blocks."""
    commands = []
    for document in (*DOCUMENTS, SKILL):
        text = (REPO / document).read_text()
        code = re.findall(r'```[a-z]*\n(.*?)```', text, re.DOTALL) + re.findall(r'`([^`\n]+)`', text)
        commands += [m['args'].strip() for block in code for m in COMMAND.finditer(block)]
    return commands


def test_the_snapshot_matches_the_documents() -> None:
    assert check(REPO).problems == ()


def test_the_phases_core_point_names_the_phases_in_order_and_the_return_from_prod() -> None:
    text = core('phases')
    named = re.findall('|'.join(p.value for p in Phase), text.split(';')[0])
    assert named == [p.value for p in Phase]
    assert 'from prod a member may return to any earlier phase' in text
    assert all(Phase.PROD.reaches(p) for p in Phase if p is not Phase.PROD)


def test_the_skill_names_every_runner_the_scaffold_writes() -> None:
    assert f'--runs-on {"|".join(r.value for r in Runner)}' in (REPO / SKILL).read_text()


@pytest.mark.parametrize('command', documented_commands())
def test_every_documented_pep_command_parses(command: str) -> None:
    filled = PLACEHOLDER.sub(lambda m: EXAMPLES.get(m[0], 'demo'), ALTERNATIVE.sub('', command))
    words = [w for w in shlex.split(filled.replace('[', ' ').replace(']', ' ')) if w not in {'…', '...'}]
    try:
        parser().parse_args(words)
    except SystemExit as e:
        pytest.fail(f'pep {command} does not parse: exit {e.code}')
