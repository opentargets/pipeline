import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from pps.core import main
from pps.decisions import decisions_for, export, load


def check(root: Path) -> list[str]:
    """Problems with the records under `root`, as `<path>: <message>`."""
    return load(root)[1]

PPS_SCRIPT = Path(sys.executable).parent / 'pps'
PPS_WIDE = 'docs/decisions'
SOURCE = 'docs/sources/gwas_catalog/decisions'
DAG_PPS_YAML = 'orchestration/src/orchestration/dags/gwas_catalog_top_hits/pps.yaml'

BODY = """
## Context

Members isolate dependencies [uv-workspace]. A [link](https://docs.astral.sh) and
`list[str]` are no citations.

```python
x: dict[str, int] = {}
```

## Decision

Use a workspace.

## Consequences

One lockfile [uv-workspace].
"""


def frontmatter(record_id: int = 1, **fields) -> dict:
    return {
        'id': record_id,
        'title': 'Use a uv workspace',
        'status': 'accepted',
        'date': '2026-12-09',
        'supersedes': [],
        'superseded_by': None,
        'scope': {'paths': ['pps/pyproject.toml'], 'members': []},
        'evidence': [{'id': 'uv-workspace', 'source': 'pps/pyproject.toml', 'claim': 'pps is a uv workspace.'}],
        **fields,
    }


def write(root: Path, folder: str, name: str, fields: dict | None = None, body: str = BODY) -> Path:
    path = root / folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    head = yaml.safe_dump(fields if fields is not None else frontmatter(int(name[:4])), sort_keys=False)
    path.write_text(f'---\n{head}---\n{body}')
    return path


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A pps workspace root inside a repository root (`tmp_path`)."""
    return tmp_path / 'pps'


def test_valid_records_in_both_folders_pass(root: Path):
    write(root, PPS_WIDE, '0001-use-a-uv-workspace.md')
    write(root, SOURCE, '0001-ingest-top-hits.md')

    assert check(root) == []


def test_no_records_pass(root: Path):
    root.mkdir()

    assert check(root) == []


@pytest.mark.parametrize(
    ('change', 'message'),
    [
        ({'title': None}, 'title'),
        ({'status': 'rejected'}, 'status'),
        ({'date': 'yesterday'}, 'date'),
        ({'owner': 'me'}, 'owner'),
        ({'scope': {'paths': [], 'members': []}}, 'scope'),
        ({'scope': {'paths': [], 'members': ['spark']}}, 'members'),
        ({'evidence': [{'id': 'x', 'source': 'y'}]}, 'claim'),
        ({'status': 'superseded'}, 'superseded_by'),
        ({'superseded_by': 2}, 'superseded_by'),
    ],
)
def test_invalid_frontmatter_is_rejected(root: Path, change: dict, message: str):
    path = write(root, PPS_WIDE, '0001-use-a-uv-workspace.md', frontmatter(1, **change))

    problems = check(root)

    assert len(problems) == 1
    assert problems[0].startswith(f'{path.relative_to(root.parent)}: ')
    assert message in problems[0]


@pytest.mark.parametrize('text', ['no frontmatter\n', '---\nid: [1\n---\n', '---\n- 1\n---\n', '---\nid: 1\n'])
def test_unreadable_frontmatter_is_rejected(root: Path, text: str):
    path = root / PPS_WIDE / '0001-use-a-uv-workspace.md'
    path.parent.mkdir(parents=True)
    path.write_text(text)

    problems = check(root)

    assert len(problems) == 1
    assert 'frontmatter' in problems[0]


def test_id_mismatch_is_rejected(root: Path):
    write(root, PPS_WIDE, '0002-use-a-uv-workspace.md', frontmatter(1))

    problems = check(root)

    assert problems == ['pps/docs/decisions/0002-use-a-uv-workspace.md: id 1 does not match the file name number 0002']


@pytest.mark.parametrize(
    'name', ['1-use-a-workspace.md', '0001_use_a_workspace.md', '0001-Use-A-Workspace.md', '0001.md']
)
def test_malformed_file_name_is_rejected(root: Path, name: str):
    write(root, PPS_WIDE, name, frontmatter(1))

    problems = check(root)

    assert len(problems) == 1
    assert 'NNNN-<kebab-slug>.md' in problems[0]


def test_duplicate_id_in_one_folder_is_rejected(root: Path):
    write(root, PPS_WIDE, '0001-use-a-uv-workspace.md')
    write(root, PPS_WIDE, '0001-split-core.md')

    problems = check(root)

    assert len(problems) == 2
    assert all('id 1 is used by more than one record' in p for p in problems)


@pytest.mark.parametrize('section', ['Context', 'Decision', 'Consequences'])
def test_missing_section_is_rejected(root: Path, section: str):
    write(root, PPS_WIDE, '0001-use-a-uv-workspace.md', body=BODY.replace(f'## {section}\n', ''))

    problems = check(root)

    assert problems == [f'pps/docs/decisions/0001-use-a-uv-workspace.md: missing section "## {section}"']


def test_section_inside_a_code_block_does_not_count(root: Path):
    body = BODY.replace('## Consequences\n', '```\n## Consequences\n```\n')
    write(root, PPS_WIDE, '0001-use-a-uv-workspace.md', body=body)

    assert check(root) == ['pps/docs/decisions/0001-use-a-uv-workspace.md: missing section "## Consequences"']


def test_two_way_supersede_link_passes(root: Path):
    write(root, PPS_WIDE, '0001-old.md', frontmatter(1, status='superseded', superseded_by=2))
    write(root, PPS_WIDE, '0002-new.md', frontmatter(2, supersedes=[1]))

    assert check(root) == []


def test_superseded_by_without_supersedes_is_rejected(root: Path):
    write(root, PPS_WIDE, '0001-old.md', frontmatter(1, status='superseded', superseded_by=2))
    write(root, PPS_WIDE, '0002-new.md', frontmatter(2))

    assert check(root) == ['pps/docs/decisions/0001-old.md: superseded by 2, but 2 does not list 1 in supersedes']


def test_supersedes_without_superseded_by_is_rejected(root: Path):
    write(root, PPS_WIDE, '0001-old.md', frontmatter(1))
    write(root, PPS_WIDE, '0002-new.md', frontmatter(2, supersedes=[1]))

    assert check(root) == ['pps/docs/decisions/0002-new.md: supersedes 1, but 1 is not superseded by 2']


def test_supersede_link_to_a_missing_record_is_rejected(root: Path):
    write(root, PPS_WIDE, '0001-old.md', frontmatter(1, status='superseded', superseded_by=3))

    assert check(root) == [
        'pps/docs/decisions/0001-old.md: superseded by 3, which does not exist in pps/docs/decisions'
    ]


def test_supersede_links_stay_within_one_folder(root: Path):
    write(root, PPS_WIDE, '0001-old.md', frontmatter(1, status='superseded', superseded_by=2))
    write(root, SOURCE, '0002-new.md', frontmatter(2, supersedes=[1]))

    assert len(check(root)) == 2


def test_undefined_evidence_reference_is_rejected(root: Path):
    write(
        root, PPS_WIDE, '0001-use-a-uv-workspace.md', body=BODY.replace('One lockfile [uv-workspace]', 'One [lockfile]')
    )

    assert check(root) == ['pps/docs/decisions/0001-use-a-uv-workspace.md: undefined evidence reference [lockfile]']


PROBE = 'claim [spec-a][spec-b] and [spec-c]: x, [Spec-D], [1], - [x] done\n'


def _undefined(problems: list[str]) -> list[str]:
    return [p.rpartition('undefined evidence reference ')[2] for p in problems if 'undefined evidence' in p]


def test_every_bracketed_token_outside_code_and_inline_links_is_a_citation(root: Path):
    write(root, PPS_WIDE, '0001-use-a-uv-workspace.md', body=BODY.replace('Use a workspace.\n', PROBE))

    assert _undefined(check(root)) == ['[spec-a]', '[spec-b]', '[spec-c]', '[Spec-D]', '[1]', '[x]']


def test_adjacent_and_colon_followed_citations_pass_when_defined(root: Path):
    evidence = [{'id': i, 'source': 's', 'claim': 'c'} for i in ('uv-workspace', 'spec-a', 'spec-b', 'spec-c')]
    body = BODY.replace('Use a workspace.\n', 'claim [spec-a][spec-b] and [spec-c]: x\n')
    write(root, PPS_WIDE, '0001-use-a-uv-workspace.md', frontmatter(1, evidence=evidence), body=body)

    assert check(root) == []


def test_task_list_markers_are_no_citations(root: Path):
    body = BODY.replace('Use a workspace.\n', '- [ ] open\n- [x] done\n  * [X] nested\n')
    write(root, PPS_WIDE, '0001-use-a-uv-workspace.md', body=body)

    assert check(root) == []


def test_duplicate_evidence_id_is_rejected(root: Path):
    evidence = [{'id': 'uv-workspace', 'source': 'a', 'claim': 'b'}] * 2
    write(root, PPS_WIDE, '0001-use-a-uv-workspace.md', frontmatter(1, evidence=evidence))

    problems = check(root)

    assert len(problems) == 1
    assert 'uv-workspace' in problems[0]


@pytest.fixture
def scoped(root: Path) -> Path:
    write(root, PPS_WIDE, '0001-spark-member.md', frontmatter(1, scope={'paths': [], 'members': ['pps-spark']}))
    write(root, PPS_WIDE, '0002-every-member.md', frontmatter(2, scope={'paths': ['pps/sources/**'], 'members': []}))
    write(root, PPS_WIDE, '0003-dag-files.md', frontmatter(3, scope={'paths': ['orchestration/**/dags/*/pps.yaml']}))
    write(root, PPS_WIDE, '0004-core.md', frontmatter(4, scope={'paths': [], 'members': ['pps']}))
    write(root, PPS_WIDE, '0005-proposed.md', frontmatter(5, status='proposed', scope={'members': ['pps-spark']}))
    write(root, PPS_WIDE, '0006-old.md', frontmatter(6, status='superseded', superseded_by=7, scope={'paths': ['**']}))
    write(root, PPS_WIDE, '0007-new.md', frontmatter(7, supersedes=[6], scope={'paths': ['pps/docs/**']}))
    write(
        root, SOURCE, '0001-gwas.md', frontmatter(1, scope={'paths': [DAG_PPS_YAML], 'members': ['pps-gwas-catalog']})
    )
    return root


def ids(decisions) -> list[tuple[str, int]]:
    return [(d.path.parent.parent.name, d.frontmatter.id) for d in decisions]


@pytest.mark.parametrize(
    ('path', 'expected'),
    [
        ('pps/sources/spark/src/pps_spark/session.py', [('docs', 1), ('docs', 2)]),
        ('pps/sources/spark', [('docs', 1), ('docs', 2)]),
        ('pps/sources/gwas_catalog/src/pps_gwas_catalog/steps.py', [('docs', 2), ('gwas_catalog', 1)]),
        ('pps/docs/sources/gwas_catalog/status.yaml', [('docs', 7), ('gwas_catalog', 1)]),
        ('pps/docs/decisions/0001-spark-member.md', [('docs', 7)]),
        (DAG_PPS_YAML, [('docs', 3), ('gwas_catalog', 1)]),
        ('orchestration/src/orchestration/dags/aida_ingestion/pps.yaml', [('docs', 3)]),
        ('pps/src/pps/core.py', [('docs', 4)]),
        ('pps/uv.lock', [('docs', 4)]),
        ('pts/src/pts/core.py', []),
    ],
)
def test_lookup_lists_accepted_decisions_covering_a_path(scoped: Path, path: str, expected: list):
    assert ids(decisions_for(scoped, path)) == expected


def test_export_lists_every_frontmatter_as_json(root: Path):
    write(root, PPS_WIDE, '0001-use-a-uv-workspace.md')
    write(root, SOURCE, '0001-ingest-top-hits.md', frontmatter(1, status='proposed'))

    records = json.loads(export(root))

    assert [(r['path'], r['id'], r['status']) for r in records] == [
        ('pps/docs/decisions/0001-use-a-uv-workspace.md', 1, 'accepted'),
        ('pps/docs/sources/gwas_catalog/decisions/0001-ingest-top-hits.md', 1, 'proposed'),
    ]
    assert records[0]['date'] == '2026-12-09'
    assert records[0]['scope'] == {'paths': ['pps/pyproject.toml'], 'members': []}
    assert records[0]['evidence'][0]['id'] == 'uv-workspace'


def pps(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run([PPS_SCRIPT, *args], capture_output=True, text=True, check=False, cwd=cwd)


def test_cli_check_fails_with_a_message_per_file(root: Path):
    write(root, PPS_WIDE, '0001-use-a-uv-workspace.md', body='')
    write(root, PPS_WIDE, '0002-split-core.md', frontmatter(1))

    result = pps('adr', '--root', str(root), 'check')

    assert result.returncode == 1
    assert 'pps/docs/decisions/0001-use-a-uv-workspace.md: missing section' in result.stderr
    assert 'pps/docs/decisions/0002-split-core.md: id 1 does not match' in result.stderr


def test_cli_check_passes_on_valid_records(root: Path):
    write(root, PPS_WIDE, '0001-use-a-uv-workspace.md')

    result = pps('adr', '--root', str(root), 'check')

    assert result.returncode == 0, result.stderr
    assert '1 decision record' in result.stdout


def test_cli_for_prints_covering_decisions(scoped: Path):
    result = pps('adr', '--root', str(scoped), 'for', DAG_PPS_YAML, cwd=scoped.parent)

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        'pps/docs/decisions/0003-dag-files.md: Use a uv workspace',
        'pps/docs/sources/gwas_catalog/decisions/0001-gwas.md: Use a uv workspace',
    ]


def test_cli_for_takes_a_path_relative_to_the_working_directory(scoped: Path):
    member = scoped / 'sources' / 'spark'
    member.mkdir(parents=True)

    result = pps('adr', '--root', str(scoped), 'for', '.', cwd=member)

    assert result.returncode == 0, result.stderr
    assert len(result.stdout.splitlines()) == 2


def test_cli_for_resolves_a_planned_path_against_the_working_directory(scoped: Path):
    result = pps('adr', '--root', str(scoped), 'for', 'sources/newsrc/pyproject.toml', cwd=scoped)

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ['pps/docs/decisions/0002-every-member.md: Use a uv workspace']


@pytest.mark.parametrize('path', ['../../outside.txt', '/'])
def test_cli_for_rejects_a_path_outside_the_repository(scoped: Path, path: str):
    result = pps('adr', '--root', str(scoped), 'for', path, cwd=scoped)

    assert result.returncode == 1
    assert 'outside the repository' in result.stderr


def test_cli_for_and_export_refuse_invalid_records(root: Path):
    write(root, PPS_WIDE, '0001-use-a-uv-workspace.md', body='')

    assert pps('adr', '--root', str(root), 'for', 'pps/pyproject.toml', cwd=root.parent).returncode == 1
    assert pps('adr', '--root', str(root), 'export').returncode == 1


def test_cli_export_prints_json(root: Path):
    write(root, PPS_WIDE, '0001-use-a-uv-workspace.md')

    result = pps('adr', '--root', str(root), 'export')

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)[0]['title'] == 'Use a uv workspace'


def test_main_dispatches_adr_to_the_decision_tooling():
    """The committed decision records pass the check."""
    with pytest.raises(SystemExit) as exit_info:
        main(['adr', 'check'])

    assert exit_info.value.code == 0


def test_other_invocations_run_the_otter_runner(tmp_path: Path):
    (tmp_path / 'config.yaml').write_text('work_path: ./work\nscratchpad: {}\nsteps:\n  empty: []\n')

    result = pps('-s', 'empty', '-c', 'config.yaml', cwd=tmp_path)

    assert result.returncode == 0, result.stderr
    assert (tmp_path / 'work' / 'manifest.json').exists()
