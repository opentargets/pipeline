"""The pts evidence steps in config match the DAG: names, ppp-only flags, edges."""

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[2]
PTS_CONFIG = ROOT / 'pts/config.yaml'
DAG_CONFIG = ROOT / 'orchestration/src/orchestration/dags/config/unified_pipeline.yaml'

assert PTS_CONFIG.is_file(), PTS_CONFIG
assert DAG_CONFIG.is_file(), DAG_CONFIG

PTS = yaml.safe_load(PTS_CONFIG.read_text())['steps']
DAG = yaml.safe_load(DAG_CONFIG.read_text())['steps']
#: the evidence steps; a `_view` step serves one, so reads no literature
EVIDENCE_STEPS = sorted(name for name in DAG if name.startswith('pts_evidence_') and not name.endswith('_view'))
VIEW_STEPS = sorted(name for name in DAG if name.startswith('pts_evidence_') and name.endswith('_view'))
LITERATURE_PREFIXES = ('input/literature', 'intermediate/literature')
DIRECT_ONLY_STEPS = [
    *EVIDENCE_STEPS,
    *VIEW_STEPS,
    'pts_l2g',
    'pts_association',
    'pts_target_view',
    'pts_credible_set_annotation',
    'gentropy_l2g_feature_matrix',
]


def dependencies(name: str) -> set[str]:
    step = DAG.get(name) or {}
    return set(step.get('depends_on') or []) | set(step.get('depends_on_ppp') or [])


def ancestors(name: str) -> set[str]:
    seen: set[str] = set()
    todo = list(dependencies(name))
    while todo:
        dep = todo.pop()
        if dep not in seen:
            seen.add(dep)
            todo.extend(dependencies(dep))
    return seen


def reads_literature(node: object) -> bool:
    if isinstance(node, str):
        return node.startswith(LITERATURE_PREFIXES)
    if isinstance(node, dict):
        return any(reads_literature(v) for v in node.values())
    if isinstance(node, list):
        return any(reads_literature(v) for v in node)
    return False


def test_pts_evidence_steps_match_the_dag() -> None:
    config_steps = {f'pts_{name}' for name in PTS if name.startswith('evidence_')}
    assert config_steps == {*EVIDENCE_STEPS, *VIEW_STEPS}


def test_ppp_only_evidence_steps_stay_ppp_only() -> None:
    for name in ['pts_evidence_encore', 'pts_evidence_validation_lab', 'pts_evidence_ot_crispr']:
        assert DAG[name].get('ppp_only') is True, name


@pytest.mark.parametrize('name', DIRECT_ONLY_STEPS)
def test_no_dependency_is_already_implied(name: str) -> None:
    direct = dependencies(name)
    redundant = sorted(d for d in direct if any(d in ancestors(other) for other in direct if other != d))
    assert not redundant, f'{name} lists {redundant}, already reachable through another dependency'


@pytest.mark.parametrize('name', EVIDENCE_STEPS)
def test_literature_edge_iff_the_step_reads_literature(name: str) -> None:
    tasks = PTS[name.removeprefix('pts_')]
    assert reads_literature(tasks) == ('pis_literature' in ancestors(name)), name


ONTOMA_PORTED_SOURCES = ['gene2phenotype', 'orphanet', 'impc', 'panel_app', 'gene_burden']


@pytest.mark.parametrize('source', ONTOMA_PORTED_SOURCES)
def test_ontoma_ported_sources_have_no_postprocess_step(source: str) -> None:
    assert f'pts_evidence_postprocess_{source}' not in DAG
    assert f'evidence_postprocess_{source}' not in PTS


@pytest.mark.parametrize('source', ONTOMA_PORTED_SOURCES)
def test_association_depends_on_ontoma_ported_sources(source: str) -> None:
    assert f'pts_evidence_{source}' in ancestors('pts_association')


@pytest.mark.parametrize('step', [*(f'evidence_{s}' for s in ONTOMA_PORTED_SOURCES), 'pharmacogenetics'])
def test_ontoma_ported_steps_have_no_pyspark_task(step: str) -> None:
    assert PTS[step], step
    assert all('pyspark' not in task for task in PTS[step]), step
    assert not any(task.get('name', '').startswith('pyspark') for task in PTS[step]), step


def _paths(node: object) -> set[str]:
    if isinstance(node, str):
        return {node}
    if isinstance(node, dict):
        return set().union(*(_paths(v) for v in node.values()))
    if isinstance(node, list):
        return set().union(*(_paths(v) for v in node))
    return set()


def _writers() -> dict[str, set[str]]:
    """Each `output/` dataset to the DAG steps whose tasks write it."""
    found: dict[str, set[str]] = {}
    for step, tasks in PTS.items():
        for task in tasks:
            for spec in [task, *task.get('do', [])]:
                for path in _paths(spec.get('destination')):
                    found.setdefault(path, set()).add(f'pts_{step}')
    return found


@pytest.mark.parametrize(
    'name',
    [
        'pts_target_view',
        'pts_target_prioritisation_view',
        'pts_study_view',
        'pts_variant_view',
        'pts_colocalisation_view',
        'pts_l2g_prediction_view',
        'pts_credible_set_view',
    ],
)
def test_every_output_a_view_step_reads_is_written_by_an_ancestor(name: str) -> None:
    writers = _writers()
    tasks = PTS[name.removeprefix('pts_')]
    reads = {p for task in tasks for p in _paths(task.get('source')) if p.startswith('output/')}
    assert reads, name
    missing = {p: writers.get(p) for p in sorted(reads) if not writers.get(p, set()) & ancestors(name)}
    assert not missing, f'{name} reads outputs no ancestor writes: {missing}'
