"""The L2G renderer: the files an L2G model's repo holds besides those copied from the run.

pts's `l2g_train` step writes the fitted classifier (`classifier.skops`) and `metrics.json`: the
feature order, each feature's missing rate, the held-out metrics in three weightings, the
hyperparameters and the split statistics. This renderer turns them, with the facts the asset's
`model.yaml` states, into three files:

- `config.json`, what code needs to use the model: the feature order, the preprocessing, the score
  threshold, the SHAP settings, the library pins, and the run the model came from;
- `requirements.txt`, the library pins, one `name==version` per line;
- `README.md`, the model card: front matter with a model-index of the flagged held-out metrics,
  then the card template (`card_template`) filled with the run, the split, the metrics, a feature
  table and the usage snippet (`usage`) pointed at the repo being published to.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

import yaml
from huggingface_hub import EvalResult, ModelCard, ModelCardData
from otter.storage.synchronous.handle import StorageHandle
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from pos.huggingface.errors import HuggingfaceError
from pos.huggingface.release import run_name
from pos.huggingface.renderers import RenderContext

REPO_ID_LINE = re.compile(r"^REPO_ID = '[^']*'$", re.MULTILINE)


class Metric(BaseModel):
    """A row of the card's evaluation table, from `model.yaml`'s `metrics:`.

    >>> m = Metric(key='areaUnderROC', type='roc_auc', label='AUROC', model_index=True)
    >>> m.label, m.model_index
    ('AUROC', True)
    """

    model_config = ConfigDict(extra='forbid', use_attribute_docstrings=True)

    key: str
    """The metric's key in each held-out block of metrics.json (`areaUnderROC`)."""
    type: str
    """The model-index metric type (`roc_auc`)."""
    label: str
    """The metric's name in the card's table and the model-index (`AUROC`)."""
    model_index: bool = False
    """Whether the card's front matter lists its held-out value in the model-index."""


class L2GFacts(BaseModel):
    """The facts an L2G card and config.json state, from the asset's `model.yaml`.

    >>> facts = L2GFacts.load(Path('config/huggingface/locus_to_gene'))
    >>> facts.card_template, facts.license, facts.requirements['xgboost']
    ('card.md.j2', 'mit', '3.4.1')
    >>> [m.label for m in facts.metrics if m.model_index]
    ['AUROC', 'Average precision', 'Top-1 accuracy']
    """

    model_config = ConfigDict(extra='forbid', use_attribute_docstrings=True)

    renderer: str
    """The renderer's name, `l2g`; read by the engine (`Asset`)."""
    name: str
    """The model's name in commit and tag messages; read by the engine (`Asset`)."""
    card_template: str
    """The card's Jinja template, a file in the asset directory."""
    usage: str
    """The card's usage snippet, a file in the asset directory with one `REPO_ID = '...'` line."""
    license: str
    """The model's licence id in the card's front matter (`mit`)."""
    tags: list[str]
    """The card's tags on the Hub."""
    metrics: list[Metric]
    """The rows of the card's evaluation table, in order."""
    config: dict[str, Any]
    """Keys copied into config.json as they are: label, id columns, preprocessing, score threshold, SHAP settings."""
    requirements: dict[str, str]
    """Every library the model needs -> the exact version it was trained with; pinned to pts/uv.lock by a test."""

    @classmethod
    def load(cls, asset_dir: Path) -> L2GFacts:
        return cls.model_validate(yaml.safe_load((asset_dir / 'model.yaml').read_text(encoding='utf-8')))


class L2GMetrics(BaseModel):
    """What the renderer reads from pts's `metrics.json`; other keys pass unread.

    >>> metrics = L2GMetrics.model_validate({
    ...     'features': ['distanceTssMean'], 'featureMissingness': {'distanceTssMean': 0.1},
    ...     'heldOut': {'areaUnderROC': 0.93}, 'heldOutUnitWeighted': {}, 'heldOutPerAssociation': {},
    ...     'split': {'n_train': 1000}, 'hyperparameters': {'max_depth': 5},
    ... })
    >>> metrics.held_out['areaUnderROC'], metrics.missingness['distanceTssMean']
    (0.93, 0.1)

    A feature without a missing rate is refused:

    >>> L2GMetrics.model_validate({
    ...     'features': ['distanceTssMean'], 'featureMissingness': {}, 'split': {},
    ...     'heldOut': {}, 'heldOutUnitWeighted': {}, 'heldOutPerAssociation': {},
    ... })  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    pydantic_core.ValidationError: no missing rate for ['distanceTssMean']
    """

    model_config = ConfigDict(extra='allow', use_attribute_docstrings=True)

    features: list[str]
    """The features in the order the classifier takes them."""
    missingness: dict[str, float] = Field(alias='featureMissingness')
    """Feature -> the share of labelled rows where it has no value; every feature has one."""
    held_out: dict[str, float] = Field(alias='heldOut')
    """Held-out metrics, each row counted once; the model-index takes its values from here."""
    held_out_unit: dict[str, float] = Field(alias='heldOutUnitWeighted')
    """Held-out metrics with the rows' training weights."""
    held_out_association: dict[str, float] = Field(alias='heldOutPerAssociation')
    """Held-out metrics with each association counted once."""
    split: dict[str, Any]
    """Train and held-out row counts (`n_train`, `n_test`, `train.n_positive`, `test.n_positive`)."""

    @model_validator(mode='after')
    def _every_feature_has_a_missing_rate(self) -> Self:
        if missing := [f for f in self.features if f not in self.missingness]:
            raise ValueError(f'no missing rate for {missing}')
        return self


class L2GFiles(BaseModel):
    """The run files an L2G release needs, by repo path; `metrics.json` is read and checked.

    Other files (the splits, the SHAP background) pass unread. `render` validates the files `Bundle.build`
    copied:

    >>> run = L2GFiles.model_validate({  # doctest: +SKIP
    ...     'classifier.skops': Path('work/files/classifier.skops'),
    ...     'metrics.json': Path('work/files/metrics.json'),
    ...     'train.parquet': Path('work/files/train.parquet'),
    ... })
    >>> run.metrics.features[:2]  # doctest: +SKIP
    ['distanceSentinelFootprint', 'distanceSentinelFootprintNeighbourhood']

    Without the classifier:

    >>> L2GFiles.model_validate({'metrics.json': {}})  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    pydantic_core.ValidationError: classifier.skops: Field required
    """

    model_config = ConfigDict(extra='allow', use_attribute_docstrings=True)

    classifier: Path = Field(alias='classifier.skops')
    """The fitted classifier, serialised with skops; copied as it is."""
    metrics: L2GMetrics = Field(alias='metrics.json')
    """pts's metrics.json, read from its local copy and checked."""

    @field_validator('metrics', mode='before')
    @classmethod
    def _read(cls, value: object) -> object:
        return json.loads(Path(value).read_text(encoding='utf-8')) if isinstance(value, str | Path) else value


def render(files: Mapping[str, Path], ctx: RenderContext) -> dict[str, bytes]:
    """Render `config.json`, `requirements.txt` and `README.md` for an L2G model.

    files: the files copied from the run, by repo path; validated as `L2GFiles`, so they must include
        `classifier.skops` and a `metrics.json` that gives every feature a missing rate
    ctx: the run and repo; the asset's `model.yaml` (`L2GFacts`) supplies the card template, the usage
        snippet, the licence, the tags, the evaluation rows, the config facts and the library pins

    The training date is the day the run's `classifier.skops` was last written; a store that reports
    no modification time fails the render. The model-index lists the `heldOut` value of each metric
    flagged `model_index`; the card's table shows every metric in all three weightings. The usage
    snippet's one `REPO_ID = '...'` line is set to `ctx.repo_id`, so the scratch repo's card loads
    from the scratch repo.
    """
    run = L2GFiles.model_validate(files)
    facts = L2GFacts.load(ctx.asset_dir)
    metrics = run.metrics
    trained_on = _trained_on(ctx.sources['classifier.skops'])

    config = {
        'task': 'tabular-classification',
        'features': metrics.features,
        **facts.config,
        'requirements': facts.requirements,
        'source': {'run': ctx.source, 'trained_on': trained_on},
    }
    card_data = ModelCardData(
        language='en',
        license=facts.license,
        library_name='sklearn',
        pipeline_tag='tabular-classification',
        tags=facts.tags,
        model_name=ctx.repo_id.rsplit('/', maxsplit=1)[-1],
        eval_results=[
            EvalResult(
                task_type='tabular-classification', task_name='Locus-to-gene prioritisation',
                dataset_type='open-targets-l2g-held-out', dataset_name=f'L2G held-out split ({run_name(ctx.source)})',
                metric_type=m.type, metric_name=m.label, metric_value=round(metrics.held_out[m.key], 4),
            )
            for m in facts.metrics
            if m.model_index
        ],
    )  # fmt: skip
    card = ModelCard.from_template(
        card_data,
        template_path=str(ctx.asset_dir / facts.card_template),
        repo_id=ctx.repo_id,
        release=ctx.release,
        run_uri=ctx.source,
        trained_on=trained_on,
        features=metrics.features,
        missingness=metrics.missingness,
        split=metrics.split,
        held_out=metrics.held_out,
        held_out_unit=metrics.held_out_unit,
        held_out_association=metrics.held_out_association,
        metrics=facts.metrics,
        usage=_usage((ctx.asset_dir / facts.usage).read_text(encoding='utf-8'), ctx.repo_id),
    )
    pins = ''.join(f'{name}=={version}\n' for name, version in facts.requirements.items())
    return {
        'config.json': (json.dumps(config, indent=2) + '\n').encode(),
        'requirements.txt': pins.encode(),
        'README.md': str(card).encode(),
    }


def _trained_on(classifier_uri: str) -> str:
    """The day the run's classifier was last written, `YYYY-MM-DD` in UTC."""
    mtime = StorageHandle(classifier_uri).stat().mtime
    if mtime is None:
        raise HuggingfaceError(f'{classifier_uri}: no modification time')
    return datetime.fromtimestamp(mtime, UTC).strftime('%Y-%m-%d')


def _usage(snippet: str, repo_id: str) -> str:
    r"""The usage snippet with its one `REPO_ID` line set to `repo_id`.

    >>> print(_usage("REPO_ID = 'opentargets/locus_to_gene'\nprint(REPO_ID)\n", 'opentargets/locus_to_gene_scratch'))
    REPO_ID = 'opentargets/locus_to_gene_scratch'
    print(REPO_ID)
    """
    if len(REPO_ID_LINE.findall(snippet)) != 1:
        raise HuggingfaceError("usage snippet: needs exactly one line `REPO_ID = '...'`")
    return REPO_ID_LINE.sub(f"REPO_ID = '{repo_id}'", snippet).rstrip('\n')
