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
    """A row of the card's evaluation table: a metrics.json key, its model-index type and its label."""

    model_config = ConfigDict(extra='forbid')

    key: str
    type: str
    label: str
    model_index: bool = False


class L2GFacts(BaseModel):
    """The facts an L2G card and config.json state, from the asset's `model.yaml`.

    requirements: every library the model needs, each at the exact version it was trained with
    """

    model_config = ConfigDict(extra='forbid')

    renderer: str
    name: str
    card_template: str
    usage: str
    license: str
    tags: list[str]
    metrics: list[Metric]
    config: dict[str, Any]
    requirements: dict[str, str]

    @classmethod
    def load(cls, asset_dir: Path) -> L2GFacts:
        return cls.model_validate(yaml.safe_load((asset_dir / 'model.yaml').read_text(encoding='utf-8')))


class L2GMetrics(BaseModel):
    """What the renderer reads from pts's `metrics.json`; other keys pass unread.

    >>> L2GMetrics.model_validate({
    ...     'features': ['distanceTssMean'], 'featureMissingness': {}, 'split': {},
    ...     'heldOut': {}, 'heldOutUnitWeighted': {}, 'heldOutPerAssociation': {},
    ... })  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    pydantic_core.ValidationError: no missing rate for ['distanceTssMean']
    """

    model_config = ConfigDict(extra='allow')

    features: list[str]
    missingness: dict[str, float] = Field(alias='featureMissingness')
    held_out: dict[str, float] = Field(alias='heldOut')
    held_out_unit: dict[str, float] = Field(alias='heldOutUnitWeighted')
    held_out_association: dict[str, float] = Field(alias='heldOutPerAssociation')
    split: dict[str, Any]

    @model_validator(mode='after')
    def _every_feature_has_a_missing_rate(self) -> Self:
        if missing := [f for f in self.features if f not in self.missingness]:
            raise ValueError(f'no missing rate for {missing}')
        return self


class L2GFiles(BaseModel):
    """The run files an L2G release needs, by repo path; `metrics.json` is read and checked.

    Other files (the splits, the SHAP background) pass unread.
    """

    model_config = ConfigDict(extra='allow')

    classifier: Path = Field(alias='classifier.skops')
    metrics: L2GMetrics = Field(alias='metrics.json')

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
