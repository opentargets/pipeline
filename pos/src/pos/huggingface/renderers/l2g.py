"""The L2G renderer: config.json, requirements.txt and the model card from the run's metrics.json."""

import json
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from huggingface_hub import EvalResult, ModelCard, ModelCardData
from otter.storage.synchronous.handle import StorageHandle
from pydantic import BaseModel, ConfigDict

from pos.huggingface import run_name
from pos.huggingface.errors import HuggingfaceError
from pos.huggingface.renderers import RenderContext

REQUIRED = ('metrics.json', 'classifier.skops')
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
    def load(cls, asset_dir: Path) -> 'L2GFacts':
        return cls.model_validate(yaml.safe_load((asset_dir / 'model.yaml').read_text(encoding='utf-8')))


def render(files: Mapping[str, Path], ctx: RenderContext) -> dict[str, bytes]:
    """config.json, requirements.txt and README.md for an L2G model."""
    facts = L2GFacts.load(ctx.asset_dir)
    for required in REQUIRED:
        if required not in files:
            raise HuggingfaceError(f'files: must include {required}')
    metrics = json.loads(files['metrics.json'].read_text(encoding='utf-8'))
    features = metrics['features']
    if missing := [f for f in features if f not in metrics['featureMissingness']]:
        raise HuggingfaceError(f'metrics.json: no missingness for {missing}')
    mtime = StorageHandle(ctx.sources['classifier.skops']).stat().mtime
    if mtime is None:
        raise HuggingfaceError(f'{ctx.sources["classifier.skops"]}: no modification time')
    trained_on = datetime.fromtimestamp(mtime, UTC).strftime('%Y-%m-%d')

    config = {
        'task': 'tabular-classification',
        'features': features,
        **facts.config,
        'requirements': facts.requirements,
        'source': {'run': ctx.source, 'trained_on': trained_on},
    }
    pins = (f'{name}=={version}' for name, version in facts.requirements.items())

    held_out = metrics['heldOut']
    usage = _usage(ctx.asset_dir / facts.usage, ctx.repo_id)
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
                metric_type=m.type, metric_name=m.label, metric_value=round(held_out[m.key], 4),
            )
            for m in facts.metrics
            if m.model_index
        ],
    )
    card = ModelCard.from_template(
        card_data,
        template_path=str(ctx.asset_dir / facts.card_template),
        repo_id=ctx.repo_id,
        release=ctx.release,
        run_uri=ctx.source,
        trained_on=trained_on,
        features=features,
        missingness=metrics['featureMissingness'],
        split=metrics['split'],
        held_out=held_out,
        held_out_unit=metrics['heldOutUnitWeighted'],
        held_out_association=metrics['heldOutPerAssociation'],
        metrics=facts.metrics,
        usage=usage,
    )
    return {
        'config.json': (json.dumps(config, indent=2) + '\n').encode(),
        'requirements.txt': ''.join(f'{pin}\n' for pin in pins).encode(),
        'README.md': str(card).encode(),
    }


def _usage(path: Path, repo_id: str) -> str:
    """The usage snippet with its one `REPO_ID` line set to `repo_id`."""
    snippet = path.read_text(encoding='utf-8')
    if len(REPO_ID_LINE.findall(snippet)) != 1:
        raise HuggingfaceError(f"{path}: needs exactly one line `REPO_ID = '...'`")
    return REPO_ID_LINE.sub(f"REPO_ID = '{repo_id}'", snippet).rstrip('\n')
