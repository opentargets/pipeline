"""The L2G renderer: config.json, requirements.txt and the model card from the run's metrics.json."""

import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from huggingface_hub import EvalResult, ModelCard, ModelCardData
from otter.storage.synchronous.handle import StorageHandle
from pydantic import BaseModel, ConfigDict

from pos.huggingface.errors import HuggingfaceError
from pos.huggingface.renderers.base import RenderContext, run_name

REQUIRED = ('metrics.json', 'classifier.skops')


class L2GFacts(BaseModel):
    """The facts an L2G card and config.json state, from the asset's `model.yaml`."""

    model_config = ConfigDict(extra='forbid')

    card_template: str
    license: str
    tags: list[str]
    # metrics.json key, model-index type, label
    metrics: list[tuple[str, str, str]]
    model_index_metrics: int
    config: dict[str, Any]
    requirements: dict[str, str | None]


def render(files: Mapping[str, Path], ctx: RenderContext) -> dict[str, bytes]:
    """config.json, requirements.txt and README.md for an L2G model."""
    facts = L2GFacts.model_validate(dict(ctx.facts))
    for required in REQUIRED:
        if required not in files:
            raise HuggingfaceError(f'files: must include {required}')
    metrics = json.loads(files['metrics.json'].read_text())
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
        **{k: facts.config[k] for k in ('label', 'id_columns', 'preprocessing', 'score_threshold', 'shap')},
        'requirements': {k: v for k, v in facts.requirements.items() if v is not None},
        'source': {'run': ctx.source, 'trained_on': trained_on},
    }
    pins = (f'{k}=={v}' if v else k for k, v in facts.requirements.items())

    held_out = metrics['heldOut']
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
                metric_type=kind, metric_name=label, metric_value=round(held_out[key], 4),
            )
            for key, kind, label in facts.metrics[: facts.model_index_metrics]
        ],
    )
    card = ModelCard.from_template(
        card_data,
        template_path=str(ctx.asset_dir / facts.card_template),
        repo_id=ctx.repo_id,
        ppp=ctx.product == 'ppp',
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
    )
    return {
        'config.json': (json.dumps(config, indent=2) + '\n').encode(),
        'requirements.txt': ''.join(f'{pin}\n' for pin in pins).encode(),
        'README.md': str(card).encode(),
    }
