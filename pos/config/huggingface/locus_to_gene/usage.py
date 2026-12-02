import json

import xgboost  # import before skops (macOS segfaults otherwise)
import polars as pl
import shap
import skops.io as sio
from huggingface_hub import snapshot_download

REPO_ID = 'opentargets/locus_to_gene'

path = snapshot_download(REPO_ID, revision='main')
with open(f'{path}/config.json') as f:
    config = json.load(f)
model = sio.load(f'{path}/classifier.skops', trusted=sio.get_untrusted_types(file=f'{path}/classifier.skops'))
dtype = config['preprocessing']['dtype']

features = pl.read_parquet(f'{path}/test.parquet')
x = features.select(config['features']).to_numpy().astype(dtype)
scores = model.predict_proba(x)[:, 1]

background = pl.read_parquet(f'{path}/{config["shap"]["background"]}').select(config['features'])
explainer = shap.TreeExplainer(
    model,
    data=shap.maskers.Independent(background.to_numpy().astype(dtype), max_samples=background.height),
    feature_perturbation=config['shap']['feature_perturbation'],
    model_output=config['shap']['model_output'],
)
shap_values = explainer.shap_values(x[:10], check_additivity=False)
