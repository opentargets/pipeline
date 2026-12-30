# Generated example (release 26.12, Platform)

These are generated artefacts of the PoC, produced from the 26.12 Platform release output on
2026-12-30. Edit the renderers, not these files.

| File | Size | SHA-256 |
| --- | --- | --- |
| `product-catalog.dcat.jsonld` | 6,770 B | `5329eb7221a270d709ab6f37325f78d28851e8e2b06197c9440c6a3609525c10` |
| `datasets-catalog.dcat.jsonld` | 325,108 B | `ebe5cedee6ce5e3876f497976abb2cc8ceac63a3636b024730ef944ed1cae541` |
| `datasets-datacontract.odcs.yaml` | 1,226,559 B / 42,768 lines | `37116833b7021997d1144035c91aa482988214a532167d7edff8460bb65e3d53` |

The contract has **64 schema objects** (the Platform release's datasets), every one with
`observed.*` and `context.instructions`. The datasets catalogue lists the same 64 datasets.

## How they were generated

The 26.12 output was written before the current `ot_datamodels` models: ten weeks of later
commits added or renamed fields (and marked `biosample_enrichment` PPP-only), so profiling the
old release with the current models would fail five datasets and pollute the contract with
fields the release does not have. The example therefore uses the **models from the release
era** through a temporary "bridge" package, and sets `PYTHONPATH` so all three generators
import those models instead of the editable checkout:

```sh
# 1. Temporarily compose the release-era datamodels package (commit d9197e03: the last datamodels
#    snapshot before 8288a45f added pharmacogenomicsId and the December changes).
#    Its old outputs need its old base, so keep the snapshot and overlay only this branch's new
#    standards/ renderer and vocabularies.py (enum descriptions).
mkdir -p /tmp/otp-2612-models
git archive d9197e03 datamodels/src/ot_datamodels | tar -x --strip-components=2 -C /tmp/otp-2612-models
cp -r datamodels/src/ot_datamodels/standards /tmp/otp-2612-models/ot_datamodels/standards
cp datamodels/src/ot_datamodels/vocabularies.py /tmp/otp-2612-models/ot_datamodels/vocabularies.py
# 26.12 Platform publishes no biosample_enrichment; mark it PPP-only as the current models do.
python - <<'PATCH'
from pathlib import Path
p = Path('/tmp/otp-2612-models/ot_datamodels/outputs/biosample_enrichment.py')
s = p.read_text()
line = "    dataset_name: ClassVar[str] = 'biosample_enrichment'\n"
p.write_text(s.replace(line, line + "    products: ClassVar[tuple[str, ...]] = ('ppp',)\n", 1))
PATCH

export PYTHONPATH=/tmp/otp-2612-models

# 2. Profile the release output (64 Platform datasets, 36.8 GB, ~1 minute)
(cd pts && uv run --frozen python -m pts.schemas.dataset.profile \
    ~/data/otp-26.12/output /tmp/opencode/profiles-26.12)

# 3. Render the ODCS contract for the Platform product (models filtered by `products`,
#    `observed.*` + `context.instructions` inlined from the profile)
(cd datamodels && uv run --frozen python scripts/odcs_poc.py \
    --out /tmp/opencode/dcat-poc --release 26.12 --tenant platform \
    --profiles /tmp/opencode/profiles-26.12/profile.parquet \
    --datasets ~/data/otp-26.12/output)

# 4. Render the two DCAT-AP 3.0 catalogues
(cd pos && uv run --frozen python scripts/catalog_poc.py \
    --datasets ~/data/otp-26.12/output --out /tmp/opencode/dcat-poc \
    --release 26.12 --product platform --date 2026-12-10 \
    --database-size clickhouse=81297902925 --database-size opensearch=20231858027)
```

Profiling succeeds for all 64 datasets with the release-era models (the same run against the
current models fails the five drifted datasets: `clinical_report`, `drug_molecule`,
`drug_warning`, `evidence_cancer_biomarkers`, `pharmacogenomics`).

## Validation

- `product-catalog.dcat.jsonld`: 69 triples, conforms to the vendored DCAT-AP 3.0 SHACL shape.
- `datasets-catalog.dcat.jsonld`: 2,711 triples, conforms to the vendored DCAT-AP 3.0 SHACL
  shape; 64 `dcat:Dataset` entries, no profile datasets.
- `datasets-datacontract.odcs.yaml`: 64 schema objects, valid against the vendored ODCS
  v3.2.0 JSON schema; `datacontract lint` passes. All 64 carry `observed.*` and
  `context.instructions`.

Reviewers can lint the contract directly:

```sh
uvx --from datacontract-cli datacontract lint \
    docs/poc/release-metadata/example/datasets-datacontract.odcs.yaml
```

## Why 64, not 69

`ot_datamodels` has 69 output models; the 5 PPP-only models (`biosample_enrichment`,
`evidence_encore`, `evidence_ot_crispr`, `evidence_ot_crispr_validation`, `otar`) belong to the
Partner Preview Platform, not the Platform release, so `odcs_poc.py --tenant platform` leaves
them out, as `products` declares. PPP is a separate product release with its own metadata:
separate site (`partner-platform.opentargets.org`), catalogues, contract (`tenant: ppp`,
`id: urn:opentargets:release:ppp:26.12`), `RESTRICTED` access rights and rights statement, no
CC0 licence, and only the `gs://open-targets-ppp-data-releases/26.12/output` mirror (no
FTP/AWS). Its contract would have the 69 models (all include `ppp`), but no PPP output is
available locally to profile. The 26.12 Platform release output has 64 dataset folders, matching
the 64 Platform models.
