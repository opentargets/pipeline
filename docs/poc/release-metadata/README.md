# Release metadata as DCAT-AP 3.0 and ODCS v3.2.0

Proof of concept for [opentargets/issues#4782](https://github.com/opentargets/issues/issues/4782),
on branch `poc/odcs-contracts`.

## What this tries to do

The pipeline publishes a release as parquet folders under `output/`, with a Croissant
descriptor and a custom `manifest.json` for discovery. This PoC publishes the same release
as machine-readable metadata in two open standards:

- **two DCAT-AP 3.0 catalogues** (JSON-LD) — the release entry point and its datasets;
- **one ODCS v3.2.0 data contract** per release (YAML) — one schema object per dataset, its
  schema, the joins between datasets, and what the release's data actually looks like.

The second half matters for the Open Targets use case: the metadata is meant for **AI agents
and analysts** deciding whether a column is useful and how to use it. A data profile of each
released dataset is therefore embedded in the contract, so the answer to "what does this column
imply?" travels with the schema: how often it is populated, how many values it takes, how they
concentrate, its range and list multiplicity.

Three pieces were built:

| Piece | Package | What it does |
| --- | --- | --- |
| Profiler | `pts` (`pts.schemas.dataset.profile`) | Measured facts per dataset and field, written as parquet |
| ODCS renderer | `datamodels` (`ot_datamodels.standards.odcs`) | Models + profile -> one data contract per release |
| DCAT renderer | `pos` (`pos.catalog.dcat`) | Product and datasets catalogues of one release |

Nothing is wired into the pipeline steps, `config.yaml`, or the CLI yet, and Croissant is
untouched.

## Output

Three files are generated for one release, with no memory of other releases:

| File | Contents |
| --- | --- |
| `product-catalog.dcat.jsonld` | Product catalogue of the release: GraphQL API, website, the release database (ClickHouse and OpenSearch disk images as distributions), and a `dcat:catalog` link to the datasets catalogue |
| `datasets-catalog.dcat.jsonld` | The datasets catalogue: one `dcat:Dataset` per dataset, four distributions each (HTTPS and FTP on `ftp.ebi.ac.uk`, GCS, S3), every dataset `dct:conformsTo` the release contract |
| `datasets-datacontract.odcs.yaml` | The release's ODCS v3.2.0 contract: one schema object per dataset, relationships, `observed.*` facts and AI `context.instructions` |

Everything is generated for one release. The documents are named by function, not by version
or product; the release folder and the IRIs carry those. A generated example of the 26.12 run
is in [`example/`](example/), with how it was produced and its validation results.

```mermaid
flowchart LR
  subgraph PCAT["product-catalog.dcat.jsonld"]
    PC["dcat:Catalog<br/>@id …/catalog/26.12"]
    SVC["dcat:DataService ×2<br/>GraphQL API, website"]
    DB["dcat:Dataset<br/>@id …/catalog/26.12/database"]
    IMG["dcat:Distribution ×2<br/>disk_images/clickhouse.tgz<br/>disk_images/opensearch.tgz"]
  end

  subgraph DCAT["datasets-catalog.dcat.jsonld"]
    DC["dcat:Catalog<br/>@id …/catalog/26.12/datasets"]
    DS["dcat:Dataset ×64<br/>@id …/catalog/26.12/datasets/{dataset}"]
    MIR["dcat:Distribution ×4 per dataset<br/>https, ftp, gcs, s3"]
  end

  subgraph ODCS["datasets-datacontract.odcs.yaml"]
    CT["DataContract (ODCS v3.2.0)<br/>id: urn:opentargets:release:platform:26.12"]
    SO["schema object ×64<br/>physicalName: {dataset}/*.parquet"]
    REL["relationships<br/>foreignKey joins"]
    OBS["customProperties: observed.*"]
    INST["context.instructions"]
  end

  PROF[("profiles/profile.parquet<br/>internal input, not in DCAT")]

  PC -->|"dcat:service"| SVC
  SVC -->|"dcat:servesDataset"| DB
  PC -->|"dcat:dataset"| DB
  DB -->|"dcat:distribution"| IMG
  PC -->|"dcat:catalog"| DC
  DC -->|"dcat:dataset"| DS
  DS -->|"dcat:distribution"| MIR
  DS -->|"dct:conformsTo"| CT
  CT -->|"schema"| SO
  SO --> REL
  SO --> OBS
  SO --> INST
  PROF -.->|"observed_from_profile()"| OBS
  PROF -.->|"generated reading"| INST
```

Solid arrows are the predicates that link the resources in the two DCAT documents and the
ODCS contract; dashed arrows are generator inputs, not part of the published metadata. The
profile parquet is not a DCAT dataset: its facts are embedded in the contract as `observed.*`
and in the generated `context.instructions`.

## Why these specifications

### Who is behind them, and why it is safe to depend on them

Both specifications are stewarded by public-interest bodies with open repositories and
versioned releases, not by a single vendor:

- **DCAT 3** is a W3C Recommendation (22 August 2024) from the W3C Dataset Exchange Working
  Group, under the W3C's royalty-free patent commitments and document licence. W3C is the
  standards body behind RDF, JSON-LD, OWL and SHACL, and DCAT is the vocabulary most public
  data portals already speak.
- **DCAT-AP 3.0.0** is an EU application profile of DCAT 3, maintained by the **SEMIC Support
  Centre** under the European Commission's Directorate-General for Digital Services
  (DG DIGIT), with DG CONNECT and the Publications Office of the EU (data.europa.eu). It is
  the profile EU public-sector portals publish, is tied to EU open-data policy (including the
  High-Value Datasets framework), and is published openly on `semiceu.github.io` /
  `interoperable-europe.ec.europa.eu` with public GitHub sources, SHACL shapes and a release
  archive.
- **ODCS v3.2.0** is maintained by **Bitol**, a project of the **Linux Foundation AI & Data
  Foundation**, in the public `bitol-io/open-data-contract-standard` repository under the
  Apache 2.0 licence. Its versions are fixed with a JSON Schema, and the standard is adopted
  by several data-catalogue and data-contract tools (including `datacontract-cli`, which we
  run in `datacontract lint`). The AI-oriented `context` block is part of the standard
  (RFC-0038), not an extension we invented.
- The pieces we rely on are standard jurisdictions: SHACL is a W3C Recommendation, the file
  types and access-right vocabularies are EU Publications Office authority tables, and media
  types are IANA registrations.

In practice that makes the dependency safe and auditable: the specifications are not tied to
one backend or deployment, their shapes/schemas are checked into this repo and pinned in
tests (`pos/tests/catalog/shacl/dcat-ap-3.0.0.ttl`,
`datamodels/tests/schemas/odcs-json-schema-v3.2.0-20261029.json`), and a malformed document
fails CI rather than being discovered by a portal. The rendering code is small and
standard-named: if a later DCAT-AP or ODCS version changes a field or adds a section, it is a
localised change, not a rewrite. And because both vocabularies are open RDF/YAML with stable
IRIs, other consumers can read our metadata without our code.

### DCAT-AP 3.0: the standard for data catalogues

DCAT-AP is the EU application profile of W3C DCAT 3, the vocabulary European data portals and
federated harvesters index. For a bioinformatics resource it buys:

- **Discoverability beyond our site.** A catalogue written in DCAT-AP can be harvested by
  institutional and public meta-catalogues without a bespoke parser: datasets, distributions,
  licences, publishers and access rights have agreed IRIs (Dublin Core, NAL authority tables,
  IANA media types, `http://publications.europa.eu/resource/authority/file-type/PARQUET`, ...).
  Third parties can link, cite and recommend our datasets with standard tools.
- **Validation is mechanical.** DCAT-AP ships SHACL shapes. The vendored shape
  (`pos/tests/catalog/shacl/dcat-ap-3.0.0.ttl`) validates both catalogues in the test suite, so
  a malformed catalogue fails CI instead of silently vanishing from a portal.
- **Rich enough for biological releases.** Titles, descriptions, keywords from the dataset
  models, CC0 or restricted access rights, the same mirrors a curator expects (HTTPS, FTP,
  GCS, S3), and — for the Partner Preview Platform — an explicit rights statement. Datasets
  are identified by release-qualified IRIs (`.../catalog/26.12/datasets/target`), so versions
  can coexist.
- **Two levels match the product.** The product catalogue describes the release: its services
  (GraphQL API, website), the release database they read (`disk_images/*.tgz` as
  distributions) and a `dcat:catalog` link to the datasets catalogue. The datasets catalogue
  holds only the datasets (64 in the 26.12 run). The services declare `dcat:servesDataset` for
  the database, not for the output datasets — they read the database, not the parquet folders.
  A release is a catalogue, not a `dcat:DatasetSeries` (a series is one dataset evolving over
  time; DCAT-AP gives it no distributions).

### ODCS v3.2.0: one contract for the whole release

The Open Data Contract Standard is vendor-neutral YAML with schema validation and tooling
(`datacontract lint`). The advantages for a bioinformatics resource:

- **One contract per release, not one per dataset.** `observed_from_profile` puts the
  product's datasets in a `schema` array — 64 for the 26.12 Platform release, 69 for the Partner
  Preview Platform — each located by the root `servers` (the product's mirrors) plus its
  `physicalName` (`<dataset>/*.parquet`). Joins are expressed once, in one document:
  `relationships` of `type: foreignKey` for top-level columns whose target is in the release
  (119 in the 26.12 contract), while nested references or references outside the release stay
  a `references` custom property. That is the shape of biological data — `targetId`,
  `diseaseId`, `variantId` — and makes the joins machine-readable rather than prose.
- **Nested structures are first-class.** Lists of structs (`transcriptConsequences[]`,
  `go[]`, `hallmarks`) are represented as ODCS `array`/`object` trees with per-field
  constraints (`logicalTypeOptions`: `pattern`, `minLength`, `minimum`/`maximum`, ...) and
  closed vocabularies (`enum` with descriptions from the model's `vocabularies`). That is much
  closer to how genomics/evidence data is shaped than a flat table schema.
- **Model expectations and measured facts are separated.** The schema says what the model
  promises; `observed.*` custom properties say what this release actually holds: support
  (`count`, `nullCount`, `nullFraction`), cardinality (`distinctCount`, `distinctRatio`),
  concentration (`topValue`, `topShare`, `topValues`, `other`), range (`min`, `max`,
  `p25`–`p99`) and list length (`meanElements`, `p95Elements`). Numbers are typed (numeric
  ranges become numbers, dates stay ISO strings) and compact (four significant digits), so the
  contract is readable by humans, agents and parsers.
- **AI context is part of the standard.** ODCS v3.2.0 `context.instructions` (RFC-0038) is a
  structured guidance block for AI agents. Each dataset schema object gets a short reading of
  its notable columns generated deterministically from the observed facts: "never null",
  "null in 73.3% of rows", "constant", "identifier-like", "37 distinct; top: 'lncRNA' 44.3%,
  'protein_coding' 25.5%", "list, mean 34.0 elements (p95 105)", "range 0.577..248936581…".
  The contract root explains how to read the document and its `observed.*` fields. This
  answers "what does this column imply" — e.g. a column that is null for 99.6% of rows is
  only populated for a rare subset, and one with one dominant value is a weak discriminator —
  without asking the model to write SQL first. The generator is a small deterministic rule
  subset (not complete); `constraints` and `verifiedStatements` remain for human curation.
- **Validated, portable, diffable.** The contract validates against the ODCS v3.2.0 JSON
  schema and passes `datacontract lint`; being plain YAML it diffs between releases. It does
  not depend on the pipeline's runtime, language or backend (unlike the Croissant descriptor,
  which is aimed at ML and is tied to a specific curation).

`quality` was deliberately dropped: its checks (`rowCount > 0`, `nullValues`,
`duplicateValues`, `invalidValues`) restated schema constraints (`required`, `unique`,
`primaryKey`, `enum`, `logicalTypeOptions`) and were unused.

### The profile: measured implications, not just statistics

The profiler (`pts/src/pts/schemas/dataset/profile.py`) runs against the release's `output/`
datasets and their models (`discover_datasets()`), one row per dataset and `walk` path
(including nested fields and list elements), with bounded memory:

- support and cardinality (`count`, `nullCount`, `nullFraction`, `distinctCount`,
  `distinctRatio`);
- concentration: exact value counts for primitives with at most `VALUE_LIMIT = 100` distinct
  values, `topValue`, `topShare`, `topValues` (top 20 `{value, count}`) and `other`; above the
  limit `approx_n_unique` (HyperLogLog, capped at the non-null count) and no value counts;
- position: `min`, `max`, `p25`, `p50`, `p75`, `p90`, `p99` for numeric/date paths;
- list multiplicity: `meanElements`, `p95Elements`.

Every number is compact text or float (integers bare, floats to four significant digits). The
profile table is the input to the contract's `observed.*` and `context.instructions`; it is
**not** separately catalogued in DCAT because the contract embeds all its facts. Profiling the
whole 26.12 release (64 datasets, 36.8 GB, 933M rows) takes about a minute on a 24-core
machine.

## Result

Run on the real 26.12 release output in `~/data/otp-26.12/output`:

| File | Size | Validation |
| --- | --- | --- |
| `product-catalog.dcat.jsonld` | 6,770 B / 69 triples | DCAT-AP 3.0 SHACL conforms |
| `datasets-catalog.dcat.jsonld` | 325,108 B / 2,711 triples | DCAT-AP 3.0 SHACL conforms (64 datasets) |
| `datasets-datacontract.odcs.yaml` | 1,226,559 B / 42,768 lines | ODCS v3.2.0 schema valid, `datacontract lint` passes |

The contract has 64 schema objects — the Platform release's 64 datasets — and every one carries
`observed.*` and `context.instructions`. The example was generated with the models from the
26.12 release era (a temporary snapshot, documented in [`example/README.md`](example/README.md))
because the current models gained or renamed fields after 26.12; five datasets would fail
profiling against the current models (`clinical_report`, `drug_molecule`, `drug_warning`,
`evidence_cancer_biomarkers`, `pharmacogenomics`). `odcs_poc.py --tenant platform` filters
models by their `products`, leaving out the five PPP-only models; PPP is a separate product
release with its own catalogues, contract (`tenant: ppp`), restricted access rights and GCS-only
mirror, not part of the Platform release metadata.

An excerpt of the generated AI context for `target`:

```
target: 78,733 rows; primary key: id
- id: identifier-like (78,452 distinct)
- biotype: 37 distinct; top: 'lncRNA' 44.3%, 'protein_coding' 25.5%, 'processed_pseudogene' 12%
- genomicLocation/chromosome: 25 distinct; top: '1' 9%, '2' 7.2%, '6' 5.4%
- genomicLocation/start: range 577..248936581, median 62190522
- go: null in 73.3% of rows; list, mean 34.0 elements (p95 105)
- go[]/evidence: 21 distinct; top: 'IEA' 31.6%, 'TAS' 15.8%, 'IDA' 14.7%
- hallmarks: null in 99.6% of rows
```

and the corresponding `observed.*` custom properties on `target.biotype`:

```yaml
observed.count: 78733
observed.distinctCount: 37
observed.distinctRatio: 0.0004699
observed.nullCount: 0
observed.nullFraction: 0.0
observed.other: 192
observed.topShare: 0.4428
observed.topValue: lncRNA
observed.topValues:
- {value: lncRNA, count: 34866}
- {value: protein_coding, count: 20107}
...
```

Tests cover the three pieces: `pts/tests/test_schema_profile.py` (17 tests),
`datamodels/tests/test_standards_odcs.py` (92 tests, including the ODCS schema validator and
generated contract validation) and `pos/tests/catalog/test_dcat.py` (19 tests, including SHACL
conformance of both catalogues).

## How to reproduce

The 26.12 output predates the current models, so first compose the temporary release-era
datamodels package and put it on `PYTHONPATH` (details and the one product-classification
patch in [`example/README.md`](example/README.md)):

```sh
export PYTHONPATH=/tmp/otp-2612-models
```

Then run from each package's directory (paths are the same demo used above):

```sh
# 1. Profile the release's output datasets into profiles/<dataset>.parquet and profile.parquet
cd pts
uv run --frozen python -m pts.schemas.dataset.profile \
    ~/data/otp-26.12/output /tmp/opencode/profiles-26.12

# 2. Render the ODCS contract for the product, inlining the profile as observed.* and
#    context.instructions; `--tenant` picks the product's models (by `products`) and mirrors
cd ../datamodels
uv run --frozen python scripts/odcs_poc.py --out /tmp/opencode/dcat-poc --release 26.12 \
    --tenant platform --profiles /tmp/opencode/profiles-26.12/profile.parquet \
    --datasets ~/data/otp-26.12/output

# 3. Render the two DCAT-AP 3.0 catalogues
cd ../pos
uv run --frozen python scripts/catalog_poc.py --datasets ~/data/otp-26.12/output \
    --out /tmp/opencode/dcat-poc --release 26.12 --product platform --date 2026-12-10 \
    --database-size clickhouse=81297902925 --database-size opensearch=20231858027
```

Without the bridge (using the current models), profiling the old 26.12 output fails the five
drifted datasets and exits non-zero; `--profiles` accepts `profile.parquet` or the folder
holding it, and `--datasets` also records `observed.bytes`. `--limit` exists on both scripts
for small demos.

## What is not done

- No `pts` step, `pos` task, `config.yaml` entry, DAG or CLI wiring; `outputs/`, `view/`,
  `search/`, `disk_images/` publishing and Croissant are untouched.
- `context.instructions` is a PoC rule subset; `constraints` and `verifiedStatements` are not
  generated.
- `profiles/` parquet files are internal inputs to the contract, not published artefacts; if a
  raw profile table is wanted as a release artefact, a single `profiles/profile.parquet` (or
  an ODCS `context` link) is the natural next step.
- The ODCS contract's `servers` point at mirror folders; the actual publish step (whether
  contracts/catalogues live under `<release>/` on GCS/FTP/S3) is not wired yet.

## Appendix: metadata coverage

A supplementary inventory of the information we want to publish for a release, and where each
item is expressed in the two standards. "DCAT" is the two DCAT-AP 3.0 documents; "ODCS" is the
release data contract.

Status: **included** — generated today; **available** — the standard has a field, not populated
yet; **not carried** — deliberately left out.

### Release, catalogue and services

| Information | DCAT-AP 3.0 | ODCS v3.2.0 | Status |
| --- | --- | --- | --- |
| Product and catalogue title | `dct:title` on the release product catalogue (`Open Targets Platform release 26.12`) and datasets catalogue (`Open Targets Platform Datasets`); release version in the datasets catalogue's `dct:identifier` | contract `name` (`platform-26.12.0`), `tenant` (`platform`) | included |
| Product and catalogue description | `dct:description` on both catalogues (and on each dataset) | contract `description.purpose`; `schema[].description` per dataset | included |
| Release identity and version | `@id` `…/catalog/26.12`, `…/catalog/26.12/datasets`; `dct:identifier` `platform-26.12`, `platform-26.12-datasets`; dataset IRIs `…/datasets/<name>` | `id` `urn:opentargets:release:platform:26.12`, `version: 26.12.0` | included (version is identity, not `dcat:version`) |
| Publication date | `dct:issued` on catalogues, datasets and distributions | `contractCreatedTs` available, not populated | available in ODCS |
| Publisher | `dct:publisher` (`foaf:Agent`: Open Targets) on catalogues and datasets | `team`, `roles` available, not populated | included in DCAT |
| Licence | catalogue `dct:license` and every distribution `dct:license` (CC0 on Platform; none on Partner Preview) | no standard field used | included in DCAT |
| Rights and access restrictions | `dct:rights` + `rdfs:label` statement; `dct:accessRights` NAL `PUBLIC` / `RESTRICTED` on each dataset | — | included in DCAT |
| Homepage | `foaf:homepage` (`foaf:Document`) on the catalogues | — | included in DCAT |
| Catalogue hierarchy | `dcat:catalog` from the product catalogue to the datasets catalogue; `dcat:dataset` members | `schema` array holds all 64 schema objects | included |
| Services (GraphQL API, website) | `dcat:service` → two `dcat:DataService`; `dcat:endpointURL`, `dcat:endpointDescription` (API schema), `dct:format` (IANA media types) | — | included in product catalogue only |
| What the services serve | `dcat:servesDataset` → the release database dataset | — | included |
| Release database (ClickHouse + OpenSearch) | `dcat:dataset` database: two distributions (`disk_images/clickhouse.tgz`, `opensearch.tgz`) with `dcat:accessURL`, `dcat:downloadURL`, `dct:format` NAL TAR, `dcat:compressFormat` IANA gzip, `dcat:byteSize`, `dct:license` | — | included in product catalogue |
| Dataset categories / tags | `dcat:keyword` from model `dataset_tags` (`Target-Disease`, `Target`, `Genetics`, `Drug`, `Ontology`, `Disease`, `Literature` — 7 values across the models) | `schema[].tags` from `dataset_tags` | included — the project's category-like classification today |
| Controlled theme / dataset type | `dcat:theme` — an EU NAL data-theme concept (e.g. `http://publications.europa.eu/resource/authority/data-theme/HEAL`) or a project SKOS scheme declared with `dcat:themeTaxonomy` on the catalogue; `dct:type` for a dataset-type/genre vocabulary | `domain` (contract) or `businessName` (schema object); ODCS has no dedicated category field | available — map the tags (or a new model field) to a controlled scheme if a formal category is wanted; see note below |
| Contact point | `dcat:contactPoint` (vCard) | `team`, `roles` | available |
| Language | `dct:language` | — | available |
| Update frequency | `dct:accrualPeriodicity` (EU frequency NAL) | — | available |
| Provenance / lineage | `dct:provenance`, `prov:wasGeneratedBy` | — | available |
| Related publications / citation | `dct:relation`, `dct:isReferencedBy`, `dct:bibliographicCitation` | — | available |
| Landing page | `dcat:landingPage` | — | available |

### Datasets and distributions

| Information | DCAT-AP 3.0 | ODCS v3.2.0 | Status |
| --- | --- | --- | --- |
| Dataset identity | `@id` `…/catalog/26.12/datasets/<name>`, `dct:identifier <name>` | `schema[].name`; `physicalName: <name>/*.parquet`; `logicalType: object`, `physicalType: table` | included |
| Dataset title | `dct:title` (model `dataset_title`) | `businessName` available, not populated | included in DCAT |
| Dataset description | `dct:description` (model `dataset_description`) | `schema[].description` | included |
| Dataset tags / categories | `dcat:keyword` (from `dataset_tags`) | `schema[].tags` (from `dataset_tags`) | included |
| Controlled theme / dataset type | `dcat:theme` / `dct:type` as above | `domain` (contract) | available |
| Publisher, issue date, access rights | `dct:publisher`, `dct:issued`, `dct:accessRights` | — | included in DCAT |
| Conformance to the data contract | `dct:conformsTo` on every dataset → `datasets-datacontract.odcs.yaml` (typed `dct:Standard`) | the contract itself: `apiVersion: v3.2.0`, `kind: DataContract` | included |
| Mirrors (HTTPS, FTP, GCS, S3) | four `dcat:distribution` per dataset (`#https`, `#ftp`, `#gcp`, `#aws`): `dcat:accessURL` mirror folder, `dct:format` NAL PARQUET, `dcat:mediaType` IANA parquet, `dcat:byteSize`, `dct:license` | root `servers`: `https` and `ftp` custom, `gcs` custom, `s3` type `s3`, each `location` and `format: parquet` | included |
| Direct download URL | `dcat:downloadURL` for single-file distributions (database images); omitted for a folder of parts | — | included where applicable |
| Compression | `dcat:compressFormat` (IANA gzip) for the database `.tgz`; parquet datasets carry their own internal compression | — | included where applicable |
| Checksums | `spdx:checksum` (DCAT 3); the release's `release_data_integrity` / manifest hold hashes | — | available |
| Dataset version | `dcat:version`; today the release version is only in the IRI and identifiers | contract `version` is release-level | available |
| Format and media type | `dct:format` (NAL PARQUET) + `dcat:mediaType` (IANA parquet) | `servers[].format: parquet`; `physicalName: *.parquet` | included |
| Size | `dcat:byteSize` (parquet folder total) | dataset `observed.bytes` (when `--datasets` is given) | included |
| Spatial coverage | `dct:spatial` (GeoNames) | — | available (ontology IDs are not geography) |
| Temporal coverage | `dct:temporal` (`dct:PeriodOfTime`) | — | available |
| Sample distribution | `adms:sample` | — | available |
| Relations to other datasets | `dct:relation` (not used here) | `relationships` — `type: foreignKey`, `from: dataset.column`, `to: dataset.column` for joins inside the release | included in ODCS |
| Inline relations (nested or out-of-release) | — | `customProperties: references` (`{dataset, column}`) where ODCS shorthand cannot resolve | included in ODCS |

### Schema, fields and values (ODCS)

| Information | ODCS v3.2.0 field | Status |
| --- | --- | --- |
| Dataset schema object | `schema[]`: `name`, `logicalType`, `physicalType`, `physicalName`, `description`, `tags` | included |
| Dataset granularity ("one row per target") | `schema[].dataGranularityDescription` | available — models do not state it yet |
| Column tree (nested structs and list elements) | `properties[]`, `items`, nested `properties` | included |
| Column name and type | `name`, `logicalType`, `physicalType` | included |
| Column description | `description` (with `Note` appended) | included |
| Nullability and optional/defaulted columns | `required`; `customProperties: mayBeAbsent: true` for a column with a default | included |
| Primary key and uniqueness | `primaryKey`, `primaryKeyPosition`, `unique` | included |
| Constraints | `logicalTypeOptions`: `pattern`, `minLength`, `maxLength`, `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `minItems`, `maxItems`, `format` | included |
| Closed vocabulary values and descriptions | `enum: [{value, description?}]` | included |
| Vocabulary name | `customProperties: vocabulary` | included |
| Examples | `examples`: one value (or nested value) from the model's `example` row | included |
| Identifier registries / ontology links | `authoritativeDefinitions`: `{url: https://bioregistry.io/<prefix>, type: id_registry}` | included |
| Joins | `relationships` (`foreignKey`) | included (119 in 26.12) |
| References ODCS shorthand cannot express | `customProperties: references` | included |
| Business name, synonyms | `businessName`, `synonyms` | available — models lack them |
| Semantic role (measure / dimension / column) | `semanticType` | available — models lack it |
| Classification / criticality | `classification`, `criticalDataElement` | available |
| Deprecation | `deprecated` | available |
| Transform / derivation | `transformDescription`, `transformLogic`, `transformSourceObjects` | available |
| Partitioning | `partitioned`, `partitionKeyPosition` | available |
| Row-level checks across columns | `quality` (models' `row_checks` were never rendered) | not carried — `quality` was removed from the PoC |
| Contract metadata | `status`, `tenant`, `servers`, `description.purpose`, `contractCreatedTs` (available), `team`/`roles`/`support`/`slaProperties`/`price` (available) | included / available as noted |
| Measured facts — dataset | `customProperties`: `observed.rowCount`, `observed.bytes` | included |
| Measured facts — per path | `customProperties`: `observed.count`, `observed.nullCount`, `observed.nullFraction`, `observed.distinctCount`, `observed.distinctRatio`, `observed.min`, `observed.max`, `observed.p25`, `observed.p50`, `observed.p75`, `observed.p90`, `observed.p99`, `observed.topValue`, `observed.topShare`, `observed.topValues`, `observed.other`, `observed.meanElements`, `observed.p95Elements` | included (non-null facts of the path's type) |
| AI reading of the data | root `context.instructions`; per schema object `context.instructions` generated from `observed` | included (PoC rule subset) |
| AI curated Q&A and negative guidance | `context.verifiedStatements`, `context.constraints` | available — curation, not generated |
| Profile table | — (internal `pts` artefact: `dataset`, `path`, `kind` + the observed facts) | not published / not in DCAT |

### Note on dataset category

The models already carry a small classification, `dataset_tags` — 7 values across all models:
`Target-Disease`, `Target`, `Genetics`, `Drug`, `Ontology`, `Disease`, `Literature`. It is
included today as `dcat:keyword` on every dataset and as `schema[].tags` in the ODCS contract
(`- Target-Disease` is exactly that). So a category-like label is not missing.

What is not present is a *controlled* DCAT theme/type vocabulary. `dcat:keyword` and ODCS
`tags` are free-text descriptors; `dcat:theme` expects a SKOS concept (an EU NAL `data-theme`
concept or a project SKOS concept scheme declared with `dcat:themeTaxonomy` on the catalogue),
and `dct:type` expects a dataset type/genre concept. If the seven tags are meant to be a
formal, machine-readable category, the next step is to publish them as a SKOS scheme and emit
`dcat:theme` (and/or `dct:type`) beside the existing `dcat:keyword`; ODCS has no separate
category field, so `schema[].tags` stays its expression.
