"""Models of the datasets pts writes under `search/` as JSON lines for OpenSearch, one per index.

They are not release outputs, so `discover_datasets()` leaves them out and `discover_models()` adds them. Each is
indexed (`opensearch = Indexed(...)`): the index is named after its `dataset_name` and loads `search/<dataset_name>`.
"""
