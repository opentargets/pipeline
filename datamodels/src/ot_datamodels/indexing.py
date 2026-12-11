"""How a search dataset is indexed in OpenSearch, declared on its model as `opensearch = Indexed(...)`.

A search dataset is one index named after its `dataset_name`, loaded from the JSON-lines documents pts writes to
`search/<dataset_name>`. The rest is derived by pos: the index name prefixed with the release's namespace, and its
mappings and settings from pos's `config/opensearch/<mappings>.json`.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Indexed:
    """How a search dataset is indexed: the pos mappings file its index is created with.

    Attributes:
        mappings: the stem of the index's mappings and settings file in pos's `config/opensearch/`.
    """

    mappings: str

    def __post_init__(self) -> None:
        if not self.mappings or '/' in self.mappings or self.mappings.endswith('.json'):
            raise ValueError(f'mappings is the stem of a file in config/opensearch, not {self.mappings!r}')
