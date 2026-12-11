"""The OpenSearch indices of a release: one per search dataset model (`opensearch = Indexed(...)`), and pos's own.

A search dataset's index is named after its `dataset_name`, prefixed with the release namespace; it loads the JSON-lines
documents in `search/<dataset_name>` and is created from `config/opensearch/<mappings>.json`. Croissant's metadata,
which pos itself writes, is one document under a fixed id in the `downloads` index. The release metadata document,
which pos writes too, is one document under a fixed id in the `metadata` index, stored but not indexed: the document
is fetched whole, never searched.
"""

from dataclasses import dataclass
from pathlib import Path

from ot_datamodels import DatasetModel
from ot_datamodels.discovery import SEARCH_PACKAGE, discover_datasets, discover_models

#: The mappings and settings files indices are created from, relative to the pos directory.
MAPPINGS_DIR = Path('config/opensearch')


@dataclass(frozen=True)
class Index:
    """One OpenSearch index.

    Attributes:
        name: the index name, before the release prefix.
        input_dir: the folder of its JSON-lines documents, relative to the synced release data.
        mappings: its mappings and settings file.
        document_id: the `_id` of every document, where the index holds one fixed document.
    """

    name: str
    input_dir: str
    mappings: Path
    document_id: str | None = None

    def prefixed(self, prefix: str) -> str:
        """The index's name in a release namespaced `prefix`."""
        return f'{prefix}_{self.name}'


#: Croissant's metadata, written by `ot_croissant` to `croissant/`.
CROISSANT = Index(
    name='downloads', input_dir='croissant', mappings=MAPPINGS_DIR / 'default.json', document_id='croissant'
)

#: The release metadata document, written by `ot_metadata` to `metadata/`.
METADATA = Index(
    name='metadata', input_dir='metadata', mappings=MAPPINGS_DIR / 'stored.json', document_id='metadata'
)


def indexed_search_datasets(product: str | None = None) -> dict[str, type[DatasetModel]]:
    """Every indexed search dataset model (`opensearch` set), by `dataset_name`; for `product`, only those it loads.

    Raises:
        ValueError: if a model outside `ot_datamodels.search` declares `opensearch`.
    """
    search = discover_datasets(SEARCH_PACKAGE)
    if others := sorted(name for name, m in discover_models().items() if m.opensearch and name not in search):
        raise ValueError(f'models {others} declare opensearch: only a search dataset is indexed')
    return {
        name: model
        for name, model in sorted(search.items())
        if model.opensearch is not None and (product is None or product in model.products)
    }


def search_index(model: type[DatasetModel]) -> Index:
    """The index of an indexed search dataset model."""
    if model.opensearch is None:
        raise ValueError(f'{model.dataset_name} is not indexed')
    return Index(
        name=model.dataset_name,
        input_dir=f'search/{model.dataset_name}',
        mappings=MAPPINGS_DIR / f'{model.opensearch.mappings}.json',
    )


def indices(product: str | None = None) -> dict[str, Index]:
    """Every index a product loads, by dataset: croissant's, the metadata's, then the search datasets'."""
    search = {name: search_index(model) for name, model in indexed_search_datasets(product).items()}
    return {'croissant': CROISSANT, 'metadata': METADATA} | search
