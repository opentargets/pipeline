"""Search facets: the `facet_search_disease` and `facet_search_target` datasets, one OpenSearch index each.

Written by pts `search_facet`. A facet is a label in a category and the entities carrying it. The rules follow
the 26.12 run's datasets: most target facets have no `datasourceId`.
"""

from typing import Annotated, ClassVar

from pydantic import Field

from ot_datamodels import DatasetModel
from ot_datamodels.indexing import Indexed


class FacetSearch(DatasetModel):
    """A search facet: a label in a category, and the entities carrying it."""

    dataset_tags: ClassVar[tuple[str, ...]] = ('Search',)
    opensearch: ClassVar[Indexed | None] = Indexed(mappings='facet_search')

    label: str = Field(min_length=1, description='Facet label')
    category: str = Field(min_length=1, description='Facet category')
    entityIds: list[Annotated[str, Field(min_length=1)]] = Field(
        min_length=1, description='Entities carrying the facet'
    )


class FacetSearchDisease(FacetSearch):
    """Disease search facets."""

    dataset_name: ClassVar[str] = 'facet_search_disease'
    dataset_title: ClassVar[str] = 'Search facets - diseases'
    dataset_description: ClassVar[str] = 'Disease and therapeutic area facets of the diseases'
    example: ClassVar[dict] = {
        'label': 'asthma',
        'category': 'Disease',
        'datasourceId': 'EFO_0000270',
        'entityIds': ['EFO_0000270'],
    }

    datasourceId: str = Field(min_length=1, description='Identifier of the facet term')


class FacetSearchTarget(FacetSearch):
    """Target search facets."""

    dataset_name: ClassVar[str] = 'facet_search_target'
    dataset_title: ClassVar[str] = 'Search facets - targets'
    dataset_description: ClassVar[str] = (
        'Facets of the targets: names, symbols, tractability, subcellular locations, GO terms, Reactome pathways and '
        'ChEMBL target classes'
    )
    example: ClassVar[dict] = {
        'label': 'Enzyme',
        'category': 'ChEMBL Target Class',
        'datasourceId': None,
        'entityIds': ['ENSG00000000419'],
    }

    datasourceId: str | None = Field(min_length=1, description='Identifier of the facet term, where it has one')
