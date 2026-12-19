"""Disease names for search: the `disease_name_view` view (pts `disease_view`).

One row per disease: its id and its lower-cased id and name, which the API matches a disease search
against for associations rolled up into ancestors.
"""

from typing import ClassVar

from pydantic import Field

from ot_datamodels import DatasetModel, from_output
from ot_datamodels.outputs.disease import Disease
from ot_datamodels.serving import Serving

DiseaseId = from_output(Disease, 'id', primary_key=True)


class DiseaseNameView(DatasetModel):
    """Disease names for search."""

    dataset_name: ClassVar[str] = 'disease_name_view'
    dataset_title: ClassVar[str] = 'Disease names for search'
    dataset_description: ClassVar[str] = 'Every disease with its lower-cased identifier and name, for search'
    clickhouse: ClassVar[Serving | None] = Serving(engine='mergetree', order_by=('id',))
    example: ClassVar[dict] = {
        'id': Disease.example['id'],
        'search': f'{Disease.example["id"]} {Disease.example["name"]}'.lower(),
    }

    id: DiseaseId
    search: str = Field(description='Lower-cased disease identifier and name, separated by a space')
