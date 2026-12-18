"""Study view: the `study_view` view (pts `study_view`).

Every study row with the ids of its credible sets, then its target symbol, biosample name and description, and the
name of each of its diseases.
"""

from collections.abc import Mapping
from typing import Annotated, ClassVar

from pydantic import Field

from ot_datamodels import Label
from ot_datamodels.derive import label_annotation
from ot_datamodels.outputs.biosample import Biosample
from ot_datamodels.outputs.disease import Disease
from ot_datamodels.outputs.patterns import MD5_HEX
from ot_datamodels.outputs.study import Study
from ot_datamodels.outputs.target import Target
from ot_datamodels.serving import Serving

LABELS: Mapping[str, Label] = {
    'targetApprovedSymbol': Label(Target, 'approvedSymbol', 'geneId'),
    'biosampleName': Label(Biosample, 'biosampleName', 'biosampleFromSourceId'),
    'biosampleDescription': Label(Biosample, 'description', 'biosampleFromSourceId'),
    'diseaseNames': Label(Disease, 'name', 'diseaseIds[]'),
}
TargetApprovedSymbol = label_annotation(LABELS['targetApprovedSymbol'])
BiosampleName = label_annotation(LABELS['biosampleName'])
BiosampleDescription = label_annotation(LABELS['biosampleDescription'])
DiseaseNames = label_annotation(LABELS['diseaseNames'])

# a list element takes no description, so not `from_output`; tests/test_views.py checks it against credible_set.id
_CredibleSetId = Annotated[str, Field(pattern=MD5_HEX)]


class StudyView(Study):
    """Study view."""

    dataset_name: ClassVar[str] = 'study_view'
    dataset_title: ClassVar[str] = 'Study view'
    dataset_description: ClassVar[str] = 'Studies with the identifiers of their credible sets nested in'
    clickhouse: ClassVar[Serving | None] = Serving(
        engine='rocksdb',
        low_cardinality=frozenset({
            'publicationJournal',
            'discoverySamples[]/ancestry',
            'replicationSamples[]/ancestry',
            'condition',
            'targetApprovedSymbol',
            'biosampleName',
            'biosampleDescription',
            'diseaseNames[]',
        }),
    )
    example: ClassVar[dict] = Study.example | {
        'credibleSetIds': ['0002c80bb07a1c4ab11e5b6d2c9e0d6c'],
        'targetApprovedSymbol': Target.example['approvedSymbol'],
        'biosampleName': Biosample.example['biosampleName'],
        'biosampleDescription': Biosample.example['description'],
        'diseaseNames': [Disease.example['name'] for _ in Study.example['diseaseIds']],
    }
    labels: ClassVar[Mapping[str, Label]] = LABELS

    credibleSetIds: list[_CredibleSetId] = Field(description='Credible sets of the study, sorted')
    targetApprovedSymbol: TargetApprovedSymbol
    biosampleName: BiosampleName
    biosampleDescription: BiosampleDescription
    diseaseNames: DiseaseNames
