"""Clinical indications by disease: the `clinical_indication_by_disease_view` view (pts `copy_view`).

The `clinical_indication` rows with a disease, served by disease, then the drug name and disease name of each row.
"""

from collections.abc import Mapping
from typing import ClassVar

from ot_datamodels import DatasetModel, Label, from_output
from ot_datamodels.outputs.clinical_indication import ClinicalIndication
from ot_datamodels.outputs.disease import Disease
from ot_datamodels.outputs.drug_molecule import DrugMolecule
from ot_datamodels.serving import Serving

Id = from_output(ClinicalIndication, 'id', primary_key=True)
DrugId = from_output(ClinicalIndication, 'drugId')
DiseaseId = from_output(ClinicalIndication, 'diseaseId', nullable=False)
MaxClinicalStage = from_output(ClinicalIndication, 'maxClinicalStage')
ClinicalReportIds = from_output(ClinicalIndication, 'clinicalReportIds')
DrugName = from_output(DrugMolecule, 'name', nullable=True)
DiseaseName = from_output(Disease, 'name', nullable=True)


class ClinicalIndicationByDiseaseView(DatasetModel):
    """Clinical indications by disease."""

    dataset_name: ClassVar[str] = 'clinical_indication_by_disease_view'
    dataset_title: ClassVar[str] = 'Clinical indications by disease'
    dataset_description: ClassVar[str] = 'The clinical indications of each disease, as served by disease'
    dataset_tags: ClassVar[tuple[str, ...]] = ClinicalIndication.dataset_tags
    clickhouse: ClassVar[Serving | None] = Serving(
        engine='mergetree',
        order_by=('diseaseId', 'id'),
        low_cardinality=frozenset({'drugId', 'diseaseId', 'drugName', 'diseaseName'}),
    )
    example: ClassVar[dict] = {
        c: ClinicalIndication.example[c] for c in ('id', 'drugId', 'diseaseId', 'maxClinicalStage', 'clinicalReportIds')
    } | {'drugName': DrugMolecule.example['name'], 'diseaseName': Disease.example['name']}
    labels: ClassVar[Mapping[str, Label]] = {
        'drugName': Label(DrugMolecule, 'name', 'drugId'),
        'diseaseName': Label(Disease, 'name', 'diseaseId'),
    }

    id: Id
    drugId: DrugId
    diseaseId: DiseaseId
    maxClinicalStage: MaxClinicalStage
    clinicalReportIds: ClinicalReportIds
    drugName: DrugName
    diseaseName: DiseaseName
