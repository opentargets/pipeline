"""The Croissant descriptor of a release, built from its output folder and written as `croissant.json` or NDJSON."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from loguru import logger
from mlcroissant import Context, Metadata

from pos.croissant.crumbs.distribution import PlatformOutputDistribution
from pos.croissant.crumbs.record_sets import PlatformOutputRecordSets
from pos.croissant.curation import InstanceCuration
from pos.croissant.schema import dataset_specs
from pos.run import Run

CITE_AS = r"@article{PMID:39657122, author = {Buniello, Annalisa and Suveges, Daniel and Cruz-Castillo, Carlos and  Llinares, Manuel Bernal and Cornu, Helena and Lopez, Irene and Tsukanov, Kirill and Rold{'a}n-Romero, Juan Mar{'\i}a and Mehta, Chintan and Fumis, Luca and McNeill, Graham and Hayhurst, James D and Martinez Osorio, Ricardo Esteban and Barkhordari, Ehsan and Ferrer, Javier and Carmona, Miguel and Uniyal, Prashant and Falaguera, Maria J and Rusina, Polina and Smit, Ines and Schwartzentruber, Jeremy and Alegbe, Tobi and Ho, Vivien W and Considine, Daniel and Ge, Xiangyu and Szyszkowski, Szymon and Tsepilov, Yakov and Ghoussaini, Maya and Dunham, Ian and Hulcoop, David G and McDonagh, Ellen M and Ochoa, David}, title = {{Open Targets Platform: facilitating therapeutic hypotheses building in drug discovery.}}, journal = {Nucleic Acids Res}, year = {2025}, volume = {53}, number = {D1}, pages = {D1467--D1475}, month = jan, affiliation = {Open Targets, Wellcome Genome Campus, Hinxton, Cambridgeshire CB10 1SD, UK.}, doi = {10.1093/nar/gkae1128}, pmid = {39657122}, pmcid = {PMC11701534}, date-added = {2024-12-16T14:58:07GMT}, date-modified = {2025-02-13T11:33:43GMT}, abstract = {The Open Targets Platform (https://platform.opentargets.org) is a unique, open-source, publicly-available knowledge base providing data and tooling for systematic drug target identification, annotation, and prioritisation. Since our last report, we have expanded the scope of the Platform through a number of significant enhancements and data updates, with the aim to enable our users to formulate more flexible and impactful therapeutic hypotheses. In this context, we have completely revamped our target-disease associations page with more interactive facets and built-in functionalities to empower users with additional control over their experience using the Platform, and added a new Target Prioritisation view. This enables users to prioritise targets based upon clinical precedence, tractability, doability and safety attributes. We have also implemented a direction of effect assessment for eight sources of target-disease association evidence, showing the effect of genetic variation on the function of a target is associated with risk or protection for a trait to inform on potential mechanisms of modulation suitable for disease treatment. These enhancements and the introduction of new back and front-end technologies to support them have increased the impact and usability of our resource within the drug discovery community.},}"  # noqa: E501


@dataclass(frozen=True)
class Release:
    """What a descriptor says of the release besides its datasets.

    Without a `data_integrity_hash` the dataset is declared live and the locations carry no `sha256`.
    """

    product: str
    version: str
    date_published: datetime
    gcp_address: str
    ftp_address: str | None = None
    aws_address: str | None = None
    data_integrity_hash: str | None = None

    @classmethod
    def of_run(cls, run: Run, scratch: bool, date_published: datetime) -> Release:
        """The release of a pos run, published at the run's addresses."""
        addresses = run.output_addresses(scratch)
        return cls(
            product=run.product,
            version=run.release,
            date_published=date_published,
            gcp_address=addresses.gcp,
            ftp_address=addresses.ftp,
            aws_address=addresses.aws,
        )


def dataset_folders(output_dir: Path) -> list[str]:
    """The absolute paths of the folders in `output_dir`, sorted."""
    directory = output_dir.expanduser().resolve()
    if not directory.is_dir():
        raise ValueError(f"The provided path '{output_dir}' is not a valid directory.")
    return sorted(str(folder.resolve()) for folder in directory.iterdir() if folder.is_dir())


def descriptor(release: Release, datasets: Path | Sequence[Path]) -> dict:
    """The JSON-LD descriptor of the release: of every dataset folder in `datasets`, or of the folders listed.

    A folder is named after its dataset; one with no output model is left out with a warning.
    """
    logger.info(f'generating metadata for the {release.product} release')
    ann = InstanceCuration().get(release.product)
    if ann is None:
        raise ValueError(f'no curation for product {release.product!r}')

    folders = dataset_folders(datasets) if isinstance(datasets, Path) else [str(d) for d in datasets]
    modelled = dataset_specs(folders)
    sha256 = release.data_integrity_hash
    ctx = Context(is_live_dataset=True) if sha256 is None else Context()

    return Metadata(
        ctx=ctx,
        name=ann.name,
        description=ann.description,
        cite_as=CITE_AS,
        url=ann.url,
        license=[ann.license],
        version=release.version,
        date_published=release.date_published,
        distribution=(
            PlatformOutputDistribution(ctx)
            .add_ftp_location(release.ftp_address, sha256)
            .add_gcp_location(release.gcp_address, sha256)
            .add_aws_location(release.aws_address, sha256)
            .add_datasets(modelled)
            .get_metadata()
        ),
        record_sets=PlatformOutputRecordSets().add_datasets([spec for _, spec in modelled]).get_metadata(),
    ).to_json()


def write(jsonld: dict, path: Path, ndjson: bool = False) -> None:
    """Write the descriptor to `path`, indented, or on one line as the NDJSON OpenSearch loads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.debug(f'writing metadata to {path}')
    path.write_text(json.dumps(jsonld, indent=None if ndjson else 2) + '\n', encoding='utf-8')
