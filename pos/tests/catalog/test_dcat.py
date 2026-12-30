"""The two DCAT-AP 3.0 catalogues: what they say, and that both conform to the profile."""

import json
import warnings
from dataclasses import replace
from datetime import date
from pathlib import Path

import rdflib
from ot_datamodels.discovery import discover_datasets
from ot_datamodels.spec import dataset_spec
from pyshacl import validate

from pos.catalog.dcat import CATALOGUES, DATABASE_IMAGES, DatasetListing, Release, catalog, product_catalog

SHACL = Path(__file__).parent / 'shacl' / 'dcat-ap-3.0.0.ttl'

MODELS = discover_datasets()

DATASETS = [
    DatasetListing(dataset_spec(MODELS['evidence_intogen']), bytes=2048),
    DatasetListing(dataset_spec(MODELS['target']), bytes=1024),
    DatasetListing(dataset_spec(MODELS['variant']), bytes=None),
]

NAMES = ['evidence_intogen', 'target', 'variant']

PLATFORM_CONTRACT = 'https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/26.12/datasets-datacontract.odcs.yaml'
PPP_CONTRACT = 'gs://open-targets-ppp-data-releases/26.12/datasets-datacontract.odcs.yaml'

GRAPHQL = 'https://api.platform.opentargets.org/api/v4/graphql'
SITE = 'https://platform.opentargets.org'

RELEASE_IRI = 'https://platform.opentargets.org/catalog/26.12'
DATASETS_IRI = f'{RELEASE_IRI}/datasets'
DATABASE_IRI = f'{RELEASE_IRI}/database'


def release(product: str = 'platform') -> Release:
    """The 26.12 release of `product`, at every mirror the product publishes."""
    if product == 'ppp':
        return Release(
            product=product,
            version='26.12',
            date_published=date(2026, 12, 10),
            gcp_address='gs://open-targets-ppp-data-releases/26.12/output/',
        )
    return Release(
        product=product,
        version='26.12',
        date_published=date(2026, 12, 10),
        gcp_address='gs://open-targets-data-releases/26.12/output/',
        ftp_address='https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/26.12/output/',
        aws_address='s3://open-targets-public-data-releases/platform/26.12/output/',
    )


def datasets_of(document: dict) -> dict[str, dict]:
    """The catalogue's `dcat:dataset` entries by their `@id`."""
    return {entry['@id']: entry for entry in document['dcat:dataset']}


def assert_conforms(document: dict) -> None:
    """Validate a document against the vendored DCAT-AP 3.0 SHACL shape."""
    with warnings.catch_warnings():
        # rdflib's JSON-LD parser and pyshacl's Dataset use still warn about deprecations
        warnings.simplefilter('ignore', DeprecationWarning)
        graph = rdflib.Graph().parse(data=json.dumps(document), format='json-ld')
        conforms, _, report = validate(graph, shacl_graph=str(SHACL), shacl_graph_format='turtle', inference='rdfs')

    assert conforms, report


def test_datasets_catalogue() -> None:
    document = catalog(release(), DATASETS)

    assert document['@context']['dcat'] == 'http://www.w3.org/ns/dcat#'
    assert document['@id'] == DATASETS_IRI
    assert document['@type'] == 'dcat:Catalog'
    assert document['dct:identifier'] == 'platform-26.12-datasets'
    assert document['dct:title'] == 'Open Targets Platform Datasets'
    assert document['dct:description'] == (
        'The datasets of Open Targets Platform release 26.12, published on 2026-12-10. Every dataset '
        "conforms to the release's one data contract, whose schema object of the same name describes it."
    )
    assert document['dct:publisher'] == {
        '@id': 'https://www.opentargets.org/',
        '@type': 'foaf:Agent',
        'foaf:name': 'Open Targets',
    }
    assert document['foaf:homepage'] == {'@id': SITE, '@type': 'foaf:Document'}
    assert document['dct:issued'] == {'@value': '2026-12-10', '@type': 'xsd:date'}
    assert document['dct:license'] == {
        '@id': 'https://creativecommons.org/publicdomain/zero/1.0/',
        '@type': 'dct:LicenseDocument',
    }


def test_catalogue_holds_one_dataset_per_model() -> None:
    document = catalog(release(), DATASETS)

    assert [entry['@id'] for entry in document['dcat:dataset']] == [f'{DATASETS_IRI}/{name}' for name in NAMES]
    # a dataset series would be a `dcat:Dataset` too, but it is not modelled
    assert {entry['@type'] for entry in document['dcat:dataset']} == {'dcat:Dataset'}


def test_the_datasets_catalogue_holds_nothing_else() -> None:
    # the database and the services are in the product catalogue, which links this one
    document = catalog(release(), DATASETS)

    assert sorted(document) == [
        '@context',
        '@id',
        '@type',
        'dcat:dataset',
        'dct:description',
        'dct:identifier',
        'dct:issued',
        'dct:license',
        'dct:publisher',
        'dct:title',
        'foaf:homepage',
    ]


def test_dataset() -> None:
    document = catalog(release(), DATASETS)
    dataset = datasets_of(document)[f'{DATASETS_IRI}/target']

    assert dataset['dct:identifier'] == 'target'
    assert dataset['dct:title'] == 'Target'
    assert dataset['dct:description'].startswith('Core annotation for drug targets')
    assert dataset['dcat:keyword'] == ['Target']
    assert dataset['dct:accessRights'] == {
        '@id': 'http://publications.europa.eu/resource/authority/access-right/PUBLIC',
        '@type': 'dct:RightsStatement',
    }
    assert dataset['dct:conformsTo'] == {'@id': PLATFORM_CONTRACT, '@type': 'dct:Standard'}


def test_one_distribution_per_mirror() -> None:
    document = catalog(release(), DATASETS)
    dataset = datasets_of(document)[f'{DATASETS_IRI}/target']
    distributions = {entry['@id']: entry for entry in dataset['dcat:distribution']}

    assert sorted(distributions) == [
        f'{DATASETS_IRI}/target#aws',
        f'{DATASETS_IRI}/target#ftp',
        f'{DATASETS_IRI}/target#gcp',
        f'{DATASETS_IRI}/target#https',
    ]
    # the EBI host serves one tree over HTTPS and FTP, at the same path
    https = distributions[f'{DATASETS_IRI}/target#https']
    ftp = distributions[f'{DATASETS_IRI}/target#ftp']
    assert https['dct:title'] == 'Target (HTTPS)'
    assert https['dcat:accessURL'] == {
        '@id': 'https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/26.12/output/target/'
    }
    assert ftp['dct:title'] == 'Target (FTP)'
    assert ftp['dcat:accessURL'] == {
        '@id': 'ftp://ftp.ebi.ac.uk/pub/databases/opentargets/platform/26.12/output/target/'
    }
    assert ftp['@type'] == 'dcat:Distribution'
    assert ftp['dct:format'] == {
        '@id': 'http://publications.europa.eu/resource/authority/file-type/PARQUET',
        '@type': 'dct:MediaTypeOrExtent',
    }
    assert ftp['dcat:mediaType'] == {
        '@id': 'https://www.iana.org/assignments/media-types/application/vnd.apache.parquet',
        '@type': 'dct:MediaType',
    }
    assert ftp['dcat:byteSize'] == {'@value': '1024', '@type': 'xsd:nonNegativeInteger'}
    assert ftp['dct:license']['@id'] == 'https://creativecommons.org/publicdomain/zero/1.0/'


def test_a_dataset_of_unknown_size_has_no_byte_size() -> None:
    document = catalog(release(), DATASETS)
    dataset = datasets_of(document)[f'{DATASETS_IRI}/variant']

    assert all('dcat:byteSize' not in entry for entry in dataset['dcat:distribution'])


def test_mirrors_the_release_lacks_are_left_out() -> None:
    gcp_only = Release(
        product='platform', version='26.12', date_published=date(2026, 12, 10), gcp_address='gs://b/26.12/output/'
    )
    document = catalog(gcp_only, DATASETS)
    dataset = datasets_of(document)[f'{DATASETS_IRI}/target']

    # FTP is published there, so its HTTPS and FTP distributions go with it
    assert [entry['@id'].rsplit('#', 1)[-1] for entry in dataset['dcat:distribution']] == ['gcp']


def test_ppp_is_restricted_and_carries_no_licence() -> None:
    document = catalog(release('ppp'), DATASETS)

    assert 'dct:license' not in document
    assert document['dct:rights'] == {
        '@type': 'dct:RightsStatement',
        'rdfs:label': 'Confidential data governed by the Open Targets consortium agreement',
    }
    assert document['@id'] == 'https://partner-platform.opentargets.org/catalog/26.12/datasets'
    dataset = datasets_of(document)['https://partner-platform.opentargets.org/catalog/26.12/datasets/target']
    assert dataset['dct:accessRights']['@id'].endswith('/RESTRICTED')
    assert dataset['dct:conformsTo'] == {'@id': PPP_CONTRACT, '@type': 'dct:Standard'}
    assert all('dct:license' not in entry for entry in dataset['dcat:distribution'])


def test_ppp_database_is_restricted_and_carries_no_licence() -> None:
    document = product_catalog(release('ppp'))
    database = datasets_of(document)['https://partner-platform.opentargets.org/catalog/26.12/database']

    assert database['dct:accessRights']['@id'].endswith('/RESTRICTED')
    assert all('dct:license' not in entry for entry in database['dcat:distribution'])


def test_every_dataset_conforms_to_the_release_contract() -> None:
    document = catalog(release(), DATASETS)

    assert {entry['dct:conformsTo']['@id'] for entry in document['dcat:dataset']} == {PLATFORM_CONTRACT}
    # the contract names each dataset by a schema object of the same name
    assert [entry['dct:identifier'] for entry in document['dcat:dataset']] == NAMES


def test_the_services_serve_the_database() -> None:
    document = product_catalog(release())
    services = {entry['@id']: entry for entry in document['dcat:service']}

    assert sorted(services) == [GRAPHQL, SITE]
    for service in services.values():
        assert service['dcat:servesDataset'] == [{'@id': DATABASE_IRI}]


def test_the_database_dataset() -> None:
    document = product_catalog(release())
    database = datasets_of(document)[DATABASE_IRI]
    distributions = {entry['@id']: entry for entry in database['dcat:distribution']}

    assert database['@type'] == 'dcat:Dataset'
    assert database['dct:identifier'] == 'database'
    assert database['dct:title'] == 'Open Targets Platform release 26.12 database'
    assert database['dct:accessRights']['@id'].endswith('/PUBLIC')
    assert database['dcat:keyword'] == ['database']
    assert sorted(distributions) == [
        f'{DATABASE_IRI}#clickhouse',
        f'{DATABASE_IRI}#opensearch',
    ]
    clickhouse = distributions[f'{DATABASE_IRI}#clickhouse']
    assert clickhouse['dcat:accessURL'] == {
        '@id': 'https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/26.12/disk_images/'
    }
    assert clickhouse['dcat:downloadURL'] == {
        '@id': 'https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/26.12/disk_images/clickhouse.tgz'
    }
    assert clickhouse['dct:format'] == {
        '@id': 'http://publications.europa.eu/resource/authority/file-type/TAR',
        '@type': 'dct:MediaTypeOrExtent',
    }
    assert clickhouse['dcat:compressFormat'] == {
        '@id': 'https://www.iana.org/assignments/media-types/application/gzip',
        '@type': 'dct:MediaType',
    }
    assert all('dcat:byteSize' not in entry for entry in distributions.values())


def test_the_database_images_carry_their_size() -> None:
    images = [replace(image, bytes=4096) for image in DATABASE_IMAGES]
    document = product_catalog(release(), images=images)
    database = datasets_of(document)[DATABASE_IRI]

    assert [entry['dcat:byteSize'] for entry in database['dcat:distribution']] == [
        {'@value': '4096', '@type': 'xsd:nonNegativeInteger'},
        {'@value': '4096', '@type': 'xsd:nonNegativeInteger'},
    ]


def test_the_same_release_renders_the_same_bytes() -> None:
    assert json.dumps(catalog(release(), DATASETS)) == json.dumps(catalog(release(), DATASETS))
    assert json.dumps(product_catalog(release())) == json.dumps(product_catalog(release()))


def test_conforms_to_dcat_ap_3() -> None:
    assert_conforms(catalog(release(), DATASETS))


def test_product_catalogue() -> None:
    document = product_catalog(release())

    assert document['@id'] == RELEASE_IRI
    assert document['@type'] == 'dcat:Catalog'
    assert document['dct:identifier'] == 'platform-26.12'
    assert document['dct:title'] == 'Open Targets Platform release 26.12'
    assert document['dct:description'] == (
        f"{CATALOGUES['platform'].description} This catalogue describes release 26.12, published on "
        '2026-12-10: its services, its database and the datasets it publishes, which conform to the '
        "release's one data contract."
    )
    assert document['foaf:homepage'] == {'@id': SITE, '@type': 'foaf:Document'}
    assert document['dct:license']['@id'] == 'https://creativecommons.org/publicdomain/zero/1.0/'

    (child,) = document['dcat:catalog']
    assert child['@id'] == DATASETS_IRI
    assert child['@type'] == 'dcat:Catalog'
    assert child['dct:identifier'] == 'platform-26.12-datasets'
    assert child['dct:title'] == 'Open Targets Platform Datasets'
    # what the datasets catalogue says of itself, so the two documents agree
    assert child['dct:description'] == catalog(release(), DATASETS)['dct:description']
    assert child['dct:publisher'] == document['dct:publisher']
    assert child['dct:issued'] == {'@value': '2026-12-10', '@type': 'xsd:date'}

    # the datasets stay in their own catalogue: a document describes whatever it names, and the
    # only dataset the product catalogue holds is the database the services serve
    assert [entry['dct:identifier'] for entry in document['dcat:dataset']] == ['database']


def test_product_catalogue_lists_the_services() -> None:
    document = product_catalog(release())
    services = {entry['@id']: entry for entry in document['dcat:service']}

    assert sorted(services) == [GRAPHQL, SITE]
    api = services[GRAPHQL]
    assert api['@type'] == 'dcat:DataService'
    assert api['dct:title'] == 'Open Targets Platform GraphQL API'
    assert api['dcat:endpointURL'] == {'@id': GRAPHQL}
    assert api['dcat:endpointDescription'] == {'@id': f'{GRAPHQL}/schema'}
    assert api['dct:format'] == {
        '@id': 'https://www.iana.org/assignments/media-types/application/graphql-response+json',
        '@type': 'dct:MediaTypeOrExtent',
    }
    web = services[SITE]
    assert web['dct:title'] == 'Open Targets Platform website'
    assert web['dct:format'] == {
        '@id': 'https://www.iana.org/assignments/media-types/text/html',
        '@type': 'dct:MediaTypeOrExtent',
    }
    # the services read the release database, not the release's output datasets
    assert all(service['dcat:servesDataset'] == [{'@id': DATABASE_IRI}] for service in services.values())


def test_ppp_titles() -> None:
    product = product_catalog(release('ppp'))
    datasets = catalog(release('ppp'), DATASETS)
    services = {entry['@id']: entry for entry in product['dcat:service']}

    assert product['dct:title'] == 'Open Targets Partner Preview Platform release 26.12'
    assert datasets['dct:title'] == 'Open Targets Partner Preview Platform Datasets'
    assert services['https://api.partner-platform.opentargets.org/api/v4/graphql']['dct:title'] == (
        'Open Targets Partner Preview Platform GraphQL API'
    )
    assert services['https://partner-platform.opentargets.org']['dct:title'] == (
        'Open Targets Partner Preview Platform website'
    )


def test_product_catalogue_conforms_to_dcat_ap_3() -> None:
    assert_conforms(product_catalog(release()))
