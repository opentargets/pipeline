"""Search documents: the `search_<entity>` datasets, one OpenSearch index each.

Written by pts `search` for diseases, drugs, studies, targets and variants, in one schema. No string is empty: study
and variant documents, and a target with no name, have a null description. A disease with no therapeutic area has a
null category; a target with no biotype has an empty one.
"""

from typing import Annotated, ClassVar, Literal

from pydantic import Field

from ot_datamodels import DatasetModel, PrimaryKey
from ot_datamodels.indexing import Indexed

_Token = Annotated[str, Field(min_length=1)]


class SearchDocument(DatasetModel):
    """A search document: an entity's name and the strings it is matched on, ranked by `multiplier`."""

    dataset_tags: ClassVar[tuple[str, ...]] = ('Search',)
    opensearch: ClassVar[Indexed | None] = Indexed(mappings='search')

    id: Annotated[str, PrimaryKey()] = Field(min_length=1, description='Entity identifier')
    name: str = Field(min_length=1, description='Entity display name')
    description: str | None = Field(min_length=1, description='Entity description')
    entity: str = Field(description='Entity type')
    category: list[_Token] = Field(description='Entity categories')
    keywords: list[_Token] = Field(description='Strings matched exactly')
    prefixes: list[_Token] = Field(description='Strings matched by prefix')
    ngrams: list[_Token] = Field(description='Strings matched by n-gram')
    terms: list[_Token] = Field(description='Names of the top 50 associated entities')
    terms25: list[_Token] = Field(description='Names of the top 25 associated entities')
    terms5: list[_Token] = Field(description='Names of the top 5 associated entities')
    multiplier: float = Field(ge=0, description='Ranking multiplier')


class SearchDisease(SearchDocument):
    """Disease search documents."""

    dataset_name: ClassVar[str] = 'search_disease'
    dataset_title: ClassVar[str] = 'Search - diseases'
    dataset_description: ClassVar[str] = 'Search documents of the diseases and phenotypes'
    example: ClassVar[dict] = {
        'id': 'EFO_0000270',
        'name': 'asthma',
        'description': 'A bronchial disease that is characterized by chronic inflammation and narrowing of the airways',
        'entity': 'disease',
        'category': ['respiratory or thoracic disease'],
        'keywords': ['asthma', 'EFO_0000270'],
        'prefixes': ['asthma'],
        'ngrams': ['asthma'],
        'terms': ['IL13', 'ORMDL3'],
        'terms25': ['IL13'],
        'terms5': [],
        'multiplier': 1.2,
    }

    entity: Literal['disease'] = Field(description='Entity type')  # ty: ignore[incompatible-mutable-override]
    category: list[_Token] | None = Field(description='Names of the therapeutic areas; null for a disease with none')  # ty: ignore[incompatible-attribute-override]


class SearchDrug(SearchDocument):
    """Drug search documents."""

    dataset_name: ClassVar[str] = 'search_drug'
    dataset_title: ClassVar[str] = 'Search - drugs'
    dataset_description: ClassVar[str] = 'Search documents of the drugs'
    example: ClassVar[dict] = {
        'id': 'CHEMBL1231367',
        'name': 'CHEMBL1231367',
        'description': 'Small molecule drug.',
        'entity': 'drug',
        'category': ['Small molecule'],
        'keywords': ['CHEMBL1231367', 'DB02614'],
        'prefixes': ['CHEMBL1231367'],
        'ngrams': ['CHEMBL1231367'],
        'terms': [],
        'terms25': [],
        'terms5': [],
        'multiplier': 0.01,
    }

    entity: Literal['drug'] = Field(description='Entity type')  # ty: ignore[incompatible-mutable-override]


class SearchStudy(SearchDocument):
    """Study search documents."""

    dataset_name: ClassVar[str] = 'search_study'
    dataset_title: ClassVar[str] = 'Search - studies'
    dataset_description: ClassVar[str] = 'Search documents of the GWAS and molecular QTL studies'
    example: ClassVar[dict] = {
        'id': 'GCST90691864',
        'name': 'GCST90691864',
        'description': None,
        'entity': 'study',
        'category': ['study'],
        'keywords': ['GCST90691864', '40968291', 'Karczewski KJ'],
        'prefixes': ['GCST90691864', '40968291', 'Karczewski KJ'],
        'ngrams': ['GCST90691864'],
        'terms': ['Standing height (UKB data field 50)', 'OBA_VT0001253'],
        'terms25': ['Standing height (UKB data field 50)', 'OBA_VT0001253'],
        'terms5': ['Standing height (UKB data field 50)', 'OBA_VT0001253'],
        'multiplier': 2.0,
    }

    entity: Literal['study'] = Field(description='Entity type')  # ty: ignore[incompatible-mutable-override]


class SearchTarget(SearchDocument):
    """Target search documents."""

    dataset_name: ClassVar[str] = 'search_target'
    dataset_title: ClassVar[str] = 'Search - targets'
    dataset_description: ClassVar[str] = 'Search documents of the targets'
    example: ClassVar[dict] = {
        'id': 'ENSG00000298207',
        'name': 'ENSG00000298207',
        'description': 'novel transcript',
        'entity': 'target',
        'category': ['lncRNA'],
        'keywords': ['novel transcript', 'ENSG00000298207'],
        'prefixes': ['novel transcript', 'ENSG00000298207'],
        'ngrams': ['novel transcript', 'ENSG00000298207'],
        'terms': [],
        'terms25': [],
        'terms5': [],
        'multiplier': 0.01,
    }

    entity: Literal['target'] = Field(description='Entity type')  # ty: ignore[incompatible-mutable-override]


class SearchVariant(SearchDocument):
    """Variant search documents."""

    dataset_name: ClassVar[str] = 'search_variant'
    dataset_title: ClassVar[str] = 'Search - variants'
    dataset_description: ClassVar[str] = 'Search documents of the variants'
    example: ClassVar[dict] = {
        'id': '1_17005_A_G',
        'name': '1_17005_A_G',
        'description': None,
        'entity': 'variant',
        'category': ['variant'],
        'keywords': ['1_17005_A_G', '1:g.17005A>G', 'rs201833382'],
        'prefixes': ['1_17005_A_G', '1:g.17005A>G', 'rs201833382'],
        'ngrams': ['1_17005_A_G', 'rs201833382'],
        'terms': [],
        'terms25': [],
        'terms5': [],
        'multiplier': 1.0,
    }

    entity: Literal['variant'] = Field(description='Entity type')  # ty: ignore[incompatible-mutable-override]
