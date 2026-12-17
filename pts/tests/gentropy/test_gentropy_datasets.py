"""`gentropy.dataset` exports every dataset gentropy defines, found rather than listed."""

import importlib
import pkgutil
import sys

import gentropy
from gentropy import dataset
from gentropy.dataset import Dataset


def _subclasses(cls: type) -> set[type]:
    return {sub for direct in cls.__subclasses__() for sub in {direct, *_subclasses(direct)}}


def test_every_dataset_is_exported_from_the_dataset_package() -> None:
    for module in pkgutil.walk_packages(gentropy.__path__, f'{gentropy.__name__}.'):
        importlib.import_module(module.name)
    defined = {
        cls.__name__
        for cls in _subclasses(Dataset)
        if cls.__module__.startswith('gentropy.') and getattr(sys.modules[cls.__module__], cls.__name__, None) is cls
    }
    assert defined | {'Dataset'} == set(dataset.__all__)


def test_every_exported_name_is_a_dataset() -> None:
    for name in dataset.__all__:
        assert issubclass(getattr(dataset, name), Dataset)
