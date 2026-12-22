"""Tests for the Platform instance curation and the dataset descriptions croissant publishes."""

import json
from importlib import resources
from pathlib import Path

from pydantic import ValidationError

from pos import croissant
from pos.croissant.models import InstanceAnnotation

ASSETS_DIR = Path(croissant.__file__).resolve().parent / 'assets'


def test_instance_file_conforms_to_model():
    """Every entry in instance.json must validate as InstanceAnnotation."""
    errors = []
    for entry in json.loads((ASSETS_DIR / 'instance.json').read_text()):
        try:
            InstanceAnnotation.model_validate(entry)
        except ValidationError as exc:
            errors.append(f'{entry.get("id", "?")}: {exc}')
    assert not errors, 'Instance entries failed model validation:\n' + '\n'.join(errors)


def test_assets_ship_with_the_package():
    assert (resources.files('pos.croissant') / 'assets/instance.json').is_file()
