"""The ClickHouse users pos ships (`config/clickhouse/users.d/users.xml`): `readonly` cannot write, `default` (pos's
loads) can."""

import xml.etree.ElementTree as ET
from pathlib import Path

FILE = Path(__file__).parents[1] / 'config' / 'clickhouse' / 'users.d' / 'users.xml'
USERS = ET.parse(FILE).getroot()  # noqa: S314 pos's own file


def _profile(user: str) -> ET.Element:
    name = USERS.findtext(f'users/{user}/profile')
    profile = USERS.find(f'profiles/{name}')
    assert profile is not None, f'user {user} has the undeclared profile {name}'
    return profile


def test_the_readonly_user_cannot_write_but_can_set_settings():
    """2: no writes or DDL; settings may still be changed per query, as the API's client does."""
    assert _profile('readonly').findtext('readonly') == '2'


def test_the_default_user_can_write():
    assert _profile('default').findtext('readonly', '0') == '0'
