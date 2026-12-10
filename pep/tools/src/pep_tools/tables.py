"""Checks of the tables read from TOML: their keys and the types of their values.

>>> string({'pep': 'ukb_ppp'}, 'pep')
'ukb_ppp'
"""

from enum import StrEnum
from typing import Any

from pep_tools.errors import InvalidTableError


def keys(mapping: dict[str, Any], required: set[str], optional: set[str]) -> None:
    """Require the `required` keys in `mapping`, and no key outside `required` and `optional`.

    >>> keys({'pep': 'ukb_ppp'}, required={'pep', 'phase'}, optional=set())  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    pep_tools.errors.InvalidTableError: missing key phase
    """
    if missing := sorted(required - mapping.keys()):
        raise InvalidTableError(f'missing key {", ".join(missing)}')
    if unknown := sorted(mapping.keys() - required - optional):
        raise InvalidTableError(f'unknown key {", ".join(unknown)}')


def string(mapping: dict[str, Any], key: str) -> str:
    """The string at `key` of `mapping`.

    >>> string({'pr': 312}, 'pr')  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    pep_tools.errors.InvalidTableError: pr must be a string, not 312
    """
    if not isinstance(value := mapping[key], str):
        raise InvalidTableError(f'{key} must be a string, not {value!r}')
    return value


def choice[E: StrEnum](value: Any, enum: type[E], key: str) -> E:
    """The member of `enum` named `value`, the value at `key`.

    >>> from enum import StrEnum
    >>> class Colour(StrEnum):
    ...     RED = 'red'
    >>> choice('red', Colour, 'colour')
    <Colour.RED: 'red'>
    """
    if not isinstance(value, str) or value not in enum:
        raise InvalidTableError(f'{key} {value} is none of {", ".join(enum)}')
    return enum(value)
