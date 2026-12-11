"""Checks of the tables read from TOML: their keys and the types of their values.

>>> string({'member': 'ukb_ppp'}, 'member')
'ukb_ppp'
"""

import datetime as dt
from enum import StrEnum
from typing import Any

from pep_tools.errors import InvalidTableError


def keys(mapping: dict[str, Any], required: set[str], optional: set[str]) -> None:
    """The check that `mapping` holds the `required` keys, and no key outside `required` and `optional`.

    >>> keys({'member': 'ukb_ppp'}, required={'member', 'phase'}, optional=set())  # doctest: +IGNORE_EXCEPTION_DETAIL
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


def array(value: Any, key: str) -> list[Any]:
    """The TOML array `value` at `key`.

    >>> array([1, 2], 'supersedes')
    [1, 2]
    """
    if not isinstance(value, list):
        raise InvalidTableError(f'{key} must be an array, not {value!r}')
    return value


def positive_integer(value: Any, key: str) -> int:
    """The positive integer `value` at `key`; a boolean is none.

    >>> positive_integer(True, 'pr')  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    pep_tools.errors.InvalidTableError: pr must be a positive integer, not True
    """
    if type(value) is not int or value <= 0:
        raise InvalidTableError(f'{key} must be a positive integer, not {value!r}')
    return value


def date(value: Any, key: str) -> dt.date:
    """The TOML date `value` at `key`; a date with a time of day is none.

    >>> date(dt.date(2026, 12, 10), 'merged')
    datetime.date(2026, 12, 10)
    """
    if type(value) is not dt.date:
        raise InvalidTableError(f'{key} must be a date, e.g. 2026-12-10, not {value!r}')
    return value
