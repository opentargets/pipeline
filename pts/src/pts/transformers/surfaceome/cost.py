"""What a run paid Claude, from the token usage its result caches record.

Every cached result carries its usage (``clinical_mira.moa.claude.USAGE_FIELDS``). A run notes how many lines a
cache has before it sends anything; the lines added after are what it paid for. Prices are Anthropic's list
prices per million tokens with the Message Batches discount (half), cache writes at 1.25 times input.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

BATCH_DISCOUNT = 0.5

PRICES = {
    'claude-haiku-5-5': {'input': 0.10, 'output': 0.50, 'cache_read': 0.01},
    'claude-sonnet-5-5': {'input': 2.0, 'output': 10.0, 'cache_read': 0.10},
    'claude-opus-5-5': {'input': 4.0, 'output': 20.0, 'cache_read': 0.20},
    'claude-opus-4-8': {'input': 5.0, 'output': 25.0, 'cache_read': 0.50},
}
"""Dollars per million tokens, before the batch discount."""


def lines(path: Path) -> int:
    """The number of lines in a cache, 0 when there is none."""
    if not path.exists():
        return 0
    with path.open(encoding='utf-8') as handle:
        return sum(1 for _ in handle)


def usage_since(path: Path, mark: int) -> dict[str, int]:
    """The token usage summed over the cache lines after the first ``mark``."""
    total = dict.fromkeys(
        ('input_tokens', 'output_tokens', 'cache_read_input_tokens', 'cache_creation_input_tokens'), 0
    )
    if not path.exists():
        return total
    with path.open(encoding='utf-8') as handle:
        for n, line in enumerate(handle):
            if n < mark or not line.strip():
                continue
            try:
                usage = json.loads(line).get('usage') or {}
            except json.JSONDecodeError:
                continue
            for field in total:
                total[field] += int(usage.get(field) or 0)
    return total


def dollars(usage: dict[str, int], model: str) -> float:
    """The batch price of ``usage`` on ``model``, rounded to the cent."""
    price = PRICES[model]
    total = (
        usage['input_tokens'] * price['input']
        + usage['cache_creation_input_tokens'] * price['input'] * 1.25
        + usage['cache_read_input_tokens'] * price['cache_read']
        + usage['output_tokens'] * price['output']
    )
    return round(total * BATCH_DISCOUNT / 1_000_000, 2)
