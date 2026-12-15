"""The error the Hugging Face step raises for repo and run states it cannot work with."""

from __future__ import annotations

from otter.util.errors import OtterError


class HuggingfaceError(OtterError):
    """A Hub repo, a run or a model's assets are not in the state publishing needs."""
