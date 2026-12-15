"""File contents as the Hub reports them, and the files at one revision of a repo."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, eq=False)
class Digest:
    """A file's content as the Hub reports it: the sha256 of a file stored in LFS, and the git blob id.

    The Hub reports the sha256 only for an LFS file, whose blob is the LFS pointer, and only the blob
    id for a file stored in git; an empty `sha256` means not reported. Two digests are equal when
    either id matches, so equality is not transitive and a digest is never a dict key.

    >>> Digest.of(b'model') == Digest(sha256=Digest.of(b'model').sha256, blob_id='pointer')
    True
    >>> Digest.of(b'card') == Digest(sha256='', blob_id=Digest.of(b'card').blob_id)
    True
    >>> Digest.of(b'model') == Digest.of(b'retrained')
    False
    """

    sha256: str
    """The sha256 of the file's content; empty when the Hub does not report it (a file stored in git)."""
    blob_id: str
    """The git blob id; for an LFS file the Hub reports the id of the pointer, not of the content."""

    __hash__ = None

    @classmethod
    def of(cls, data: bytes) -> Digest:
        """The digest of `data`; the blob id is git's.

        >>> Digest.of(b'').blob_id
        'e69de29bb2d1d6434b8b29ae775ad8c2e48c5391'
        """
        blob = hashlib.sha1(f'blob {len(data)}\0'.encode() + data, usedforsecurity=False).hexdigest()
        return cls(sha256=hashlib.sha256(data).hexdigest(), blob_id=blob)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Digest):
            return NotImplemented
        return (bool(self.sha256) and self.sha256 == other.sha256) or self.blob_id == other.blob_id


@dataclass(frozen=True)
class RepoTree:
    """The files at one revision of a repo, by path.

    >>> tree = RepoTree({'README.md': Digest.of(b'card'), 'classifier.skops': Digest.of(b'model')})
    >>> sorted(tree.files)
    ['README.md', 'classifier.skops']
    >>> tree.files['README.md'] == Digest.of(b'card')
    True
    """

    files: Mapping[str, Digest]
    """Repo path -> the file's digest; folders are not entries, the files in them are (`docs/notes.md`)."""

    @classmethod
    def read(cls, files: Mapping[str, Path]) -> RepoTree:
        """The tree of local files, by the repo path each is published at.

        >>> import tempfile
        >>> card = Path(tempfile.mkdtemp()) / 'README.md'
        >>> _ = card.write_bytes(b'card')
        >>> RepoTree.read({'README.md': card}).files['README.md'] == Digest.of(b'card')
        True
        """
        return cls({name: Digest.of(path.read_bytes()) for name, path in files.items()})

    def holds(self, expected: RepoTree) -> bool:
        """Whether every expected file is here with the expected content; other files pass through.

        >>> tree = RepoTree({'README.md': Digest.of(b'card'), 'LICENSE': Digest.of(b'mit')})
        >>> tree.holds(RepoTree({'README.md': Digest.of(b'card')}))
        True
        >>> tree.holds(RepoTree({'README.md': Digest.of(b'old card')}))
        False
        """
        return all(self.files.get(name) == digest for name, digest in expected.files.items())
