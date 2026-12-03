"""Cell surface evidence extracted from literature sentences with Claude, adapted from the Surfaceome method.

Staging (``surfaceome_literature``) runs in the ``surfaceome_staging`` DAG, never in the release. It reads
the target and literature match datasets of a published release, so a gene id can lag the release being
built by one release.
"""
