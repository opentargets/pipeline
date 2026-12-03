"""Intermediate schemas of the surfaceome staging step."""

import polars as pl

SURFACE_CALL = pl.Struct({'source': pl.String, 'isoform': pl.String, 'location': pl.String})
"""One source's surface call: ``uniprot``, ``hpa`` or ``go``; the isoform it is limited to, if any; the location."""
