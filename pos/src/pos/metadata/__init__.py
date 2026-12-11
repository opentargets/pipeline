"""pos.metadata generates the release metadata document (`ot_datamodels.metadata.Metadata`).

* `columns` -- the flat column entries of a dataset, from its model.
* `measure` -- what is measured on the data: files, rows, statistics and reference coverage.
* `document` -- the whole document of a release, and writing it.
* `app` -- the `ot_metadata` command line.

It runs next to `pos.croissant`, which it is meant to replace (opentargets/issues#4782).
"""
