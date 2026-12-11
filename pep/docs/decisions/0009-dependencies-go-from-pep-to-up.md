+++
id = 9
title = "Dependencies go from pep to up only, and up holds what is strongly maintained"
status = "accepted"
date = 2026-12-11

[scope]
paths = ["pep/pipelines/**", "pis/**", "pts/**", "datamodels/**", "pep/tools/**"]

[[evidence]]
id = "user-direction"
source = "design discussion of 2026-12-11 with the project lead"
claim = "Dependencies go one way, up to pep; up changes only for functionality that is reused, apart from the configs of new inputs; strongly maintained functionality goes to up, short-lived ingestion code to peps."

[[evidence]]
id = "add-pts"
source = "pep/tools/src/pep_tools/scaffold.py"
claim = "pep scaffold --add-pts makes a pep depend on pts at its latest release tag, from the git repository."

[[evidence]]
id = "up-check"
source = "scripts/tests/test_pr.py"
claim = "A test fails when the pyproject of an up package depends on a pep."
+++

## Context

The unified-pipeline packages, **up** (pis, pts and datamodels, with pep-tools among them), run in every release and are maintained for as long as their features exist. A pep is short-lived code: it runs at least once, may run again, and is fixed only when it is needed again, perhaps once a year. Code that sits in the wrong place either burdens up with one datasource's needs, or leaves reusable methods unmaintained inside a pep [user-direction].

## Decision

Dependencies go one way: a pep may depend on up, from a release tag [add-pts], and up never depends on a pep [up-check].

Up changes only for functionality that is reused. A pep that needs something new implements it in its own code; the one change a pep brings to up is the config that adds its outputs as pis or pts inputs, at hand-off [user-direction].

Where code goes depends on how strongly it is maintained:

- **Strongly maintained** functionality goes to up, where any pep can reuse it. For example, the GWAS Catalog methods of gentropy (harmonisation, clumping, SuSiE, PICS) belong in pts.
- **Loosely maintained** code stays in its pep. For example, the ingestion of deCODE or of UKB PPP runs at least once and is maintained only when it runs again.

## Consequences

A pep never forces a change on up, and up stays free of single-datasource code. Code that several peps come to need moves into up deliberately, as a reviewed change of up, and the peps then depend on the release that holds it.
