"""Schemas of the datasets of the genetic correlation DAG."""

import polars as pl

representatives_schema = pl.Schema({
    'diseaseId': pl.String(),
    'ldAncestry': pl.String(),
    'studyId': pl.String(),
    'effectiveSampleSize': pl.Float64(),
    'nSamples': pl.Int32(),
    'nCases': pl.Int32(),
    'nControls': pl.Int32(),
    'ancestryShare': pl.Float64(),
    'nSignificantVariants': pl.Int64(),
    'nSignificantCredibleSets': pl.Int64(),
    'h2': pl.Float64(),
    'h2StandardError': pl.Float64(),
    'h2ZScore': pl.Float64(),
    'lambdaGc': pl.Float64(),
    'excludedFromRelease': pl.Boolean(),
})
"""The representative study of each disease and LD ancestry, with what it was chosen on."""

representative_changes_schema = pl.Schema({
    'diseaseId': pl.String(),
    'ldAncestry': pl.String(),
    'studyId': pl.String(),
    'previousStudyId': pl.String(),
    'change': pl.String(),
})
"""How each disease and ancestry's representative changed since the previous run: `added`,
`unchanged`, `replaced` or `dropped`. `studyId` is null for a dropped one, `previousStudyId` for an
added one, and every one is `added` without a previous run."""

missing_heritability_schema = pl.Schema({
    'studyId': pl.String(),
    'ldAncestry': pl.String(),
    'diseaseIds': pl.List(pl.String()),
    'effectiveSampleSize': pl.Float64(),
    'nSignificantVariants': pl.Int64(),
    'excludedFromRelease': pl.Boolean(),
    'heritabilityRunStatus': pl.String(),
})
"""The studies eligible but for a heritability estimate: they have no successful one.
`heritabilityRunStatus` is the status of their unsuccessful run, null when they have no run."""

munged_schema = pl.Schema({
    'snp': pl.UInt32(),
    'z': pl.Float64(),
    'sampleSize': pl.Float64(),
    'ldScore': pl.Float64(),
})
"""One munged study: its z-scores on the panel's SNPs, aligned to the panel's alleles. `snp` is the
SNP's row in the panel, so sorting by it is genomic order and two studies of one ancestry join on it."""

munged_studies_schema = pl.Schema({
    'studyId': pl.String(),
    'ldAncestry': pl.String(),
    'nSnps': pl.Int64(),
    'error': pl.String(),
    'isUsable': pl.Boolean(),
    'isReused': pl.Boolean(),
})
"""Each representative study's number of panel SNPs once munged, whether it has enough to be
correlated, and whether its munged file was copied from the previous run. A study that could not be
munged has no SNP count and says why in `error`."""

panels_schema = pl.Schema({
    'ldAncestry': pl.String(),
    'nSnps': pl.Int64(),
    'mSnps': pl.Int64(),
    'panelChecksum': pl.String(),
    'mungeVersion': pl.Int64(),
})
"""Each LD score panel's number of SNPs, its M, the checksum of its files, and the version of the
munging its studies went through."""

heritability_schema = pl.Schema({
    'studyId': pl.String(),
    'ldAncestry': pl.String(),
    'nSnps': pl.Int64(),
    'h2': pl.Float64(),
    'h2StandardError': pl.Float64(),
    'intercept': pl.Float64(),
    'interceptStandardError': pl.Float64(),
    'meanChiSquare': pl.Float64(),
    'lambdaGc': pl.Float64(),
    'h2DeleteValues': pl.List(pl.Float64()),
    'error': pl.String(),
    'isReused': pl.Boolean(),
})
"""Each usable munged study's LDSC heritability on its own panel SNPs. `h2DeleteValues` is `h2` with
each jackknife block of the panel left out. A fit that failed has null estimates and says why in
`error`. `isReused` marks a row copied from the previous run."""

genetic_correlation_schema = pl.Schema({
    'leftStudyId': pl.String(),
    'rightStudyId': pl.String(),
    'ldAncestry': pl.String(),
    'runStatus': pl.String(),
    'skipReason': pl.String(),
    'nSnps': pl.Int64(),
    'rg': pl.Float64(),
    'rgStandardError': pl.Float64(),
    'geneticCovariance': pl.Float64(),
    'geneticCovarianceStandardError': pl.Float64(),
    'intercept': pl.Float64(),
    'interceptStandardError': pl.Float64(),
    'leftH2': pl.Float64(),
    'leftH2StandardError': pl.Float64(),
    'rightH2': pl.Float64(),
    'rightH2StandardError': pl.Float64(),
    'mSnps': pl.Int64(),
    'isDeprecated': pl.Boolean(),
    'deprecationReason': pl.String(),
})
"""One row per pair. `runStatus` is `success`, `skipped` or `error`; estimates are null otherwise,
and null where undefined (rg when a heritability is not positive). A deprecated pair is one a
previous run correlated whose studies are no longer both correlated; it keeps that run's values."""

parameters_schema = pl.Schema({'settings': pl.String(), 'ldscVersion': pl.Int64()})
"""The settings and version of the regression the pairs were computed with: one row."""
