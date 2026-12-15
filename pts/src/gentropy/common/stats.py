"""Sample-size statistics of studies, read from their design flags and sample counts."""

import polars as pl
from pydantic import BaseModel, ConfigDict


class StudyDesign(BaseModel):
    """The `qualityControls` values marking a study's design, which decides its effective sample size.

    >>> design = StudyDesign(
    ...     case_control='Study has non empty or zero nCases, nControls & nSamples with matching sum',
    ...     measurement='Study has non empty or zero nSamples with empty nCases and nControls',
    ... )
    >>> design.measurement.endswith('empty nCases and nControls')
    True
    """

    model_config = ConfigDict(frozen=True, extra='forbid', use_attribute_docstrings=True)

    case_control: str
    """The flag of a study with cases and controls summing to its sample size."""
    measurement: str
    """The flag of a study with a sample size and no cases or controls."""

    def effective_sample_size(self) -> pl.Expr:
        """The effective sample size of each study, null where its design is neither.

        A case-control study has `4 * nCases * nControls / (nCases + nControls)`, truncated to an
        integer, and null for a zero denominator; a measurement study has `nSamples`.

        >>> design = StudyDesign(case_control='cc', measurement='m')
        >>> df = pl.DataFrame({
        ...     'qualityControls': [['cc'], ['cc'], ['cc'], ['cc'], ['m'], []],
        ...     'nCases': [100, 50, 0, 0, None, None],
        ...     'nControls': [200, 50, 100, 0, None, None],
        ...     'nSamples': [300, 100, 100, 0, 500, 500],
        ... })
        >>> df.select(design.effective_sample_size()).to_series().to_list()
        [266, 100, 0, None, 500, None]
        """
        qc = pl.col('qualityControls')
        n_cases, n_controls = pl.col('nCases').cast(pl.Float64), pl.col('nControls').cast(pl.Float64)
        denominator = n_cases + n_controls
        case_control = pl.when(denominator != 0).then(4 * n_cases * n_controls / denominator)
        return (
            pl
            .when(qc.list.contains(self.case_control))
            .then(case_control.cast(pl.Int32, strict=False))
            .when(qc.list.contains(self.measurement))
            .then(pl.col('nSamples').cast(pl.Int32))
        )
