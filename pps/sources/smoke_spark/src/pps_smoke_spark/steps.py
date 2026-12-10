"""Steps of the smoke test member."""

from pps_spark.session import Session
from pydantic import BaseModel, ConfigDict


class WriteSmokeSettings(BaseModel):
    """Settings of `write_smoke`.

    >>> WriteSmokeSettings(destination='gs://ot_orchestration/test/pps_smoke/output/smoke').destination
    'gs://ot_orchestration/test/pps_smoke/output/smoke'
    """

    model_config = ConfigDict(extra='forbid', frozen=True, use_attribute_docstrings=True)

    destination: str
    """Path of the parquet dataset written by the step."""


def write_smoke(session: Session, settings: WriteSmokeSettings) -> None:
    """Write a two-row parquet dataset to `settings.destination`, in the session's write mode."""
    df = session.spark.createDataFrame([(1, 'pps'), (2, 'smoke')], 'id int, name string')
    df.write.mode(session.write_mode).parquet(settings.destination)
