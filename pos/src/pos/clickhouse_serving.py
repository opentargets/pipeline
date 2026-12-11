"""Load a served view into ClickHouse: its parquet into the landing table, then its table and dictionaries.

`load_view` runs the whole of `clickhouse_ddl.load_sql` on a client; a re-run over an earlier load, finished or not,
leaves one copy of the view.
"""

from collections.abc import Sequence
from pathlib import Path

from clickhouse_connect.driver.client import Client
from clickhouse_connect.driver.exceptions import ClickHouseError
from clickhouse_connect.driver.tools import insert_file
from loguru import logger
from ot_datamodels.base import DatasetModel
from otter.util.errors import OtterError

from pos.clickhouse_ddl import LoadSql, load_sql

# synchronous, so an insert returns once its data is written; a landing column missing from the parquet fails the
# insert instead of loading as its type's default
INSERT_SETTINGS = {'async_insert': 0, 'input_format_parquet_allow_missing_columns': 0}


class ClickhouseLoadError(OtterError):
    """A served view did not load."""


def load_view(client: Client, model: type[DatasetModel], files: Sequence[Path]) -> None:
    """Load the view's parquet `files` and build its table and dictionaries; the landing table is dropped.

    A failed insert truncates the landing table and inserts every file once more.

    Raises:
        ClickhouseLoadError: if there are no files, the retry fails too (naming the file and the generated table), or
            the landing rows cannot be served (a repeated RocksDB key).
    """
    name = model.dataset_name
    if not files:
        raise ClickhouseLoadError(f'no parquet files for {name}')
    sql = load_sql(model)
    for statement in sql.create:
        logger.info(statement)
        client.command(statement)
    _insert_with_retry(client, name, sql, files)
    for check in sql.checks:
        try:
            client.command(check)
        except ClickHouseError as e:
            raise ClickhouseLoadError(f'loading {name} failed: {e}') from e
    for statement in sql.build:
        logger.info(statement)
        client.command(statement)
    if sql.count is not None:
        logger.info(f'{name}: {client.command(sql.count)} rows')


def _insert_with_retry(client: Client, name: str, sql: LoadSql, files: Sequence[Path]) -> None:
    try:
        _insert(client, sql.landing, files)
    except ClickHouseError as e:
        logger.warning(f'loading {sql.landing} failed ({e}); truncating it and loading every file again')
        client.command(f'TRUNCATE TABLE `{sql.landing}`')
        try:
            _insert(client, sql.landing, files)
        except _FileError as again:
            message = f'loading {name} into {sql.landing} failed on {again.file}: {again.cause}; its table: '
            raise ClickhouseLoadError(message + sql.create[-1]) from again.cause
    logger.info(f'{sql.landing}: {client.command(f"SELECT count() FROM `{sql.landing}`")} rows')  # noqa: S608 generated name


class _FileError(ClickHouseError):
    """An insert failed on `file`."""

    def __init__(self, file: Path, cause: ClickHouseError) -> None:
        super().__init__(str(cause))
        self.file, self.cause = file, cause


def _insert(client: Client, table: str, files: Sequence[Path]) -> None:
    for file in files:
        logger.debug(f'inserting {file} into {table}')
        try:
            insert_file(client, table, str(file), fmt='Parquet', settings=INSERT_SETTINGS)
        except ClickHouseError as e:
            raise _FileError(file, e) from e
