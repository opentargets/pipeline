"""A served view loads (`pos.clickhouse_serving.load_view`): its landing table from its parquet, then its table and
dictionaries; and the `clickhouse_load` task that loads one from its folder."""

import dataclasses
from pathlib import Path
from typing import Annotated
from unittest.mock import MagicMock

import polars as pl
import pytest
from clickhouse_connect.driver.exceptions import DatabaseError, OperationalError
from loguru import logger
from ot_datamodels import ClickHouseDictionary, Serving
from ot_datamodels.base import DatasetModel, PrimaryKey

from pos import clickhouse_ddl, clickhouse_serving
from pos.clickhouse_ddl import load_sql
from pos.clickhouse_serving import ClickhouseLoadError, load_view
from pos.tasks import clickhouse_load
from pos.tasks.clickhouse_load import ClickhouseLoad, ClickhouseLoadSpec


class Toy(DatasetModel):
    dataset_name = 'toy_view'
    dataset_title = 'Toy'
    dataset_description = 'Toy.'
    example = {}
    clickhouse = Serving(engine='mergetree', order_by=('id',))

    id: Annotated[str, PrimaryKey()]


class Declared(DatasetModel):
    dataset_name = 'declared_view'
    dataset_title = 'Declared'
    dataset_description = 'Declared.'
    example = {}
    clickhouse = Serving(
        engine='rocksdb', dictionaries=(ClickHouseDictionary('declared_names', key='id', attributes=('name',)),)
    )

    id: Annotated[str, PrimaryKey()]
    name: str
    target: str | None


class ByTarget(DatasetModel):
    dataset_name = 'by_target_view'
    dataset_title = 'By target'
    dataset_description = 'By target.'
    example = {}
    clickhouse = Serving(engine='mergetree', order_by=('target', 'id'))

    id: str
    name: str
    target: str | None


class PppOnly(DatasetModel):
    dataset_name = 'ppp_only_view'
    dataset_title = 'PPP only'
    dataset_description = 'PPP only.'
    example = {}
    products = ('ppp',)
    clickhouse = Serving(engine='mergetree', order_by=('id',))

    id: str


MODELS = {m.dataset_name: m for m in (Toy, Declared, ByTarget, PppOnly)}
TOY_CREATE = 'CREATE TABLE IF NOT EXISTS `toy_view_log` (`id` String) ENGINE = Log'


@pytest.fixture(autouse=True)
def models(monkeypatch):
    monkeypatch.setattr(clickhouse_ddl, 'discover_models', lambda: MODELS)
    monkeypatch.setattr(clickhouse_ddl, 'discover_datasets', dict)


def _spec(dataset: str = 'toy_view', product: str = 'platform', **kw) -> ClickhouseLoadSpec:
    return ClickhouseLoadSpec(
        name=f'clickhouse_load {dataset}', dataset=dataset, data_dir_parent='release_data', product=product, **kw
    )


def _task(tmp_path, spec: ClickhouseLoadSpec | None = None) -> ClickhouseLoad:
    return ClickhouseLoad(spec or _spec(), MagicMock(config=MagicMock(work_path=tmp_path)))


def _run(task):
    ClickhouseLoad.run.__wrapped__(task)  # ty: ignore[missing-attribute]


@pytest.fixture
def info():
    lines: list[str] = []
    sink = logger.add(lambda m: lines.append(m.record['message']), level='INFO')
    yield lines
    logger.remove(sink)


def test_clickhouse_load_fails_on_no_parquet(tmp_path, monkeypatch):
    (tmp_path / 'release_data' / 'view' / 'toy_view').mkdir(parents=True)
    client = MagicMock()
    monkeypatch.setattr(clickhouse_load, 'connect', lambda **kw: client)
    with pytest.raises(ClickhouseLoadError, match=r'dataset toy_view in .*release_data/view/toy_view'):
        _run(_task(tmp_path))
    client.command.assert_not_called()


def test_an_unknown_view_fails_at_spec_time(tmp_path):
    with pytest.raises(ClickhouseLoadError, match='unable to load config for evidence'):
        _task(tmp_path, _spec('evidence'))


def test_a_view_not_served_for_the_product_fails_at_spec_time(tmp_path):
    with pytest.raises(ClickhouseLoadError, match='ppp_only_view: is not served for platform'):
        _task(tmp_path, _spec('ppp_only_view'))
    _task(tmp_path, _spec('ppp_only_view', 'ppp'))


def test_no_files_is_an_error():
    client = MagicMock()
    with pytest.raises(ClickhouseLoadError, match='no parquet files for toy_view'):
        load_view(client, Toy, [])
    client.command.assert_not_called()


# a failed insert, injected


def _failing_inserts(monkeypatch, failures):
    """A client that records commands, and inserts of part-1 that raise the given errors in turn, then succeed."""
    client = MagicMock()
    events = []
    errors = list(failures)

    def insert(c, table, path, fmt, settings):
        name = path.rsplit('/', 1)[1]
        if errors and name == 'part-1.parquet':
            events.append(('failed', name))
            raise errors.pop(0)
        events.append(('insert', table, name))

    monkeypatch.setattr(clickhouse_serving, 'insert_file', insert)
    client.command.side_effect = lambda sql: events.append(('command', sql))
    return client, events


FILES = [Path('view/toy_view/part-0.parquet'), Path('view/toy_view/part-1.parquet')]


def test_a_failed_insert_truncates_and_reloads_every_file(monkeypatch):
    client, events = _failing_inserts(monkeypatch, [OperationalError('timed out')])
    load_view(client, Toy, FILES)
    truncate = events.index(('command', 'TRUNCATE TABLE `toy_view_log`'))
    assert ('failed', 'part-1.parquet') in events[:truncate]
    assert events[truncate + 1 : truncate + 4] == [
        ('insert', 'toy_view_log', 'part-0.parquet'),
        ('insert', 'toy_view_log', 'part-1.parquet'),
        ('command', 'SELECT count() FROM `toy_view_log`'),
    ]


def test_a_failed_reload_names_the_file_and_the_generated_table(monkeypatch):
    client, events = _failing_inserts(monkeypatch, [DatabaseError('code: 159'), DatabaseError('code: 159')])
    with pytest.raises(ClickhouseLoadError) as raised:
        load_view(client, Toy, FILES)
    assert [e for e in events if e[0] == 'command'] == [
        ('command', 'DROP TABLE IF EXISTS `toy_view_log` SYNC'),
        ('command', TOY_CREATE),
        ('command', 'TRUNCATE TABLE `toy_view_log`'),
    ]
    message = str(raised.value)
    assert 'loading toy_view into toy_view_log failed on view/toy_view/part-1.parquet: ' in message
    assert message.endswith(f'; its table: {TOY_CREATE}')
    assert isinstance(raised.value.__cause__, DatabaseError)


# on a live ClickHouse

ROWS = {'id': ['a', 'b', 'c'], 'name': ['na', 'nb', 'nc'], 'target': ['t1', None, 't2']}


def _files(tmp_path, rows: dict, dataset: str = 'declared_view') -> list[Path]:
    data = tmp_path / 'release_data' / 'view' / dataset
    data.mkdir(parents=True, exist_ok=True)
    schema = {'id': pl.String, 'name': pl.String, 'target': pl.String}
    pl.DataFrame(rows, schema=schema).write_parquet(data / 'part-0.parquet')
    return [data / 'part-0.parquet']


def _tables(client) -> set[str]:
    return set(client.query('SELECT name FROM system.tables WHERE database = currentDatabase()').result_columns[0])


def test_the_task_loads_the_view_from_its_folder(tmp_path, clickhouse_database, clickhouse_server):
    _files(tmp_path, ROWS)
    host, port = clickhouse_server
    spec = _spec(
        'declared_view', clickhouse_host=host, clickhouse_port=port, clickhouse_database=clickhouse_database.database
    )
    _run(_task(tmp_path, spec))
    assert clickhouse_database.command('SELECT count() FROM declared_view') == 3


def test_the_view_s_table_is_built_and_the_landing_dropped(tmp_path, clickhouse_database, info):
    live = clickhouse_database
    load_view(live, Declared, _files(tmp_path, ROWS))
    assert live.query('SELECT id, name, target FROM declared_view ORDER BY id').result_rows == [
        ('a', 'na', 't1'), ('b', 'nb', None), ('c', 'nc', 't2'),
    ]  # fmt: skip
    load_view(live, ByTarget, _files(tmp_path, ROWS, 'by_target_view'))
    assert live.query('SELECT id, target FROM by_target_view ORDER BY id').result_rows == [
        ('a', 't1'), ('b', None), ('c', 't2'),
    ]  # fmt: skip
    assert _tables(live) == {'declared_view', 'declared_names', 'by_target_view'}
    assert load_sql(ByTarget).create[-1] in info
    assert 'by_target_view: 3 rows' in info


def test_a_load_reruns_over_its_dictionary(tmp_path, clickhouse_database):
    live = clickhouse_database
    load_view(live, Declared, _files(tmp_path, ROWS))
    assert live.command("SELECT dictGet('declared_names', 'name', tuple('b'))") == 'nb'
    load_view(live, Declared, _files(tmp_path, ROWS | {'name': ['na', 'nb2', 'nc']}))
    assert live.command('SELECT count() FROM declared_view') == 3
    assert live.command("SELECT dictGet('declared_names', 'name', tuple('b'))") == 'nb2'


class Retired(DatasetModel):
    """`Declared` once its dictionary is retired."""

    dataset_name = 'declared_view'
    dataset_title = 'Declared'
    dataset_description = 'Declared.'
    example = {}
    clickhouse = Serving(engine='rocksdb')

    id: Annotated[str, PrimaryKey()]
    name: str
    target: str | None


def test_a_load_drops_a_retired_dictionary_over_its_table(tmp_path, clickhouse_database, monkeypatch):
    live = clickhouse_database
    load_view(live, Declared, _files(tmp_path, ROWS))
    monkeypatch.setitem(clickhouse_ddl.RETIRED_DICTIONARIES, 'declared_view', ('declared_names',))
    load_view(live, Retired, _files(tmp_path, ROWS))
    assert live.command('SELECT count() FROM declared_view') == 3
    assert not live.command('EXISTS DICTIONARY declared_names')


def test_no_count_on_a_rocksdb_table(tmp_path, clickhouse_database, monkeypatch, info):
    sent: list[str] = []
    command = clickhouse_database.command
    monkeypatch.setattr(clickhouse_database, 'command', lambda sql, *a, **k: sent.append(sql) or command(sql, *a, **k))
    load_view(clickhouse_database, Declared, _files(tmp_path, ROWS))
    counts = [sql for sql in sent if 'count()' in sql and 'throwIf' not in sql]
    assert counts == ['SELECT count() FROM `declared_view_log`']
    assert 'declared_view_log: 3 rows' in info


def test_duplicate_rocksdb_key_fails_the_load(tmp_path, clickhouse_database):
    duplicated = {'id': ['a', 'a'], 'name': ['n1', 'n2'], 'target': ['t1', 't2']}
    with pytest.raises(ClickhouseLoadError, match='duplicate id in declared_view'):
        load_view(clickhouse_database, Declared, _files(tmp_path, duplicated))
    assert not clickhouse_database.command('EXISTS TABLE declared_view')


@pytest.mark.parametrize('column', ['name', 'target'])
def test_a_parquet_without_a_view_column_fails_the_load(tmp_path, clickhouse_database, column):
    """ClickHouse would fill the column with its type's default ('' or NULL); the load fails naming it instead."""
    (file,) = _files(tmp_path, ROWS)
    pl.read_parquet(file).drop(column).write_parquet(file)
    with pytest.raises(ClickhouseLoadError, match=rf'loading declared_view .*\b{column}\b'):
        load_view(clickhouse_database, Declared, [file])
    assert not clickhouse_database.command('EXISTS TABLE declared_view')


def test_rerun_after_a_failed_build_loads_one_copy(tmp_path, clickhouse_database, monkeypatch):
    live = clickhouse_database
    real = load_sql(Declared)
    # the table is built, then the build fails before the landing table is dropped
    failing = dataclasses.replace(real, build=(*real.build[:-1], "SELECT throwIf(1, 'build failed')"))
    with monkeypatch.context() as m:
        m.setattr(clickhouse_serving, 'load_sql', lambda model: failing)
        with pytest.raises(DatabaseError, match='build failed'):
            load_view(live, Declared, _files(tmp_path, ROWS))
    assert live.command('SELECT count() FROM declared_view_log') == 3
    load_view(live, Declared, _files(tmp_path, ROWS))
    assert live.command('SELECT count() FROM declared_view') == 3


def test_the_bucketed_rocksdb_build_holds_every_row_once(tmp_path, clickhouse_database):
    n = 1000
    rows = {'id': [f'k{i}' for i in range(n)], 'name': ['n'] * n, 'target': ['t'] * n}
    for _ in range(2):
        load_view(clickhouse_database, Declared, _files(tmp_path, rows))
        assert clickhouse_database.query('SELECT count(), uniqExact(id) FROM declared_view').result_rows == [(n, n)]


def test_null_rocksdb_key_is_not_a_duplicate(clickhouse_database):
    (check,) = load_sql(Declared).checks
    clickhouse_database.command('CREATE TABLE declared_view_log (id Nullable(String)) ENGINE = Log')
    clickhouse_database.command("INSERT INTO declared_view_log VALUES (NULL), ('a')")
    clickhouse_database.command(check)
    clickhouse_database.command('INSERT INTO declared_view_log VALUES (NULL)')
    with pytest.raises(DatabaseError, match='duplicate id in declared_view'):
        clickhouse_database.command(check)
