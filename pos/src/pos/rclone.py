"""Every rclone call pos makes: its flags, its config and its remote syntax live here only."""

import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from subprocess import CompletedProcess

from loguru import logger
from otter.util.errors import OtterError

CONFIG = 'config/rclone.conf'
# URI scheme to the remote of that name in CONFIG
REMOTES = {'gs://': 'gcs', 's3://': 'aws'}
# a NOTICE stats line every minute and one at the end, without -v's line per file
STATS_FLAGS = ['--stats', '1m', '--stats-one-line', '--stats-log-level', 'NOTICE']
TAIL_LINES = 50
# a file still being written, renamed to its own name once whole
PARTIAL_SUFFIX = '.partial'


class RcloneError(OtterError):
    """rclone exited non-zero."""


def path(uri: str | Path) -> str:
    """A `gs://` or `s3://` URI as an rclone remote path (`gcs:b/x`, `aws:b/x`); a local path unchanged."""
    uri = str(uri)
    for scheme, name in REMOTES.items():
        if uri.startswith(scheme):
            return f'{name}:{uri.removeprefix(scheme)}'
    return uri


def _command(*args: str) -> list[str]:
    """An rclone argv with the pos config."""
    return ['rclone', '--config', CONFIG, *args]


def copy(
    source: str | Path, destination: str | Path, *, transfers: int, exclude: Sequence[str] = ()
) -> CompletedProcess:
    """Copy a directory, deleting nothing at the destination.

    exclude: directories, relative to `source`, to leave out.
    """
    n = str(transfers)
    argv = _command(
        'copy', path(source), path(destination), '--transfers', n, '--checkers', n, *_excludes(exclude), *STATS_FLAGS
    )
    return _run(argv, f'copy {source} {destination}')


def sync(
    source: str | Path,
    destination: str | Path,
    *,
    transfers: int,
    include_from: str | Path | None = None,
    exclude: Sequence[str] = (),
    max_delete: int | None = None,
) -> CompletedProcess:
    """Make `destination` match `source`: copy what differs, then delete what `source` lacks.

    include_from: an rclone include list; only the files it lists are synced.
    exclude: directories, relative to `source`, to leave out; without an include list, `*.partial` files are left
        out too. rclone neither copies nor deletes what a filter leaves out.
    max_delete: fail after deleting this many files; rclone deletes only after every copy succeeded.
    """
    if include_from is not None and exclude:
        # rclone's order between --include-from and --exclude is undefined
        raise ValueError('sync takes an include list or excludes, not both')
    if include_from is not None:
        filters = ['--include-from', str(include_from)]
    else:
        filters = [*_excludes(exclude), '--exclude', f'*{PARTIAL_SUFFIX}']
    cap = ['--max-delete', str(max_delete)] if max_delete is not None else []
    n = str(transfers)
    argv = _command(
        'sync', path(source), path(destination), '--transfers', n, '--checkers', n, *cap, *filters, *STATS_FLAGS
    )
    return _run(argv, f'sync {source} {destination}')


def _excludes(directories: Sequence[str]) -> list[str]:
    """`--exclude` flags for directories relative to the source root."""
    return [a for e in directories for a in ('--exclude', f'/{e.strip("/")}/**')]


def copyto(source: str | Path, destination: str | Path) -> CompletedProcess:
    """Copy one file to the given name."""
    return _run(_command('copyto', path(source), path(destination), *STATS_FLAGS), f'copyto {source} {destination}')


def moveto(source: str | Path, destination: str | Path) -> CompletedProcess:
    """Move one file to the given name, replacing it; server-side within a bucket."""
    return _run(_command('moveto', path(source), path(destination), *STATS_FLAGS), f'moveto {source} {destination}')


def deletefile(uri: str | Path) -> CompletedProcess:
    """Delete one file."""
    return _run(_command('deletefile', path(uri)), f'deletefile {uri}')


def partial(destination: str | Path) -> str:
    """The name a file is written under until it is whole."""
    return f'{destination}{PARTIAL_SUFFIX}'


def rcat_command(destination: str | Path) -> list[str]:
    """The argv that writes its stdin to `destination`; rclone commits the object at EOF, whole or not."""
    return _command('rcat', path(destination))


def tail(text: str, lines: int = TAIL_LINES) -> str:
    return '\n'.join(text.rstrip().splitlines()[-lines:])


def _run(argv: list[str], label: str) -> CompletedProcess:
    """Run rclone with its output captured: raise with its stderr tail on failure, log a summary line."""
    logger.debug(f'running: {" ".join(argv)}')
    start = time.monotonic()
    rclone = subprocess.run(argv, capture_output=True, text=True, check=False)
    elapsed = time.monotonic() - start
    if rclone.returncode != 0:
        raise RcloneError(f'rclone {label} exited {rclone.returncode}; stderr tail:\n{tail(rclone.stderr)}')
    last = tail(rclone.stderr, 1)
    logger.info(f'rclone {label} done in {elapsed:.0f} s' + (f': {last}' if last else ''))
    return rclone
