"""Atomically replace a file with bytes serialized by the caller.

A symlinked target is replaced by a regular file, and hardlinks are broken.
The target directory must be writable. There is no directory fsync on POSIX.
"""

import os
import stat
import time
from uuid import uuid4


_WINDOWS = os.name == 'nt'


def replace_with_retry(source, target):
    """Replace target, retrying transient Windows permission errors."""
    for attempt in range(6):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if not _WINDOWS or attempt == 5:
                raise
            time.sleep(0.1)


def atomic_write_bytes(target, data):
    """Write and sync a sibling temporary file before replacing target."""
    target = os.fspath(target)
    directory = os.path.dirname(target) or '.'
    mode = None
    if os.name == 'posix':
        try:
            mode = stat.S_IMODE(os.stat(target).st_mode)
        except FileNotFoundError:
            pass

    temp_path = os.path.join(directory, '.labelimg-%s.tmp' % uuid4().hex)
    # Let the kernel apply the umask for a new file without changing it
    # process-wide. Keep an existing file's replacement private until chmod.
    fd = os.open(temp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_BINARY', 0),
                 0o600 if mode is not None else 0o666)
    try:
        try:
            temp = os.fdopen(fd, 'wb')
        except BaseException:
            os.close(fd)
            raise
        with temp:
            temp.write(data)
            temp.flush()
            if mode is not None:
                try:
                    os.chmod(temp_path, mode)
                except OSError:
                    pass
            os.fsync(temp.fileno())

        replace_with_retry(temp_path, target)
    except BaseException:
        try:
            os.unlink(temp_path)
        except OSError:
            # Cleanup is best-effort and must preserve the write error.
            pass
        raise
