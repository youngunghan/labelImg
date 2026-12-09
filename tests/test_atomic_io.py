import errno
import os
import stat
from pathlib import Path

import pytest

from libs import atomic_io


def test_replace_publishes_complete_bytes(tmp_path, monkeypatch):
    target = tmp_path / 'labels.xml'
    target.write_bytes(b'old annotation')
    replace = os.replace

    def publish(source, destination):
        assert Path(source).parent == target.parent
        assert Path(source).read_bytes() == b'new annotation'
        assert target.read_bytes() == b'old annotation'
        replace(source, destination)

    monkeypatch.setattr(atomic_io.os, 'replace', publish)
    atomic_io.atomic_write_bytes(target, b'new annotation')

    assert target.read_bytes() == b'new annotation'
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize('stage', ['write', 'fsync', 'replace'])
def test_failure_keeps_original_and_removes_temp(tmp_path, monkeypatch, stage):
    target = tmp_path / 'labels.xml'
    original = b'original annotation\r\n'
    target.write_bytes(original)

    def fail(*args):
        raise OSError('injected ' + stage)

    if stage == 'write':
        fdopen = os.fdopen

        class PartialWrite:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.file.close()

            def write(self, data):
                self.file.write(data[:3])
                fail()

        def open_temp(fd, mode):
            temp = PartialWrite()
            temp.file = fdopen(fd, mode)
            return temp

        monkeypatch.setattr(atomic_io.os, 'fdopen', open_temp)
    else:
        monkeypatch.setattr(atomic_io.os, stage, fail)

    with pytest.raises(OSError, match='injected ' + stage):
        atomic_io.atomic_write_bytes(target, b'incomplete replacement')
    assert target.read_bytes() == original
    assert list(tmp_path.iterdir()) == [target]


def test_cleanup_permission_error_preserves_original_exception(tmp_path, monkeypatch):
    target = tmp_path / 'labels.xml'
    target.write_bytes(b'old')
    cleanup_attempts = []

    def fail_sync(fd):
        raise OSError('injected sync failure')

    def fail_unlink(path):
        cleanup_attempts.append(Path(path))
        raise PermissionError('temp file busy')

    with monkeypatch.context() as patch:
        patch.setattr(atomic_io.os, 'fsync', fail_sync)
        patch.setattr(atomic_io.os, 'unlink', fail_unlink)
        with pytest.raises(OSError, match='injected sync failure') as error:
            atomic_io.atomic_write_bytes(target, b'new')

    assert type(error.value) is OSError
    assert target.read_bytes() == b'old'
    assert len(cleanup_attempts) == 1
    cleanup_attempts[0].unlink()


@pytest.mark.skipif(os.name != 'posix', reason='POSIX permission bits')
def test_preserves_existing_posix_mode(tmp_path):
    target = tmp_path / 'labels.xml'
    target.write_bytes(b'old')
    target.chmod(0o640)

    atomic_io.atomic_write_bytes(target, b'new')

    assert stat.S_IMODE(target.stat().st_mode) == 0o640


@pytest.mark.skipif(os.name != 'posix', reason='POSIX umask')
def test_new_file_respects_umask(tmp_path):
    target = tmp_path / 'new.xml'
    old_umask = os.umask(0o027)
    try:
        atomic_io.atomic_write_bytes(target, b'new')
    finally:
        os.umask(old_umask)

    assert stat.S_IMODE(target.stat().st_mode) == 0o640


@pytest.mark.parametrize('failures', [5, None], ids=['eventually-succeeds', 'exhausted'])
def test_windows_replace_retries_permission_error(tmp_path, monkeypatch, failures):
    target = tmp_path / 'labels.xml'
    target.write_bytes(b'old')
    replace = os.replace
    attempts, sleeps = [], []

    def busy(source, destination):
        attempts.append(destination)
        assert target.read_bytes() == b'old'
        if failures is None or len(attempts) <= failures:
            raise PermissionError('target busy')
        replace(source, destination)

    monkeypatch.setattr(atomic_io, '_WINDOWS', True)
    monkeypatch.setattr(atomic_io.os, 'replace', busy)
    monkeypatch.setattr(atomic_io.time, 'sleep', sleeps.append)

    if failures is not None:
        atomic_io.atomic_write_bytes(target, b'new')
        assert target.read_bytes() == b'new'
    else:
        with pytest.raises(PermissionError, match='target busy'):
            atomic_io.atomic_write_bytes(target, b'new')
        assert target.read_bytes() == b'old'
    assert len(attempts) == 6
    assert sleeps == [0.1] * 5
    assert list(tmp_path.iterdir()) == [target]


def test_windows_replace_does_not_retry_other_os_errors(tmp_path, monkeypatch):
    source = tmp_path / 'staged.xml'
    target = tmp_path / 'labels.xml'
    failure = OSError(errno.EINVAL, 'invalid replace')
    attempts, sleeps = [], []

    def invalid_replace(source, target):
        attempts.append((source, target))
        raise failure

    monkeypatch.setattr(atomic_io, '_WINDOWS', True)
    monkeypatch.setattr(atomic_io.os, 'replace', invalid_replace)
    monkeypatch.setattr(atomic_io.time, 'sleep', sleeps.append)

    with pytest.raises(OSError) as error:
        atomic_io.replace_with_retry(source, target)

    assert error.value is failure
    assert attempts == [(source, target)]
    assert not sleeps
