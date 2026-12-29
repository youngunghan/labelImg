import ntpath
import os
import re
import sys

import pytest

from libs import msvc_runtime


def test_pytest_preloads_msvc_runtime_before_collection():
    from pathlib import Path

    text = Path(__file__).with_name('conftest.py').read_text(encoding='utf-8')
    preload = re.search(r'(?m)^import libs\.msvc_runtime\b', text)
    first_pyqt_import = re.search(r'(?m)^\s*(from|import)\s+PySide6', text)

    assert preload is not None
    assert first_pyqt_import is None or preload.start() < first_pyqt_import.start()


def _name(path):
    return ntpath.basename(path) if '\\' in path else os.path.basename(path)


def _fake_file_version(path, versions):
    return versions.get(_name(path), (14, 44))


def _prepare_runtime(monkeypatch, tmp_path, versions=None, missing=()):
    import ctypes

    process_dir = tmp_path / 'python'
    system32 = tmp_path / 'Windows' / 'System32'
    system32.mkdir(parents=True)
    monkeypatch.setattr(msvc_runtime.sys, 'platform', 'win32')
    monkeypatch.setattr(msvc_runtime.sys, 'frozen', False, raising=False)
    monkeypatch.delitem(sys.modules, 'PySide6.QtCore', raising=False)
    monkeypatch.setenv('SystemRoot', str(tmp_path / 'Windows'))
    process_calls = []

    def process_directory():
        process_calls.append(True)
        return str(process_dir)

    monkeypatch.setattr(msvc_runtime, '_process_directory', process_directory)

    versions = versions or {}
    for name in ('msvcp140.dll', 'msvcp140_1.dll'):
        if name not in missing:
            (system32 / name).touch()
    monkeypatch.setattr(
        msvc_runtime, '_file_version',
        lambda path: _fake_file_version(path, versions))

    loaded = []

    def load_library(path):
        loaded.append(path)
        return object()

    monkeypatch.setattr(ctypes, 'WinDLL', load_library, raising=False)
    return process_dir, system32, loaded, process_calls


def test_preload_skips_non_windows(monkeypatch, tmp_path):
    _process_dir, _system32, loaded, process_calls = _prepare_runtime(
        monkeypatch, tmp_path)
    monkeypatch.setattr(msvc_runtime.sys, 'platform', 'linux')

    assert msvc_runtime.preload() == []
    assert loaded == []
    assert process_calls == []


def test_preload_skips_frozen_build(monkeypatch, tmp_path):
    _process_dir, _system32, loaded, process_calls = _prepare_runtime(
        monkeypatch, tmp_path)
    monkeypatch.setattr(msvc_runtime.sys, 'frozen', True, raising=False)

    assert msvc_runtime.preload() == []
    assert loaded == []
    assert process_calls == []


def test_preload_skips_when_pyqt_core_is_imported(monkeypatch, tmp_path):
    _process_dir, _system32, loaded, process_calls = _prepare_runtime(
        monkeypatch, tmp_path)
    monkeypatch.setitem(sys.modules, 'PySide6.QtCore', object())

    assert msvc_runtime.preload() == []
    assert loaded == []
    assert process_calls == []


def test_preload_skips_when_process_directory_has_runtime(monkeypatch, tmp_path):
    process_dir, _system32, loaded, _process_calls = _prepare_runtime(monkeypatch, tmp_path)
    process_dir.mkdir()
    (process_dir / 'msvcp140.dll').touch()

    assert msvc_runtime.preload() == []
    assert loaded == []


def test_preload_replaces_outdated_process_directory_runtime(monkeypatch, tmp_path):
    process_dir, system32, loaded, _process_calls = _prepare_runtime(monkeypatch, tmp_path)
    process_dir.mkdir()
    old_dll = process_dir / 'msvcp140.dll'
    old_dll.touch()
    monkeypatch.setattr(
        msvc_runtime, '_file_version',
        lambda path: (14, 26) if os.path.normcase(path) == os.path.normcase(str(old_dll)) else (14, 44))

    handles = msvc_runtime.preload()

    assert loaded == [
        str(system32 / 'msvcp140.dll'),
        str(system32 / 'msvcp140_1.dll'),
    ]
    assert len(handles) == 2


@pytest.mark.parametrize('missing,version', [
    (('msvcp140.dll',), (14, 40)),
    ((), (14, 39)),
])
def test_preload_skips_missing_or_old_system_runtime(
        monkeypatch, tmp_path, missing, version):
    versions = {'msvcp140.dll': version}
    _process_dir, _system32, loaded, _process_calls = _prepare_runtime(
        monkeypatch, tmp_path, versions=versions, missing=missing)

    assert msvc_runtime.preload() == []
    assert loaded == []


def test_fake_file_version_handles_ntpath_joined_paths():
    old_version = (14, 39)

    assert _fake_file_version(
        ntpath.join('C:\\Windows', 'System32', 'msvcp140.dll'),
        {'msvcp140.dll': old_version}) == old_version


def test_preload_loads_current_system_runtimes_in_dependency_order(monkeypatch, tmp_path):
    _process_dir, system32, loaded, _process_calls = _prepare_runtime(monkeypatch, tmp_path)

    handles = msvc_runtime.preload()

    assert loaded == [
        str(system32 / 'msvcp140.dll'),
        str(system32 / 'msvcp140_1.dll'),
    ]
    assert len(handles) == 2


@pytest.mark.parametrize('missing,second_version', [
    (('msvcp140_1.dll',), (14, 40)),
    ((), (14, 39)),
])
def test_preload_keeps_base_runtime_when_companion_is_missing_or_old(
        monkeypatch, tmp_path, missing, second_version):
    _process_dir, system32, loaded, _process_calls = _prepare_runtime(
        monkeypatch, tmp_path,
        versions={'msvcp140_1.dll': second_version}, missing=missing)

    handles = msvc_runtime.preload()

    assert loaded == [str(system32 / 'msvcp140.dll')]
    assert len(handles) == 1


def test_preload_swallows_loader_exceptions(monkeypatch, tmp_path):
    import ctypes

    _prepare_runtime(monkeypatch, tmp_path)
    monkeypatch.setattr(
        ctypes, 'WinDLL', lambda _path: (_ for _ in ()).throw(TypeError('load failed')),
        raising=False)

    assert msvc_runtime.preload() == []


def test_labelimg_preloads_runtime_before_first_pyqt_import():
    from pathlib import Path

    source = Path(__file__).resolve().parents[1].joinpath('labelImg.py').read_text(
        encoding='utf-8')
    preload = source.index('import libs.msvc_runtime')
    first_pyqt_import = re.search(r'(?m)^\s*(?:from|import)\s+PySide6\b', source)

    assert first_pyqt_import is not None
    assert preload < first_pyqt_import.start()


@pytest.mark.skipif(sys.platform != 'win32', reason='_file_version reads the Windows VERSIONINFO API')
def test_file_version_reads_file_version_ms_and_ls_words(monkeypatch):
    import ctypes
    from types import SimpleNamespace

    class VersionApi:
        def GetFileVersionInfoSizeW(self, _path, _handle):
            return 1

        def GetFileVersionInfoW(self, _path, _handle, _size, _buffer):
            return 1

        def VerQueryValueW(self, _buffer, _sub_block, _info, _length):
            return 1

    monkeypatch.setattr(ctypes, 'WinDLL', lambda _name: VersionApi(), raising=False)
    monkeypatch.setattr(ctypes, 'create_string_buffer', lambda _size: object())
    monkeypatch.setattr(ctypes, 'c_void_p', lambda: object())
    monkeypatch.setattr(ctypes, 'c_uint', lambda: object())
    monkeypatch.setattr(ctypes, 'byref', lambda value: value)
    monkeypatch.setattr(ctypes, 'cast', lambda *_args: SimpleNamespace(
        contents=(0, 0, (14 << 16) | 40, (22 << 16) | 7)))

    assert msvc_runtime._file_version('runtime.dll') == (14, 40)
