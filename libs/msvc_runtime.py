"""Bind the process to a current MSVC C++ runtime before PySide6 loads its own.

PyQt5-Qt5 5.15.2 (the last PyQt5-Qt5 wheel for Windows) ships msvcp140.dll
14.26 in PyQt5/Qt5/bin, and PyQt5 adds that directory to the DLL search path.
When the interpreter's own directory has no msvcp140.dll (python.org installs;
conda installs do have one), the first Qt import binds the whole process to
that 14.26 copy, and importing onnxruntime afterwards crashes the process with
an access violation: its native module needs msvcp140.dll >= 14.40.

A DLL that is already loaded is reused by name, so loading the system copy
first makes Qt and onnxruntime share it. That is safe for Qt, because a newer
MSVC runtime runs code built with an older toolset. Nothing is done when it
would not help or is not needed: off Windows, in a frozen build (labelImg.spec
already ships a current runtime at the bundle root), when the interpreter's
directory supplies msvcp140.dll itself, when Qt is already imported, or when the
system copy is missing or older than 14.40.

Import this module before the first PySide6 import.
"""

import os
import sys

MINIMUM_VERSION = (14, 40)


def _file_version(path):
    import ctypes

    version = ctypes.WinDLL('version')
    size = version.GetFileVersionInfoSizeW(path, None)
    if not size:
        return None
    buffer = ctypes.create_string_buffer(size)
    if not version.GetFileVersionInfoW(path, 0, size, buffer):
        return None
    info = ctypes.c_void_p()
    length = ctypes.c_uint()
    if not version.VerQueryValueW(buffer, '\\', ctypes.byref(info), ctypes.byref(length)):
        return None
    words = ctypes.cast(info, ctypes.POINTER(ctypes.c_uint32 * 4)).contents
    return (words[2] >> 16, words[2] & 0xFFFF)


def _process_directory():
    import ctypes

    buffer = ctypes.create_unicode_buffer(32768)
    if not ctypes.WinDLL('kernel32').GetModuleFileNameW(None, buffer, len(buffer)):
        return None
    return os.path.dirname(buffer.value)


def preload():
    """Load the system msvcp140.dll (and msvcp140_1.dll) when that fixes the clash.

    Returns the list of loaded handles; empty when nothing was loaded.
    """
    if sys.platform != 'win32' or getattr(sys, 'frozen', False):
        return []
    if 'PySide6.QtCore' in sys.modules:
        return []
    handles = []
    try:
        process_directory = _process_directory()
        if process_directory is None:
            return []
        local_runtime = os.path.join(process_directory, 'msvcp140.dll')
        if os.path.isfile(local_runtime):
            local_version = _file_version(local_runtime)
            if local_version is not None and local_version >= MINIMUM_VERSION:
                return []
        system_root = os.environ.get('SystemRoot') or os.environ.get('windir') or r'C:\Windows'
        import ctypes

        # msvcp140.dll first: msvcp140_1.dll imports from it.
        for name in ('msvcp140.dll', 'msvcp140_1.dll'):
            system_copy = os.path.join(system_root, 'System32', name)
            if not os.path.isfile(system_copy):
                break
            found = _file_version(system_copy)
            if found is None or found < MINIMUM_VERSION:
                break
            handles.append(ctypes.WinDLL(system_copy))
    except Exception:  # Best effort: never worse than not preloading.
        pass
    return handles


_handles = preload()
