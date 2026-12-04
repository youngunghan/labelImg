# -*- mode: python ; coding: utf-8 -*-
import os

# 경로를 SPECPATH(이 spec 파일 위치) 기준으로 고정 — 다른 작업 디렉터리에서
# 빌드해도 libs 패키지가 번들에서 빠지지 않는다(빠지면 실행 시
# "No module named 'libs'"로 즉사).

binaries = []
datas = [(os.path.join(SPECPATH, 'data'), 'data')]
hiddenimports = ['xml', 'xml.etree', 'xml.etree.ElementTree', 'lxml.etree']

# onnxruntime ships native artifacts -- onnxruntime_pybind11_state*.pyd, its
# DLLs, the onnxruntime/capi data payload -- that PyInstaller's static import
# analysis does not reliably discover on its own; a plain hiddenimports entry
# is not enough (see release notes / FORK_CHANGES.md: the released exe used to
# contain the AI *code* but not this *runtime*, so build_backend() always hit
# MissingDependency inside the frozen app).
#
# collect_all('onnxruntime') was tried first and BREAKS THE BUILD: it also
# returns ~168 hiddenimports covering every onnxruntime submodule, including
# onnxruntime.transformers.torch_onnx_export_helper (`import torch`) and
# onnxruntime.quantization (needs the `onnx` package, not installed). Forcing
# those two onto PyInstaller's static analysis makes it run pyinstaller-hooks-
# contrib's torch hook, which shells out to an isolated subprocess to collect
# torch's own submodules -- and that subprocess dies (exit code 3) on a plain
# `.[ai]` install with no working torch build, aborting the whole exe build.
# None of this is needed: this fork only ever calls plain CPU inference
# (`libs/inference/yolo_onnx.py`), never the training/quantization/transformer-
# export helpers, so we collect exactly what inference needs instead --
# collect_dynamic_libs() for the onnxruntime.dll / onnxruntime_providers_
# shared.dll pair, collect_data_files() for the onnxruntime/capi data payload
# (LICENSE, datasets/*.onnx fixtures, etc.) -- and declare only the handful of
# hiddenimports inference actually touches. numpy is imported LAZILY inside
# yolo_onnx.py (see that module's docstring), so PyInstaller's static source
# scan never sees it either; it needs its own hiddenimport for the same reason
# onnxruntime's native extension does. PyInstaller's built-in numpy hook
# handles numpy's own native bits once it knows numpy is reachable, so no
# collect_all/collect_dynamic_libs call is needed for numpy itself.
#
# Guarded on whether the package is importable in THIS build environment, not
# just on collect_dynamic_libs()/collect_data_files() being importable
# (PyInstaller is always present while running this spec) -- a contributor
# building from a base install (`pip install pyinstaller pyqt5 lxml`, no
# `.[ai]` extra) must still get a working exe, just one where the AI menu is
# disabled at runtime (libs/inference/registry.py degrades to None), not a
# PyInstaller failure.
excludes = []
try:
    __import__('onnxruntime')
except ImportError:
    pass
else:
    from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

    binaries += collect_dynamic_libs('onnxruntime')
    datas += collect_data_files('onnxruntime')
    hiddenimports += [
        'onnxruntime',
        'onnxruntime.capi',
        'onnxruntime.capi._pybind_state',
        'onnxruntime.capi.onnxruntime_pybind11_state',
    ]
    try:
        __import__('numpy')
    except ImportError:
        pass
    else:
        hiddenimports += ['numpy']
    # Heavy/optional onnxruntime extras this fork never imports -- keep them
    # out even if some future hiddenimport (or a contributor's local hook)
    # would otherwise drag them in. torch in particular is what broke
    # collect_all() above; excluding it here is what makes that impossible
    # again regardless of which hiddenimports end up in the list.
    excludes += [
        'torch',
        'onnxruntime.training',
        'onnxruntime.quantization',
        'onnxruntime.transformers',
    ]

a = Analysis(
    [os.path.join(SPECPATH, 'labelImg.py')],
    pathex=[os.path.join(SPECPATH, 'libs'), SPECPATH],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

# PyQt5-Qt5 5.15.2 (the last PyQt5-Qt5 wheel for Windows) ships a private MSVC
# C++ runtime in PyQt5/Qt5/bin (msvcp140*.dll / vcruntime140*.dll, 14.26).
# PyInstaller bundles it there, and in the frozen app that copy is the one the
# whole process binds to: Qt5Core.dll and its runtime are already loaded before
# labelImg.py runs, and PyQt5/Qt5/bin precedes the bundle root on the DLL search
# path. onnxruntime's native module needs a newer msvcp140.dll (>= 14.40, the
# VS 2022 17.10 std::mutex change); bound to 14.26 it dies with an access
# violation inside MSVCP140.dll while onnxruntime_pybind11_state.pyd loads, so
# the exe crashes instead of degrading. Drop Qt's private copies so Qt and
# onnxruntime share the bundle-root copies PyInstaller resolves for the other
# binaries (the MSVC runtime is backward compatible: code built with an older
# toolset runs on a newer runtime, not the other way round). A DLL with no
# bundle-root counterpart moves to the root, taken from the directory the root
# msvcp140.dll came from when that directory has it, so the set stays matched.
_MSVC_RUNTIME = {'msvcp140.dll', 'msvcp140_1.dll', 'msvcp140_2.dll',
                 'vcruntime140.dll', 'vcruntime140_1.dll', 'concrt140.dll'}
_QT_BIN = os.path.normcase(os.path.join('PyQt5', 'Qt5', 'bin'))
_root = {os.path.basename(e[0]).lower(): e[1] for e in a.binaries if not os.path.dirname(e[0])}
_binaries = []
for _entry in a.binaries:
    _name = os.path.basename(_entry[0]).lower()
    if os.path.normcase(os.path.dirname(_entry[0])) == _QT_BIN and _name in _MSVC_RUNTIME:
        if _name in _root:
            continue
        _source = _entry[1]
        if 'msvcp140.dll' in _root:
            _sibling = os.path.join(os.path.dirname(_root['msvcp140.dll']), os.path.basename(_entry[0]))
            if os.path.isfile(_sibling):
                _source = _sibling
        _entry = (os.path.basename(_entry[0]), _source, _entry[2])
        _root[_name] = _source
    _binaries.append(_entry)
a.binaries = _binaries

if os.name == 'nt' and 'onnxruntime' in hiddenimports:
    import ctypes

    def _file_version(path):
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

    # Fail the build rather than ship an exe that crashes on the first AI use.
    for _entry in a.binaries:
        if os.path.basename(_entry[0]).lower() in ('msvcp140.dll', 'msvcp140_1.dll', 'msvcp140_2.dll'):
            _found = _file_version(_entry[1])
            if _found is None or _found < (14, 40):
                raise SystemExit('labelImg.spec: %s from %s is MSVC runtime %s; onnxruntime needs >= 14.40'
                                 % (_entry[0], _entry[1], _found))

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='labelImg',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
