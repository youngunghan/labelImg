# -*- mode: python ; coding: utf-8 -*-
import os

# 경로를 SPECPATH(이 spec 파일 위치) 기준으로 고정 — 다른 작업 디렉터리에서
# 빌드해도 libs 패키지가 번들에서 빠지지 않는다(빠지면 실행 시
# "No module named 'libs'"로 즉사).

binaries = []
datas = [(os.path.join(SPECPATH, 'data'), 'data')]
hiddenimports = ['xml', 'xml.etree', 'xml.etree.ElementTree', 'lxml.etree', 'PySide6.support.deprecated']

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

# labelImg never uses QtNetwork; PySide6/__init__.py has a conditional
# `from . import QtNetwork` for Windows SSL probing that would otherwise pull
# PySide6.QtNetwork + hook-PySide6.QtNetwork.py (which collects TLS/network
# plugins and runner-side OpenSSL libcrypto-3-x64.dll / libssl-3-x64.dll).
excludes += ['PySide6.QtNetwork']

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

# Exclude unused Qt plugins that pull in unbundled Qt modules (e.g. Qt6Pdf,
# Qt6VirtualKeyboard, Qt6Network via qtuiotouchplugin / networkinformation / tls)
# or runner-side OpenSSL (libcrypto-3-x64.dll / libssl-3-x64.dll via
# qopensslbackend). On Windows, also drop Qt6Network.dll directly so unused
# network dependencies do not ship.
_EXCLUDED_QT_PLUGINS = frozenset({
    'qpdf',
    'libqpdf',
    'qtvirtualkeyboardplugin',
    'libqtvirtualkeyboardplugin',
    'qtuiotouchplugin',
    'libqtuiotouchplugin',
    'qopensslbackend',
    'libqopensslbackend',
    'qcertonlybackend',
    'libqcertonlybackend',
    'qschannelbackend',
    'libqschannelbackend',
    'qnetworklistmanager',
    'libqnetworklistmanager',
})
_EXCLUDED_WIN_QT_DLLS = frozenset({'qt6network.dll'})


def _filter_unused_qt_plugins(entries, *, is_windows):
    kept = []
    for entry in entries:
        norm_path = entry[0].replace('\\', '/').lower()
        base = os.path.basename(norm_path)
        if '/plugins/' in ('/' + norm_path):
            stem = base.split('.', 1)[0]
            if stem in _EXCLUDED_QT_PLUGINS:
                continue
        if is_windows and base in _EXCLUDED_WIN_QT_DLLS:
            continue
        kept.append(entry)
    return kept


a.binaries = _filter_unused_qt_plugins(a.binaries, is_windows=(os.name == 'nt'))
a.datas = _filter_unused_qt_plugins(a.datas, is_windows=(os.name == 'nt'))

# PySide6-Essentials 6.9.2 and shiboken6 6.9.2 ship private MSVC C++ runtime
# DLLs under PySide6/ and shiboken6/ (PE x64 14.44.35211.0). On pinned CI builds
# (LABELIMG_MSVC_REDIST_DIR set), strip every unmangled MSVC runtime DLL from
# a.binaries—eliminating competing copies from Python, PySide6/, and shiboken6/
# while preserving delvewheel-mangled numpy.libs/msvcp140-*.dll—and append
# validated LABELIMG_MSVC_REDIST_DIR copies exclusively at bundle root so Qt and
# onnxruntime share one verified runtime. On local builds without a pinned
# directory, deduplicate Qt's private copies against the bundle root.
#
# Load the shared unmangled MSVC runtime matcher and PE helpers directly from
# tools/select_msvc_redist.py so CI selection and PyInstaller bundling use the
# exact same implementation (delvewheel hash-mangled wheel-private copies such
# as numpy.libs/msvcp140-*.dll are excluded so wheel loaders keep working).
import importlib.util as _importlib_util

_SELECT_MSVC_PATH = os.path.join(SPECPATH, 'tools', 'select_msvc_redist.py')
_SELECT_MSVC_SPEC = _importlib_util.spec_from_file_location(
    '_labelimg_select_msvc_redist', _SELECT_MSVC_PATH
)
_select_msvc = _importlib_util.module_from_spec(_SELECT_MSVC_SPEC)
_SELECT_MSVC_SPEC.loader.exec_module(_select_msvc)

_MSVC_RUNTIME_RE = _select_msvc.MSVC_RUNTIME_RE
_CORE_MSVC_DLLS = _select_msvc.CORE_MSVC_DLLS
_PE_MACHINE_AMD64 = _select_msvc.PE_MACHINE_AMD64
_QT_BINS = frozenset({os.path.normcase('PySide6'), os.path.normcase('shiboken6')})


def _basename(name):
    return os.path.basename(name.replace('\\', '/'))


def _is_msvc_runtime(name):
    return _select_msvc.is_unmangled_msvc_runtime(_basename(name))


def _pe_machine(path):
    from pathlib import Path as _Path

    return _select_msvc.read_pe_machine(_Path(path))


def _file_version(path):
    from pathlib import Path as _Path

    ver = _select_msvc.read_windows_file_version(_Path(path))
    return None if ver is None else ver[:2]


def _is_symlink_or_reparse(path):
    from pathlib import Path as _Path

    return _select_msvc._is_symlink_or_reparse(_Path(path))


def _has_symlink_or_reparse_ancestor(path):
    from pathlib import Path as _Path

    return _select_msvc._has_symlink_or_reparse_ancestor(_Path(path))


def _apply_msvc_runtime_policy(
    binaries,
    *,
    is_windows,
    has_onnxruntime,
    pinned_dir=None,
    env_required_csv=None,
    pe_machine_fn=_pe_machine,
    file_version_fn=_file_version,
):
    if pinned_dir is not None:
        if not str(pinned_dir).strip():
            raise SystemExit(
                'labelImg.spec: LABELIMG_MSVC_REDIST_DIR is set but empty/whitespace'
            )
        redirected_pin = _has_symlink_or_reparse_ancestor(pinned_dir)
        if redirected_pin is not None:
            raise SystemExit(
                'labelImg.spec: LABELIMG_MSVC_REDIST_DIR contains symlink/reparse point: %s'
                % redirected_pin
            )
        if not os.path.isdir(pinned_dir):
            raise SystemExit(
                'labelImg.spec: LABELIMG_MSVC_REDIST_DIR is not a regular directory: %s' % pinned_dir
            )
        available = {}
        for entry_name in sorted(os.listdir(pinned_dir), key=lambda n: (n.lower(), n)):
            if not _is_msvc_runtime(entry_name):
                continue
            full_path = os.path.join(pinned_dir, entry_name)
            if _is_symlink_or_reparse(full_path) or not os.path.isfile(full_path):
                raise SystemExit(
                    'labelImg.spec: invalid MSVC runtime entry in %s: %s' % (pinned_dir, full_path)
                )
            lower_name = entry_name.lower()
            if lower_name in available:
                raise SystemExit(
                    'labelImg.spec: case-colliding MSVC runtime DLLs in %s: %s, %s'
                    % (pinned_dir, available[lower_name][0], entry_name)
                )
            machine = pe_machine_fn(full_path)
            if machine != _PE_MACHINE_AMD64:
                raise SystemExit(
                    'labelImg.spec: %s is not PE x64 (machine=%s)' % (full_path, machine)
                )
            ver = file_version_fn(full_path)
            if ver is None or ver < (14, 40):
                raise SystemExit(
                    'labelImg.spec: %s is MSVC runtime %s; pinned release requires >= 14.40'
                    % (full_path, ver)
                )
            available[lower_name] = (entry_name, full_path)

        missing_core = [name for name in _CORE_MSVC_DLLS if name not in available]
        if missing_core:
            raise SystemExit(
                'labelImg.spec: %s is missing core MSVC DLL(s): %s'
                % (pinned_dir, ', '.join(missing_core))
            )

        stripped_names = set()
        kept = []
        for entry in binaries:
            if _is_msvc_runtime(entry[0]):
                stripped_names.add(_basename(entry[0]).lower())
                continue
            kept.append(entry)

        env_required = set()
        if env_required_csv is not None and env_required_csv != '':
            parts = env_required_csv.split(',')
            for part in parts:
                item = part.strip().lower()
                if not item or not _select_msvc.is_unmangled_msvc_runtime(item):
                    raise SystemExit(
                        'labelImg.spec: invalid LABELIMG_MSVC_REQUIRED_DLLS entry: %r' % (part,)
                    )
                env_required.add(item)
        required = set(stripped_names) | set(env_required)
        if has_onnxruntime or stripped_names or env_required:
            required.update(_CORE_MSVC_DLLS)

        missing_required = sorted(name for name in required if name not in available)
        if missing_required:
            raise SystemExit(
                'labelImg.spec: LABELIMG_MSVC_REDIST_DIR %s lacks required MSVC DLL(s): %s'
                % (pinned_dir, ', '.join(missing_required))
            )

        for name in sorted(required):
            orig_name, full_path = available[name]
            kept.append((orig_name, full_path, 'BINARY'))
        return kept

    if env_required_csv is not None:
        raise SystemExit(
            'labelImg.spec: LABELIMG_MSVC_REQUIRED_DLLS is set without LABELIMG_MSVC_REDIST_DIR'
        )

    # Local contributor build without LABELIMG_MSVC_REDIST_DIR: drop Qt's
    # private copies so Qt and onnxruntime share the bundle-root runtime.
    root = {
        _basename(e[0]).lower(): e[1]
        for e in binaries
        if not os.path.dirname(e[0].replace('\\', '/')) and _is_msvc_runtime(e[0])
    }
    kept = []
    for entry in binaries:
        norm_dir = os.path.normcase(os.path.dirname(entry[0].replace('\\', '/')))
        name = _basename(entry[0]).lower()
        if norm_dir in _QT_BINS and _is_msvc_runtime(entry[0]):
            if name in root:
                continue
            source = entry[1]
            if 'msvcp140.dll' in root:
                sibling = os.path.join(os.path.dirname(root['msvcp140.dll']), _basename(entry[0]))
                if os.path.isfile(sibling):
                    source = sibling
            entry = (_basename(entry[0]), source, entry[2])
            root[name] = source
        kept.append(entry)

    if is_windows:
        bundled_msvc = {}
        for entry in kept:
            if not _is_msvc_runtime(entry[0]):
                continue
            machine = pe_machine_fn(entry[1])
            if machine != _PE_MACHINE_AMD64:
                raise SystemExit(
                    'labelImg.spec: %s from %s is not PE x64 (machine=%s)'
                    % (entry[0], entry[1], machine)
                )
            bundled_msvc[_basename(entry[0]).lower()] = entry[1]
            if has_onnxruntime:
                found = file_version_fn(entry[1])
                if found is None or found < (14, 40):
                    raise SystemExit(
                        'labelImg.spec: %s from %s is MSVC runtime %s; onnxruntime needs >= 14.40'
                        % (entry[0], entry[1], found)
                    )
        if has_onnxruntime:
            for required_name in ('msvcp140.dll', 'vcruntime140.dll'):
                if required_name not in bundled_msvc:
                    raise SystemExit(
                        'labelImg.spec: AI build is missing required MSVC runtime %s' % required_name
                    )
    return kept


a.binaries = _apply_msvc_runtime_policy(
    a.binaries,
    is_windows=(os.name == 'nt'),
    has_onnxruntime=('onnxruntime' in hiddenimports),
    pinned_dir=os.environ.get('LABELIMG_MSVC_REDIST_DIR'),
    env_required_csv=os.environ.get('LABELIMG_MSVC_REQUIRED_DLLS'),
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    contents_directory='_internal',
    name='labelImg',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='labelImg',
)
