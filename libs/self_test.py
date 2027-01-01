"""Non-interactive smoke checks used by installers and frozen releases."""

import json
import os
import sys
import tempfile


_QT_PROBE_MODULES = ('PySide6.QtCore', 'PySide6.QtGui', 'PySide6.QtWidgets')
_WIN_QT_LIBS = ('Qt6Core.dll', 'Qt6Gui.dll', 'Qt6Widgets.dll')
_LINUX_QT_LIBS = ('libQt6Core.so.6', 'libQt6Gui.so.6', 'libQt6Widgets.so.6')


def _sha256_file(path):
    import hashlib

    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _write_report(report_path, report):
    parent = os.path.dirname(os.path.abspath(os.fspath(report_path)))
    os.makedirs(parent, exist_ok=True)
    with open(report_path, 'w', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
        stream.flush()


def _missing_frozen_qt_libs():
    if not getattr(sys, 'frozen', False):
        return []
    meipass = getattr(sys, '_MEIPASS', None)
    if not meipass:
        return []
    if sys.platform == 'win32':
        expected = _WIN_QT_LIBS
        primary = os.path.join(meipass, 'PySide6')
    elif sys.platform.startswith('linux'):
        expected = _LINUX_QT_LIBS
        primary = os.path.join(meipass, 'PySide6', 'Qt', 'lib')
    else:
        return []
    search_dir = primary if os.path.isdir(primary) else meipass
    return [name for name in expected if not os.path.exists(os.path.join(search_dir, name))]


def probe_qt_imports(report_path):
    """Import Qt modules sequentially before module-level Qt imports in labelImg.

    Writes a structured JSON failure report and exits non-zero when a Qt module
    or shared library fails to load, avoiding a blocking loader dialog on frozen
    windowed builds.
    """
    import importlib

    for mod_name in _QT_PROBE_MODULES:
        try:
            importlib.import_module(mod_name)
        except (ImportError, OSError) as exc:
            report = {
                'passed': False,
                'frozen': bool(getattr(sys, 'frozen', False)),
                'python': sys.version,
                'qt_import_error': {
                    'module': mod_name,
                    'error': str(exc),
                    'missing_qt_libs': _missing_frozen_qt_libs(),
                },
            }
            try:
                _write_report(report_path, report)
            except Exception:
                sys.exit(2)
            sys.exit(1)
    return None


def _parse_linux_proc_maps(maps_text):
    import re

    pattern = re.compile(r'(libQt6(?:Core|Gui|Widgets)\.so\.6)(?:\.\d+)*$')
    found = {}
    for line in maps_text.splitlines():
        parts = line.split(None, 5)
        if len(parts) < 6:
            continue
        mapped_path = parts[5].strip()
        if not mapped_path.startswith('/'):
            continue
        if mapped_path.endswith(' (deleted)'):
            continue
        match = pattern.fullmatch(os.path.basename(mapped_path))
        if match:
            soname = match.group(1)
            real = os.path.realpath(mapped_path)
            if soname not in found and os.path.isfile(real):
                found[soname] = real
    return found


def _loaded_qt_library_paths():
    paths = {}
    if sys.platform == 'win32':
        import ctypes

        k32 = ctypes.WinDLL('kernel32', use_last_error=True)
        k32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
        k32.GetModuleHandleW.restype = ctypes.c_void_p
        k32.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint]
        k32.GetModuleFileNameW.restype = ctypes.c_uint
        for dll_name in _WIN_QT_LIBS:
            handle = k32.GetModuleHandleW(dll_name)
            if not handle:
                continue
            buf = ctypes.create_unicode_buffer(32768)
            length = k32.GetModuleFileNameW(handle, buf, len(buf))
            if length:
                real = os.path.realpath(buf.value)
                if os.path.isfile(real):
                    paths[dll_name] = real
    elif sys.platform.startswith('linux'):
        try:
            with open('/proc/self/maps', 'r', encoding='utf-8', errors='replace') as handle:
                paths = _parse_linux_proc_maps(handle.read())
        except OSError:
            return {}
    result = {}
    for name, real in sorted(paths.items()):
        try:
            digest = _sha256_file(real)
        except OSError:
            continue
        result[name] = {'path': real, 'sha256': digest}
    return result


def run_self_test(report_path, get_main_app, bundled_class_file):
    report = {
        'resources': 'error: not checked',
        'main_window': 'error: not checked',
        'bundled_class_file': 'error: not checked',
        'predefined_classes': 0,
        'strings': 'error: not checked',
        'image_open': 'error: not checked',
        'ai': 'error: not checked',
        'qt_version': None,
        'loaded_qt_libs': {},
        'frozen': bool(getattr(sys, 'frozen', False)),
        'python': sys.version,
        'passed': False,
    }

    try:
        if os.path.isfile(bundled_class_file) and os.path.getsize(bundled_class_file) > 0:
            report['bundled_class_file'] = 'ok'
        else:
            report['bundled_class_file'] = 'error: missing %s' % bundled_class_file

        try:
            from PySide6.QtCore import QFile, qVersion
            from PySide6.QtGui import QIcon
            from PySide6.QtWidgets import QApplication
            import libs.resources  # noqa: F401
            qt_app = QApplication.instance()
            if qt_app is None:
                qt_app = QApplication([sys.argv[0]])
            report['qt_version'] = qVersion()
            if QIcon(':/app').isNull() or not QFile(':/strings').exists():
                raise RuntimeError('Qt resources are missing or incomplete')
            report['resources'] = 'ok'
        except Exception as exc:
            report['resources'] = 'error: %s' % exc

        window = None
        try:
            _app, window = get_main_app([sys.argv[0]])
            report['main_window'] = 'ok'
            report['predefined_classes'] = len(window.label_hist or [])
        except Exception as exc:
            report['main_window'] = 'error: %s' % exc

        try:
            report['loaded_qt_libs'] = _loaded_qt_library_paths()
        except Exception as exc:
            report['loaded_qt_libs'] = {'error': str(exc)}

        if window is not None:
            try:
                required_keys = (
                    'openDir',
                    'editDefaultClasses',
                    'aiModelSettings',
                    'str5AiModelDisabled',
                )
                for key in required_keys:
                    value = window.string_bundle.get_string(key)
                    if not value or value == key:
                        raise RuntimeError('string bundle did not resolve %s' % key)
                report['strings'] = 'ok'
            except Exception as exc:
                report['strings'] = 'error: %s' % exc

            try:
                from PySide6.QtGui import QColor, QImage

                with tempfile.TemporaryDirectory() as tmp_dir:
                    img = QImage(32, 24, QImage.Format_RGB32)
                    img.fill(QColor(24, 128, 200))
                    for ext, fmt in (('png', 'PNG'), ('jpg', 'JPEG')):
                        img_path = os.path.join(tmp_dir, 'smoke.' + ext)
                        if not img.save(img_path, fmt):
                            raise RuntimeError('failed to save smoke %s image' % fmt)
                        if not os.path.isfile(img_path) or os.path.getsize(img_path) <= 0:
                            raise RuntimeError('smoke %s image missing or empty' % fmt)
                        if not window.load_file(img_path):
                            raise RuntimeError('window.load_file returned False for %s' % fmt)
                        if window.image.isNull() or window.image.width() != 32 or window.image.height() != 24:
                            raise RuntimeError('unexpected loaded %s image dimensions' % fmt)
                        if window.canvas.pixmap is None or window.canvas.pixmap.isNull():
                            raise RuntimeError('canvas pixmap is null after loading %s' % fmt)
                        window.dirty = False
                report['image_open'] = 'ok'
            except Exception as exc:
                report['image_open'] = 'error: %s' % exc

        try:
            from libs.inference.yolo_onnx import _require
            from libs.inference.backend import MissingDependency
        except Exception as exc:
            report['ai'] = 'error: %s' % exc
        else:
            try:
                onnxruntime = _require('onnxruntime')
                numpy = _require('numpy')
            except (MissingDependency, ImportError) as exc:
                report['ai'] = 'unavailable: %s' % exc
            except Exception as exc:
                report['ai'] = 'error: %s' % exc
            else:
                try:
                    report['onnxruntime_version'] = onnxruntime.__version__
                    model = os.path.join(os.path.dirname(onnxruntime.__file__),
                                         'datasets', 'mul_1.onnx')
                    if not os.path.isfile(model):
                        raise RuntimeError('onnxruntime smoke model not found at %s' % model)
                    session = onnxruntime.InferenceSession(
                        model, providers=['CPUExecutionProvider'])
                    input_name = session.get_inputs()[0].name
                    values = numpy.array([[1, 2], [3, 4], [5, 6]], dtype=numpy.float32)
                    output = session.run(None, {input_name: values})[0]
                    if not numpy.array_equal(output, values * values):
                        raise RuntimeError('ONNX smoke model output was not the elementwise square')
                    report['ai'] = 'ok'
                except Exception as exc:
                    report['ai'] = 'error: %s' % exc
    except Exception as exc:
        # Keep the self-test boundary non-throwing even for unexpected failures.
        report['unexpected_error'] = '%s: %s' % (type(exc).__name__, exc)

    ai_required = os.environ.get('LABELIMG_SELF_TEST_REQUIRE_AI') == '1'
    passed = (report['resources'] == 'ok'
              and report['main_window'] == 'ok'
              and report['bundled_class_file'] == 'ok'
              and report['strings'] == 'ok'
              and report['image_open'] == 'ok'
              and report['predefined_classes'] > 0
              and (report['ai'] == 'ok' or not ai_required))
    report['passed'] = bool(passed)
    try:
        _write_report(report_path, report)
    except Exception:
        return 2
    return 0 if passed else 1
