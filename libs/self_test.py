"""Non-interactive smoke checks used by installers and frozen releases."""

import json
import os
import sys
import tempfile


def run_self_test(report_path, get_main_app, bundled_class_file):
    report = {
        'resources': 'error: not checked',
        'main_window': 'error: not checked',
        'bundled_class_file': 'error: not checked',
        'predefined_classes': 0,
        'strings': 'error: not checked',
        'image_open': 'error: not checked',
        'ai': 'error: not checked',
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
            from PySide6.QtCore import QFile
            from PySide6.QtGui import QIcon
            from PySide6.QtWidgets import QApplication
            import libs.resources  # noqa: F401
            qt_app = QApplication.instance()
            if qt_app is None:
                qt_app = QApplication([sys.argv[0]])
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
        parent = os.path.dirname(os.path.abspath(os.fspath(report_path)))
        os.makedirs(parent, exist_ok=True)
        with open(report_path, 'w', encoding='utf-8') as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
            stream.flush()
    except Exception:
        return 2
    return 0 if passed else 1
