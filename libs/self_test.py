"""Non-interactive smoke checks used by installers and frozen releases."""

import json
import os
import sys


def run_self_test(report_path, get_main_app):
    report = {
        'resources': 'error: not checked',
        'main_window': 'error: not checked',
        'predefined_classes': 0,
        'strings': 'error: not checked',
        'ai': 'error: not checked',
        'frozen': bool(getattr(sys, 'frozen', False)),
        'python': sys.version,
        'passed': False,
    }

    try:
        try:
            from PyQt5.QtCore import QFile
            from PyQt5.QtGui import QIcon
            from PyQt5.QtWidgets import QApplication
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
                value = window.string_bundle.get_string('openDir')
                if not value or value == 'openDir':
                    raise RuntimeError('string bundle did not resolve openDir')
                report['strings'] = 'ok'
            except Exception as exc:
                report['strings'] = 'error: %s' % exc

        try:
            from libs.inference.yolo_onnx import _require
            from libs.inference.backend import MissingDependency
            onnxruntime = _require('onnxruntime')
            report['onnxruntime_version'] = onnxruntime.__version__
            numpy = _require('numpy')
            _require('onnxruntime.datasets')
            model = onnxruntime.datasets.get_example('mul_1.onnx')
            session = onnxruntime.InferenceSession(
                model, providers=['CPUExecutionProvider'])
            input_name = session.get_inputs()[0].name
            values = numpy.array([[1, 2], [3, 4], [5, 6]], dtype=numpy.float32)
            output = session.run(None, {input_name: values})[0]
            if not numpy.array_equal(output, values * values):
                raise RuntimeError('ONNX smoke model output was not the elementwise square')
            report['ai'] = 'ok'
        except MissingDependency as exc:
            report['ai'] = 'unavailable: %s' % exc
        except ImportError as exc:
            report['ai'] = 'unavailable: %s' % exc
        except Exception as exc:
            report['ai'] = 'error: %s' % exc
    except Exception as exc:
        # Keep the self-test boundary non-throwing even for unexpected failures.
        report['unexpected_error'] = '%s: %s' % (type(exc).__name__, exc)

    ai_required = os.environ.get('LABELIMG_SELF_TEST_REQUIRE_AI') == '1'
    passed = (report['resources'] == 'ok'
              and report['main_window'] == 'ok'
              and report['strings'] == 'ok'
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
