import json
import importlib.util
import os
import sys

import pytest

from libs import self_test


def test_run_self_test_reports_runtime_state_and_preserves_settings(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('USERPROFILE', str(home))
    report_path = tmp_path / 'nested' / 'report.json'

    import labelImg

    result = self_test.run_self_test(report_path, labelImg.get_main_app)
    report = json.loads(report_path.read_text(encoding='utf-8'))

    assert result == 0
    assert report['resources'] == report['main_window'] == report['strings'] == 'ok'
    assert report['predefined_classes'] > 0
    assert report['frozen'] is False
    if importlib.util.find_spec('onnxruntime') is not None:
        assert report['ai'] == 'ok'
    assert not (home / '.labelImgSettings.pkl').exists()


def test_ai_unavailable_is_required_only_when_requested(tmp_path, monkeypatch):
    from libs.inference.backend import MissingDependency
    from libs.inference import yolo_onnx

    monkeypatch.setattr(yolo_onnx, '_require', lambda _name: (_ for _ in ()).throw(
        MissingDependency('forced missing dependency')))
    monkeypatch.setenv('LABELIMG_SELF_TEST_REQUIRE_AI', '1')
    required = tmp_path / 'required.json'
    import labelImg

    assert self_test.run_self_test(required, labelImg.get_main_app) == 1
    required_report = json.loads(required.read_text(encoding='utf-8'))
    assert required_report['ai'].startswith('unavailable: ')
    assert required_report['passed'] is False

    monkeypatch.delenv('LABELIMG_SELF_TEST_REQUIRE_AI')
    optional = tmp_path / 'optional.json'
    assert self_test.run_self_test(optional, labelImg.get_main_app) == 0
    assert json.loads(optional.read_text(encoding='utf-8'))['ai'].startswith('unavailable: ')


def test_main_window_exception_is_reported_without_escaping(tmp_path, monkeypatch):
    def fail_to_create_window(_argv):
        raise RuntimeError('forced window failure')

    report_path = tmp_path / 'report.json'
    assert self_test.run_self_test(report_path, fail_to_create_window) == 1
    report = json.loads(report_path.read_text(encoding='utf-8'))
    assert report['main_window'].startswith('error: ')
    assert report['passed'] is False


def test_unwritable_report_returns_two(tmp_path):
    parent_file = tmp_path / 'not-a-directory'
    parent_file.write_text('file', encoding='utf-8')
    import labelImg

    assert self_test.run_self_test(parent_file / 'report.json', labelImg.get_main_app) == 2


def test_self_test_source_does_not_import_labelimg_module():
    import re
    from pathlib import Path

    source = Path(self_test.__file__).read_text(encoding='utf-8')
    assert re.search(r'(?m)^\s*(?:import\s+labelImg\b|from\s+labelImg\b)', source) is None


def test_main_dispatches_self_test_or_existing_event_loop(tmp_path, monkeypatch):
    import labelImg

    report = tmp_path / 'report.json'
    monkeypatch.setenv('LABELIMG_SELF_TEST', str(report))
    sentinel = lambda _argv: pytest.fail('event loop path used')
    monkeypatch.setattr(labelImg, 'get_main_app', sentinel)

    captured = {}

    def fake_self_test(report_path, get_main_app):
        captured['report_path'] = report_path
        captured['get_main_app'] = get_main_app
        return 9

    monkeypatch.setattr(self_test, 'run_self_test', fake_self_test)
    assert labelImg.main() == 9
    assert captured == {'report_path': str(report), 'get_main_app': sentinel}

    class FakeApp:
        def exec_(self):
            return 17

    monkeypatch.delenv('LABELIMG_SELF_TEST')
    monkeypatch.setattr(labelImg, 'get_main_app', lambda _argv: (FakeApp(), object()))
    assert labelImg.main() == 17


def test_compile_qt_resources_writes_generated_module_and_fails_clearly(tmp_path, monkeypatch):
    import PyQt5.pyrcc_main
    from libs.build_resources import compile_qt_resources

    qrc = os.path.abspath('resources.qrc')
    output = tmp_path / 'build' / 'libs' / 'resources.py'
    compile_qt_resources(qrc, str(output), os.getcwd())
    assert 'qt_resource_data' in output.read_text(encoding='utf-8')

    with pytest.raises(RuntimeError, match='resources.qrc was not found'):
        compile_qt_resources(str(tmp_path / 'missing.qrc'), str(output), os.getcwd())

    monkeypatch.setattr(PyQt5.pyrcc_main, 'processResourceFile', lambda *_args: False)
    with pytest.raises(RuntimeError, match='pyrcc5 returned failure'):
        compile_qt_resources(qrc, str(tmp_path / 'failed' / 'resources.py'), os.getcwd())
