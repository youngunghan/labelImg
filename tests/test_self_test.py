import json
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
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

    result = self_test.run_self_test(
        report_path, labelImg.get_main_app, labelImg.bundled_class_file_path())
    report = json.loads(report_path.read_text(encoding='utf-8'))

    assert result == 0
    assert report['resources'] == report['main_window'] == report['strings'] == report['image_open'] == 'ok'
    assert report['bundled_class_file'] == 'ok'
    assert report['predefined_classes'] > 0
    assert report['frozen'] is False
    assert isinstance(report['qt_version'], str) and report['qt_version']
    loaded_qt = report['loaded_qt_libs']
    assert isinstance(loaded_qt, dict)
    if sys.platform == 'win32':
        for name in ('Qt6Core.dll', 'Qt6Widgets.dll'):
            assert name in loaded_qt
            assert os.path.isfile(loaded_qt[name]['path'])
            assert len(loaded_qt[name]['sha256']) == 64
    elif sys.platform.startswith('linux'):
        for name in ('libQt6Core.so.6', 'libQt6Widgets.so.6'):
            assert name in loaded_qt
            assert os.path.isfile(loaded_qt[name]['path'])
            assert len(loaded_qt[name]['sha256']) == 64
    if importlib.util.find_spec('onnxruntime') is not None:
        assert report['ai'] == 'ok'
    assert not (home / '.labelImgSettings.pkl').exists()


def test_parse_linux_proc_maps_normalizes_versioned_qt_soname(monkeypatch):
    core_path = '/opt/labelImg/_internal/PySide6/Qt/lib/libQt6Core.so.6'
    widgets_real = '/opt/labelImg/_internal/PySide6/Qt/lib/libQt6Widgets.so.6.9.2'
    gui_deleted = '/opt/labelImg/_internal/PySide6/Qt/lib/libQt6Gui.so.6.9.2'
    monkeypatch.setattr(self_test.os.path, 'isfile', lambda p: p in (core_path, widgets_real))
    monkeypatch.setattr(self_test.os.path, 'realpath', lambda p: p)
    maps = (
        f'7f000000-7f001000 r-xp 00000000 08:01 1 {core_path}\n'
        f'7f002000-7f003000 r-xp 00000000 08:01 2 {widgets_real}\n'
        f'7f004000-7f005000 r-xp 00000000 08:01 3 {gui_deleted} (deleted)\n'
    )
    parsed = self_test._parse_linux_proc_maps(maps)
    assert parsed == {
        'libQt6Core.so.6': core_path,
        'libQt6Widgets.so.6': widgets_real,
    }


@pytest.mark.parametrize('platform_name,qt_rel,present_files,expected_missing', [
    ('win32', ('PySide6',), ('Qt6Core.dll', 'Qt6Gui.dll'), ['Qt6Widgets.dll']),
    ('linux', ('PySide6', 'Qt', 'lib'), ('libQt6Core.so.6', 'libQt6Gui.so.6'), ['libQt6Widgets.so.6']),
])
def test_probe_qt_imports_writes_structured_error_and_exits(
    tmp_path, monkeypatch, platform_name, qt_rel, present_files, expected_missing,
):
    import importlib

    fake_meipass = tmp_path / '_internal'
    qt_dir = fake_meipass.joinpath(*qt_rel)
    qt_dir.mkdir(parents=True)
    for fname in present_files:
        (qt_dir / fname).write_bytes(b'lib')

    monkeypatch.setattr(sys, 'platform', platform_name)
    monkeypatch.setattr(sys, 'frozen', True, raising=False)
    monkeypatch.setattr(sys, '_MEIPASS', str(fake_meipass), raising=False)

    def fake_import(mod_name):
        if mod_name == 'PySide6.QtWidgets':
            raise ImportError('DLL load failed while importing QtWidgets')
        return object()

    monkeypatch.setattr(importlib, 'import_module', fake_import)
    report_path = tmp_path / f'probe-{platform_name}.json'
    with pytest.raises(SystemExit) as exc_info:
        self_test.probe_qt_imports(str(report_path))
    assert exc_info.value.code == 1
    rep = json.loads(report_path.read_text(encoding='utf-8'))
    assert rep['passed'] is False
    assert rep['frozen'] is True
    assert rep['qt_import_error']['module'] == 'PySide6.QtWidgets'
    assert 'DLL load failed' in rep['qt_import_error']['error']
    assert rep['qt_import_error']['missing_qt_libs'] == expected_missing


def test_missing_frozen_qt_libs_returns_empty_on_macos(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'platform', 'darwin')
    monkeypatch.setattr(sys, 'frozen', True, raising=False)
    monkeypatch.setattr(sys, '_MEIPASS', str(tmp_path), raising=False)
    assert self_test._missing_frozen_qt_libs() == []


def test_ai_unavailable_is_required_only_when_requested(tmp_path, monkeypatch):
    from libs.inference.backend import MissingDependency
    from libs.inference import yolo_onnx

    monkeypatch.setattr(yolo_onnx, '_require', lambda _name: (_ for _ in ()).throw(
        MissingDependency('forced missing dependency')))
    monkeypatch.setenv('LABELIMG_SELF_TEST_REQUIRE_AI', '1')
    required = tmp_path / 'required.json'
    import labelImg

    assert self_test.run_self_test(
        required, labelImg.get_main_app, labelImg.bundled_class_file_path()) == 1
    required_report = json.loads(required.read_text(encoding='utf-8'))
    assert required_report['ai'].startswith('unavailable: ')
    assert required_report['passed'] is False

    monkeypatch.delenv('LABELIMG_SELF_TEST_REQUIRE_AI')
    optional = tmp_path / 'optional.json'
    assert self_test.run_self_test(
        optional, labelImg.get_main_app, labelImg.bundled_class_file_path()) == 0
    assert json.loads(optional.read_text(encoding='utf-8'))['ai'].startswith('unavailable: ')


def test_main_window_exception_is_reported_without_escaping(tmp_path, monkeypatch):
    def fail_to_create_window(_argv):
        raise RuntimeError('forced window failure')

    report_path = tmp_path / 'report.json'
    import labelImg

    assert self_test.run_self_test(
        report_path, fail_to_create_window, labelImg.bundled_class_file_path()) == 1
    report = json.loads(report_path.read_text(encoding='utf-8'))
    assert report['main_window'].startswith('error: ')
    assert report['passed'] is False


def test_unwritable_report_returns_two(tmp_path):
    parent_file = tmp_path / 'not-a-directory'
    parent_file.write_text('file', encoding='utf-8')
    import labelImg

    assert self_test.run_self_test(
        parent_file / 'report.json', labelImg.get_main_app,
        labelImg.bundled_class_file_path()) == 2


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

    def fake_self_test(report_path, get_main_app, bundled_class_file):
        captured['report_path'] = report_path
        captured['get_main_app'] = get_main_app
        captured['bundled_class_file'] = bundled_class_file
        return 9

    monkeypatch.setattr(self_test, 'run_self_test', fake_self_test)
    assert labelImg.main() == 9
    assert captured == {
        'report_path': str(report),
        'get_main_app': sentinel,
        'bundled_class_file': labelImg.bundled_class_file_path(),
    }

    class FakeApp:
        def exec(self):
            return 17

    monkeypatch.delenv('LABELIMG_SELF_TEST')
    monkeypatch.setattr(labelImg, 'get_main_app', lambda _argv: (FakeApp(), object()))
    assert labelImg.main() == 17


def test_compile_qt_resources_writes_generated_module_and_fails_clearly(tmp_path, monkeypatch):
    from libs import build_resources
    from libs.build_resources import compile_qt_resources

    repo_root = Path(__file__).resolve().parents[1]
    qrc = str(repo_root / 'resources.qrc')
    output = tmp_path / 'build' / 'libs' / 'resources.py'
    compile_qt_resources(qrc, str(output), str(repo_root))
    assert 'qt_resource_data' in output.read_text(encoding='utf-8')

    with pytest.raises(RuntimeError, match='resources.qrc was not found'):
        compile_qt_resources(str(tmp_path / 'missing.qrc'), str(output), str(repo_root))

    monkeypatch.setattr(build_resources, '_run_rcc', lambda *_args: (_ for _ in ()).throw(RuntimeError('Qt resource build failed: rcc returned 1')))
    with pytest.raises(RuntimeError, match='rcc returned 1'):
        compile_qt_resources(qrc, str(tmp_path / 'failed' / 'resources.py'), str(repo_root))


def test_bundled_class_file_must_exist_and_be_nonempty(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import labelImg

    window = SimpleNamespace(
        label_hist=['person'],
        string_bundle=SimpleNamespace(get_string=lambda _string_id: 'Open Directory'),
    )

    monkeypatch.setenv('LABELIMG_SELF_TEST_REQUIRE_AI', '0')
    for bundled_file in (tmp_path / 'missing.txt', tmp_path / 'empty.txt'):
        if bundled_file.name == 'empty.txt':
            bundled_file.write_text('', encoding='utf-8')
        report_path = tmp_path / (bundled_file.stem + '.json')
        assert self_test.run_self_test(
            report_path, lambda _argv: (None, window), str(bundled_file)) == 1
        report = json.loads(report_path.read_text(encoding='utf-8'))
        assert report['bundled_class_file'].startswith('error: ')
        assert report['passed'] is False


def test_missing_onnxruntime_smoke_model_is_an_error_when_ai_is_required(
        tmp_path, monkeypatch):
    if importlib.util.find_spec('onnxruntime') is None:
        pytest.skip('onnxruntime is not installed')
    import labelImg

    original_isfile = os.path.isfile
    monkeypatch.setattr(
        self_test.os.path, 'isfile',
        lambda path: False if str(path).endswith(os.path.join('datasets', 'mul_1.onnx'))
        else original_isfile(path))
    monkeypatch.setenv('LABELIMG_SELF_TEST_REQUIRE_AI', '1')
    report_path = tmp_path / 'missing-model.json'
    result = self_test.run_self_test(
        report_path, labelImg.get_main_app, labelImg.bundled_class_file_path())
    report = json.loads(report_path.read_text(encoding='utf-8'))

    assert result == 1
    assert report['ai'].startswith('error: ')
    assert report['passed'] is False


def test_unresolved_string_id_is_reported_as_error(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import labelImg

    window = SimpleNamespace(
        label_hist=[],
        string_bundle=SimpleNamespace(get_string=lambda string_id: string_id),
    )
    monkeypatch.setenv('LABELIMG_SELF_TEST_REQUIRE_AI', '0')
    report_path = tmp_path / 'strings.json'
    result = self_test.run_self_test(
        report_path, lambda _argv: (None, window), labelImg.bundled_class_file_path())
    report = json.loads(report_path.read_text(encoding='utf-8'))

    assert result == 1
    assert report['strings'].startswith('error: ')
    assert report['passed'] is False


def test_zero_predefined_classes_fails_self_test(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import labelImg

    window = SimpleNamespace(
        label_hist=[],
        string_bundle=SimpleNamespace(get_string=lambda _string_id: 'resolved value'),
    )
    monkeypatch.setenv('LABELIMG_SELF_TEST_REQUIRE_AI', '0')
    report_path = tmp_path / 'empty-classes.json'
    result = self_test.run_self_test(
        report_path, lambda _argv: (None, window), labelImg.bundled_class_file_path())
    report = json.loads(report_path.read_text(encoding='utf-8'))

    assert result == 1
    assert report['predefined_classes'] == 0
    assert report['strings'] == 'ok'
    assert report['passed'] is False


def test_missing_representative_string_key_fails_self_test(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import labelImg

    def get_string(string_id):
        if string_id == 'aiModelSettings':
            raise KeyError('Missing string id: aiModelSettings')
        return 'resolved value'

    window = SimpleNamespace(
        label_hist=['person'],
        string_bundle=SimpleNamespace(get_string=get_string),
    )
    monkeypatch.setenv('LABELIMG_SELF_TEST_REQUIRE_AI', '0')
    report_path = tmp_path / 'missing-key.json'
    result = self_test.run_self_test(
        report_path, lambda _argv: (None, window), labelImg.bundled_class_file_path())
    report = json.loads(report_path.read_text(encoding='utf-8'))

    assert result == 1
    assert 'aiModelSettings' in report['strings']
    assert report['passed'] is False


def test_image_open_failure_fails_self_test(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import labelImg

    window = SimpleNamespace(
        label_hist=['person'],
        string_bundle=SimpleNamespace(get_string=lambda _string_id: 'resolved value'),
        load_file=lambda _path: False,
        dirty=False,
    )
    monkeypatch.setenv('LABELIMG_SELF_TEST_REQUIRE_AI', '0')
    report_path = tmp_path / 'image-open-fail.json'
    result = self_test.run_self_test(
        report_path, lambda _argv: (None, window), labelImg.bundled_class_file_path())
    report = json.loads(report_path.read_text(encoding='utf-8'))

    assert result == 1
    assert report['image_open'].startswith('error: ')
    assert report['passed'] is False


def test_setup_build_hook_packages_resources_and_predefined_classes(tmp_path):
    pytest.importorskip('setuptools')
    repo_root = Path(__file__).resolve().parents[1]
    source_dir = tmp_path / 'source'
    source_dir.mkdir()
    for filename in (
            'setup.py', '__init__.py', 'labelImg.py', 'README.rst',
            'HISTORY.rst', 'resources.qrc'):
        shutil.copy2(repo_root / filename, source_dir / filename)
    for directory in ('resources', 'data'):
        shutil.copytree(repo_root / directory, source_dir / directory)
    shutil.copytree(
        repo_root / 'libs', source_dir / 'libs',
        ignore=shutil.ignore_patterns('resources.py', '__pycache__'))

    assert not (source_dir / 'libs' / 'resources.py').exists()

    build_dir = tmp_path / 'build'
    subprocess.run(
        [sys.executable, 'setup.py', '-q', 'build_py', '-d', str(build_dir)],
        cwd=str(source_dir), check=True)

    generated_resources = build_dir / 'libs' / 'resources.py'
    assert generated_resources.is_file()
    assert 'qt_resource_data' in generated_resources.read_text(encoding='utf-8')
    assert (build_dir / 'labelImg' / 'data' / 'predefined_classes.txt').is_file()
