"""Atomic preference writes through Settings and the affected window actions."""

import os
import pickle
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QProcess
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QInputDialog, QMessageBox
from PySide6.QtWidgets import QApplication

from labelImg import get_main_app
from libs import atomic_io
from libs.constants import SETTING_CLASSIFY_TARGETS, SETTING_MODEL_PATH, SETTING_SAVE_DIR
from libs.settings import Settings

APP = QApplication.instance() or QApplication([])


def fail_replace(monkeypatch, target, *, failures=None, error=OSError):
    """Fail only replacements of this test's preference file."""
    original_replace = os.replace
    attempts = []

    def replace(source, destination):
        if Path(destination) == target:
            attempts.append(Path(source))
            if failures is None or len(attempts) <= failures:
                raise error('injected settings replace failure')
        return original_replace(source, destination)

    monkeypatch.setattr(os, 'replace', replace)
    return attempts


def test_settings_replace_failure_is_atomic(tmp_path, monkeypatch):
    settings = Settings()
    target = Path(settings.path)
    settings['preference'] = 'stored'
    assert settings.save()
    before = target.read_bytes()
    settings['preference'] = 'pending'

    attempts = fail_replace(monkeypatch, target)
    with pytest.raises(OSError, match='injected settings replace failure'):
        settings.save()

    assert len(attempts) == 1 and attempts[0].parent == tmp_path
    assert target.read_bytes() == before
    assert settings.data == {'preference': 'pending'}
    assert list(tmp_path.iterdir()) == [target]


def test_settings_round_trip_uses_windows_replace_retry(tmp_path, monkeypatch):
    settings = Settings()
    target = Path(settings.path)
    settings['categories'] = [('g', 'good')]
    delays = []
    monkeypatch.setattr(atomic_io, '_WINDOWS', True)
    monkeypatch.setattr(atomic_io, 'time', SimpleNamespace(sleep=delays.append))
    attempts = fail_replace(monkeypatch, target, failures=2, error=PermissionError)

    assert settings.save() is True

    restored = Settings()
    assert restored.load() is True
    assert restored.data == {'categories': [('g', 'good')]}
    assert len(attempts) == 3 and delays == [0.1, 0.1]
    assert list(tmp_path.iterdir()) == [target]


def test_settings_save_after_reset_is_silent_noop(tmp_path, capsys):
    settings = Settings()
    assert settings.save()
    settings.reset()
    capsys.readouterr()

    assert settings.path is None and settings.save() is False
    assert capsys.readouterr() == ('', '')
    assert list(tmp_path.iterdir()) == []


def test_close_does_not_persist_a_missing_save_directory(window_case, tmp_path):
    window, _image, _messages = window_case
    missing = tmp_path / 'removed-label-directory'
    window.default_save_dir = str(missing)
    assert not missing.exists()
    settings_path = Path(window.settings.path)

    assert window.close()

    persisted = pickle.loads(settings_path.read_bytes())
    assert persisted[SETTING_SAVE_DIR] == ''


def test_close_persists_assist_model_path(window_case):
    window, _image, _messages = window_case
    window.assist.model_path = 'models/custom.onnx'
    settings_path = Path(window.settings.path)

    assert window.close()

    persisted = pickle.loads(settings_path.read_bytes())
    assert persisted[SETTING_MODEL_PATH] == 'models/custom.onnx'


@pytest.fixture
def window_case(tmp_path, monkeypatch):
    messages = []
    exceptions = []

    def answer(*args):
        messages.append(('prompt', args[1]))
        return QMessageBox.No

    def critical(*args):
        messages.append(('error', args[1], args[2]))
        return QMessageBox.Ok

    monkeypatch.setattr(QMessageBox, 'warning', answer)
    monkeypatch.setattr(QMessageBox, 'critical', critical)
    monkeypatch.setattr('sys.excepthook', lambda _, error, __: exceptions.append(error))
    image_file = tmp_path / 'image.png'
    image = QImage(16, 16, QImage.Format_RGB32)
    image.fill(0xffffffff)
    assert image.save(str(image_file))
    qt_app, window = get_main_app(['labelImg', str(image_file)])
    try:
        qt_app.processEvents()
        assert window.file_path == str(image_file)
        yield window, image_file, messages
    finally:
        if window.isVisible():
            window.set_clean()
            window.close()
        assert not exceptions


def test_close_settings_failure_reports_error_and_still_closes(window_case, monkeypatch):
    window, image, messages = window_case
    target = Path(window.settings.path)
    annotation = image.with_suffix('.xml')
    annotation.write_bytes(b'annotation already on disk')
    window.settings['preference'] = 'stored'
    assert window.settings.save()
    before = target.read_bytes()
    data = window.settings.data
    window.set_dirty()
    with monkeypatch.context() as patch:
        attempts = fail_replace(patch, target)
        assert window.close() is True

    assert not window.isVisible()
    assert [message[0] for message in messages] == ['prompt', 'error']
    assert 'injected settings replace failure' in messages[1][2]
    assert len(attempts) == 1 and target.read_bytes() == before
    assert window.settings.data is data and data == {'preference': 'stored'}
    assert annotation.read_bytes() == b'annotation already on disk'


def test_classify_settings_failure_rolls_back_and_next_close_keeps_old_categories(
        window_case, monkeypatch):
    window, _, messages = window_case
    target = Path(window.settings.path)
    original_categories = list(window.classify_targets)
    original_actions = list(window.classify_actions)
    window.settings[SETTING_CLASSIFY_TARGETS] = original_categories
    assert window.settings.save()
    before = target.read_bytes()
    data = window.settings.data
    picked = []
    monkeypatch.setattr(QInputDialog, 'getMultiLineText',
                        lambda *args: picked.append(args[1]) or ('F8 reviewed', True))

    with monkeypatch.context() as patch:
        attempts = fail_replace(patch, target)
        window.actions.editCategories.trigger()

    assert picked == ['Edit Classify Categories']
    assert len(attempts) == 1 and target.read_bytes() == before
    assert [message[0] for message in messages] == ['error']
    assert 'injected settings replace failure' in messages[0][2]
    assert window.classify_targets == original_categories
    assert window.classify_actions == original_actions
    assert window.settings.data is data and data == {SETTING_CLASSIFY_TARGETS: original_categories}
    assert window.close() is True
    assert pickle.loads(target.read_bytes())[SETTING_CLASSIFY_TARGETS] == original_categories


def test_reset_all_prompts_once_and_shuts_down_without_saving(window_case, monkeypatch):
    window, _, messages = window_case
    target = Path(window.settings.path)
    assert window.settings.save()
    window.set_dirty()
    saves, restarts = [], []
    monkeypatch.setattr(window.settings, 'save', lambda: saves.append(True))
    monkeypatch.setattr(QProcess, 'startDetached',
                        lambda *args: restarts.append(args) or (True, 123))

    window.actions.resetAll.trigger()

    assert [message[0] for message in messages] == ['prompt']
    assert not window.isVisible() and window._settings_reset_in_progress
    assert window.inference_service.parent() is None
    assert window.inference_service.predict_async('image', object()) is False
    assert saves == [] and len(restarts) == 1
    assert window.settings.path is None and not target.exists()


def test_reset_all_handles_os_error_without_restart(window_case, monkeypatch):
    window, _, messages = window_case
    target = Path(window.settings.path)
    assert window.settings.save()
    before = target.read_bytes()
    restarts = []

    def fail_reset():
        raise OSError('permission denied')

    monkeypatch.setattr(window.settings, 'reset', fail_reset)
    monkeypatch.setattr(QProcess, 'startDetached',
                        lambda *args: restarts.append(args) or (True, 123))

    window.actions.resetAll.trigger()

    assert target.read_bytes() == before
    assert not window._settings_reset_in_progress
    assert restarts == []
    assert [m[0] for m in messages] == ['error']
    assert 'permission denied' in messages[0][2]


@pytest.mark.parametrize('restart_result', [False, (False, 0)])
def test_reset_all_handles_failed_restart(window_case, monkeypatch, restart_result):
    window, _, messages = window_case
    target = Path(window.settings.path)
    assert window.settings.save()
    monkeypatch.setattr(QProcess, 'startDetached', lambda *args: restart_result)

    window.actions.resetAll.trigger()

    assert not target.exists()
    assert window.settings.path is None
    assert window.settings.data == {}
    assert [m[0] for m in messages] == ['error']
    assert 'relaunch labelImg manually' in messages[0][2]
