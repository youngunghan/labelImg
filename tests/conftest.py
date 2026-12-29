# Preload a current MSVC runtime before test collection can import PySide6.
# Keep this import before any PySide6 import.
import libs.msvc_runtime

import pytest
from PySide6.QtWidgets import QColorDialog, QDialog, QFileDialog, QInputDialog, QMessageBox


@pytest.fixture(autouse=True)
def isolated_profile(tmp_path, monkeypatch):
    for variable in ('HOME', 'USERPROFILE', 'APPDATA', 'XDG_CONFIG_HOME'):
        monkeypatch.setenv(variable, str(tmp_path))
    monkeypatch.setenv('LC_ALL', 'C')


@pytest.fixture(autouse=True)
def reject_unpatched_modal_dialogs(monkeypatch):
    """Return immediately from accidental modal calls and fail after the test."""
    calls = []

    def record(name, result):
        def guarded(*_args, **_kwargs):
            calls.append(name)
            return result
        return guarded

    for name in ('information', 'question', 'warning', 'critical'):
        monkeypatch.setattr(QMessageBox, name, record('QMessageBox.' + name, QMessageBox.Cancel))
    for name in ('getOpenFileName', 'getOpenFileNames', 'getSaveFileName'):
        monkeypatch.setattr(QFileDialog, name, record('QFileDialog.' + name, ('', '')))
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory',
                        record('QFileDialog.getExistingDirectory', ''))
    for name in ('getInt', 'getDouble', 'getItem', 'getText'):
        monkeypatch.setattr(QInputDialog, name, record('QInputDialog.' + name, (None, False)))
    monkeypatch.setattr(QColorDialog, 'getColor', record('QColorDialog.getColor', None))
    monkeypatch.setattr(QDialog, 'exec', record('QDialog.exec', QDialog.Rejected))
    monkeypatch.setattr(QDialog, 'exec', record('QDialog.exec', QDialog.Rejected), raising=False)
    yield
    assert calls == [], 'Unpatched modal dialog call(s): ' + ', '.join(calls)
