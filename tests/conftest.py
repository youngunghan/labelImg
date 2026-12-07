# Preload a current MSVC runtime before test collection can import PyQt5.
# Keep this import before any PyQt5 import.
import libs.msvc_runtime

import pytest


@pytest.fixture(autouse=True)
def isolated_profile(tmp_path, monkeypatch):
    for variable in ('HOME', 'USERPROFILE', 'APPDATA', 'XDG_CONFIG_HOME'):
        monkeypatch.setenv(variable, str(tmp_path))
