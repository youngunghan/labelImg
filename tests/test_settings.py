#!/usr/bin/env python
import os
import sys
import tempfile
import time
import unittest
from unittest import mock

__author__ = 'TzuTaLin'

dir_name = os.path.abspath(os.path.dirname(__file__))
libs_path = os.path.join(dir_name, '..', 'libs')
sys.path.insert(0, libs_path)
from settings import Settings

class TestSettings(unittest.TestCase):

    def test_basic(self):
        # Settings.__init__ resolves its path from os.path.expanduser("~"):
        # without mocking that, this test wrote test0/test1/test2 into --
        # and then reset() DELETED -- the real developer's
        # ~/.labelImgSettings.pkl (found during a labelImg.py/controller.py
        # ML-assist persistence audit, when a full `python -m unittest
        # discover tests` run silently wiped a real settings file). Route it
        # at a throwaway temp dir instead, the same way every other test
        # module in this suite that touches Settings already does (see
        # tests/test_assist.py's AssistTestCase.launch).
        with tempfile.TemporaryDirectory() as tmp_home:
            with mock.patch('os.path.expanduser', return_value=tmp_home):
                settings = Settings()
                settings['test0'] = 'hello'
                settings['test1'] = 10
                settings['test2'] = [0, 2, 3]
                self.assertEqual(settings.get('test3', 3), 3)
                self.assertEqual(settings.save(), True)

                settings.load()
                self.assertEqual(settings.get('test0'), 'hello')
                self.assertEqual(settings.get('test1'), 10)

                settings.reset()

    def test_non_dict_pickle_is_rejected_cleanly(self):
        import pickle
        with tempfile.TemporaryDirectory() as tmp_home:
            with mock.patch('os.path.expanduser', return_value=tmp_home):
                settings = Settings()
                with open(settings.path, 'wb') as f:
                    pickle.dump(['not', 'a', 'dict'], f)
                self.assertFalse(settings.load())
                self.assertEqual({}, settings.data)

    def test_corrupt_pickle_returns_false_and_unexpected_error_propagates(self):
        with tempfile.TemporaryDirectory() as tmp_home:
            with mock.patch('os.path.expanduser', return_value=tmp_home):
                settings = Settings()
                with open(settings.path, 'wb') as f:
                    f.write(b'not a valid pickle')
                self.assertFalse(settings.load())

                with open(settings.path, 'wb') as f:
                    f.write(b'\x80\x04\x95' + b'\xff' * 8)
                self.assertFalse(settings.load())

                import pickle
                with open(settings.path, 'wb') as f:
                    pickle.dump({'ok': True}, f)
                with mock.patch('settings._LegacyQtUnpickler.load', side_effect=RuntimeError('boom')):
                    with self.assertRaises(RuntimeError):
                        settings.load()


if __name__ == '__main__':
    unittest.main()


def test_legacy_pyqt5_pickle_loads_into_pyside6_and_roundtrips_cleanly(tmp_path, monkeypatch):
    import io
    import pickle
    import sys
    from PySide6.QtCore import QByteArray, QPoint, QSize
    from PySide6.QtGui import QColor

    # Block any attempt to import PyQt5 or sip during legacy load.
    monkeypatch.setitem(sys.modules, 'PyQt5', None)
    monkeypatch.setitem(sys.modules, 'PyQt5.QtCore', None)
    monkeypatch.setitem(sys.modules, 'PyQt5.QtGui', None)
    monkeypatch.setitem(sys.modules, 'sip', None)

    def _encode_legacy_pair(module, name, args):
        # Match PyQt5's sip._unpickle_type(module, name, args) reduce payload.
        class _Shim:
            def __reduce__(self):
                import types
                fn = types.FunctionType(lambda: None, {})
                fn.__module__ = 'sip'
                fn.__qualname__ = '_unpickle_type'
                return (fn, (module, name, args))
        return _Shim()

    # Craft exact raw pickle bytes referencing sip._unpickle_type (no sip import).
    def _build_legacy_dict(items):
        # Build via protocol 4 opcodes: GLOBAL 'sip _unpickle_type' + (mod, cls, args) + REDUCE
        buf = bytearray(b'\x80\x04}')
        for key, mod, cls, args in items:
            buf += pickle.dumps(key, protocol=4)[2:-1]
            buf += b'csip\n_unpickle_type\n'
            buf += pickle.dumps((mod, cls, args), protocol=4)[2:-1]
            buf += b'Rs'
        buf += b'.'
        return bytes(buf)

    legacy_bytes = _build_legacy_dict([
        ('window/size', 'PyQt5.QtCore', 'QSize', (1024, 768)),
        ('window/position', 'PyQt5.QtCore', 'QPoint', (42, 84)),
        ('line/color', 'PyQt5.QtGui', 'QColor', (10, 20, 30, 128)),
        ('window/state', 'PyQt5.QtCore', 'QByteArray', (b'state-bytes',)),
    ])
    path = tmp_path / 'legacy.pkl'
    path.write_bytes(legacy_bytes)

    s = Settings()
    s.path = str(path)
    assert s.load() is True
    assert isinstance(s.get('window/size'), QSize) and s.get('window/size') == QSize(1024, 768)
    assert isinstance(s.get('window/position'), QPoint) and s.get('window/position') == QPoint(42, 84)
    assert isinstance(s.get('line/color'), QColor) and s.get('line/color') == QColor(10, 20, 30, 128)
    assert isinstance(s.get('window/state'), QByteArray) and bytes(s.get('window/state')) == b'state-bytes'

    # First PySide6 save must preserve exact values and drop PyQt5/sip tokens.
    assert s.save() is True
    resaved = path.read_bytes()
    assert b'PyQt5' not in resaved and b'sip' not in resaved

    s2 = Settings()
    s2.path = str(path)
    assert s2.load() is True
    assert s2.get('window/size') == QSize(1024, 768)
    assert s2.get('window/position') == QPoint(42, 84)
    assert s2.get('line/color') == QColor(10, 20, 30, 128)
    assert bytes(s2.get('window/state')) == b'state-bytes'

    # Non-allowlisted PyQt5 type must fail closed.
    bad_bytes = _build_legacy_dict([
        ('bad', 'PyQt5.QtWidgets', 'QWidget', ()),
    ])
    bad_path = tmp_path / 'bad_legacy.pkl'
    bad_path.write_bytes(bad_bytes)
    s_bad = Settings()
    s_bad.path = str(bad_path)
    assert s_bad.load() is False
    assert s_bad.data == {}

    # Non-allowlisted globals outside PyQt5/sip namespaces must also fail closed.
    for mod, cls in (('PySide6.QtWidgets', 'QWidget'), ('os', 'system')):
        ext_bytes = b'\x80\x04}K\x01c' + mod.encode() + b'\n' + cls.encode() + b'\n)Rs.'
        ext_path = tmp_path / f'bad_{cls}.pkl'
        ext_path.write_bytes(ext_bytes)
        s_ext = Settings()
        s_ext.path = str(ext_path)
        assert s_ext.load() is False
        assert s_ext.data == {}

    # Pickle extension opcodes (EXT1/EXT2/EXT4) must fail closed even when cached.
    import copyreg
    called = []
    code = 0x7E

    def _cached_target():
        called.append(True)
        return {}

    fake_mod = type(sys)('_labelimg_ext_test')
    fake_mod._cached_target = _cached_target
    monkeypatch.setitem(sys.modules, '_labelimg_ext_test', fake_mod)
    old_cache = dict(copyreg._extension_cache)
    old_inv = dict(copyreg._inverted_registry)
    old_reg = dict(copyreg._extension_registry)
    try:
        copyreg._extension_cache[code] = _cached_target
        copyreg._inverted_registry[code] = ('_labelimg_ext_test', '_cached_target')
        copyreg._extension_registry[('_labelimg_ext_test', '_cached_target')] = code
        ext_path = tmp_path / 'ext1.pkl'
        ext_path.write_bytes(b'\x80\x04}\x8c\x01k\x82' + bytes([code]) + b')Rs.')
        s_ext_op = Settings()
        s_ext_op.path = str(ext_path)
        assert s_ext_op.load() is False
        assert s_ext_op.data == {}
        assert called == []
    finally:
        copyreg._extension_cache.clear()
        copyreg._extension_cache.update(old_cache)
        copyreg._inverted_registry.clear()
        copyreg._inverted_registry.update(old_inv)
        copyreg._extension_registry.clear()
        copyreg._extension_registry.update(old_reg)


def test_color_dialog_restore_role_equality(monkeypatch):
    from PySide6.QtGui import QColor
    from PySide6.QtWidgets import QApplication, QDialogButtonBox
    from libs.colorDialog import ColorDialog

    QApplication.instance() or QApplication([])
    dlg = ColorDialog()
    try:
        default = QColor(10, 20, 30, 255)
        dlg.default = default
        dlg.setCurrentColor(QColor(200, 100, 50, 255))
        reset_btn = next(
            b for b in dlg.bb.buttons()
            if dlg.bb.buttonRole(b) == QDialogButtonBox.ResetRole
        )
        dlg.check_restore(reset_btn)
        assert dlg.currentColor() == default
    finally:
        dlg.close()
