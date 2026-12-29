import io
import os
import pickle
import pickletools

from libs.atomic_io import atomic_write_bytes

_LEGACY_QT_VALUE_TYPES = {
    ('PyQt5.QtCore', 'QSize'): ('PySide6.QtCore', 'QSize'),
    ('PyQt5.QtCore', 'QSizeF'): ('PySide6.QtCore', 'QSizeF'),
    ('PyQt5.QtCore', 'QPoint'): ('PySide6.QtCore', 'QPoint'),
    ('PyQt5.QtCore', 'QPointF'): ('PySide6.QtCore', 'QPointF'),
    ('PyQt5.QtCore', 'QByteArray'): ('PySide6.QtCore', 'QByteArray'),
    ('PyQt5.QtCore', 'QRect'): ('PySide6.QtCore', 'QRect'),
    ('PyQt5.QtCore', 'QRectF'): ('PySide6.QtCore', 'QRectF'),
    ('PyQt5.QtGui', 'QColor'): ('PySide6.QtGui', 'QColor'),
}


_ALLOWED_GLOBALS = {
    ('PySide6.QtCore', 'QSize'),
    ('PySide6.QtCore', 'QSizeF'),
    ('PySide6.QtCore', 'QPoint'),
    ('PySide6.QtCore', 'QPointF'),
    ('PySide6.QtCore', 'QByteArray'),
    ('PySide6.QtCore', 'QRect'),
    ('PySide6.QtCore', 'QRectF'),
    ('PySide6.QtGui', 'QColor'),
    ('libs.labelFile', 'LabelFileFormat'),
    ('labelFile', 'LabelFileFormat'),
    ('builtins', 'set'),
    ('builtins', 'frozenset'),
    ('builtins', 'dict'),
    ('builtins', 'list'),
    ('builtins', 'tuple'),
    ('builtins', 'str'),
    ('builtins', 'bytes'),
    ('builtins', 'bytearray'),
    ('builtins', 'int'),
    ('builtins', 'float'),
    ('builtins', 'bool'),
    ('builtins', 'complex'),
}


def _legacy_unpickle_qt_type(module_name, type_name, args):
    target = _LEGACY_QT_VALUE_TYPES.get((module_name, type_name))
    if target is None or not isinstance(args, tuple):
        raise pickle.UnpicklingError(
            'Refusing non-allowlisted legacy Qt type: %s.%s' % (module_name, type_name)
        )
    qt_mod_name, qt_cls_name = target
    qt_mod = __import__(qt_mod_name, fromlist=[qt_cls_name])
    qt_cls = getattr(qt_mod, qt_cls_name)
    return qt_cls(*args)


class _LegacyQtUnpickler(pickle.Unpickler):
    """Restricted unpickler allowing only supported settings types.

    Translates legacy PyQt5 Qt value types into PySide6 equivalents without
    importing PyQt5 or sip, and refuses all non-allowlisted globals.
    """

    def find_class(self, module, name):
        if (module, name) in (('sip', '_unpickle_type'), ('PyQt5.sip', '_unpickle_type')):
            return _legacy_unpickle_qt_type
        if (module, name) in _ALLOWED_GLOBALS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(
            'Refusing non-allowlisted global: %s.%s' % (module, name)
        )


class Settings(object):
    def __init__(self):
        # Be default, the home will be in the same folder as labelImg
        home = os.path.expanduser("~")
        self.data = {}
        self.path = os.path.join(home, '.labelImgSettings.pkl')

    def __setitem__(self, key, value):
        self.data[key] = value

    def __getitem__(self, key):
        return self.data[key]

    def get(self, key, default=None):
        if key in self.data:
            return self.data[key]
        return default

    def save(self, *, data=None):
        """Persist current settings or a caller's staged settings."""
        if not self.path:
            return False
        values = self.data if data is None else data
        atomic_write_bytes(self.path, pickle.dumps(values, pickle.HIGHEST_PROTOCOL))
        return True

    def load(self):
        try:
            if os.path.exists(self.path):
                with open(self.path, 'rb') as f:
                    raw = f.read()
                for op, _arg, _pos in pickletools.genops(raw):
                    if op.name in ('EXT1', 'EXT2', 'EXT4'):
                        raise pickle.UnpicklingError(
                            'Refusing pickle extension opcode: %s' % op.name
                        )
                loaded = _LegacyQtUnpickler(io.BytesIO(raw)).load()
                if not isinstance(loaded, dict):
                    print('Loading setting failed: expected dict, got %s' % type(loaded).__name__)
                    self.data = {}
                    return False
                self.data = loaded
                return True
        except (OSError, pickle.UnpicklingError, EOFError, AttributeError,
                ImportError, IndexError, KeyError, ValueError, TypeError,
                OverflowError, RecursionError):
            print('Loading setting failed')
        return False

    def reset(self):
        if os.path.exists(self.path):
            os.remove(self.path)
            print('Remove setting pkl file ${0}'.format(self.path))
        self.data = {}
        self.path = None
