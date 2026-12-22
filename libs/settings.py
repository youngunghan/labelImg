import os
import pickle

from libs.atomic_io import atomic_write_bytes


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
                    loaded = pickle.load(f)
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
