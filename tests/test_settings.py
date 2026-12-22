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

                with mock.patch('pickle.load', side_effect=RuntimeError('boom')):
                    with self.assertRaises(RuntimeError):
                        settings.load()


if __name__ == '__main__':
    unittest.main()
