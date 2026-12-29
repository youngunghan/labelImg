import locale
import os
import sys
import warnings
import unittest
from unittest import mock
import resources
from PySide6.QtCore import QLocale
from stringBundle import StringBundle

class TestStringBundle(unittest.TestCase):

    def test_loadDefaultBundle_withoutError(self):
        str_bundle = StringBundle.get_bundle('en')
        self.assertEqual(str_bundle.get_string("openDir"), 'Open Dir', 'Fail to load the default bundle')

    def test_fallback_withoutError(self):
        str_bundle = StringBundle.get_bundle('zh-TW')
        self.assertEqual(str_bundle.get_string("openDir"), u'\u958B\u555F\u76EE\u9304', 'Fail to load the zh-TW bundle')

    def test_setInvaleLocaleToEnv_printErrorMsg(self):
        # 환경에 LC_ALL/LANG이 없어도 동작하도록 get()으로 안전 조회 후 원복.
        prev_lc = os.environ.get('LC_ALL')
        prev_lang = os.environ.get('LANG')
        os.environ['LC_ALL'] = 'UTF-8'
        os.environ['LANG'] = 'UTF-8'
        try:
            str_bundle = StringBundle.get_bundle()
            self.assertEqual(str_bundle.get_string("openDir"), 'Open Dir', 'Fail to load the default bundle')
        finally:
            if prev_lc is None:
                os.environ.pop('LC_ALL', None)
            else:
                os.environ['LC_ALL'] = prev_lc
            if prev_lang is None:
                os.environ.pop('LANG', None)
            else:
                os.environ['LANG'] = prev_lang

    def _with_env(self, overrides, fn):
        keys = ('LC_ALL', 'LC_CTYPE', 'LANG', 'LANGUAGE')
        saved = {k: os.environ.get(k) for k in keys}
        try:
            for k in keys:
                os.environ.pop(k, None)
            for k, v in overrides.items():
                os.environ[k] = v
            return fn()
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_posix_locale_precedence_and_no_deprecation_warning(self):
        cases = [
            ({'LC_ALL': 'C', 'LANG': 'zh_TW.UTF-8'}, 'Open Dir'),
            ({'LC_ALL': 'POSIX', 'LANG': 'zh_TW.UTF-8'}, 'Open Dir'),
            ({'LC_ALL': 'C.UTF-8', 'LANG': 'zh_TW.UTF-8'}, 'Open Dir'),
            ({'LC_ALL': 'UTF-8', 'LANG': 'zh_TW.UTF-8'}, 'Open Dir'),
            ({'LC_CTYPE': 'C', 'LANG': 'zh_TW.UTF-8'}, 'Open Dir'),
            ({'LC_ALL': 'ja_JP.UTF-8', 'LC_CTYPE': 'zh_CN.UTF-8', 'LANG': 'zh_TW.UTF-8'},
             StringBundle.get_bundle('ja-JP').get_string('openDir')),
            ({'LC_CTYPE': 'zh_CN.UTF-8@mod', 'LANG': 'zh_TW.UTF-8'},
             StringBundle.get_bundle('zh-CN').get_string('openDir')),
            ({'LANG': 'zh_TW.UTF-8'}, u'\u958B\u555F\u76EE\u9304'),
            ({'LANG': 'ko_KR.UTF-8'}, StringBundle.get_bundle('ko-KR').get_string('openDir')),
        ]
        for env, expected in cases:
            with self.subTest(env=env):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always', DeprecationWarning)
                    bundle = self._with_env(env, StringBundle.get_bundle)
                self.assertEqual(expected, bundle.get_string('openDir'))
                dep_msgs = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]
                self.assertEqual([], dep_msgs)

    def test_unset_env_falls_back_to_qt_then_python_then_en(self):
        with mock.patch.object(QLocale, 'system', return_value=QLocale('zh_TW')):
            bundle = self._with_env({}, StringBundle.get_bundle)
            self.assertEqual(u'\u958B\u555F\u76EE\u9304', bundle.get_string('openDir'))

        bad_qt = mock.Mock()
        bad_qt.name.return_value = 'C'
        with mock.patch.object(QLocale, 'system', return_value=bad_qt), \
                mock.patch.object(locale, 'getlocale', return_value=('zh_TW', 'UTF-8')):
            bundle = self._with_env({}, StringBundle.get_bundle)
            self.assertEqual(u'\u958B\u555F\u76EE\u9304', bundle.get_string('openDir'))

        with mock.patch.object(QLocale, 'system', return_value=bad_qt), \
                mock.patch.object(locale, 'getlocale', return_value=(None, None)):
            bundle = self._with_env({}, StringBundle.get_bundle)
            self.assertEqual('Open Dir', bundle.get_string('openDir'))

    def test_missing_string_key_raises_key_error_with_build_resources_hint(self):
        bundle = StringBundle.get_bundle('en')
        with self.assertRaises(KeyError) as ctx:
            bundle.get_string('definitelyMissingKey123')
        self.assertIn('libs.build_resources', str(ctx.exception))

    def test_normalize_locale_terminates_on_c_posix_or_invalid_entry(self):
        from stringBundle import _normalize_locale
        for raw in ('C:zh_TW', 'POSIX:zh_TW', 'UTF-8:zh_TW', '123bad:zh_TW',
                    'GBK', 'EUC-KR', 'EUC-TW', 'TIS-620', 'GBK:zh_TW',
                    'HZ', 'HZ:zh_TW', 'US'):
            with self.subTest(raw=raw):
                self.assertIsNone(_normalize_locale(raw))
        for raw in ('C:zh_TW', 'UTF-8:zh_TW'):
            with self.subTest(language_env=raw):
                bundle = self._with_env({'LANGUAGE': raw}, StringBundle.get_bundle)
                self.assertEqual('Open Dir', bundle.get_string('openDir'))
        for lc_all in ('GBK', 'EUC-KR', 'HZ'):
            with self.subTest(lc_all=lc_all):
                bundle = self._with_env(
                    {'LC_ALL': lc_all, 'LANG': 'zh_TW.UTF-8'},
                    StringBundle.get_bundle)
                self.assertEqual('Open Dir', bundle.get_string('openDir'))


if __name__ == '__main__':
    unittest.main()
