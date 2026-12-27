#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
if items were added in files in the resources/strings folder,
then execute "pyrcc5 resources.qrc -o resources.py" in the root directory
and execute "pyrcc5 ../resources.qrc -o resources.py" in the libs directory
"""
import codecs
import re
import os
import sys
import locale
from libs.ustr import ustr

try:
    from PyQt5.QtCore import *
except ImportError:
    if sys.version_info.major >= 3:
        import sip
        sip.setapi('QVariant', 2)
    from PyQt4.QtCore import *


_LOCALE_TAG_RE = re.compile(r'^[A-Za-z]{2,3}(?:[_-](?:[A-Za-z]{2,4}|\d{3}))*$')
_CHARSET_TOKENS = {'UTF', 'ASCII', 'ANSI', 'EUC', 'ISO', 'KOI', 'CP', 'GB', 'GBK', 'BIG', 'UCS', 'TIS', 'OEM'}


def _is_charset_name(base):
    head = re.split(r'[_-]', base, maxsplit=1)[0].upper()
    if head in _CHARSET_TOKENS:
        return True
    # Reject registered Python charsets (including 2-char names like HZ/US).
    try:
        codecs.lookup(base)
        return True
    except LookupError:
        pass
    return False


def _strip_locale_suffixes(value):
    return value.split('@', 1)[0].split('.', 1)[0].strip()


def _normalize_locale(raw):
    if not isinstance(raw, str) or not raw.strip():
        return None
    for entry in raw.split(':'):
        base = _strip_locale_suffixes(entry.strip())
        if not base or base.upper() in ('C', 'POSIX') or _is_charset_name(base):
            return None
        if _LOCALE_TAG_RE.match(base):
            return base.replace('_', '-')
        return None
    return None


def _resolve_system_locale():
    for var in ('LC_ALL', 'LC_CTYPE', 'LANG'):
        raw = os.environ.get(var, '').strip()
        if not raw:
            continue
        base = _strip_locale_suffixes(raw)
        if base.upper() in ('C', 'POSIX'):
            return 'en'
        normalized = _normalize_locale(raw)
        return normalized if normalized is not None else 'en'
    lang_list = os.environ.get('LANGUAGE', '').strip()
    if lang_list:
        first_base = _strip_locale_suffixes(lang_list.split(':', 1)[0].strip())
        if first_base.upper() in ('C', 'POSIX'):
            return 'en'
        normalized = _normalize_locale(lang_list)
        return normalized if normalized is not None else 'en'
    try:
        qt_locale = _normalize_locale(QLocale.system().name())
        if qt_locale is not None:
            return qt_locale
    except Exception:
        pass
    try:
        py_locale = _normalize_locale(locale.getlocale()[0])
        if py_locale is not None:
            return py_locale
    except Exception:
        pass
    return 'en'


class StringBundle:

    __create_key = object()

    def __init__(self, create_key, locale_str):
        assert(create_key == StringBundle.__create_key), "StringBundle must be created using StringBundle.getBundle"
        self.id_to_message = {}
        paths = self.__create_lookup_fallback_list(locale_str)
        for path in paths:
            self.__load_bundle(path)

    @classmethod
    def get_bundle(cls, locale_str=None):
        if locale_str is None:
            locale_str = _resolve_system_locale()

        return StringBundle(cls.__create_key, locale_str)

    def get_string(self, string_id):
        if string_id not in self.id_to_message:
            raise KeyError(
                'Missing string id: %s (if running from source, run: '
                'pyrcc5 -o libs/resources.py resources.qrc)' % string_id)
        return self.id_to_message[string_id]

    def __create_lookup_fallback_list(self, locale_str):
        result_paths = []
        base_path = ":/strings"
        result_paths.append(base_path)
        if locale_str is not None:
            # Don't follow standard BCP47. Simple fallback
            tags = re.split('[^a-zA-Z]', locale_str)
            for tag in tags:
                last_path = result_paths[-1]
                result_paths.append(last_path + '-' + tag)

        return result_paths

    def __load_bundle(self, path):
        PROP_SEPERATOR = '='
        f = QFile(path)
        if f.exists():
            if f.open(QIODevice.ReadOnly | QFile.Text):
                text = QTextStream(f)
                text.setCodec("UTF-8")
                while not text.atEnd():
                    line = ustr(text.readLine())
                    stripped = line.strip()
                    if not stripped or stripped.startswith('#') or PROP_SEPERATOR not in line:
                        continue
                    key_value = line.split(PROP_SEPERATOR)
                    key = key_value[0].strip()
                    if not key:
                        continue
                    value = PROP_SEPERATOR.join(key_value[1:]).strip()
                    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
                        value = value[1:-1]
                    self.id_to_message[key] = value
                f.close()
