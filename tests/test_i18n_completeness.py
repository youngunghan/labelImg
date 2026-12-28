"""Completeness, uniqueness, placeholder parity, and loader checks for i18n bundles."""

from collections import Counter
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import pytest

from libs import resources  # noqa: F401 - register compiled Qt resources
from libs.stringBundle import StringBundle


REPO_ROOT = Path(__file__).resolve().parents[1]
STRINGS_DIR = REPO_ROOT / 'resources' / 'strings'
QRC_PATH = REPO_ROOT / 'resources.qrc'
LOCALES = ('ja-JP', 'zh-CN', 'zh-TW', 'ko-KR')
SPEC_RE = re.compile(r'%(?:\.\d+)?[sdfr]|%%')

SAMPLE_ARGS = {
    'classifyAction': ('Good', 'g', 'good'),
    'classifyActionDetail': ('good',),
    'aiCancelScoring': (2, 5),
    'aiCancelAutoLabelFolder': (3, 7),
    'str5AiModelApplied': ('yolo_onnx', '/tmp/model.onnx'),
    'str5RunningModelOn': ('/tmp/img.png',),
    'str5ModelFailed': ('boom',),
    'str5AcceptedSuggestions': (2,),
    'str5RejectedSuggestions': (3,),
    'str5AcceptedSelectedSuggestion': ('cat',),
    'str5RejectedSelectedSuggestion': ('dog',),
    'str5SuggestionsFound': (4, '50%', 7),
    'str5SuggestionsSkippedBlankClass': (1,),
    'str5ScoringCancelled': (2, 5),
    'str5ScoringProgress': (1, 5),
    'str5ScoredImagesSummary': (4, 1),
    'str5SortedImagesSummary': (8, 3),
    'str5UncertaintyScoreLabel': (0.375, 'rank 2/9'),
    'str5RankLabel': (2, 9),
    'str5BackendUnavailableHint': ('yolo_onnx',),
    'str5AutoLabelProgress': (1, 4),
    'str5AutoLabelCancelled': (1, 2, 0, 1),
    'str5AutoLabelSummary': (3, 1, 0, 0),
    'str5SamPreviewReady': (0.85,),
    'str5SamFailed': ('boom',),
    'str5SamAccepted': ('cat',),
    'triageStatsRemaining': (5,),
    'triageStatsUndo': (2,),
}


def _parse_properties(path):
    entries = []
    for line in path.read_text(encoding='utf-8').splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            continue
        key, sep, value = line.partition('=')
        assert sep, f'Malformed line in {path.name}: {line!r}'
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
            value = value[1:-1]
        entries.append((key, value))
    keys = [k for k, _ in entries]
    dups = sorted(k for k, count in Counter(keys).items() if count > 1)
    assert not dups, f'Duplicate keys in {path.name}: {dups}'
    return dict(entries)


def test_all_string_bundles_registered_in_qrc():
    tree = ET.parse(QRC_PATH)
    registered = {elem.text.replace('\\', '/') for elem in tree.findall('.//file')}
    for path in sorted(STRINGS_DIR.glob('*.properties')):
        rel = path.relative_to(REPO_ROOT).as_posix()
        assert rel in registered, f'{rel} is not registered in resources.qrc'


def test_all_locales_have_key_and_placeholder_parity():
    base = _parse_properties(STRINGS_DIR / 'strings.properties')
    for locale in ('en',) + LOCALES:
        if locale == 'en':
            bundle = base
        else:
            bundle = _parse_properties(STRINGS_DIR / f'strings-{locale}.properties')
            assert set(bundle) == set(base), (
                f'{locale} key mismatch: '
                f'missing={sorted(set(base) - set(bundle))}, '
                f'extra={sorted(set(bundle) - set(base))}'
            )
        for key, base_value in base.items():
            value = bundle[key]
            assert value, f'{locale}:{key} is empty'
            base_specs = SPEC_RE.findall(base_value)
            loc_specs = SPEC_RE.findall(value)
            assert loc_specs == base_specs, (
                f'{locale}:{key} printf placeholder mismatch: {loc_specs!r} != {base_specs!r}'
            )
            if base_specs:
                assert key in SAMPLE_ARGS, f'Add SAMPLE_ARGS entry for formatted key {key!r}'
                formatted = value % SAMPLE_ARGS[key]
                assert formatted


@pytest.mark.parametrize('locale,expected_open,expected_auto_folder', [
    ('ja-JP', 'ファイルを開く', 'フォルダを自動ラベル付け'),
    ('zh-CN', '打开文件', '自动标注文件夹'),
    ('zh-TW', '開啟檔案', '自動標註資料夾'),
    ('ko-KR', '열기', '폴더 자동 라벨링'),
    ('ko_KR', '열기', '폴더 자동 라벨링'),
])
def test_string_bundle_loads_localized_values(locale, expected_open, expected_auto_folder):
    bundle = StringBundle.get_bundle(locale)
    assert bundle.get_string('openFile') == expected_open
    assert bundle.get_string('aiAutoLabelFolder') == expected_auto_folder
    assert bundle.get_string('aiAutoLabelImage') != StringBundle.get_bundle('en').get_string('aiAutoLabelImage')


def test_string_bundle_ignores_comments_and_blank_lines(tmp_path):
    prop = tmp_path / 'sample.properties'
    prop.write_text(
        '\n# leading comment with = sign\n'
        '   # indented comment\n'
        'no_equals_here\n'
        'alpha=hello\n',
        encoding='utf-8',
    )
    bundle = StringBundle(StringBundle._StringBundle__create_key, None)
    bundle.id_to_message.clear()
    bundle._StringBundle__load_bundle(str(prop))
    assert bundle.id_to_message == {'alpha': 'hello'}
