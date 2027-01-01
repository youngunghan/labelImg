"""Compliance, icon finalization, notices, and Help dialog tests."""

import importlib.util
import os
from pathlib import Path
import re
import shutil
import sys
import xml.etree.ElementTree as ET

import pytest
import PySide6
from PySide6.QtCore import QByteArray, qVersion
from PySide6.QtGui import QAction, QImage
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication, QMessageBox

import labelImg
from libs.app_info import (
    FORK_HOTKEYS_URL,
    FORK_REPO_URL,
    FORK_TUTORIAL_URL,
    build_info_dialog_text,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
_QT_APP = None


def _qt_app():
    global _QT_APP
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
        _QT_APP = app
    return app


def _load_tool(name):
    path = REPO_ROOT / 'tools' / f'{name}.py'
    spec = importlib.util.spec_from_file_location(f'tool_{name}', path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_app_svg_is_original_mit_valid_svg():
    svg_path = REPO_ROOT / 'resources' / 'icons' / 'app.svg'
    raw = svg_path.read_text(encoding='utf-8')
    lower = raw.lower()
    assert 'mit license' in lower
    assert 'potrace' not in lower
    assert 'nick roach' not in lower
    assert '<!doctype' not in lower
    assert '<script' not in lower
    assert 'http://' not in lower.replace('http://www.w3.org/2000/svg', '')
    assert 'https://' not in lower

    root = ET.fromstring(raw)
    assert root.tag == '{http://www.w3.org/2000/svg}svg'
    assert root.attrib.get('viewBox') == '0 0 256 256'

    _qt_app()
    renderer = QSvgRenderer(QByteArray(raw.encode('utf-8')))
    assert renderer.isValid()


def _setup_finalize_fixture(tmp_path):
    icons = tmp_path / 'resources' / 'icons'
    licenses = tmp_path / 'third_party_licenses'
    sqlite_dir = licenses / 'sqlite-3.49.1.0'
    icons.mkdir(parents=True)
    sqlite_dir.mkdir(parents=True)

    shutil.copy2(REPO_ROOT / 'resources' / 'icons' / 'app.svg', icons / 'app.svg')
    (icons / 'app.png').write_bytes(b'LEGACY_PNG')
    (icons / 'app.icns').write_bytes(b'LEGACY8B')
    (sqlite_dir / 'sqlite3.h').write_text('/* dummy sqlite header */\n', encoding='utf-8')

    sources_raw = (
        'component\tversion\tpath\turl\tarchive_member\tupstream_ref\tsha256\tversion_evidence\n'
        'PyQt5\t5.15.11\tthird_party_licenses/PyQt5-5.15.11/LICENSE\thttps://example.org/pyqt5\t\t5.15.11\tdeadbeef\tevidence-1\n'
        'sqlite-bundled-in-CPython\t3.49.1.0\tthird_party_licenses/sqlite-3.49.1.0/sqlite3.h\thttps://example.org/sqlite3.h\t\tsqlite-3.49.1.0\tcafebabe\tevidence-2\n'
        'zlib\t1.4\tthird_party_licenses/zlib-1.4/LICENSE\thttps://example.org/zlib\t\tv1.4\t01234567\tevidence-3\n'
    ).encode('utf-8')
    (licenses / 'SOURCES.tsv').write_bytes(sources_raw)
    return icons, licenses, sqlite_dir, sources_raw


def test_finalize_icon_and_cleanup_workflow(tmp_path):
    tool = _load_tool('finalize_icon_and_cleanup')
    icons, licenses, sqlite_dir, original_sources = _setup_finalize_fixture(tmp_path)
    sources_path = licenses / 'SOURCES.tsv'

    # Before running, --check must fail.
    assert tool.main(['--repo-root', str(tmp_path), '--check']) == 1

    # --dry-run must report planned work without modifying files.
    assert tool.main(['--repo-root', str(tmp_path), '--dry-run']) == 0
    assert (icons / 'app.png').read_bytes() == b'LEGACY_PNG'
    assert (icons / 'app.icns').read_bytes() == b'LEGACY8B'
    assert (sqlite_dir / 'sqlite3.h').is_file()
    assert sources_path.read_bytes() == original_sources

    # Full run renders PNG + ICNS, removes sqlite3.h + dir, and drops only the sqlite row.
    assert tool.main(['--repo-root', str(tmp_path)]) == 0
    png_bytes = (icons / 'app.png').read_bytes()
    icns_bytes = (icons / 'app.icns').read_bytes()
    assert png_bytes.startswith(b'\x89PNG\r\n\x1a\n')
    img = QImage()
    assert img.loadFromData(png_bytes, 'PNG')
    assert img.width() == 256 and img.height() == 256

    chunks = tool.parse_icns_chunks(icns_bytes)
    assert set(chunks.keys()) == {b'ic07', b'ic08'}
    for ostype, expected_size in ((b'ic07', 128), (b'ic08', 256)):
        cimg = QImage()
        assert cimg.loadFromData(chunks[ostype], 'PNG')
        assert cimg.width() == expected_size and cimg.height() == expected_size

    assert not (sqlite_dir / 'sqlite3.h').exists()
    assert not sqlite_dir.exists()

    old_lines = original_sources.decode('utf-8').splitlines(keepends=True)
    new_lines = sources_path.read_bytes().decode('utf-8').splitlines(keepends=True)
    assert len(new_lines) == len(old_lines) - 1
    expected_kept = [
        line for line in old_lines
        if 'sqlite-bundled-in-CPython' not in line
    ]
    assert new_lines == expected_kept

    # --check passes and second run is idempotent.
    assert tool.main(['--repo-root', str(tmp_path), '--check']) == 0
    assert tool.finalize(tmp_path) == []

    # Nonempty sqlite dir containing an unrelated file is preserved by finalize() and accepted by --check.
    sqlite_dir.mkdir()
    unrelated = sqlite_dir / 'README.note'
    unrelated.write_text('keep me\n', encoding='utf-8')
    assert tool.finalize(tmp_path) == []
    assert unrelated.is_file()
    assert tool.main(['--repo-root', str(tmp_path), '--check']) == 0
    unrelated.unlink()
    # Empty sqlite dir must be rejected by --check until removed.
    assert tool.main(['--repo-root', str(tmp_path), '--check']) == 1
    sqlite_dir.rmdir()
    assert tool.main(['--repo-root', str(tmp_path), '--check']) == 0

    # An extra unchecked ICNS chunk must fail --check (prevents legacy artwork surviving).
    extra_icns = tool.build_icns_bytes([
        (b'ic07', chunks[b'ic07']),
        (b'ic08', chunks[b'ic08']),
        (b'ic09', chunks[b'ic08']),
    ])
    (icons / 'app.icns').write_bytes(extra_icns)
    assert tool.main(['--repo-root', str(tmp_path), '--check']) == 1


def test_finalize_icon_and_cleanup_refuses_symlink(tmp_path):
    tool = _load_tool('finalize_icon_and_cleanup')
    icons, _licenses, _sqlite_dir, _raw = _setup_finalize_fixture(tmp_path)
    target = tmp_path / 'outside.png'
    target.write_bytes(b'KEEP')
    png_path = icons / 'app.png'
    png_path.unlink()
    try:
        os.symlink(target, png_path)
    except (OSError, NotImplementedError):
        pytest.skip('Symlink creation is not permitted in this environment')
    assert tool.main(['--repo-root', str(tmp_path)]) == 1
    assert tool.main(['--repo-root', str(tmp_path), '--check']) == 1
    assert target.read_bytes() == b'KEEP'


def test_finalize_icon_and_cleanup_refuses_symlink_simulated(tmp_path, monkeypatch):
    tool = _load_tool('finalize_icon_and_cleanup')
    icons, _licenses, _sqlite_dir, _raw = _setup_finalize_fixture(tmp_path)
    png_path = icons / 'app.png'
    real_is_symlink = Path.is_symlink

    def fake_is_symlink(self):
        if self == png_path:
            return True
        return real_is_symlink(self)

    monkeypatch.setattr(Path, 'is_symlink', fake_is_symlink)
    assert tool.main(['--repo-root', str(tmp_path)]) == 1
    assert tool.main(['--repo-root', str(tmp_path), '--check']) == 1
    assert png_path.read_bytes() == b'LEGACY_PNG'

    # Ancestor directory symlink/reparse point and repo_root symlink must also be refused.
    resources_dir = tmp_path / 'resources'

    def fake_ancestor_symlink(self):
        if self == resources_dir:
            return True
        return real_is_symlink(self)

    monkeypatch.setattr(Path, 'is_symlink', fake_ancestor_symlink)
    assert tool.main(['--repo-root', str(tmp_path)]) == 1
    assert tool.main(['--repo-root', str(tmp_path), '--check']) == 1

    def fake_root_symlink(self):
        if self == tmp_path:
            return True
        return real_is_symlink(self)

    monkeypatch.setattr(Path, 'is_symlink', fake_root_symlink)
    assert tool.main(['--repo-root', str(tmp_path)]) == 1
    assert tool.main(['--repo-root', str(tmp_path), '--check']) == 1

    # Ancestor above --repo-root that is a symlink/reparse point must also be refused.
    parent_ancestor = tmp_path.parent

    def fake_parent_symlink(self):
        if self == parent_ancestor:
            return True
        return real_is_symlink(self)

    monkeypatch.setattr(Path, 'is_symlink', fake_parent_symlink)
    assert tool.main(['--repo-root', str(tmp_path)]) == 1
    assert tool.main(['--repo-root', str(tmp_path), '--check']) == 1

    # A path containing a symlink followed by '..' must be refused BEFORE abspath collapses it.
    symlink_hop = tmp_path / 'hop_link'
    tricky_root = symlink_hop / '..'

    def fake_hop_symlink(self):
        if self == symlink_hop:
            return True
        return real_is_symlink(self)

    monkeypatch.setattr(Path, 'is_symlink', fake_hop_symlink)
    assert tool.main(['--repo-root', str(tricky_root)]) == 1
    assert tool.main(['--repo-root', str(tricky_root), '--check']) == 1

    # Dangling Windows reparse point (exists() == False, is_symlink() == False) must still be refused.
    monkeypatch.setattr(Path, 'is_symlink', real_is_symlink)
    import types
    real_lstat = os.lstat

    def fake_dangling_lstat(path):
        if Path(path) == sqlite_dir_path:
            return types.SimpleNamespace(st_file_attributes=0x400)
        return real_lstat(path)

    sqlite_dir_path = tmp_path / 'third_party_licenses' / 'sqlite-3.49.1.0'
    monkeypatch.setattr(os, 'lstat', fake_dangling_lstat)
    assert tool.main(['--repo-root', str(tmp_path)]) == 1
    assert tool.main(['--repo-root', str(tmp_path), '--check']) == 1


def test_help_dialogs_and_about_qt(tmp_path, monkeypatch):
    _qt_app()
    monkeypatch.setattr('os.path.expanduser', lambda _path: str(tmp_path))

    text = build_info_dialog_text(
        'labelImg',
        version='1.8.6+fork.10',
        python_version='3.12.10',
        qt_version='5.15.2',
        pyside_version='6.9.2',
    )
    assert 'youngunghan fork' in text
    assert '1.8.6+fork.10' in text
    assert FORK_REPO_URL in text
    assert '3.12.10' in text
    assert '5.15.2' in text
    assert '6.9.2' in text
    assert 'MIT License' in text
    assert 'PySide6 (LGPL v3)' in text
    assert 'LGPL v3' in text
    assert 'THIRD_PARTY_NOTICES.md' in text
    assert 'About Qt' in text

    window = labelImg.MainWindow()
    try:
        help_texts = [a.text() for a in window.menus.help.actions() if isinstance(a, QAction)]
        assert 'About Qt' in help_texts

        info_calls = []
        about_qt_calls = []
        opened_urls = []
        monkeypatch.setattr(QMessageBox, 'information', lambda *args: info_calls.append(args))
        monkeypatch.setattr(QMessageBox, 'aboutQt', lambda *args: about_qt_calls.append(args))
        monkeypatch.setattr(labelImg.wb, 'open', lambda url, new=2: opened_urls.append(url))

        window.show_info_dialog()
        assert len(info_calls) == 1
        assert info_calls[0][1] == 'Information'
        assert qVersion() in info_calls[0][2]
        assert PySide6.__version__ in info_calls[0][2]
        assert FORK_REPO_URL in info_calls[0][2]

        window.show_about_qt_dialog()
        assert len(about_qt_calls) == 1
        assert about_qt_calls[0][1] == 'About Qt'

        window.show_shortcuts_dialog()
        window.show_default_tutorial_dialog()
        assert opened_urls == [FORK_HOTKEYS_URL, FORK_TUTORIAL_URL]
        assert all('tzutalin/labelImg' not in u for u in opened_urls)
    finally:
        window.close()


def test_third_party_notices_and_readme_disclosures():
    notices = (REPO_ROOT / 'THIRD_PARTY_NOTICES.md').read_text(encoding='utf-8')
    sentences = re.findall(
        r'^The build-only pins are (`[A-Za-z0-9_.-]+`(?:,\s+`[A-Za-z0-9_.-]+`)*)\.$',
        notices,
        re.MULTILINE,
    )
    assert len(sentences) == 1
    for required in (
        'GPL v3',
        'LGPL v3',
        'PySide6-Essentials',
        'shiboken6',
        'upx=False',
        'git_commit',
        'release_ref',
        'module_owners',
        'msvc_source_hashes',
        'cpython_binary_hashes',
        'tools/finalize_icon_and_cleanup.py',
        'does not self-host',
        '§4(d)(0)',
        '§4(d)(1)',
        'onedir',
        'labelImg-windows-x86_64.zip',
        'labelImg-linux-x86_64.tar.gz',
        'youngunghan',
        'PySide6-Essentials==6.9.3',
        'verify_publish_eligibility()',
        'have been rendered from `app.svg`',
        'has been removed via `tools/finalize_icon_and_cleanup.py`',
        'unconditionally enforces',
    ):
        assert required in notices, f'Missing disclosure in THIRD_PARTY_NOTICES.md: {required}'
    hold_active = bool(re.search(
        r'public[\s*_`]+release-tag[\s*_`]+hold[\s*_`]+remains[\s*_`]+active',
        notices,
        re.IGNORECASE,
    ))
    html_open_re = re.compile(
        r'<((?:pre|code|script|style|textarea|xmp|noscript|template))\b[^>]*>',
        re.IGNORECASE,
    )
    lift_re = re.compile(
        r'^public release-tag hold lifted by repository owner youngunghan\.$',
        re.IGNORECASE,
    )
    prose_lines = []
    fence_char = None
    fence_len = 0
    in_comment = False
    html_tag = None
    for line in notices.splitlines():
        pos = 0
        if fence_char is not None:
            if re.match(rf'^ {{0,3}}{re.escape(fence_char)}{{{fence_len},}}\s*$', line):
                fence_char = None
                fence_len = 0
            prose_lines.append('')
            continue
        if not in_comment and html_tag is None:
            m_fence = re.match(r'^ {0,3}(`{3,}|~{3,})', line)
            if m_fence:
                fence_char = m_fence.group(1)[0]
                fence_len = len(m_fence.group(1))
                prose_lines.append('')
                continue
        out_parts = []
        while pos < len(line):
            if in_comment:
                end_idx = line.find('-->', pos)
                if end_idx == -1:
                    pos = len(line)
                    break
                in_comment = False
                pos = end_idx + 3
                continue
            if html_tag is not None:
                m_close = re.search(rf'</{html_tag}\s*>', line[pos:], re.IGNORECASE)
                if m_close is None:
                    pos = len(line)
                    break
                html_tag = None
                pos += m_close.end()
                continue
            c_idx = line.find('<!--', pos)
            m_open = html_open_re.search(line, pos)
            o_idx = m_open.start() if m_open is not None else -1
            if c_idx != -1 and (o_idx == -1 or c_idx < o_idx):
                out_parts.append(line[pos:c_idx])
                in_comment = True
                pos = c_idx + 4
            elif o_idx != -1:
                out_parts.append(line[pos:o_idx])
                html_tag = m_open.group(1).lower()
                pos = m_open.end()
            else:
                out_parts.append(line[pos:])
                pos = len(line)
        prose_lines.append(''.join(out_parts))
    lift_count = sum(
        1
        for idx, line in enumerate(prose_lines)
        if lift_re.fullmatch(line)
        and ((idx == 0) or (not prose_lines[idx - 1].strip()))
        and ((idx == len(prose_lines) - 1) or (not prose_lines[idx + 1].strip()))
    )
    hold_lifted = (lift_count == 1)
    assert hold_active != hold_lifted, (
        'THIRD_PARTY_NOTICES.md must declare either an active hold or a standalone owner hold-lift line'
    )
    assert '--clean-pyqt5' not in notices
    assert 'still pending' not in notices.lower()
    assert 'remain pending' not in notices.lower()

    readme = (REPO_ROOT / 'README.rst').read_text(encoding='utf-8')
    readme_ws = ' '.join(readme.split())
    assert 'Nick Roach' not in readme
    assert 'pending replacement' not in readme
    assert 'kept in\nthe repository only' not in readme
    assert 'THIRD_PARTY_NOTICES.md' in readme
    assert 'LGPL v3' in readme
    assert 'PySide6-Essentials' in readme
    assert 'libxcb-cursor0' in readme
    assert 'with binary ``app.png`` and ``app.icns`` rendered from it via ``tools/finalize_icon_and_cleanup.py``.' in readme_ws
    assert 'resources/icons/app.svg' in readme
    assert 'app.png' in readme
    assert 'app.icns' in readme
    assert 'tools/finalize_icon_and_cleanup.py' in readme


def test_repo_icons_and_sources_are_finalized():
    tool = _load_tool('finalize_icon_and_cleanup')
    assert tool.main(['--repo-root', str(REPO_ROOT), '--check']) == 0


def _make_square_rgba(size=32):
    bg = bytes((30, 40, 60, 255))
    fg = bytes((20, 180, 120, 255))
    buf = bytearray(size * size * 4)
    for y in range(size):
        for x in range(size):
            color = fg if (8 <= x <= 23 and 8 <= y <= 23) else bg
            idx = (y * size + x) * 4
            buf[idx:idx + 4] = color
    return bytes(buf)


def _set_px(buf, size, x, y, delta):
    idx = (y * size + x) * 4
    for ch, d in enumerate(delta):
        buf[idx + ch] = max(0, min(255, buf[idx + ch] + d))


def test_rgba_matches_downscaled_allows_edge_aa_and_enforces_bounds():
    tool = _load_tool('finalize_icon_and_cleanup')
    size = 32
    expected = _make_square_rgba(size)
    edge_coords = [
        (x, y)
        for y in range(size)
        for x in range(size)
        if any(
            (expected[(ny * size + nx) * 4:(ny * size + nx) * 4 + 4]
             != expected[(y * size + x) * 4:(y * size + x) * 4 + 4])
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
            for nx, ny in ((x + dx, y + dy),)
            if 0 <= nx < size and 0 <= ny < size
        )
    ]
    assert len(edge_coords) >= 60

    # Exact match passes.
    ok, stats = tool._rgba_matches_downscaled(expected, expected, size)
    assert ok is True
    assert stats['mean_abs'] == 0.0
    assert stats['flat_violations'] == 0
    assert stats['edge_violations'] == 0
    assert stats['differing_ratio'] == 0.0

    # Edge-only AA jitter (+1..+4 on 10 edge pixels) passes.
    aa = bytearray(expected)
    for i, (x, y) in enumerate(edge_coords[:10]):
        step = (i % 4) + 1
        _set_px(aa, size, x, y, (step, step, 0, 0))
    ok, stats = tool._rgba_matches_downscaled(bytes(aa), expected, size)
    assert ok is True
    assert stats['flat_violations'] == 0
    assert stats['edge_violations'] == 0
    assert 0 < stats['max_edge_diff'] <= 4
    assert stats['mean_abs'] <= tool.IC07_MAX_MEAN_ABS_CHANNEL_DIFF
    assert stats['differing_ratio'] <= tool.IC07_MAX_DIFFERING_EDGE_PIXEL_RATIO

    # Single flat interior pixel perturbed by +1 fails.
    flat_1 = bytearray(expected)
    _set_px(flat_1, size, 0, 0, (1, 0, 0, 0))
    ok, stats = tool._rgba_matches_downscaled(bytes(flat_1), expected, size)
    assert ok is False
    assert stats['flat_violations'] == 1
    assert stats['max_flat_diff'] == 1

    # Localized 4x4 contrasting patch on flat interior fails.
    flat_patch = bytearray(expected)
    for py in range(1, 5):
        for px in range(1, 5):
            _set_px(flat_patch, size, px, py, (120, 0, 0, 0))
    ok, stats = tool._rgba_matches_downscaled(bytes(flat_patch), expected, size)
    assert ok is False
    assert stats['flat_violations'] == 16

    # Localized 4x4 contrasting patch straddling edge fails.
    edge_patch = bytearray(expected)
    for py in range(7, 11):
        for px in range(12, 16):
            _set_px(edge_patch, size, px, py, (120, 0, 0, 0))
    ok, stats = tool._rgba_matches_downscaled(bytes(edge_patch), expected, size)
    assert ok is False
    assert stats['edge_violations'] > 0

    # Single edge pixel perturbed by +5 fails.
    ex, ey = edge_coords[0]
    edge_5 = bytearray(expected)
    _set_px(edge_5, size, ex, ey, (5, 0, 0, 0))
    ok, stats = tool._rgba_matches_downscaled(bytes(edge_5), expected, size)
    assert ok is False
    assert stats['edge_violations'] == 1
    assert stats['max_edge_diff'] == 5
    assert stats['flat_violations'] == 0

    # Aggregate differing_ratio > 0.05 (52 edge px +1 on R only, mean_abs <= 0.05) fails.
    ratio_fail = bytearray(expected)
    for x, y in edge_coords[:52]:
        _set_px(ratio_fail, size, x, y, (1, 0, 0, 0))
    ok, stats = tool._rgba_matches_downscaled(bytes(ratio_fail), expected, size)
    assert ok is False
    assert stats['flat_violations'] == 0
    assert stats['edge_violations'] == 0
    assert stats['mean_abs'] <= tool.IC07_MAX_MEAN_ABS_CHANNEL_DIFF
    assert stats['differing_ratio'] > tool.IC07_MAX_DIFFERING_EDGE_PIXEL_RATIO

    # Aggregate mean_abs > 0.05 (40 edge px +4/+4/+4/-4, differing_ratio <= 0.05) fails.
    mean_fail = bytearray(expected)
    for x, y in edge_coords[:40]:
        _set_px(mean_fail, size, x, y, (4, 4, 4, -4))
    ok, stats = tool._rgba_matches_downscaled(bytes(mean_fail), expected, size)
    assert ok is False
    assert stats['flat_violations'] == 0
    assert stats['edge_violations'] == 0
    assert stats['differing_ratio'] <= tool.IC07_MAX_DIFFERING_EDGE_PIXEL_RATIO
    assert stats['mean_abs'] > tool.IC07_MAX_MEAN_ABS_CHANNEL_DIFF

    # Invalid sizes and mismatched buffer lengths raise FinalizeError.
    with pytest.raises(tool.FinalizeError):
        tool._rgba_matches_downscaled(b'', b'', 0)
    with pytest.raises(tool.FinalizeError):
        tool._rgba_matches_downscaled(expected[:-1], expected, size)
    with pytest.raises(tool.FinalizeError):
        tool._rgba_matches_downscaled(expected, expected[:-4], size)


def _rgba_to_png_bytes(tool, rgba, size):
    img = QImage(rgba, size, size, size * 4, QImage.Format_RGBA8888).copy()
    return tool.image_to_png_bytes(img)


def test_check_finalized_keeps_png_and_ic08_exact_and_bounds_ic07(tmp_path):
    tool = _load_tool('finalize_icon_and_cleanup')
    icons, _licenses, _sqlite_dir, _raw = _setup_finalize_fixture(tmp_path)
    assert tool.main(['--repo-root', str(tmp_path)]) == 0
    assert tool.check_finalized(tmp_path) == []

    orig_png = (icons / 'app.png').read_bytes()
    orig_icns = (icons / 'app.icns').read_bytes()
    orig_chunks = tool.parse_icns_chunks(orig_icns)

    # +1 channel tweak on app.png must fail (remains pixel-exact).
    png_rgba = bytearray(tool._decode_png_rgba(orig_png, 256))
    _set_px(png_rgba, 256, 0, 0, (1, 0, 0, 0))
    (icons / 'app.png').write_bytes(_rgba_to_png_bytes(tool, bytes(png_rgba), 256))
    probs = tool.check_finalized(tmp_path)
    assert any('app.png pixels do not match' in p for p in probs)
    (icons / 'app.png').write_bytes(orig_png)

    # +1 channel tweak on ic08 must fail (remains pixel-exact).
    ic08_rgba = bytearray(tool._decode_png_rgba(orig_chunks[b'ic08'], 256))
    _set_px(ic08_rgba, 256, 0, 0, (1, 0, 0, 0))
    (icons / 'app.icns').write_bytes(tool.build_icns_bytes([
        (b'ic07', orig_chunks[b'ic07']),
        (b'ic08', _rgba_to_png_bytes(tool, bytes(ic08_rgba), 256)),
    ]))
    probs = tool.check_finalized(tmp_path)
    assert any('ic08 pixels do not match' in p for p in probs)

    # Find one edge pixel in ic07 and verify +1 passes.
    ic07_orig_rgba = tool._decode_png_rgba(orig_chunks[b'ic07'], 128)
    edge_xy = None
    for y in range(1, 127):
        for x in range(1, 127):
            c = ic07_orig_rgba[(y * 128 + x) * 4:(y * 128 + x) * 4 + 4]
            if any(
                ic07_orig_rgba[((y + dy) * 128 + (x + dx)) * 4:((y + dy) * 128 + (x + dx)) * 4 + 4] != c
                for dy in (-1, 0, 1)
                for dx in (-1, 0, 1)
            ):
                edge_xy = (x, y)
                break
        if edge_xy is not None:
            break
    assert edge_xy is not None

    ic07_edge = bytearray(ic07_orig_rgba)
    _set_px(ic07_edge, 128, edge_xy[0], edge_xy[1], (1, 0, 0, 0))
    (icons / 'app.icns').write_bytes(tool.build_icns_bytes([
        (b'ic07', _rgba_to_png_bytes(tool, bytes(ic07_edge), 128)),
        (b'ic08', orig_chunks[b'ic08']),
    ]))
    assert tool.check_finalized(tmp_path) == []

    # +1 channel tweak on flat corner (0, 0) of ic07 must fail with flat_violations=1.
    ic07_flat = bytearray(ic07_orig_rgba)
    _set_px(ic07_flat, 128, 0, 0, (1, 0, 0, 0))
    (icons / 'app.icns').write_bytes(tool.build_icns_bytes([
        (b'ic07', _rgba_to_png_bytes(tool, bytes(ic07_flat), 128)),
        (b'ic08', orig_chunks[b'ic08']),
    ]))
    probs = tool.check_finalized(tmp_path)
    assert any('ic07 pixels do not match' in p and 'flat_violations=1' in p for p in probs)

    # 4x4 contrasting patch on ic07 must fail with diagnostic stats.
    ic07_patch = bytearray(ic07_orig_rgba)
    for py in range(10, 14):
        for px in range(10, 14):
            _set_px(ic07_patch, 128, px, py, (120, 0, 0, 255))
    (icons / 'app.icns').write_bytes(tool.build_icns_bytes([
        (b'ic07', _rgba_to_png_bytes(tool, bytes(ic07_patch), 128)),
        (b'ic08', orig_chunks[b'ic08']),
    ]))
    probs = tool.check_finalized(tmp_path)
    assert any('ic07 pixels do not match' in p and 'mean_abs=' in p and 'max_diff=' in p for p in probs)
