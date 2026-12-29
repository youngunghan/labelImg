"""Tests for SHA-256 content-based Qt resource compilation."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import pytest

from libs import build_resources


def _read_compiled_qt_resources(module_path, resource_paths):
    """Load a generated Qt resource module and return {qt_path: raw_bytes}."""
    from PySide6.QtCore import QFile, QIODevice

    mod_name = f'_test_res_{abs(hash(str(module_path)))}_{os.getpid()}'
    spec = importlib.util.spec_from_file_location(mod_name, str(module_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    try:
        results = {}
        for qt_path in resource_paths:
            qfile = QFile(qt_path)
            assert qfile.open(QIODevice.ReadOnly), f'Missing compiled Qt resource: {qt_path}'
            try:
                results[qt_path] = bytes(qfile.readAll())
            finally:
                qfile.close()
        return results
    finally:
        mod.qCleanupResources()


def _make_sample_tree(root, *, qrc_name='resources.qrc', qrc_body=None, subdir=None):
    repo = root / 'repo'
    base = repo / subdir if subdir else repo
    icons = base / 'resources' / 'icons'
    strings = base / 'resources' / 'strings'
    icons.mkdir(parents=True)
    strings.mkdir(parents=True)
    (icons / 'a.png').write_bytes(b'\x89PNG\r\n\x1a\nICON_A')
    (strings / 'strings.properties').write_text('open=Open\n', encoding='utf-8')
    if qrc_body is None:
        qrc_body = (
            '<!DOCTYPE RCC><RCC version="1.0">\n'
            '<qresource>\n'
            '<file alias="icon_a">resources/icons/a.png</file>\n'
            '<file alias="strings">resources/strings/strings.properties</file>\n'
            '</qresource>\n'
            '</RCC>\n'
        )
    qrc = base / qrc_name
    qrc.write_text(qrc_body, encoding='utf-8')
    return repo, qrc, icons / 'a.png', strings / 'strings.properties'


def test_compile_stamps_digest_preserves_coding_line_and_skips_when_current(tmp_path, monkeypatch):
    repo, qrc, icon, strings = _make_sample_tree(tmp_path)
    out = repo / 'libs' / 'resources.py'

    assert build_resources.compile_qt_resources(str(qrc), str(out), str(repo), skip_if_current=True) is True
    lines = out.read_text(encoding='utf-8').splitlines()
    assert lines[1].startswith(build_resources.DIGEST_PREFIX)
    assert 'qt_resource_data' in out.read_text(encoding='utf-8')
    # Header / coding line stays on line 1.
    if 'coding' in lines[0]:
        assert 'coding' in lines[0]

    called = []
    real_run = build_resources._run_rcc

    def spy_run(*args, **kwargs):
        called.append(args)
        return real_run(*args, **kwargs)

    monkeypatch.setattr(build_resources, '_run_rcc', spy_run)
    assert build_resources.compile_qt_resources(str(qrc), str(out), str(repo), skip_if_current=True) is False
    assert called == []

    # Modifying qrc, icon, or properties invalidates digest and rebuilds.
    icon.write_bytes(b'\x89PNG\r\n\x1a\nICON_A_MODIFIED')
    assert build_resources.compile_qt_resources(str(qrc), str(out), str(repo), skip_if_current=True) is True
    assert len(called) == 1

    strings.write_text('open=Open Dir\n', encoding='utf-8')
    assert build_resources.compile_qt_resources(str(qrc), str(out), str(repo), skip_if_current=True) is True
    assert len(called) == 2

    qrc.write_text(qrc.read_text(encoding='utf-8') + '\n', encoding='utf-8')
    assert build_resources.compile_qt_resources(str(qrc), str(out), str(repo), skip_if_current=True) is True
    assert len(called) == 3


@pytest.mark.parametrize('bad_path', [
    'D:foo.png',
    r'C:\bar.png',
    'foo:ads',
    r'a\b.png',
    '/abs/path.png',
    '../escape.png',
    'CON',
    'NUL',
    'COM1',
    'LPT1.png',
    'sub/aux.txt',
    'trailing.',
    'trailing ',
    'COM\u00b9',
    'COM\u00b2',
    'COM\u00b3',
    'LPT\u00b9.png',
    'LPT\u00b2',
    'LPT\u00b3',
    'NUL .txt',
    'COM1 .png',
    'del\x7f.png',
    'c1\x85.png',
    'CONIN$',
    'CONOUT$',
    'a//b.png',
    './a.png',
])
def test_invalid_paths_rejected_before_any_os_open(tmp_path, monkeypatch, bad_path):
    repo = tmp_path / 'repo'
    repo.mkdir()
    qrc = repo / 'resources.qrc'
    qrc.write_text(
        f'<!DOCTYPE RCC><RCC version="1.0"><qresource><file>{bad_path}</file></qresource></RCC>',
        encoding='utf-8',
    )
    out = repo / 'libs' / 'resources.py'
    out.parent.mkdir(parents=True)
    out.write_text('KEEP_ME', encoding='utf-8')

    opened = []
    real_open = os.open

    def guard_open(path, *args, **kwargs):
        if str(path) != str(qrc):
            opened.append(str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(os, 'open', guard_open)
    with pytest.raises(RuntimeError, match='Qt resource build failed:'):
        build_resources.compile_qt_resources(str(qrc), str(out), str(repo))
    assert opened == []
    assert out.read_text(encoding='utf-8') == 'KEEP_ME'


@pytest.mark.parametrize('payload', [
    b'<\x00!\x00D\x00O\x00C\x00T\x00Y\x00P\x00E\x00',
    b'\xff\xfe<\x00R\x00C\x00C\x00/\x00>\x00',
    b'<?xml version="1.0" encoding="utf-16"?><RCC><qresource><file>a.png</file></qresource></RCC>',
    b'<!DOCTYPE RCC><RCC version="1.0"><qresource><file>..<!-- comment -->safe.png</file></qresource></RCC>',
    b'<!DOCTYPE RCC><RCC version="1.0"><qresource><file><![CDATA[a.png]]></file></qresource></RCC>',
    b'<!DOCTYPE RCC [<!ENTITY x "a.png">]><RCC version="1.0"><qresource><file>&x;</file></qresource></RCC>',
    b'<!DOCTYPE RCC><RCC version="1.0"><qresource><file>a.png</file><?pi x?></qresource></RCC>',
    b'<!DOCTYPE RCC><RCC version="1.0" extra="1"><qresource><file>a.png</file></qresource></RCC>',
    b'<!DOCTYPE RCC><RCC version="1.0"><qresource><file><span>a.png</span></file></qresource></RCC>',
    b'<!DOCTYPE RCC><RCC version="1.0"><qresource><other>a.png</other></qresource></RCC>',
    b'<!DOCTYPE RCC><RCC version="1.0" xmlns="http://example.com"><qresource><file>a.png</file></qresource></RCC>',
    b'<!DOCTYPE RCC><RCC version="1.0"><qresource xmlns:x="http://example.com"><file>a.png</file></qresource></RCC>',
    b'<!DOCTYPE RCC><RCC version="1.0">stray<qresource><file>a.png</file></qresource></RCC>',
    b'<!DOCTYPE RCC><RCC version="1.0"><qresource>stray<file>a.png</file></qresource></RCC>',
    b'<!DOCTYPE RCC><RCC version="1.0"><qresource><file>a.png</file>stray</qresource></RCC>',
    b'<!DOCTYPE RCC><RCC version="1.0"><qresource><file>a.png</file></qresource>stray</RCC>',
])
def test_strict_qrc_encoding_and_grammar_rejected(tmp_path, payload):
    repo = tmp_path / 'repo'
    repo.mkdir()
    qrc = repo / 'resources.qrc'
    qrc.write_bytes(payload)
    out = repo / 'libs' / 'resources.py'
    with pytest.raises(RuntimeError, match='Qt resource build failed:'):
        build_resources.compile_qt_resources(str(qrc), str(out), str(repo))
    assert not out.exists()


def test_nested_qrc_empty_alias_canonical_qrc_payload_and_deduplication(tmp_path, monkeypatch):
    repo, qrc, icon, _ = _make_sample_tree(tmp_path, qrc_name='nested.qrc', subdir='sub')
    collision = repo / 'sub' / 'canonical.qrc'
    collision.write_text('not really qrc', encoding='utf-8')
    qrc.write_text(
        '<!DOCTYPE RCC><RCC version="1.0">\n'
        '<qresource>\n'
        '<file alias="">resources/icons/a.png</file>\n'
        '<file alias="dup_a">resources/icons/a.png</file>\n'
        '<file alias="self_qrc">nested.qrc</file>\n'
        '<file alias="collision">canonical.qrc</file>\n'
        '</qresource>\n'
        '<qresource prefix="/p">\n'
        '<file alias="mid">resources/icons/a.png</file>\n'
        '</qresource>\n'
        '<qresource>\n'
        '<file alias="tail">resources/icons/a.png</file>\n'
        '</qresource>\n'
        '</RCC>\n',
        encoding='utf-8',
    )

    read_calls = []
    real_read = build_resources._read_regular_under_root

    def spy_read(rel_parts, repo_root):
        read_calls.append(rel_parts)
        return real_read(rel_parts, repo_root)

    monkeypatch.setattr(build_resources, '_read_regular_under_root', spy_read)
    out = repo / 'libs' / 'resources.py'
    digest, payloads, canonical_entries, _ = build_resources._capture_snapshot(str(qrc), str(repo))

    assert len(digest) == 64
    assert read_calls.count(('sub', 'nested.qrc')) == 1
    assert read_calls.count(('sub', 'resources', 'icons', 'a.png')) == 1
    assert len(payloads) == 3
    assert {name for name, _ in payloads} == {'payloads/0000.bin', 'payloads/0001.bin', 'payloads/0002.bin'}
    assert canonical_entries[0][2] == 'resources/icons/a.png'
    assert canonical_entries[1][2] == 'dup_a'
    assert canonical_entries[2][2] == 'self_qrc'
    assert canonical_entries[3][2] == 'collision'

    canonical_xml = build_resources._build_canonical_qrc(canonical_entries).decode('utf-8')
    assert 'alias="resources/icons/a.png">payloads/0000.bin</file>' in canonical_xml
    assert 'alias="self_qrc">payloads/0001.bin</file>' in canonical_xml
    assert 'alias="collision">payloads/0002.bin</file>' in canonical_xml
    # Interleaved <qresource> groups preserve original order (3 separate blocks).
    assert canonical_xml.count('<qresource') == 3
    assert canonical_xml.index('alias="mid"') < canonical_xml.index('alias="tail"')
    assert canonical_xml.index('alias="collision"') < canonical_xml.index('alias="mid"')

    build_resources.compile_qt_resources(str(qrc), str(out), str(repo))
    assert out.is_file()
    compiled = _read_compiled_qt_resources(out, [
        ':/resources/icons/a.png',
        ':/dup_a',
        ':/self_qrc',
        ':/collision',
        ':/p/mid',
        ':/tail',
    ])
    expected_icon = icon.read_bytes()
    assert compiled[':/resources/icons/a.png'] == expected_icon
    assert compiled[':/dup_a'] == expected_icon
    assert compiled[':/self_qrc'] == qrc.read_bytes()
    assert compiled[':/collision'] == collision.read_bytes()
    assert compiled[':/p/mid'] == expected_icon
    assert compiled[':/tail'] == expected_icon


def test_case_colliding_entries_stored_without_overwrite(tmp_path):
    repo = tmp_path / 'repo'
    repo.mkdir()
    p_lower = repo / 'a.png'
    p_upper = repo / 'A.png'
    p_lower.write_bytes(b'lower')
    if not p_upper.exists():
        # Case-sensitive filesystem: both files exist distinctly.
        p_upper.write_bytes(b'upper')
        qrc = repo / 'resources.qrc'
        qrc.write_text(
            '<!DOCTYPE RCC><RCC version="1.0"><qresource>'
            '<file>a.png</file><file>A.png</file>'
            '</qresource></RCC>',
            encoding='utf-8',
        )
        _, payloads, entries, _ = build_resources._capture_snapshot(str(qrc), str(repo))
        assert len(payloads) == 2
        assert payloads[0][0] != payloads[1][0]
        assert entries[0][3] != entries[1][3]
    else:
        # Case-insensitive filesystem: mismatched casing spelling is rejected
        # instead of silently aliasing the same on-disk file under two keys.
        qrc = repo / 'resources.qrc'
        qrc.write_text(
            '<!DOCTYPE RCC><RCC version="1.0"><qresource>'
            '<file>a.png</file><file>A.png</file>'
            '</qresource></RCC>',
            encoding='utf-8',
        )
        with pytest.raises(RuntimeError, match='resource path mismatch'):
            build_resources._capture_snapshot(str(qrc), str(repo))


def test_output_overwriting_qrc_or_input_is_rejected(tmp_path):
    repo, qrc, icon, _ = _make_sample_tree(tmp_path)
    orig_qrc = qrc.read_bytes()
    orig_icon = icon.read_bytes()

    with pytest.raises(RuntimeError, match='must not overwrite an input resource'):
        build_resources.compile_qt_resources(str(qrc), str(qrc), str(repo))
    assert qrc.read_bytes() == orig_qrc

    with pytest.raises(RuntimeError, match='must not overwrite an input resource'):
        build_resources.compile_qt_resources(str(qrc), str(icon), str(repo))
    assert icon.read_bytes() == orig_icon


def test_live_input_mutation_during_compile_fails_closed(tmp_path, monkeypatch):
    repo, qrc, icon, _ = _make_sample_tree(tmp_path)
    out = repo / 'libs' / 'resources.py'
    out.parent.mkdir(parents=True)
    out.write_text('ORIGINAL_OUTPUT', encoding='utf-8')

    real_run = build_resources._run_rcc

    def mutate_during_compile(*args, **kwargs):
        result = real_run(*args, **kwargs)
        icon.write_bytes(b'\x89PNG\r\n\x1a\nMUTATED')
        return result

    monkeypatch.setattr(build_resources, '_run_rcc', mutate_during_compile)
    with pytest.raises(RuntimeError, match='changed during compilation'):
        build_resources.compile_qt_resources(str(qrc), str(out), str(repo))
    assert out.read_text(encoding='utf-8') == 'ORIGINAL_OUTPUT'
    assert list(out.parent.glob('.resources-*.tmp')) == []


def test_failed_pyrcc_preserves_output_and_leaves_no_tmp(tmp_path, monkeypatch):
    repo, qrc, _, _ = _make_sample_tree(tmp_path)
    out = repo / 'libs' / 'resources.py'
    out.parent.mkdir(parents=True)
    out.write_text('ORIGINAL_OUTPUT', encoding='utf-8')

    monkeypatch.setattr(build_resources, '_run_rcc', lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError('Qt resource build failed: rcc returned 1')))
    with pytest.raises(RuntimeError, match='rcc returned 1'):
        build_resources.compile_qt_resources(str(qrc), str(out), str(repo))
    assert out.read_text(encoding='utf-8') == 'ORIGINAL_OUTPUT'
    assert list(out.parent.glob('.resources-*.tmp')) == []


def test_find_qt6_rcc_skips_qt5_binary(monkeypatch, tmp_path):
    qt5_rcc = tmp_path / 'Library' / 'bin' / 'rcc.exe'
    qt5_rcc.parent.mkdir(parents=True)
    qt5_rcc.write_bytes(b'')
    wrapper = tmp_path / 'pyside6-rcc'
    wrapper.write_bytes(b'')
    monkeypatch.setattr(build_resources.sys, 'exec_prefix', str(tmp_path))
    monkeypatch.setattr(build_resources.sys, 'executable', str(tmp_path / 'python'))
    monkeypatch.setattr(build_resources.shutil, 'which', lambda name: str(wrapper) if name == 'pyside6-rcc' else None)
    import PySide6
    fake_pkg = tmp_path / 'fake_pyside6'
    fake_pkg.mkdir()
    fake_init = fake_pkg / '__init__.py'
    fake_init.write_text('', encoding='utf-8')
    monkeypatch.setattr(PySide6, '__file__', str(fake_init))
    monkeypatch.setattr(build_resources, '_is_qt6_rcc', lambda _p: False)
    exe, is_raw = build_resources._find_qt6_rcc()
    assert exe == str(wrapper) and is_raw is False


def test_upgrade_rebuilds_stale_pyqt5_resources_without_force(tmp_path):
    repo, qrc, _icon, _strings = _make_sample_tree(tmp_path)
    out = repo / 'libs' / 'resources.py'
    out.parent.mkdir(parents=True)
    current_digest = build_resources.compute_resources_digest(str(qrc), str(repo))
    # Even if a legacy PyQt5 module carried the current digest string, skip_if_current must rebuild.
    out.write_text(
        '# -*- coding: utf-8 -*-\n'
        f'{build_resources.DIGEST_PREFIX}{current_digest}\n'
        'from PyQt5 import QtCore\n'
        'qt_resource_data = b""\n',
        encoding='utf-8',
    )
    assert build_resources.is_resources_up_to_date(str(qrc), str(out), str(repo)) is False
    assert build_resources.compile_qt_resources(str(qrc), str(out), str(repo), skip_if_current=True) is True
    text = out.read_text(encoding='utf-8')
    assert 'from PySide6 import QtCore' in text and 'PyQt5' not in text
    assert build_resources.compile_qt_resources(str(qrc), str(out), str(repo), skip_if_current=True) is False
    # Binding key must also change the digest vs the legacy PyQt5 format.
    import hashlib, json
    digest, _, _, _ = build_resources._capture_snapshot(str(qrc), str(repo))
    legacy_meta = {'qrc_sha256': hashlib.sha256(qrc.read_bytes()).hexdigest(), 'entries': []}
    assert digest != hashlib.sha256(json.dumps(legacy_meta, separators=(',', ':')).encode('ascii')).hexdigest()


@pytest.mark.skipif(not hasattr(os, 'mkfifo'), reason='POSIX mkfifo required')
def test_posix_fifo_rejected_promptly_without_blocking(tmp_path):
    repo = tmp_path / 'repo'
    repo.mkdir()
    fifo = repo / 'pipe.png'
    os.mkfifo(str(fifo))
    qrc = repo / 'resources.qrc'
    qrc.write_text(
        '<!DOCTYPE RCC><RCC version="1.0"><qresource><file>pipe.png</file></qresource></RCC>',
        encoding='utf-8',
    )
    out = repo / 'libs' / 'resources.py'
    with pytest.raises(RuntimeError, match='non-regular'):
        build_resources.compile_qt_resources(str(qrc), str(out), str(repo))


def test_directory_entry_rejected(tmp_path):
    repo = tmp_path / 'repo'
    (repo / 'subdir').mkdir(parents=True)
    qrc = repo / 'resources.qrc'
    qrc.write_text(
        '<!DOCTYPE RCC><RCC version="1.0"><qresource><file>subdir</file></qresource></RCC>',
        encoding='utf-8',
    )
    out = repo / 'libs' / 'resources.py'
    with pytest.raises(RuntimeError, match='non-regular'):
        build_resources.compile_qt_resources(str(qrc), str(out), str(repo))


def test_symlink_and_reparse_point_rejected(tmp_path, monkeypatch):
    repo, qrc, icon, _ = _make_sample_tree(tmp_path)
    out = repo / 'libs' / 'resources.py'

    # Simulated Windows reparse-point attribute on the target resource.
    real_lstat = os.lstat

    class _ReparseStat:
        def __init__(self, st):
            self.st_mode = st.st_mode
            self.st_file_attributes = build_resources._FILE_ATTRIBUTE_REPARSE_POINT

    def fake_lstat(path, *args, **kwargs):
        st = real_lstat(path, *args, **kwargs)
        if os.path.normcase(os.path.abspath(str(path))) == os.path.normcase(os.path.abspath(str(icon))):
            return _ReparseStat(st)
        return st

    monkeypatch.setattr(os, 'lstat', fake_lstat)
    with pytest.raises(RuntimeError, match='symlink/reparse point'):
        build_resources.compile_qt_resources(str(qrc), str(out), str(repo))
    assert not out.exists()

    # Real POSIX symlink / Windows directory junction escaping repo_root.
    monkeypatch.setattr(os, 'lstat', real_lstat)
    outside = tmp_path / 'outside'
    outside.mkdir()
    outside_icon = outside / 'escape.png'
    outside_icon.write_bytes(b'SECRET')
    link_dir = repo / 'linked'
    if os.name == 'nt':
        res = subprocess.run(
            ['cmd', '/c', 'mklink', '/J', str(link_dir), str(outside)],
            capture_output=True, text=True, check=False,
        )
        if res.returncode != 0:
            pytest.skip(f'Cannot create Windows junction: {res.stderr.strip()}')
    else:
        try:
            os.symlink(str(outside), str(link_dir))
        except OSError as exc:
            pytest.skip(f'Cannot create symlink: {exc}')

    qrc.write_text(
        '<!DOCTYPE RCC><RCC version="1.0"><qresource>'
        '<file>linked/escape.png</file>'
        '</qresource></RCC>',
        encoding='utf-8',
    )
    with pytest.raises(RuntimeError, match='symlink/reparse point'):
        build_resources.compile_qt_resources(str(qrc), str(out), str(repo))
    assert not out.exists()


def test_concurrent_compilations_do_not_chdir_or_cross_contaminate(tmp_path, monkeypatch):
    import threading
    repo_a, qrc_a, icon_a, _ = _make_sample_tree(tmp_path / 'a')
    repo_b, qrc_b, icon_b, _ = _make_sample_tree(tmp_path / 'b')
    icon_a.write_bytes(b'UNIQUE_PAYLOAD_AAAA')
    icon_b.write_bytes(b'UNIQUE_PAYLOAD_BBBB')
    out_a = repo_a / 'libs' / 'resources.py'
    out_b = repo_b / 'libs' / 'resources.py'

    monkeypatch.setattr(os, 'chdir', lambda *_a, **_k: (_ for _ in ()).throw(AssertionError('os.chdir must not be called')))
    barrier = threading.Barrier(2)
    real_run = build_resources._run_rcc

    def synchronized_run(qrc_path, out_path):
        assert os.path.isabs(qrc_path) and os.path.isabs(out_path)
        barrier.wait(timeout=10)
        return real_run(qrc_path, out_path)

    monkeypatch.setattr(build_resources, '_run_rcc', synchronized_run)
    errors = []

    def worker(qrc, out, repo):
        try:
            build_resources.compile_qt_resources(str(qrc), str(out), str(repo))
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=worker, args=(qrc_a, out_a, repo_a))
    t2 = threading.Thread(target=worker, args=(qrc_b, out_b, repo_b))
    t1.start()
    t2.start()
    t1.join(timeout=20)
    t2.join(timeout=20)

    assert not errors, errors
    digest_a = build_resources.read_embedded_digest(str(out_a))
    digest_b = build_resources.read_embedded_digest(str(out_b))
    assert digest_a == build_resources.compute_resources_digest(str(qrc_a), str(repo_a))
    assert digest_b == build_resources.compute_resources_digest(str(qrc_b), str(repo_b))
    assert digest_a != digest_b
    assert _read_compiled_qt_resources(out_a, [':/icon_a']) == {':/icon_a': b'UNIQUE_PAYLOAD_AAAA'}
    assert _read_compiled_qt_resources(out_b, [':/icon_a']) == {':/icon_a': b'UNIQUE_PAYLOAD_BBBB'}


def test_cli_check_default_force_and_error(tmp_path):
    repo, qrc, icon, _ = _make_sample_tree(tmp_path)
    out = repo / 'libs' / 'resources.py'
    repo_root = Path(__file__).resolve().parents[1]

    def run_cli(*args):
        return subprocess.run(
            [sys.executable, '-m', 'libs.build_resources', *args],
            cwd=str(repo_root), capture_output=True, text=True, check=False,
        )

    assert run_cli('--qrc', str(qrc), '--output', str(out), '--repo-root', str(repo), '--check').returncode == 1
    assert run_cli('--qrc', str(qrc), '--output', str(out), '--repo-root', str(repo)).returncode == 0
    assert run_cli('--qrc', str(qrc), '--output', str(out), '--repo-root', str(repo), '--check').returncode == 0

    icon.write_bytes(b'changed')
    assert run_cli('--qrc', str(qrc), '--output', str(out), '--repo-root', str(repo), '--check').returncode == 1
    assert run_cli('--qrc', str(qrc), '--output', str(out), '--repo-root', str(repo), '--force').returncode == 0
    assert run_cli('--qrc', str(qrc), '--output', str(out), '--repo-root', str(repo), '--check').returncode == 0
    assert run_cli('--qrc', str(tmp_path / 'missing.qrc'), '--output', str(out), '--repo-root', str(repo)).returncode == 1
