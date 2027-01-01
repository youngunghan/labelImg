"""Release gate, MSVC Redist selector, labelImg.spec, and provenance tests."""

import ast
import csv
import importlib.util
from pathlib import Path
import struct
import subprocess

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_select_msvc():
    path = REPO_ROOT / 'tools' / 'select_msvc_redist.py'
    spec = importlib.util.spec_from_file_location('tool_select_msvc_redist', path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _synthetic_pe(machine):
    pe_offset = 0x40
    dos = bytearray(pe_offset)
    dos[0:2] = b'MZ'
    struct.pack_into('<I', dos, 0x3C, pe_offset)
    pe = b'PE\x00\x00' + struct.pack('<H', machine) + b'\x00' * 16
    return bytes(dos) + pe


def _write_crt_dir(base, version_dir, dll_specs):
    crt = base / 'VC' / 'Redist' / 'MSVC' / version_dir / 'x64' / 'Microsoft.VC143.CRT'
    crt.mkdir(parents=True, exist_ok=True)
    versions = {}
    for name, (machine, ver) in dll_specs.items():
        path = crt / name
        path.write_bytes(_synthetic_pe(machine))
        versions[path] = ver
    return crt, versions


def _default_dll_specs(ver=(14, 44, 35211, 0), machine=0x8664):
    return {
        'msvcp140.dll': (machine, ver),
        'msvcp140_1.dll': (machine, ver),
        'msvcp140_2.dll': (machine, ver),
        'vcruntime140.dll': (machine, ver),
        'vcruntime140_1.dll': (machine, ver),
    }


def test_select_msvc_redist_highest_valid_and_rejections(tmp_path):
    mod = _load_select_msvc()

    vs_old = tmp_path / 'vs_old'
    vs_bad_extra = tmp_path / 'vs_bad_extra'
    vs_x86 = tmp_path / 'vs_x86'
    vs_missing = tmp_path / 'vs_missing'
    vs_new = tmp_path / 'vs_new'

    all_versions = {}
    _, v = _write_crt_dir(vs_old, '14.40.33807', _default_dll_specs((14, 40, 33807, 0)))
    all_versions.update(v)
    bad_extra_specs = _default_dll_specs((14, 45, 0, 0))
    bad_extra_specs['msvcp140_atomic_wait.dll'] = (0x8664, (14, 39, 0, 0))
    _, v = _write_crt_dir(vs_bad_extra, '14.45.00000', bad_extra_specs)
    all_versions.update(v)
    _, v = _write_crt_dir(vs_x86, '14.46.00000', _default_dll_specs((14, 46, 0, 0), machine=0x014C))
    all_versions.update(v)
    missing_specs = _default_dll_specs((14, 47, 0, 0))
    del missing_specs['vcruntime140_1.dll']
    _, v = _write_crt_dir(vs_missing, '14.47.00000', missing_specs)
    all_versions.update(v)
    good_specs = _default_dll_specs((14, 44, 35211, 0))
    good_specs['concrt140.dll'] = (0x8664, (14, 44, 35211, 0))
    expected_crt, v = _write_crt_dir(vs_new, '14.44.35211', good_specs)
    all_versions.update(v)

    selected, dlls = mod.select_msvc_redist(
        install_paths=[vs_old, vs_bad_extra, vs_x86, vs_missing, vs_new],
        version_reader=lambda p: all_versions.get(p),
    )
    assert selected == expected_crt
    assert 'concrt140.dll' in dlls
    assert 'msvcp140.dll' in dlls

    # Missing vswhere.exe must fail closed with no System32 fallback.
    with pytest.raises(mod.MsvcRedistError, match='no System32 fallback'):
        mod.select_msvc_redist(vswhere_path=tmp_path / 'missing-vswhere.exe')

    # Only invalid directories -> fail closed.
    with pytest.raises(mod.MsvcRedistError):
        mod.select_msvc_redist(
            install_paths=[vs_bad_extra, vs_x86, vs_missing],
            version_reader=lambda p: all_versions.get(p),
        )

    # Ancestor symlink/reparse point above install/CRT must fail closed.
    import os as _os
    import types as _types
    real_lstat = _os.lstat
    ancestor_target = tmp_path

    def fake_ancestor_lstat(path):
        st = real_lstat(path)
        if Path(path) == ancestor_target:
            return _types.SimpleNamespace(st_file_attributes=0x400)
        return st

    old_lstat = _os.lstat
    _os.lstat = fake_ancestor_lstat
    try:
        with pytest.raises(mod.MsvcRedistError, match='symlink/reparse point'):
            mod.select_msvc_redist(
                install_paths=[vs_new],
                version_reader=lambda p: all_versions.get(p),
            )
    finally:
        _os.lstat = old_lstat


def test_select_msvc_redist_non_destructive_and_source_hashes(tmp_path, monkeypatch):
    import json

    mod = _load_select_msvc()
    vs_root = tmp_path / 'vs'
    crt, all_versions = _write_crt_dir(vs_root, '14.44.35211', _default_dll_specs((14, 44, 35211, 0)))

    # Removed destructive Qt cleanup API and CLI flags must stay absent.
    assert not hasattr(mod, 'clean_pyqt5_msvc_dlls')
    assert not hasattr(mod, '_default_pyqt5_qt_bin')
    with pytest.raises(SystemExit):
        mod.main(['--clean-pyqt5'])

    # Case-colliding matching DLLs (simulated case-distinct directory listing) must fail closed.
    real_iterdir = Path.iterdir
    dup_dir = tmp_path / 'dup_crt'
    dup_dir.mkdir()
    p_lower = dup_dir / 'msvcp140.dll'
    p_upper = dup_dir / 'MSVCP140.DLL'
    p_lower.write_bytes(_synthetic_pe(0x8664))
    fake_entries = [p_lower, p_upper]
    monkeypatch.setattr(Path, 'iterdir', lambda self: iter(fake_entries) if self == dup_dir else real_iterdir(self))
    real_is_file = Path.is_file
    monkeypatch.setattr(Path, 'is_file', lambda self: True if self == p_upper else real_is_file(self))
    with pytest.raises(mod.MsvcRedistError, match='case-colliding'):
        mod.validate_redist_dir(dup_dir, version_reader=lambda _p: (14, 44, 0, 0))
    monkeypatch.setattr(Path, 'iterdir', real_iterdir)
    monkeypatch.setattr(Path, 'is_file', real_is_file)

    # Extra validated DLL is included in LABELIMG_MSVC_SOURCE_HASHES without touching any wheel dir.
    (crt / 'msvcp140_atomic_wait.dll').write_bytes(_synthetic_pe(0x8664))
    all_versions[crt / 'msvcp140_atomic_wait.dll'] = (14, 44, 35211, 0)

    vswhere = tmp_path / 'vswhere.exe'
    vswhere.write_bytes(b'stub')
    monkeypatch.setattr(mod, 'read_windows_file_version', lambda p: all_versions.get(p))
    monkeypatch.setattr(
        subprocess,
        'run',
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, stdout=str(vs_root) + '\n', stderr=''),
    )

    gh_env = tmp_path / 'github_env'
    gh_path = tmp_path / 'github_path'
    rc = mod.main([
        '--vswhere', str(vswhere),
        '--github-env', str(gh_env),
        '--github-path', str(gh_path),
    ])
    assert rc == 0
    env_lines = dict(line.split('=', 1) for line in gh_env.read_text(encoding='utf-8').splitlines())
    assert env_lines['LABELIMG_MSVC_REDIST_DIR'] == str(crt)
    assert 'vcruntime140_1.dll' in env_lines['LABELIMG_MSVC_REQUIRED_DLLS'].split(',')
    hashes = json.loads(env_lines['LABELIMG_MSVC_SOURCE_HASHES'])
    assert hashes['msvcp140.dll'] == mod.sha256_file(crt / 'msvcp140.dll')
    assert hashes['msvcp140_atomic_wait.dll'] == mod.sha256_file(crt / 'msvcp140_atomic_wait.dll')
    assert gh_path.read_text(encoding='utf-8').strip() == str(crt)


def _load_spec_policy():
    spec_path = REPO_ROOT / 'labelImg.spec'
    source = spec_path.read_text(encoding='utf-8')
    tree = ast.parse(source, filename=str(spec_path))
    wanted_names = {
        '_EXCLUDED_QT_PLUGINS', '_EXCLUDED_WIN_QT_DLLS', '_filter_unused_qt_plugins',
        '_SELECT_MSVC_PATH', '_SELECT_MSVC_SPEC', '_select_msvc',
        '_MSVC_RUNTIME_RE', '_CORE_MSVC_DLLS', '_PE_MACHINE_AMD64', '_QT_BINS',
        '_basename', '_is_msvc_runtime', '_is_symlink_or_reparse',
        '_has_symlink_or_reparse_ancestor', '_pe_machine',
        '_file_version', '_apply_msvc_runtime_policy',
    }
    ns = {'os': __import__('os'), 'SPECPATH': str(REPO_ROOT), '_importlib_util': importlib.util}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted_names:
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(spec_path), 'exec'), ns)
        elif isinstance(node, ast.Assign):
            targets = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if targets & wanted_names:
                exec(compile(ast.Module(body=[node], type_ignores=[]), str(spec_path), 'exec'), ns)
        elif (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and node.value.func.attr == 'exec_module'
        ):
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(spec_path), 'exec'), ns)
    return source, ns


def test_labelimg_spec_upx_and_msvc_policy(tmp_path):
    source, ns = _load_spec_policy()
    assert 'upx=False' in source
    assert 'upx=True' not in source
    assert 'exclude_binaries=True' in source
    assert "contents_directory='_internal'" in source
    assert 'COLLECT(' in source
    assert 'strip=False' in source
    # Confirm shared matcher implementation comes directly from tools/select_msvc_redist.py.
    select_mod = _load_select_msvc()
    assert ns['_MSVC_RUNTIME_RE'].pattern == select_mod.MSVC_RUNTIME_RE.pattern
    assert ns['_CORE_MSVC_DLLS'] == select_mod.CORE_MSVC_DLLS
    assert select_mod.is_unmangled_msvc_runtime('vccorlib140.dll') is True
    assert ns['_is_msvc_runtime']('vccorlib140.dll') is True
    assert select_mod.is_unmangled_msvc_runtime('msvcp140-0123456789abcdef0123456789abcdef.dll') is False

    apply_policy = ns['_apply_msvc_runtime_policy']
    # Explicitly empty/whitespace LABELIMG_MSVC_REDIST_DIR must fail closed.
    for empty_pin in ('', '   '):
        with pytest.raises(SystemExit, match='empty/whitespace'):
            apply_policy([], is_windows=True, has_onnxruntime=False, pinned_dir=empty_pin)
    # LABELIMG_MSVC_REQUIRED_DLLS without LABELIMG_MSVC_REDIST_DIR must fail closed.
    with pytest.raises(SystemExit, match='without LABELIMG_MSVC_REDIST_DIR'):
        apply_policy([], is_windows=True, has_onnxruntime=False, pinned_dir=None, env_required_csv='msvcp140.dll')
    pinned = tmp_path / 'pinned'
    pinned.mkdir()
    versions = {}
    for name in ('msvcp140.dll', 'msvcp140_1.dll', 'msvcp140_2.dll', 'vcruntime140.dll', 'vcruntime140_1.dll', 'concrt140.dll'):
        p = pinned / name
        p.write_bytes(_synthetic_pe(0x8664))
        versions[str(p)] = (14, 44)

    numpy_mangled = tmp_path / 'msvcp140-0123456789abcdef0123456789abcdef.dll'
    numpy_mangled.write_bytes(_synthetic_pe(0x8664))
    binaries = [
        ('msvcp140.dll', str(tmp_path / 'python_msvcp140.dll'), 'BINARY'),
        ('PySide6\\msvcp140.dll', str(tmp_path / 'pyside6_msvcp140.dll'), 'BINARY'),
        ('shiboken6\\vcruntime140.dll', str(tmp_path / 'shiboken6_vcruntime140.dll'), 'BINARY'),
        ('numpy.libs/msvcp140-0123456789abcdef0123456789abcdef.dll', str(numpy_mangled), 'BINARY'),
    ]

    # Pinned CI build strips competing unmangled copies from Python, PySide6/,
    # and shiboken6/, preserves delvewheel-mangled numpy DLL, and injects
    # validated copies exclusively at bundle root.
    result = apply_policy(
        binaries,
        is_windows=True,
        has_onnxruntime=True,
        pinned_dir=str(pinned),
        env_required_csv='concrt140.dll',
        file_version_fn=lambda p: versions.get(p),
    )
    out_map = {name: src for name, src, _ in result}
    assert 'numpy.libs/msvcp140-0123456789abcdef0123456789abcdef.dll' in out_map
    assert out_map['concrt140.dll'] == str(pinned / 'concrt140.dll')
    assert out_map['msvcp140.dll'] == str(pinned / 'msvcp140.dll')
    assert out_map['vcruntime140.dll'] == str(pinned / 'vcruntime140.dll')
    assert 'PySide6\\msvcp140.dll' not in out_map
    assert 'shiboken6\\vcruntime140.dll' not in out_map

    # Verify unused Qt plugin and Windows Qt6Network.dll filter.
    filter_fn = ns['_filter_unused_qt_plugins']
    raw_qt = [
        ('PySide6/plugins/imageformats/qpdf.dll', 'x', 'BINARY'),
        ('PySide6/Qt/plugins/imageformats/libqpdf.so', 'x', 'BINARY'),
        ('PySide6/plugins/platforminputcontexts/qtvirtualkeyboardplugin.dll', 'x', 'BINARY'),
        ('PySide6/plugins/generic/qtuiotouchplugin.dll', 'x', 'BINARY'),
        ('PySide6/plugins/tls/qopensslbackend.dll', 'x', 'BINARY'),
        ('PySide6/Qt/plugins/tls/libqopensslbackend.so', 'x', 'BINARY'),
        ('PySide6/plugins/tls/qcertonlybackend.dll', 'x', 'BINARY'),
        ('PySide6/Qt/plugins/tls/libqcertonlybackend.so', 'x', 'BINARY'),
        ('PySide6/plugins/tls/qschannelbackend.dll', 'x', 'BINARY'),
        ('PySide6/Qt/plugins/tls/libqschannelbackend.so', 'x', 'BINARY'),
        ('PySide6/plugins/networkinformation/qnetworklistmanager.dll', 'x', 'BINARY'),
        ('PySide6/Qt/plugins/networkinformation/libqnetworklistmanager.so', 'x', 'BINARY'),
        ('PySide6/Qt6Network.dll', 'x', 'BINARY'),
        ('PySide6/plugins/imageformats/qjpeg.dll', 'x', 'BINARY'),
        ('PySide6/Qt6Core.dll', 'x', 'BINARY'),
    ]
    win_filtered = [e[0] for e in filter_fn(raw_qt, is_windows=True)]
    assert win_filtered == ['PySide6/plugins/imageformats/qjpeg.dll', 'PySide6/Qt6Core.dll']
    lin_filtered = [e[0] for e in filter_fn(raw_qt, is_windows=False)]
    assert 'PySide6/Qt6Network.dll' in lin_filtered
    for excluded_lin in (
        'PySide6/Qt/plugins/imageformats/libqpdf.so',
        'PySide6/Qt/plugins/tls/libqopensslbackend.so',
        'PySide6/Qt/plugins/tls/libqcertonlybackend.so',
        'PySide6/Qt/plugins/tls/libqschannelbackend.so',
        'PySide6/Qt/plugins/networkinformation/libqnetworklistmanager.so',
        'PySide6/plugins/tls/qopensslbackend.dll',
        'PySide6/plugins/networkinformation/qnetworklistmanager.dll',
    ):
        assert excluded_lin not in lin_filtered
    assert 'PySide6.support.deprecated' in source
    assert "excludes += ['PySide6.QtNetwork']" in source
    spec_tree = ast.parse(source, filename=str(REPO_ROOT / 'labelImg.spec'))
    qt_net_idx = None
    analysis_idx = None
    for idx, stmt in enumerate(spec_tree.body):
        if (
            isinstance(stmt, ast.AugAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id == 'excludes'
            and isinstance(stmt.op, ast.Add)
            and isinstance(stmt.value, ast.List)
            and [getattr(elt, 'value', None) for elt in stmt.value.elts] == ['PySide6.QtNetwork']
        ):
            qt_net_idx = idx
        if (
            isinstance(stmt, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == 'a' for t in stmt.targets)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Name)
            and stmt.value.func.id == 'Analysis'
        ):
            analysis_idx = idx
    assert qt_net_idx is not None and analysis_idx is not None and qt_net_idx < analysis_idx

    # Pinned CI build fails closed if env_required_csv names a malformed, path-containing, or empty entry.
    for bad_csv in ('../evil.dll', '../msvcp140.dll', 'sub\\vcruntime140.dll', 'msvcp140.dll,,vcruntime140.dll', 'msvcp140.dll,'):
        with pytest.raises(SystemExit, match='invalid LABELIMG_MSVC_REQUIRED_DLLS'):
            apply_policy(
                binaries,
                is_windows=True,
                has_onnxruntime=True,
                pinned_dir=str(pinned),
                env_required_csv=bad_csv,
                file_version_fn=lambda p: versions.get(p),
            )

    # Pinned CI build fails closed on a Windows reparse-point pinned_dir (simulated st_file_attributes).
    import os as _os
    import types as _types
    real_lstat = _os.lstat

    def fake_lstat(path):
        st = real_lstat(path)
        if str(path) == str(pinned):
            return _types.SimpleNamespace(st_file_attributes=0x400)
        return st

    old_lstat = _os.lstat
    _os.lstat = fake_lstat
    try:
        with pytest.raises(SystemExit, match='symlink/reparse point'):
            apply_policy(
                binaries,
                is_windows=True,
                has_onnxruntime=True,
                pinned_dir=str(pinned),
                file_version_fn=lambda p: versions.get(p),
            )
    finally:
        _os.lstat = old_lstat

    # Ancestor above pinned_dir that is a reparse point must also fail closed.
    ancestor_pin = pinned.parent

    def fake_ancestor_lstat(path):
        st = real_lstat(path)
        if str(path) == str(ancestor_pin):
            return _types.SimpleNamespace(st_file_attributes=0x400)
        return st

    _os.lstat = fake_ancestor_lstat
    try:
        with pytest.raises(SystemExit, match='symlink/reparse point'):
            apply_policy(
                binaries,
                is_windows=True,
                has_onnxruntime=True,
                pinned_dir=str(pinned),
                file_version_fn=lambda p: versions.get(p),
            )
    finally:
        _os.lstat = old_lstat

    # Pinned CI build fails closed if env_required_csv names a DLL missing from pinned_dir.
    with pytest.raises(SystemExit, match='msvcp140_atomic_wait.dll'):
        apply_policy(
            binaries,
            is_windows=True,
            has_onnxruntime=True,
            pinned_dir=str(pinned),
            env_required_csv='msvcp140_atomic_wait.dll',
            file_version_fn=lambda p: versions.get(p),
        )

    # Local build: non-x64 must fail even for non-AI builds.
    bad_x86 = tmp_path / 'x86_vcruntime140.dll'
    bad_x86.write_bytes(_synthetic_pe(0x014C))
    with pytest.raises(SystemExit, match='not PE x64'):
        apply_policy(
            [('vcruntime140.dll', str(bad_x86), 'BINARY')],
            is_windows=True,
            has_onnxruntime=False,
        )

    # Local non-AI build permits 14.26 x64.
    old_x64 = tmp_path / 'old_vcruntime140.dll'
    old_x64.write_bytes(_synthetic_pe(0x8664))
    kept_non_ai = apply_policy(
        [('vcruntime140.dll', str(old_x64), 'BINARY')],
        is_windows=True,
        has_onnxruntime=False,
        file_version_fn=lambda _p: (14, 26),
    )
    assert len(kept_non_ai) == 1

    # Local AI build rejects < 14.40 and rejects missing msvcp140.dll / vcruntime140.dll.
    with pytest.raises(SystemExit, match='>= 14.40'):
        apply_policy(
            [('vcruntime140.dll', str(old_x64), 'BINARY')],
            is_windows=True,
            has_onnxruntime=True,
            file_version_fn=lambda _p: (14, 26),
        )
    with pytest.raises(SystemExit, match='missing required MSVC runtime'):
        apply_policy(
            [('msvcp140.dll', str(pinned / 'msvcp140.dll'), 'BINARY')],
            is_windows=True,
            has_onnxruntime=True,
            file_version_fn=lambda _p: (14, 44),
        )


def _extract_release_provenance_helpers():
    rel_text = (REPO_ROOT / '.github' / 'workflows' / 'release.yml').read_text(encoding='utf-8')
    marker = '      - name: Inventory the final onedir bundle and collect licences\n'
    block = rel_text.split(marker, 1)[1].split("          '@ | python -", 1)[0]
    py_src = '\n'.join(line[10:] for line in block.split("        run: |\n          @'\n", 1)[1].splitlines())
    ns = {
        're': __import__('re'),
        'subprocess': __import__('subprocess'),
        'json': __import__('json'),
        'os': __import__('os'),
        'sys': __import__('sys'),
        'io': __import__('io'),
        'hashlib': __import__('hashlib'),
        'importlib': __import__('importlib.util'),
        'marshal': __import__('marshal'),
        'posixpath': __import__('posixpath'),
        'csv': __import__('csv'),
        'stat': __import__('stat'),
        'struct': __import__('struct'),
        'types': __import__('types'),
        'zlib': __import__('zlib'),
        'Path': Path,
        'ZipFile': __import__('zipfile').ZipFile,
        'BadZipFile': __import__('zipfile').BadZipFile,
        'metadata': __import__('importlib.metadata', fromlist=['metadata']),
    }
    tree = ast.parse(py_src)
    wanted = {
        'SHA40_RE', 'SHA64_RE', 'RELEASE_TAG_RE', 'EXPECTED_OPENGL32SW_SHA256',
        'CORE_MSVC_DLLS', 'resolve_release_ref', 'expand_and_validate_urls',
        'module_path', '_module_from_path', 'pe_details', '_raise_walk_error',
        '_is_symlink_or_reparse_stat', '_normalize_zip_member_path',
        '_inspect_base_library_zip', '_read_raw_carchive_toc', 'inventory_with_sources',
        'mesa_static_components', 'qt_static_components',
        'verify_msvc_source_hashes', 'collect_module_owners',
    }
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            exec(compile(ast.Module(body=[node], type_ignores=[]), 'release.yml', 'exec'), ns)
        elif isinstance(node, ast.Assign):
            targets = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if targets & wanted:
                exec(compile(ast.Module(body=[node], type_ignores=[]), 'release.yml', 'exec'), ns)
    return rel_text, ns


def test_release_workflow_provenance_and_finalization_gate():
    rel_text, ns = _extract_release_provenance_helpers()
    assert 'tools/select_msvc_redist.py' in rel_text
    assert 'tools/finalize_icon_and_cleanup.py' in rel_text
    assert 'python tools/finalize_icon_and_cleanup.py --check' in rel_text
    assert '$global:LASTEXITCODE = 0' not in rel_text
    assert 'non-tag builds continue' not in rel_text
    gate_marker = '      - name: Check icon and dormant-notice finalization\n'
    assert gate_marker in rel_text
    gate_block = rel_text.split(gate_marker, 1)[1].split('\n      - name:', 1)[0]
    gate_lines = [line.strip() for line in gate_block.splitlines() if line.strip()]
    assert gate_lines == [
        'shell: pwsh',
        'run: python tools/finalize_icon_and_cleanup.py --check',
    ], f'Unexpected finalization gate step lines: {gate_lines!r}'
    assert not any(line.startswith('if:') for line in gate_lines)
    assert not any(line.startswith('continue-on-error:') for line in gate_lines)
    assert 'if (' not in gate_block
    assert 'System32\\msvcp140.dll' not in rel_text
    sign_marker = '      - name: Sign the exe (optional Authenticode)\n'
    assert sign_marker in rel_text
    sign_block = rel_text.split(sign_marker, 1)[1].split('\n      - name:', 1)[0]
    assert 'IsNullOrEmpty($env:WINDOWS_SIGNING_CERT_PFX_BASE64)' in sign_block
    assert 'IsNullOrEmpty($env:WINDOWS_SIGNING_CERT_PASSWORD)' in sign_block
    assert 'WINDOWS_SIGNING_CERT_PFX_BASE64 must not be whitespace-only.' in sign_block
    assert 'IsNullOrWhiteSpace($env:WINDOWS_SIGNING_CERT_PFX_BASE64)' in sign_block
    assert 'WINDOWS_SIGNING_TIMESTAMP_URL must not be whitespace-only.' in sign_block

    head = 'a' * 40
    other = 'b' * 40
    resolve_ref = ns['resolve_release_ref']
    expand_urls = ns['expand_and_validate_urls']

    # Valid tag matching HEAD^{commit} returns the tag.
    assert resolve_ref('refs/tags/v1.8.6-fork.10', head, head, lambda _ref: head) == ('v1.8.6-fork.10', head)

    # Tag resolving to another commit fails closed.
    with pytest.raises(ValueError, match='resolves to'):
        resolve_ref('refs/tags/v1.8.6-fork.10', head, head, lambda _ref: other)

    # Version-looking branch resolves to HEAD commit SHA, never branch name.
    assert resolve_ref('refs/heads/v1.8.6-fork.11', head, head, lambda _ref: other) == (head, head)

    # GITHUB_SHA mismatch or bad/missing SHA fails closed.
    with pytest.raises(ValueError, match='does not match'):
        resolve_ref('refs/heads/master', other, head, lambda _ref: head)
    with pytest.raises(ValueError, match='Invalid GITHUB_SHA'):
        resolve_ref('refs/heads/master', '', head, lambda _ref: head)

    # Real manifest expands cleanly against resolved tag and SHA.
    manifest = REPO_ROOT / 'requirements' / 'release-windows-py312-licenses.tsv'
    with manifest.open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader((line for line in handle if not line.startswith('#')), delimiter='\t'))
    expanded = expand_urls(rows, 'v1.8.6-fork.10')
    labelimg_row = next(r for r in expanded if r['component'] == 'labelImg')
    assert labelimg_row['upstream_license_url'] == 'https://github.com/youngunghan/labelImg/blob/v1.8.6-fork.10/LICENSE'
    assert labelimg_row['corresponding_source_url'] == 'https://github.com/youngunghan/labelImg/tree/v1.8.6-fork.10'

    # Negative URL validation cases.
    with pytest.raises(ValueError, match='unexpanded template'):
        expand_urls([{'component': 'x', 'upstream_license_url': 'https://e/{other}', 'corresponding_source_url': ''}], head)
    with pytest.raises(ValueError, match='https://'):
        expand_urls([{'component': 'x', 'upstream_license_url': 'http://insecure.example', 'corresponding_source_url': ''}], head)
    with pytest.raises(ValueError, match='must equal'):
        expand_urls([{'component': 'labelImg', 'upstream_license_url': f'https://github.com/youngunghan/labelImg/blob/master/{head}', 'corresponding_source_url': ''}], head)
    with pytest.raises(ValueError, match='must equal'):
        expand_urls([{'component': 'labelImg', 'upstream_license_url': f'https://github.com/youngunghan/labelImg/blob/{head}/LICENSE?spoof=1', 'corresponding_source_url': ''}], head)
    for empty_val in ('', '   ', ';;'):
        with pytest.raises(ValueError, match='must equal'):
            expand_urls([{'component': 'labelImg', 'upstream_license_url': empty_val, 'corresponding_source_url': f'https://github.com/youngunghan/labelImg/tree/{head}'}], head)
        with pytest.raises(ValueError, match='must equal'):
            expand_urls([{'component': 'labelImg', 'upstream_license_url': f'https://github.com/youngunghan/labelImg/blob/{head}/LICENSE', 'corresponding_source_url': empty_val}], head)


def _load_collect_linux_notices():
    path = REPO_ROOT / 'tools' / 'collect_linux_notices.py'
    spec = importlib.util.spec_from_file_location('tool_collect_linux_notices', path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_collect_linux_notices_zip_and_fail_closed(tmp_path):
    import json
    import sys
    from zipfile import ZipFile

    mod = _load_collect_linux_notices()
    head = 'c' * 40
    other = 'd' * 40

    assert mod.resolve_release_ref('refs/tags/v1.8.6-fork.13', head, head, lambda _r: head) == ('v1.8.6-fork.13', head)
    assert mod.resolve_release_ref('refs/heads/feat/phase3-i18n-linux-attest', head, head, lambda _r: head) == (head, head)
    with pytest.raises(mod.LinuxNoticeError, match='resolves to'):
        mod.resolve_release_ref('refs/tags/v1.8.6-fork.13', head, head, lambda _r: other)
    for bad_ref in ('', '   ', 'master', 'refs/heads/bad..name', 'refs/heads/trailing/'):
        with pytest.raises(mod.LinuxNoticeError):
            mod.resolve_release_ref(bad_ref, head, head, lambda _r: head)
    with pytest.raises(mod.LinuxNoticeError, match='Invalid GITHUB_SHA'):
        mod.resolve_release_ref('refs/heads/master', '', head, lambda _r: head)

    repo_root = tmp_path / 'repo'
    repo_root.mkdir()
    (repo_root / 'THIRD_PARTY_NOTICES.md').write_text('notices\n', encoding='utf-8')
    (repo_root / 'LICENSE').write_text('MIT\n', encoding='utf-8')
    fallback_py = repo_root / 'third_party_licenses' / 'cpython-license-rst-3.12.10'
    fallback_py.mkdir(parents=True)
    (fallback_py / 'license.rst').write_text('PSF\nSipHash24\nCopyright (c) 2008-2020 Stefan Krah\n', encoding='utf-8')

    req_file = tmp_path / 'reqs.txt'
    req_file.write_text('demo-pkg==1.0.0\naltgraph==0.17.5\n', encoding='utf-8')
    binary = tmp_path / 'labelImg'
    binary.write_bytes(b'ELF_DUMMY')

    pkg_dir = tmp_path / 'site'
    lic = pkg_dir / 'demo_pkg-1.0.0.dist-info' / 'LICENSE'
    lic.parent.mkdir(parents=True)
    lic.write_text('Demo MIT\n', encoding='utf-8')
    wheel_so = pkg_dir / 'demo_pkg' / 'mod.so'
    wheel_so.parent.mkdir(parents=True)
    wheel_so.write_bytes(b'WHEEL_MOD_SO')
    wheel_helper = pkg_dir / 'demo_pkg' / 'helper-bin'
    wheel_helper.write_bytes(b'WHEEL_HELPER_BIN')
    py_lib_dir = tmp_path / 'pylib'
    py_lib_dir.mkdir()
    libpython_name = f'libpython{sys.version_info.major}.{sys.version_info.minor}.so.1.0'
    libpython_so = py_lib_dir / libpython_name
    libpython_so.write_bytes(b'CPYTHON_SO')
    sys_copy = tmp_path / 'usr' / 'share' / 'doc' / 'libstdc++6' / 'copyright'
    sys_copy.parent.mkdir(parents=True)
    sys_copy.write_text('GPL3 with GCC Runtime Exception\n', encoding='utf-8')

    valid_hashes = {
        'demo_pkg/mod.so': mod.sha256_file(wheel_so),
        'demo_pkg/helper-bin': mod.sha256_file(wheel_helper),
        'libstdc++.so.6': 'a' * 64,
        libpython_name: mod.sha256_file(libpython_so),
    }

    class _FakePath:
        def __init__(self, rel):
            self._rel = rel

        def as_posix(self):
            return self._rel

    class _FakeDist:
        version = '1.0.0'
        files = [
            _FakePath('demo_pkg-1.0.0.dist-info/LICENSE'),
            _FakePath('demo_pkg/mod.so'),
            _FakePath('demo_pkg/helper-bin'),
            _FakePath('demo_pkg/sub.py'),
        ]

        def locate_file(self, entry):
            return pkg_dir / entry.as_posix()

    # Runtime dist module (demo_pkg.sub) and stdlib (json) are allowed.
    out_zip = tmp_path / 'out.zip'
    payload = mod.collect_linux_notices(
        binary_path=binary,
        output_zip=out_zip,
        requirements_path=req_file,
        repo_root=repo_root,
        release_ref='v1.8.6-fork.13',
        git_commit=head,
        archive_reader=lambda _p: (
            ['demo_pkg/helper-bin', 'demo_pkg/mod.so', 'libstdc++.so.6', libpython_name],
            ['json', 'demo_pkg.sub'],
            valid_hashes,
        ),
        dpkg_lookup=lambda m, _sha=None: sys_copy if m == 'libstdc++.so.6' else None,
        dist_lookup=lambda _name: _FakeDist(),
        libpython_dirs=(str(py_lib_dir),),
    )
    assert payload['platform'] == 'linux-x86_64'
    assert payload['release_ref'] == 'v1.8.6-fork.13'
    assert payload['build_only_pins'] == {'altgraph': '0.17.5'}
    with ZipFile(out_zip) as zf:
        names = set(zf.namelist())
        assert 'THIRD_PARTY_NOTICES.md' in names
        assert 'index.json' in names
        assert 'licenses/demo-pkg/demo_pkg-1.0.0.dist-info/LICENSE' in names
        assert 'licenses/system/libstdc++6/copyright' in names
        idx = json.loads(zf.read('index.json').decode('utf-8'))
        assert idx['git_commit'] == head

    # Mismatched wheel .so hash must NOT bypass dpkg lookup (fails closed).
    with pytest.raises(mod.LinuxNoticeError, match='unmapped bundled binary'):
        mod.collect_linux_notices(
            binary_path=binary,
            output_zip=tmp_path / 'bad_wheel_sha.zip',
            requirements_path=req_file,
            repo_root=repo_root,
            release_ref=head,
            git_commit=head,
            archive_reader=lambda _p: (['demo_pkg/mod.so'], [], {'demo_pkg/mod.so': 'b' * 64}),
            dpkg_lookup=lambda _m, _sha=None: None,
            dist_lookup=lambda _name: _FakeDist(),
            libpython_dirs=(str(py_lib_dir),),
        )

    # Unmapped system .so must fail closed.
    with pytest.raises(mod.LinuxNoticeError, match='unmapped bundled binary'):
        mod.collect_linux_notices(
            binary_path=binary,
            output_zip=tmp_path / 'bad.zip',
            requirements_path=req_file,
            repo_root=repo_root,
            release_ref=head,
            git_commit=head,
            archive_reader=lambda _p: (['libunknown.so.1'], [], {'libunknown.so.1': 'c' * 64}),
            dpkg_lookup=lambda _m, _sha=None: None,
            dist_lookup=lambda _name: _FakeDist(),
            libpython_dirs=(str(py_lib_dir),),
        )

    # Runtime dist with zero licence files must fail closed.
    class _NoLicenceDist:
        version = '1.0.0'
        files = []

        def locate_file(self, entry):
            return pkg_dir / entry.as_posix()

    with pytest.raises(mod.LinuxNoticeError, match='no licence/notice file collected'):
        mod.collect_linux_notices(
            binary_path=binary,
            output_zip=tmp_path / 'bad2.zip',
            requirements_path=req_file,
            repo_root=repo_root,
            release_ref=head,
            git_commit=head,
            archive_reader=lambda _p: (['demo_pkg/mod.so'], [], {'demo_pkg/mod.so': valid_hashes['demo_pkg/mod.so']}),
            dpkg_lookup=lambda _m, _sha=None: None,
            dist_lookup=lambda _name: _NoLicenceDist(),
            libpython_dirs=(str(py_lib_dir),),
        )

    # Empty archive binary inventory must fail closed.
    with pytest.raises(mod.LinuxNoticeError, match='archive binary inventory is empty'):
        mod.collect_linux_notices(
            binary_path=binary,
            output_zip=tmp_path / 'bad_empty.zip',
            requirements_path=req_file,
            repo_root=repo_root,
            release_ref=head,
            git_commit=head,
            archive_reader=lambda _p: ([], [], {}),
            dpkg_lookup=lambda _m, _sha=None: None,
            dist_lookup=lambda _name: _FakeDist(),
            libpython_dirs=(str(py_lib_dir),),
        )

    # Nested libpython under an unrelated directory must NOT bypass dpkg lookup.
    with pytest.raises(mod.LinuxNoticeError, match='unmapped bundled binary'):
        mod.collect_linux_notices(
            binary_path=binary,
            output_zip=tmp_path / 'bad_nested_py.zip',
            requirements_path=req_file,
            repo_root=repo_root,
            release_ref=head,
            git_commit=head,
            archive_reader=lambda _p: ([f'nested/{libpython_name}'], [], {f'nested/{libpython_name}': valid_hashes[libpython_name]}),
            dpkg_lookup=lambda _m, _sha=None: None,
            dist_lookup=lambda _name: _FakeDist(),
            libpython_dirs=(str(py_lib_dir),),
        )

    # Unmapped shared library under PyQt5/ or lib-dynload/ must NOT bypass dpkg lookup.
    with pytest.raises(mod.LinuxNoticeError, match='unmapped bundled binary'):
        mod.collect_linux_notices(
            binary_path=binary,
            output_zip=tmp_path / 'bad3.zip',
            requirements_path=req_file,
            repo_root=repo_root,
            release_ref=head,
            git_commit=head,
            archive_reader=lambda _p: (['PyQt5/Qt5/lib/libunmapped.so.1'], [], {'PyQt5/Qt5/lib/libunmapped.so.1': 'd' * 64}),
            dpkg_lookup=lambda _m, _sha=None: None,
            dist_lookup=lambda _name: _FakeDist(),
            libpython_dirs=(str(py_lib_dir),),
        )
    with pytest.raises(mod.LinuxNoticeError, match='unmapped bundled binary'):
        mod.collect_linux_notices(
            binary_path=binary,
            output_zip=tmp_path / 'bad4.zip',
            requirements_path=req_file,
            repo_root=repo_root,
            release_ref=head,
            git_commit=head,
            archive_reader=lambda _p: (['lib-dynload/unmapped.so'], [], {'lib-dynload/unmapped.so': 'e' * 64}),
            dpkg_lookup=lambda _m, _sha=None: None,
            dist_lookup=lambda _name: _FakeDist(),
            libpython_dirs=(str(py_lib_dir),),
        )

    # Bundled build-only module (e.g. flatbuffers / google.protobuf) inside PYZ must fail closed.
    for mod_name in ('flatbuffers.builder', 'google.protobuf.message'):
        with pytest.raises(mod.LinuxNoticeError, match='build-only distribution'):
            mod.collect_linux_notices(
                binary_path=binary,
                output_zip=tmp_path / 'bad_pyz.zip',
                requirements_path=req_file,
                repo_root=repo_root,
                release_ref=head,
                git_commit=head,
                archive_reader=lambda _p: (['demo_pkg/mod.so'], [], valid_hashes),
                module_reader=lambda _p, m=mod_name: [m],
                dpkg_lookup=lambda _m, _sha=None: None,
                dist_lookup=lambda _name: _FakeDist(),
                libpython_dirs=(str(py_lib_dir),),
            )

    # Unmapped submodule under an allowed top-level package or stdlib package must fail closed.
    for unmapped_sub in ('demo_pkg.untracked_helper', 'json.untracked_helper'):
        with pytest.raises(mod.LinuxNoticeError, match=f'unmapped bundled Python module: {unmapped_sub}'):
            mod.collect_linux_notices(
                binary_path=binary,
                output_zip=tmp_path / 'bad_unmapped_sub.zip',
                requirements_path=req_file,
                repo_root=repo_root,
                release_ref=head,
                git_commit=head,
                archive_reader=lambda _p, m=unmapped_sub: (['demo_pkg/mod.so'], [m], valid_hashes),
                dpkg_lookup=lambda _m, _sha=None: None,
                dist_lookup=lambda _name: _FakeDist(),
                libpython_dirs=(str(py_lib_dir),),
            )

    # libpython located only in a system lib dir (outside verified sys.base_prefix) must NOT bypass dpkg lookup.
    with pytest.raises(mod.LinuxNoticeError, match='unmapped bundled binary'):
        mod.collect_linux_notices(
            binary_path=binary,
            output_zip=tmp_path / 'bad_sys_libpython.zip',
            requirements_path=req_file,
            repo_root=repo_root,
            release_ref=head,
            git_commit=head,
            archive_reader=lambda _p: ([libpython_name], [], {libpython_name: valid_hashes[libpython_name]}),
            dpkg_lookup=lambda _m, _sha=None: None,
            dist_lookup=lambda _name: _FakeDist(),
            libpython_dirs=(),
        )

    # Unmapped third-party module in PYZ must fail closed (allowlist enforcement).
    with pytest.raises(mod.LinuxNoticeError, match='unmapped bundled Python module: mystery_pkg.helper'):
        mod.collect_linux_notices(
            binary_path=binary,
            output_zip=tmp_path / 'bad_unmapped_mod.zip',
            requirements_path=req_file,
            repo_root=repo_root,
            release_ref=head,
            git_commit=head,
            archive_reader=lambda _p: (['demo_pkg/mod.so'], ['mystery_pkg.helper'], valid_hashes),
            dpkg_lookup=lambda _m, _sha=None: None,
            dist_lookup=lambda _name: _FakeDist(),
            libpython_dirs=(str(py_lib_dir),),
        )

    # Installed distribution version mismatch against pinned requirements must fail closed.
    class _WrongVersionDist(_FakeDist):
        version = '9.9.9'

    with pytest.raises(mod.LinuxNoticeError, match='expected version 1.0.0, found 9.9.9'):
        mod.collect_linux_notices(
            binary_path=binary,
            output_zip=tmp_path / 'bad_ver.zip',
            requirements_path=req_file,
            repo_root=repo_root,
            release_ref=head,
            git_commit=head,
            archive_reader=lambda _p: (['demo_pkg/mod.so'], [], valid_hashes),
            dpkg_lookup=lambda _m, _sha=None: None,
            dist_lookup=lambda _name: _WrongVersionDist(),
            libpython_dirs=(str(py_lib_dir),),
        )

    # dpkg -S owner parser preserves full arch qualifiers and detects multi-owner ambiguity.
    assert mod._parse_dpkg_s_owners(
        'libstdc++6:amd64: /usr/lib/x86_64-linux-gnu/libstdc++.so.6\n'
    ) == {'libstdc++6:amd64'}
    assert mod._parse_dpkg_s_owners(
        'pkg1:amd64, pkg2:amd64: /usr/lib/foo.so\n'
    ) == {'pkg1:amd64', 'pkg2:amd64'}
    assert mod._parse_dpkg_s_owners(
        'libfoo:amd64: /usr/lib/x86_64-linux-gnu/libfoo.so\n'
        'libfoo:i386: /usr/lib/i386-linux-gnu/libfoo.so\n'
    ) == {'libfoo:amd64', 'libfoo:i386'}

    # _default_dpkg_lookup rejects missing files and SHA-256 mismatches (no wildcard fallback).
    fake_lib_dir = tmp_path / 'syslib'
    fake_lib_dir.mkdir()
    fake_so = fake_lib_dir / 'libexample.so.1'
    fake_so.write_bytes(b'ACTUAL_BYTES')
    called = []
    res_missing = mod._default_dpkg_lookup(
        'libmissing.so.1',
        '0' * 64,
        search_dirs=(str(fake_lib_dir),),
        runner=lambda *a, **kw: called.append(a),
    )
    assert res_missing is None and called == []
    res_mismatch = mod._default_dpkg_lookup(
        'libexample.so.1',
        'f' * 64,
        search_dirs=(str(fake_lib_dir),),
        runner=lambda *a, **kw: called.append(a),
    )
    assert res_mismatch is None and called == []

    # _default_dpkg_lookup ignores dpkg -S lines whose reported path does not resolve to the verified file.
    other_so = tmp_path / 'other_libexample.so.1'
    other_so.write_bytes(b'DIFFERENT_FILE')
    real_sha = mod.sha256_file(fake_so)
    res_wrong_owner_path = mod._default_dpkg_lookup(
        'libexample.so.1',
        real_sha,
        search_dirs=(str(fake_lib_dir),),
        runner=lambda *a, **kw: subprocess.CompletedProcess(
            a[0], 0, stdout=f'libfake:amd64: {other_so}\n', stderr='',
        ),
    )
    assert res_wrong_owner_path is None

    # Unmapped non-.so CArchive binary entry must fail closed too.
    with pytest.raises(mod.LinuxNoticeError, match='unmapped bundled binary'):
        mod.collect_linux_notices(
            binary_path=binary,
            output_zip=tmp_path / 'bad_non_so.zip',
            requirements_path=req_file,
            repo_root=repo_root,
            release_ref=head,
            git_commit=head,
            archive_reader=lambda _p: (['custom-helper-bin'], [], {'custom-helper-bin': '2' * 64}),
            dpkg_lookup=lambda _m, _sha=None: None,
            dist_lookup=lambda _name: _FakeDist(),
            libpython_dirs=(str(py_lib_dir),),
        )

    # Nested path under lib-dynload/ must NOT bypass provenance check.
    with pytest.raises(mod.LinuxNoticeError, match='unmapped bundled binary'):
        mod.collect_linux_notices(
            binary_path=binary,
            output_zip=tmp_path / 'bad_nested_dynload.zip',
            requirements_path=req_file,
            repo_root=repo_root,
            release_ref=head,
            git_commit=head,
            archive_reader=lambda _p: (['lib-dynload/sub/unmapped.so'], [], {'lib-dynload/sub/unmapped.so': '3' * 64}),
            dpkg_lookup=lambda _m, _sha=None: None,
            dist_lookup=lambda _name: _FakeDist(),
            libpython_dirs=(str(py_lib_dir),),
        )

    # Leading dot/traversal/absolute archive paths with identical SHA-256 must NOT inherit wheel provenance.
    wheel_sha = valid_hashes['demo_pkg/mod.so']
    with pytest.raises(mod.LinuxNoticeError, match='unmapped bundled binary'):
        mod.collect_linux_notices(
            binary_path=binary,
            output_zip=tmp_path / 'bad_dot_prefix.zip',
            requirements_path=req_file,
            repo_root=repo_root,
            release_ref=head,
            git_commit=head,
            archive_reader=lambda _p: (['.demo_pkg/mod.so'], [], {'.demo_pkg/mod.so': wheel_sha}),
            dpkg_lookup=lambda _m, _sha=None: None,
            dist_lookup=lambda _name: _FakeDist(),
            libpython_dirs=(str(py_lib_dir),),
        )
    for unsafe_member in ('../demo_pkg/mod.so', '/demo_pkg/mod.so'):
        with pytest.raises(mod.LinuxNoticeError, match='unsafe bundled binary path'):
            mod.collect_linux_notices(
                binary_path=binary,
                output_zip=tmp_path / 'bad_unsafe_member.zip',
                requirements_path=req_file,
                repo_root=repo_root,
                release_ref=head,
                git_commit=head,
                archive_reader=lambda _p, m=unsafe_member: ([m], [], {m: wheel_sha}),
                dpkg_lookup=lambda _m, _sha=None: None,
                dist_lookup=lambda _name: _FakeDist(),
                libpython_dirs=(str(py_lib_dir),),
            )

    # Empty THIRD_PARTY_NOTICES.md or LICENSE must fail closed.
    empty_repo = tmp_path / 'empty_repo'
    empty_repo.mkdir()
    (empty_repo / 'THIRD_PARTY_NOTICES.md').write_text('   \n', encoding='utf-8')
    (empty_repo / 'LICENSE').write_text('MIT\n', encoding='utf-8')
    with pytest.raises(mod.LinuxNoticeError, match='Empty THIRD_PARTY_NOTICES.md'):
        mod.collect_linux_notices(
            binary_path=binary,
            output_zip=tmp_path / 'bad_empty_notices.zip',
            requirements_path=req_file,
            repo_root=empty_repo,
            release_ref=head,
            git_commit=head,
            archive_reader=lambda _p: (['demo_pkg/mod.so'], [], valid_hashes),
            dpkg_lookup=lambda _m, _sha=None: None,
            dist_lookup=lambda _name: _FakeDist(),
            libpython_dirs=(str(py_lib_dir),),
        )

    # Empty licence file in dist.files must fail closed.
    empty_lic = pkg_dir / 'demo_pkg-1.0.0.dist-info' / 'NOTICE'
    empty_lic.write_text('  \n\t', encoding='utf-8')

    class _EmptyLicenceDist(_FakeDist):
        files = [
            _FakePath('demo_pkg-1.0.0.dist-info/LICENSE'),
            _FakePath('demo_pkg-1.0.0.dist-info/NOTICE'),
            _FakePath('demo_pkg/mod.so'),
        ]

    with pytest.raises(mod.LinuxNoticeError, match='empty licence/notice file'):
        mod.collect_linux_notices(
            binary_path=binary,
            output_zip=tmp_path / 'bad_empty_lic.zip',
            requirements_path=req_file,
            repo_root=repo_root,
            release_ref=head,
            git_commit=head,
            archive_reader=lambda _p: (['demo_pkg/mod.so'], [], valid_hashes),
            dpkg_lookup=lambda _m, _sha=None: None,
            dist_lookup=lambda _name: _EmptyLicenceDist(),
            libpython_dirs=(str(py_lib_dir),),
        )

    # Missing-on-disk licence entry in dist.files must fail closed.
    class _MissingLicenceEntryDist(_FakeDist):
        files = [
            _FakePath('demo_pkg-1.0.0.dist-info/LICENSE'),
            _FakePath('demo_pkg-1.0.0.dist-info/licenses/MISSING.txt'),
            _FakePath('demo_pkg/mod.so'),
        ]

    with pytest.raises(mod.LinuxNoticeError, match='missing on disk'):
        mod.collect_linux_notices(
            binary_path=binary,
            output_zip=tmp_path / 'bad_missing_lic.zip',
            requirements_path=req_file,
            repo_root=repo_root,
            release_ref=head,
            git_commit=head,
            archive_reader=lambda _p: (['demo_pkg/mod.so'], [], valid_hashes),
            dpkg_lookup=lambda _m, _sha=None: None,
            dist_lookup=lambda _name: _MissingLicenceEntryDist(),
            libpython_dirs=(str(py_lib_dir),),
        )

    # Unreadable licence entry in dist.files (OSError) must fail closed.
    class _UnreadableLicenceDist(_FakeDist):
        def locate_file(self, entry):
            if entry.as_posix().endswith('LICENSE'):
                raise OSError('permission denied')
            return pkg_dir / entry.as_posix()

    with pytest.raises(mod.LinuxNoticeError, match='unreadable licence/notice'):
        mod.collect_linux_notices(
            binary_path=binary,
            output_zip=tmp_path / 'bad_unreadable_lic.zip',
            requirements_path=req_file,
            repo_root=repo_root,
            release_ref=head,
            git_commit=head,
            archive_reader=lambda _p: (['demo_pkg/mod.so'], [], valid_hashes),
            dpkg_lookup=lambda _m, _sha=None: None,
            dist_lookup=lambda _name: _UnreadableLicenceDist(),
            libpython_dirs=(str(py_lib_dir),),
        )

    # Empty dpkg copyright file must fail closed.
    empty_copy = tmp_path / 'usr' / 'share' / 'doc' / 'libempty0' / 'copyright'
    empty_copy.parent.mkdir(parents=True)
    empty_copy.write_text(' \n', encoding='utf-8')
    with pytest.raises(mod.LinuxNoticeError, match='empty dpkg copyright file'):
        mod.collect_linux_notices(
            binary_path=binary,
            output_zip=tmp_path / 'bad_empty_copy.zip',
            requirements_path=req_file,
            repo_root=repo_root,
            release_ref=head,
            git_commit=head,
            archive_reader=lambda _p: (['demo_pkg/mod.so', 'libempty.so.0'], [], {
                'demo_pkg/mod.so': valid_hashes['demo_pkg/mod.so'],
                'libempty.so.0': '1' * 64,
            }),
            dpkg_lookup=lambda m, _sha=None: empty_copy if m == 'libempty.so.0' else None,
            dist_lookup=lambda _name: _FakeDist(),
            libpython_dirs=(str(py_lib_dir),),
        )


def test_build_dist_wheel_smoke_test_runs_real_entrypoint():
    rel_text = (REPO_ROOT / '.github' / 'workflows' / 'release.yml').read_text(encoding='utf-8')
    marker = '  build-dist:\n'
    build_dist = rel_text.split(marker, 1)[1].split('\n  publish:\n', 1)[0]
    assert 'libxcb-cursor0' in rel_text
    assert '--clean-pyqt5' not in rel_text
    assert '$report.image_open -ne \'ok\'' in rel_text
    assert "d['image_open'] == 'ok'" in rel_text
    assert 'Install Qt runtime libraries (Linux)' in build_dist
    assert 'libxcb-cursor0' in build_dist
    assert 'pip install dist/python/*.whl' in build_dist
    assert '--no-deps --no-index dist/python/*.whl' not in build_dist
    assert 'LABELIMG_SELF_TEST: ${{ runner.temp }}/selftest-wheel.json' in build_dist
    assert '"$venv/bin/labelImg"' in build_dist
    assert "d['frozen'] is False" in build_dist


def _make_synthetic_carchive(records=(), options=(), *, pylib_name=b'python312.dll', stub=b'STUB'):
    """Build valid PyInstaller 6 CArchive binary bytes with raw TOC records (duplicates allowed)."""
    toc_fmt = '!IIIIBc'
    toc_len = struct.calcsize(toc_fmt)
    toc_parts = []
    all_records = [(opt, 'o') for opt in options] + list(records)
    for name, tc in all_records:
        raw_name = name if isinstance(name, (bytes, bytearray)) else name.encode('utf-8')
        raw_tc = tc if isinstance(tc, bytes) else tc.encode('ascii')
        name_with_nul = bytes(raw_name) + b'\x00'
        entry_len = ((toc_len + len(name_with_nul) + 15) // 16) * 16
        padded = name_with_nul.ljust(entry_len - toc_len, b'\x00')
        toc_parts.append(struct.pack(toc_fmt, entry_len, 0, 0, 0, 0, raw_tc) + padded)
    toc_data = b''.join(toc_parts)
    cookie_magic = b'MEI\x0c\x0b\x0a\x0b\x0e'
    cookie_fmt = '!8sIIII64s'
    cookie_len = struct.calcsize(cookie_fmt)
    archive_len = len(toc_data) + cookie_len
    cookie = struct.pack(cookie_fmt, cookie_magic, archive_len, 0, len(toc_data), 312, pylib_name)
    return stub + toc_data + cookie


def test_read_carchive_contents_captures_elf_and_so_data_entries(tmp_path, monkeypatch):
    import hashlib
    import sys
    import types

    mod = _load_collect_linux_notices()
    elf_bytes = b'\x7fELFfake-data-executable'
    so_bytes = b'NOT_ELF_SO_STUB'
    txt_bytes = b'cat\ndog\n'

    payloads = {
        'data/hidden-elf': elf_bytes,
        'nested/libfake.so.1': so_bytes,
        'data/predefined_classes.txt': txt_bytes,
    }

    class _FakeCArchiveReader:
        toc = {
            'data/hidden-elf': (0, len(elf_bytes), len(elf_bytes), 0, 'x', 'data/hidden-elf'),
            'nested/libfake.so.1': (0, len(so_bytes), len(so_bytes), 0, 'x', 'nested/libfake.so.1'),
            'data/predefined_classes.txt': (0, len(txt_bytes), len(txt_bytes), 0, 'x', 'data/predefined_classes.txt'),
            'flatbuffers/builder.pyc': (0, 0, 0, 0, 'm', 'flatbuffers/builder.pyc'),
            'mystery_mod.pyc': (0, 0, 0, 0, 'M', 'mystery_mod.pyc'),
        }

        def __init__(self, _path):
            pass

        def extract(self, name):
            return payloads[name]

    fake_readers = types.ModuleType('PyInstaller.archive.readers')
    fake_readers.CArchiveReader = _FakeCArchiveReader
    fake_archive = types.ModuleType('PyInstaller.archive')
    fake_pyinstaller = types.ModuleType('PyInstaller')
    monkeypatch.setitem(sys.modules, 'PyInstaller', fake_pyinstaller)
    monkeypatch.setitem(sys.modules, 'PyInstaller.archive', fake_archive)
    monkeypatch.setitem(sys.modules, 'PyInstaller.archive.readers', fake_readers)

    dummy_bin = tmp_path / 'dummy-bin'
    dummy_bin.write_bytes(_make_synthetic_carchive(
        records=[(name, entry[4]) for name, entry in _FakeCArchiveReader.toc.items()],
    ))
    binaries, modules, hashes = mod.read_carchive_contents(dummy_bin)
    assert binaries == ['data/hidden-elf', 'nested/libfake.so.1']
    assert modules == ['flatbuffers.builder', 'mystery_mod']
    assert hashes == {
        'data/hidden-elf': hashlib.sha256(elf_bytes).hexdigest(),
        'nested/libfake.so.1': hashlib.sha256(so_bytes).hexdigest(),
    }


def test_read_carchive_contents_validates_symlinks(tmp_path, monkeypatch):
    import hashlib
    import sys
    import types

    mod = _load_collect_linux_notices()
    so_bytes = b'\x7fELFreal-shared-lib'

    def _run_with_toc(toc, payloads):
        class _FakeReader:
            def __init__(self, _path):
                self.toc = toc

            def extract(self, name):
                return payloads[name]

        fake_readers = types.ModuleType('PyInstaller.archive.readers')
        fake_readers.CArchiveReader = _FakeReader
        fake_archive = types.ModuleType('PyInstaller.archive')
        fake_pyinstaller = types.ModuleType('PyInstaller')
        monkeypatch.setitem(sys.modules, 'PyInstaller', fake_pyinstaller)
        monkeypatch.setitem(sys.modules, 'PyInstaller.archive', fake_archive)
        monkeypatch.setitem(sys.modules, 'PyInstaller.archive.readers', fake_readers)
        dummy_bin = tmp_path / 'dummy-bin'
        dummy_bin.write_bytes(_make_synthetic_carchive(
            records=[(name, entry[4]) for name, entry in toc.items()],
        ))
        return mod.read_carchive_contents(dummy_bin)

    # Valid in-archive symlink resolves to bundled .so without hashing target path string.
    binaries, _modules, hashes = _run_with_toc(
        {
            'lib/libfoo.so.1': (0, 1, 1, 0, 'b', 'lib/libfoo.so.1'),
            'lib/libfoo.so': (0, 1, 1, 0, 'n', 'lib/libfoo.so'),
        },
        {
            'lib/libfoo.so.1': so_bytes,
            'lib/libfoo.so': b'libfoo.so.1',
        },
    )
    assert binaries == ['lib/libfoo.so.1']
    assert hashes == {'lib/libfoo.so.1': hashlib.sha256(so_bytes).hexdigest()}

    # Dangling symlink fails closed.
    with pytest.raises(mod.LinuxNoticeError, match='dangling archive symlink'):
        _run_with_toc(
            {'lib/libfoo.so': (0, 1, 1, 0, 'n', 'lib/libfoo.so')},
            {'lib/libfoo.so': b'libmissing.so.1'},
        )

    # Escaping symlink fails closed.
    with pytest.raises(mod.LinuxNoticeError, match='unsafe archive symlink'):
        _run_with_toc(
            {'lib/libfoo.so': (0, 1, 1, 0, 'n', 'lib/libfoo.so')},
            {'lib/libfoo.so': b'../../etc/passwd'},
        )

    # Cyclic symlink fails closed.
    with pytest.raises(mod.LinuxNoticeError, match='cyclic archive symlink'):
        _run_with_toc(
            {
                'lib/a.so': (0, 1, 1, 0, 'n', 'lib/a.so'),
                'lib/b.so': (0, 1, 1, 0, 'n', 'lib/b.so'),
            },
            {
                'lib/a.so': b'b.so',
                'lib/b.so': b'a.so',
            },
        )


def test_read_carchive_contents_scans_scripts_and_base_library(tmp_path, monkeypatch):
    import importlib.util
    import io
    import marshal
    import sys
    import types
    from zipfile import ZipFile

    mod = _load_collect_linux_notices()

    def _valid_pyc():
        return importlib.util.MAGIC_NUMBER + (b'\x00' * 12) + marshal.dumps(compile('', '<test>', 'exec'))

    def _make_zip(members):
        buf = io.BytesIO()
        with ZipFile(buf, 'w') as zf:
            for member in members:
                if isinstance(member, tuple):
                    name, data = member
                else:
                    name, data = member, _valid_pyc()
                zf.writestr(name, data)
        return buf.getvalue()

    def _run_toc(toc, payloads, options=()):
        class _FakeReader:
            def __init__(self, _path):
                self.toc = toc
                self.options = list(options)

            def extract(self, name):
                return payloads[name]

        fake_readers = types.ModuleType('PyInstaller.archive.readers')
        fake_readers.CArchiveReader = _FakeReader
        fake_archive = types.ModuleType('PyInstaller.archive')
        fake_pyinstaller = types.ModuleType('PyInstaller')
        monkeypatch.setitem(sys.modules, 'PyInstaller', fake_pyinstaller)
        monkeypatch.setitem(sys.modules, 'PyInstaller.archive', fake_archive)
        monkeypatch.setitem(sys.modules, 'PyInstaller.archive.readers', fake_readers)
        dummy_bin = tmp_path / 'dummy-bin'
        dummy_bin.write_bytes(_make_synthetic_carchive(
            records=[(name, entry[4]) for name, entry in toc.items()],
            options=options,
        ))
        return mod.read_carchive_contents(dummy_bin)

    _bins, mods, _hashes = _run_toc(
        {
            'labelImg': (0, 0, 0, 0, 's', 'labelImg'),
            'unknown_script': (0, 0, 0, 0, 's', 'unknown_script'),
            'vendor_hidden/mod.py': (0, 0, 0, 0, 'x', 'vendor_hidden/mod.py'),
            'base_library.zip': (0, 0, 0, 0, 'x', 'base_library.zip'),
        },
        {
            'vendor_hidden/mod.py': b'print(1)\n',
            'base_library.zip': _make_zip(['json/__init__.pyc', 'rogue_third_party/__init__.pyc']),
        },
    )
    assert 'labelImg' in mods
    assert 'unknown_script' in mods
    assert 'vendor_hidden.mod' in mods
    assert 'json' in mods
    assert 'rogue_third_party' in mods

    # Unexpected non-bytecode file (including .py source) in base_library.zip fails closed.
    for bad_member in ('payload.bin', 'json/__init__.py'):
        with pytest.raises(mod.LinuxNoticeError, match='unexpected non-bytecode entry'):
            _run_toc(
                {'base_library.zip': (0, 0, 0, 0, 'x', 'base_library.zip')},
                {'base_library.zip': _make_zip([bad_member])},
            )

    # Unreadable extensionless CArchive data entry fails closed.
    with pytest.raises(mod.LinuxNoticeError, match='unreadable CArchive data entry'):
        _run_toc(
            {'opaque_blob': (0, 0, 0, 0, 'x', 'opaque_blob')},
            {'opaque_blob': None},
        )

    # Unmapped script & unmapped base_library.zip module both fail closed in collect_linux_notices.
    repo_root = tmp_path / 'repo'
    repo_root.mkdir()
    (repo_root / 'THIRD_PARTY_NOTICES.md').write_text('notices\n', encoding='utf-8')
    (repo_root / 'LICENSE').write_text('MIT\n', encoding='utf-8')
    fb = repo_root / 'third_party_licenses' / 'cpython-license-rst-3.12.10'
    fb.mkdir(parents=True)
    (fb / 'license.rst').write_text('PSF\nSipHash24\nCopyright (c) 2008-2020 Stefan Krah\n', encoding='utf-8')
    req_file = tmp_path / 'reqs.txt'
    req_file.write_text('demo-pkg==1.0.0\n', encoding='utf-8')
    pkg_dir = tmp_path / 'site'
    lic = pkg_dir / 'demo_pkg-1.0.0.dist-info' / 'LICENSE'
    lic.parent.mkdir(parents=True)
    lic.write_text('MIT\n', encoding='utf-8')
    wheel_so = pkg_dir / 'demo_pkg' / 'mod.so'
    wheel_so.parent.mkdir(parents=True)
    wheel_so.write_bytes(b'SO')
    bin_path = tmp_path / 'labelImg'
    bin_path.write_bytes(b'BIN')

    class _FakePath:
        def __init__(self, rel):
            self._rel = rel

        def as_posix(self):
            return self._rel

    class _FakeDist:
        version = '1.0.0'
        files = [_FakePath('demo_pkg-1.0.0.dist-info/LICENSE'), _FakePath('demo_pkg/mod.so')]

        def locate_file(self, entry):
            return pkg_dir / entry.as_posix()

    with pytest.raises(mod.LinuxNoticeError) as exc_info:
        mod.collect_linux_notices(
            binary_path=bin_path,
            output_zip=tmp_path / 'out.zip',
            requirements_path=req_file,
            repo_root=repo_root,
            release_ref='c' * 40,
            git_commit='c' * 40,
            archive_reader=lambda _p: (['demo_pkg/mod.so'], mods, {'demo_pkg/mod.so': mod.sha256_file(wheel_so)}),
            dpkg_lookup=lambda _m, _sha=None: None,
            dist_lookup=lambda _name: _FakeDist(),
        )
    msg = str(exc_info.value)
    assert 'unmapped bundled Python module: unknown_script' in msg
    assert 'unmapped bundled Python module: vendor_hidden.mod' in msg
    assert 'unmapped bundled Python module: rogue_third_party' in msg
    assert 'unmapped bundled Python module: labelImg' not in msg
    assert 'unmapped bundled Python module: json' not in msg

    # Duplicate raw TOC name with disallowed first entry + allowed second entry fails closed even when dict collapses.
    class _FakeCollapsedReader:
        def __init__(self, _path):
            self.toc = {'shadow.so': (0, 0, 0, 0, 's', 'shadow.so')}
            self.options = []

        def extract(self, _name):
            return b''

    fake_readers = types.ModuleType('PyInstaller.archive.readers')
    fake_readers.CArchiveReader = _FakeCollapsedReader
    monkeypatch.setitem(sys.modules, 'PyInstaller', types.ModuleType('PyInstaller'))
    monkeypatch.setitem(sys.modules, 'PyInstaller.archive', types.ModuleType('PyInstaller.archive'))
    monkeypatch.setitem(sys.modules, 'PyInstaller.archive.readers', fake_readers)
    dup_bin = tmp_path / 'dup-onefile'
    dup_bin.write_bytes(_make_synthetic_carchive(records=[('shadow.so', 'b'), ('shadow.so', 's')]))
    with pytest.raises(mod.LinuxNoticeError, match='duplicate raw CArchive TOC entry'):
        mod.read_carchive_contents(dup_bin)


def test_collect_linux_notices_ubuntu24_fixes(tmp_path, monkeypatch):
    import os
    import sys

    mod = _load_collect_linux_notices()
    head = 'e' * 40

    class _FakePath:
        def __init__(self, rel):
            self._rel = rel

        def as_posix(self):
            return self._rel

    # 1. PyInstaller rthooks helper package preserves exact dotted module names.
    class _FakePyInstallerDist:
        files = [
            _FakePath('PyInstaller/hooks/rthooks/_pyi_rth_utils/__init__.py'),
            _FakePath('PyInstaller/hooks/rthooks/_pyi_rth_utils/qt.py'),
            _FakePath('PyInstaller/fake-modules/_pyi_fake_helper.py'),
        ]

    pyi_mods = mod._collect_dist_modules('pyinstaller', _FakePyInstallerDist())
    assert '_pyi_rth_utils' in pyi_mods
    assert '_pyi_rth_utils.qt' in pyi_mods
    assert '_pyi_fake_helper' in pyi_mods
    assert '__init__' not in pyi_mods
    assert 'qt' not in pyi_mods

    # 2. Repo-owned data/predefined_classes.txt passes only with exact SHA-256 (and never for .so).
    repo_root = tmp_path / 'repo'
    (repo_root / 'data').mkdir(parents=True)
    classes_file = repo_root / 'data' / 'predefined_classes.txt'
    classes_file.write_text('cat\ndog\n', encoding='utf-8')
    fake_data_so = repo_root / 'data' / 'libbad.so.1'
    fake_data_so.write_bytes(b'BAD_SO')
    (repo_root / 'THIRD_PARTY_NOTICES.md').write_text('notices\n', encoding='utf-8')
    (repo_root / 'LICENSE').write_text('MIT\n', encoding='utf-8')
    fb = repo_root / 'third_party_licenses' / 'cpython-license-rst-3.12.10'
    fb.mkdir(parents=True)
    (fb / 'license.rst').write_text('PSF\nSipHash24\nCopyright (c) 2008-2020 Stefan Krah\n', encoding='utf-8')

    req_file = tmp_path / 'reqs.txt'
    req_file.write_text('demo-pkg==1.0.0\n', encoding='utf-8')
    pkg_dir = tmp_path / 'site'
    lic = pkg_dir / 'demo_pkg-1.0.0.dist-info' / 'LICENSE'
    lic.parent.mkdir(parents=True)
    lic.write_text('MIT\n', encoding='utf-8')
    wheel_so = pkg_dir / 'demo_pkg' / 'mod.so'
    wheel_so.parent.mkdir(parents=True)
    wheel_so.write_bytes(b'SO')
    bin_path = tmp_path / 'labelImg'
    bin_path.write_bytes(b'BIN')

    class _FakeDist:
        version = '1.0.0'
        files = [_FakePath('demo_pkg-1.0.0.dist-info/LICENSE'), _FakePath('demo_pkg/mod.so')]

        def locate_file(self, entry):
            return pkg_dir / entry.as_posix()

    classes_sha = mod.sha256_file(classes_file)
    wheel_sha = mod.sha256_file(wheel_so)
    data_so_sha = mod.sha256_file(fake_data_so)

    mod.collect_linux_notices(
        binary_path=bin_path,
        output_zip=tmp_path / 'ok_data.zip',
        requirements_path=req_file,
        repo_root=repo_root,
        release_ref=head,
        git_commit=head,
        archive_reader=lambda _p: (
            ['demo_pkg/mod.so', 'data/predefined_classes.txt'],
            [],
            {'demo_pkg/mod.so': wheel_sha, 'data/predefined_classes.txt': classes_sha},
        ),
        dpkg_lookup=lambda _m, _sha=None: None,
        dist_lookup=lambda _name: _FakeDist(),
    )

    with pytest.raises(mod.LinuxNoticeError, match='unmapped bundled binary: data/predefined_classes.txt'):
        mod.collect_linux_notices(
            binary_path=bin_path,
            output_zip=tmp_path / 'bad_data_sha.zip',
            requirements_path=req_file,
            repo_root=repo_root,
            release_ref=head,
            git_commit=head,
            archive_reader=lambda _p: (
                ['demo_pkg/mod.so', 'data/predefined_classes.txt'],
                [],
                {'demo_pkg/mod.so': wheel_sha, 'data/predefined_classes.txt': '0' * 64},
            ),
            dpkg_lookup=lambda _m, _sha=None: None,
            dist_lookup=lambda _name: _FakeDist(),
        )

    with pytest.raises(mod.LinuxNoticeError, match='unmapped bundled binary: data/libbad.so.1'):
        mod.collect_linux_notices(
            binary_path=bin_path,
            output_zip=tmp_path / 'bad_data_so.zip',
            requirements_path=req_file,
            repo_root=repo_root,
            release_ref=head,
            git_commit=head,
            archive_reader=lambda _p: (
                ['demo_pkg/mod.so', 'data/libbad.so.1'],
                [],
                {'demo_pkg/mod.so': wheel_sha, 'data/libbad.so.1': data_so_sha},
            ),
            dpkg_lookup=lambda _m, _sha=None: None,
            dist_lookup=lambda _name: _FakeDist(),
        )

    # 3. Versioned Linux stdlib dynload path pythonX.Y/lib-dynload/*.so matches SHA-256 only.
    dynload_dir = tmp_path / 'dynload'
    dynload_dir.mkdir()
    dyn_so = dynload_dir / 'fake.so'
    dyn_so.write_bytes(b'DYNLOAD_SO')
    dyn_sha = mod.sha256_file(dyn_so)
    ver_prefix = f'python{sys.version_info.major}.{sys.version_info.minor}/lib-dynload'

    assert mod.is_wheel_bundled_binary(
        f'{ver_prefix}/fake.so', {}, dyn_sha, stdlib_dynload_dir=dynload_dir,
    ) is True
    assert mod.is_wheel_bundled_binary(
        f'{ver_prefix}/fake.so', {}, 'f' * 64, stdlib_dynload_dir=dynload_dir,
    ) is False
    assert mod.is_wheel_bundled_binary(
        f'{ver_prefix}/sub/fake.so', {}, dyn_sha, stdlib_dynload_dir=dynload_dir,
    ) is False

    # 4. _default_dpkg_lookup resolves symlinked .so via realpath (e.g. libreadline.so.8 -> .8.2).
    syslib_dir = tmp_path / 'syslib'
    syslib_dir.mkdir()
    link_so = syslib_dir / 'libreadline.so.8'
    real_so = syslib_dir / 'libreadline.so.8.2'
    real_so.write_bytes(b'READLINE_BYTES')
    link_so.write_bytes(b'READLINE_BYTES')
    rl_sha = mod.sha256_file(real_so)

    doc_root = tmp_path / 'doc'
    rl_copy = doc_root / 'libreadline8t64' / 'copyright'
    rl_copy.parent.mkdir(parents=True)
    rl_copy.write_text('GPL-3+\n', encoding='utf-8')

    orig_realpath = os.path.realpath

    def _fake_realpath(p):
        if str(p) == str(link_so):
            return str(real_so)
        return orig_realpath(p)

    monkeypatch.setattr(os.path, 'realpath', _fake_realpath)
    queried = []

    def _fake_runner(cmd, **_kwargs):
        queried.append(cmd[-1])
        if cmd[-1] == str(real_so):
            return subprocess.CompletedProcess(
                cmd, 0, stdout=f'libreadline8t64:amd64: {real_so}\n', stderr='',
            )
        return subprocess.CompletedProcess(cmd, 1, stdout='', stderr='no path found')

    resolved = mod._default_dpkg_lookup(
        'libreadline.so.8',
        rl_sha,
        search_dirs=(str(syslib_dir),),
        doc_root=doc_root,
        runner=_fake_runner,
    )
    assert resolved == rl_copy
    assert str(real_so) in queried

    # 5. _parse_dpkg_s_owners skips only DEP17 .usr-is-merged diversion pairs.
    dep17_stdout = (
        'diversion by libreadline8t64 from: /lib/x86_64-linux-gnu/libreadline.so.8\n'
        'diversion by libreadline8t64 to: /lib/x86_64-linux-gnu/libreadline.so.8.usr-is-merged\n'
        'libreadline8t64:amd64: /usr/lib/x86_64-linux-gnu/libreadline.so.8\n'
    )
    assert mod._parse_dpkg_s_owners(dep17_stdout) == {'libreadline8t64:amd64'}

    local_div_stdout = (
        'local diversion from: /usr/lib/x86_64-linux-gnu/libfoo.so.1\n'
        'local diversion to: /usr/lib/x86_64-linux-gnu/libfoo.so.1.distrib\n'
        'libfoo1:amd64: /usr/lib/x86_64-linux-gnu/libfoo.so.1\n'
    )
    assert len(mod._parse_dpkg_s_owners(local_div_stdout)) > 1

    non_usrmerge_div_stdout = (
        'diversion by otherpkg from: /usr/lib/x86_64-linux-gnu/libfoo.so.1\n'
        'diversion by otherpkg to: /usr/lib/x86_64-linux-gnu/libfoo.so.1.orig\n'
        'libfoo1:amd64: /usr/lib/x86_64-linux-gnu/libfoo.so.1\n'
    )
    assert len(mod._parse_dpkg_s_owners(non_usrmerge_div_stdout)) > 1


def test_third_party_sources_bidirectional_parity():
    import hashlib

    lic_root = REPO_ROOT / 'third_party_licenses'
    sources_path = lic_root / 'SOURCES.tsv'
    assert sources_path.is_file()

    with sources_path.open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle, delimiter='\t'))

    assert rows, 'SOURCES.tsv must not be empty'
    seen_paths = set()
    for row in rows:
        rel_path = row['path']
        assert rel_path, f'Empty path in SOURCES.tsv row: {row!r}'
        assert rel_path not in seen_paths, f'Duplicate path in SOURCES.tsv: {rel_path}'
        seen_paths.add(rel_path)

        target = REPO_ROOT / rel_path
        assert target.is_file(), f'SOURCES.tsv entry missing on disk: {rel_path}'
        actual_sha = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual_sha == row['sha256'].lower(), (
            f'SHA-256 mismatch for {rel_path}: {actual_sha} != {row["sha256"]}'
        )
        assert row['version_evidence'].strip(), f'Empty version_evidence for {rel_path}'

    excluded_meta = {
        'third_party_licenses/SOURCES.tsv',
        'third_party_licenses/QT_ATTRIBUTION_ENUMERATION.tsv',
    }
    disk_paths = {
        p.relative_to(REPO_ROOT).as_posix()
        for p in lic_root.rglob('*')
        if p.is_file() and p.relative_to(REPO_ROOT).as_posix() not in excluded_meta
    }
    untracked = sorted(disk_paths - seen_paths)
    assert not untracked, f'Unlisted file(s) under third_party_licenses/: {untracked}'
    missing = sorted(seen_paths - disk_paths)
    assert not missing, f'SOURCES.tsv row(s) missing on disk: {missing}'

    obsolete_prefixes = (
        'third_party_licenses/PyQt5-5.15.11/',
        'third_party_licenses/angle-qt5.15.2-bundled/',
        'third_party_licenses/mesa-12.0.0-rc2/',
        'third_party_licenses/qt5.15.2-',
    )
    obsolete_found = sorted(p for p in seen_paths if p.startswith(obsolete_prefixes))
    assert not obsolete_found, f'Obsolete Qt5/PyQt5/ANGLE/Mesa-12 notice(s) still present: {obsolete_found}'


def test_qt6_enumeration_manifest_and_release_helpers(tmp_path, monkeypatch):
    import hashlib
    import json
    import sys

    # 1. Verify QT_ATTRIBUTION_ENUMERATION.tsv has 12 columns and 61 rows (40 in, 2 pd-in, 19 out).
    enum_path = REPO_ROOT / 'third_party_licenses' / 'QT_ATTRIBUTION_ENUMERATION.tsv'
    with enum_path.open(encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        assert reader.fieldnames == [
            'repo', 'json_path', 'id', 'name', 'license_id', 'license_files',
            'decision', 'host_dlls', 'linux_decision', 'linux_host_libs',
            'evidence_kind', 'evidence',
        ]
        enum_rows = list(reader)
    assert len(enum_rows) == 61
    assert sum(1 for r in enum_rows if r['decision'] == 'in') == 40
    assert sum(1 for r in enum_rows if r['decision'] == 'pd-in') == 2
    assert sum(1 for r in enum_rows if r['decision'] == 'out') == 19
    by_id = {(r['repo'], r['id']): r for r in enum_rows}
    assert by_id[('qtbase', 'xcb-xinput')]['linux_decision'] == 'in'
    assert by_id[('qtbase', 'xcb-xinput')]['evidence_kind'] == 'uncertain-include'
    assert by_id[('qtbase', 'forkfd')]['linux_decision'] == 'in'
    assert by_id[('qtbase', 'libdbus-1-headers')]['linux_decision'] == 'in'
    assert by_id[('qtbase', 'zlib')]['linux_decision'] == 'out'
    assert by_id[('qtbase', 'grayraster')]['linux_decision'] == 'in'

    # 2. Verify Windows manifest committed paths & hashes match SOURCES.tsv.
    sources_path = REPO_ROOT / 'third_party_licenses' / 'SOURCES.tsv'
    with sources_path.open(encoding='utf-8', newline='') as handle:
        sources = {r['path']: r for r in csv.DictReader(handle, delimiter='\t')}
    manifest_path = REPO_ROOT / 'requirements' / 'release-windows-py312-licenses.tsv'
    with manifest_path.open(encoding='utf-8', newline='') as handle:
        mrows = list(csv.DictReader((ln for ln in handle if not ln.startswith('#')), delimiter='\t'))
    m_by_comp = {r['component']: r for r in mrows}
    assert 'PySide6-Essentials' in m_by_comp and 'shiboken6' in m_by_comp
    assert 'qt.conf' not in m_by_comp['PySide6-Essentials']['matches']
    assert 'PySide6/' not in m_by_comp['MSVC-runtime']['matches']
    assert 'shiboken6/' not in m_by_comp['MSVC-runtime']['matches']
    assert 'd3dcompiler' not in m_by_comp and 'ANGLE' not in m_by_comp
    assert m_by_comp['Mesa-llvmpipe']['matches'] == 'static/mesa/llvmpipe'
    for row in mrows:
        if row['source_kind'] in {'fetched', 'public-domain'}:
            paths = row['license_paths'].split(';')
            shas = row['sha256'].split(';')
            assert len(paths) == len(shas)
            for p_raw, sha in zip(paths, shas):
                rel = p_raw.partition('#')[0]
                assert rel in sources, f'Manifest path missing in SOURCES.tsv: {rel}'
                assert sources[rel]['sha256'].lower() == sha.lower()

    # 3. Verify release.yml embedded helpers: mesa SHA check, qt_static_components, MSVC source hashes, module_owners.
    rel_text, ns = _extract_release_provenance_helpers()
    inv_marker = '      - name: Inventory the final onedir bundle and collect licences\n'
    inv_block = rel_text.split(inv_marker, 1)[1].split("          '@ | python -", 1)[0]
    inv_py = '\n'.join(line[10:] for line in inv_block.split("        run: |\n          @'\n", 1)[1].splitlines())
    assert '.removesuffix(' not in inv_py
    assert '.removeprefix(' not in inv_py
    assert 'sys.stdlib_module_names' not in inv_py
    monkeypatch.delattr(sys, 'stdlib_module_names', raising=False)
    assert ns['module_path']('sys') == 'stdlib/sys'
    assert ns['module_path']('labelImg') == 'module/labelImg'
    owners_38, o_errs_38 = ns['collect_module_owners'](
        {'sys': {'pyz'}, 'labelImg': {'carchive-script'}},
        {'CPython': ['stdlib/sys'], 'labelImg': ['module/labelImg']},
    )
    assert not o_errs_38
    assert owners_38['sys']['owner'] == 'CPython'
    assert owners_38['labelImg']['owner'] == 'labelImg'
    qt_hosts, qt_errs = ns['qt_static_components'](
        mrows,
        {
            'PySide6/Qt6Core.dll': {'sha256': 'a' * 64},
            'PySide6/Qt6Gui.dll': {'sha256': 'a' * 64},
            'PySide6/Qt6Svg.dll': {'sha256': 'a' * 64},
            'PySide6/plugins/platforms/qwindows.dll': {'sha256': 'a' * 64},
            'PySide6/plugins/platforms/qdirect2d.dll': {'sha256': 'a' * 64},
            'PySide6/plugins/imageformats/qjpeg.dll': {'sha256': 'a' * 64},
            'PySide6/plugins/imageformats/qtiff.dll': {'sha256': 'a' * 64},
            'PySide6/plugins/imageformats/qwebp.dll': {'sha256': 'a' * 64},
        },
        sources,
    )
    assert not qt_errs, f'Unexpected qt_static_components errors: {qt_errs}'
    assert len(qt_hosts) == 42
    assert 'static/qt/qtbase/emoji-segmenter' in qt_hosts
    assert 'static/qt/qtbase/sha1' in qt_hosts
    assert 'static/qt/qtbase/md4' in qt_hosts
    mesa_ok, mesa_err = ns['mesa_static_components'](
        {'PySide6/opengl32sw.dll': {'sha256': ns['EXPECTED_OPENGL32SW_SHA256']}}
    )
    assert mesa_ok and not mesa_err
    mesa_bad, mesa_bad_err = ns['mesa_static_components'](
        {'PySide6/opengl32sw.dll': {'sha256': '0' * 64}}
    )
    assert not mesa_bad and any('refusing to attribute Mesa/LLVM' in e for e in mesa_bad_err)

    # verify_msvc_source_hashes fails closed when env missing or non-root copy leaked.
    _v, missing_env_errs = ns['verify_msvc_source_hashes']({'MSVC-runtime': []}, {}, env={})
    assert any('LABELIMG_MSVC_REDIST_DIR' in e for e in missing_env_errs)
    assert any('LABELIMG_MSVC_SOURCE_HASHES' in e for e in missing_env_errs)

    core_hashes = {name: hashlib.sha256(name.encode()).hexdigest() for name in ns['CORE_MSVC_DLLS']}
    native_ok = {name: {'sha256': digest} for name, digest in core_hashes.items()}
    env_ok = {
        'LABELIMG_MSVC_REDIST_DIR': 'C:\\vs\\crt',
        'LABELIMG_MSVC_SOURCE_HASHES': json.dumps(core_hashes),
    }
    verified, ok_errs = ns['verify_msvc_source_hashes'](
        {'MSVC-runtime': list(ns['CORE_MSVC_DLLS'])}, native_ok, env=env_ok
    )
    assert not ok_errs and len(verified) == 5

    _v2, leak_errs = ns['verify_msvc_source_hashes'](
        {'MSVC-runtime': list(ns['CORE_MSVC_DLLS']) + ['PySide6/msvcp140.dll']},
        {**native_ok, 'PySide6/msvcp140.dll': {'sha256': '1' * 64}},
        env=env_ok,
    )
    assert any('unexpected non-root MSVC runtime copy' in e for e in leak_errs)

    # collect_module_owners remains Python 3.8/3.9 importable (no sys.stdlib_module_names default)
    # and rejects builtin impersonation from carchive-script even alongside pyz/base_library.zip.
    import inspect
    assert 'stdlib_names' not in inspect.signature(ns['collect_module_owners']).parameters
    owners, o_errs = ns['collect_module_owners'](
        {'sys': {'carchive-script'}, 'labelImg': {'carchive-script'}},
        {'CPython': ['stdlib/sys'], 'labelImg': ['module/labelImg']},
    )
    assert 'labelImg' in owners and owners['labelImg']['owner'] == 'labelImg'
    assert any('builtin' in e for e in o_errs)
    _owners2, o_errs2 = ns['collect_module_owners'](
        {'sys': {'carchive-script', 'base_library.zip'}},
        {'CPython': ['stdlib/sys']},
    )
    assert any('builtin' in e for e in o_errs2)


def test_collect_linux_notices_qt6_markers_owners_and_cpython_hashes(tmp_path):
    import json
    import sys
    from zipfile import ZipFile

    mod = _load_collect_linux_notices()
    assert mod._strip_uncertain_suffix(' libfoo.so (uncertain) ') == 'libfoo.so'
    assert mod._strip_uncertain_suffix('Qt6Core.dll') == 'Qt6Core.dll'
    assert 'pyside6-essentials' in mod.REPO_FALLBACK_LICENCES
    assert 'shiboken6' in mod.REPO_FALLBACK_LICENCES
    head = 'f' * 40

    # Use real REPO_ROOT for Qt 6.9.2 / ICU 73.2 SHA-256 verification.
    req_file = tmp_path / 'reqs.txt'
    req_file.write_text('lxml==6.2.1\nnumpy==2.5.5\n', encoding='utf-8')
    binary = tmp_path / 'labelImg'
    binary.write_bytes(b'ELF')
    site = tmp_path / 'site'
    (site / 'lxml-6.2.1.dist-info').mkdir(parents=True)
    (site / 'lxml-6.2.1.dist-info' / 'LICENSES.txt').write_text('libxml2 libxslt zlib\n', encoding='utf-8')
    (site / 'numpy-2.5.5.dist-info').mkdir(parents=True)
    (site / 'numpy-2.5.5.dist-info' / 'LICENSE.txt').write_text('OpenBLAS GCC\n', encoding='utf-8')
    py_lib = tmp_path / 'pylib'
    py_lib.mkdir()
    libpython = f'libpython{sys.version_info.major}.{sys.version_info.minor}.so.1.0'
    (py_lib / libpython).write_bytes(b'PY')
    libpy_sha = mod.sha256_file(py_lib / libpython)

    class _FP:
        def __init__(self, r):
            self._r = r

        def as_posix(self):
            return self._r

    class _Dist:
        def __init__(self, ver, files):
            self.version = ver
            self.files = [_FP(f) for f in files]

        def locate_file(self, e):
            return site / e.as_posix()

    dists = {
        'lxml': _Dist('6.2.1', ['lxml-6.2.1.dist-info/LICENSES.txt', 'lxml/etree.py']),
        'numpy': _Dist('2.5.5', ['numpy-2.5.5.dist-info/LICENSE.txt', 'numpy/__init__.py']),
    }
    qt_libs = [
        'PySide6/Qt/lib/libQt6Core.so.6',
        'PySide6/Qt/lib/libQt6Gui.so.6',
        'PySide6/Qt/lib/libQt6DBus.so.6',
        'PySide6/Qt/lib/libQt6XcbQpa.so.6',
        'PySide6/Qt/lib/libQt6Svg.so.6',
        'PySide6/Qt/plugins/imageformats/libqjpeg.so',
        'PySide6/Qt/plugins/imageformats/libqtiff.so',
        'PySide6/Qt/plugins/imageformats/libqwebp.so',
        'PySide6/Qt/lib/libicudata.so.73',
    ]
    hashes = {b: 'a' * 64 for b in qt_libs}
    hashes[libpython] = libpy_sha
    sys_copy = tmp_path / 'usr' / 'share' / 'doc' / 'libqt6' / 'copyright'
    sys_copy.parent.mkdir(parents=True)
    sys_copy.write_text('Qt copyright stub\n', encoding='utf-8')

    out_zip = tmp_path / 'linux.zip'
    payload = mod.collect_linux_notices(
        binary_path=binary,
        output_zip=out_zip,
        requirements_path=req_file,
        repo_root=REPO_ROOT,
        release_ref=head,
        git_commit=head,
        archive_reader=lambda _p: (
            qt_libs + [libpython],
            ['lxml.etree', 'numpy'],
            hashes,
            {'lxml.etree': {'pyz'}, 'numpy': {'pyz'}},
        ),
        dpkg_lookup=lambda _m, _sha=None: sys_copy,
        dist_lookup=lambda name: dists[name],
        libpython_dirs=(str(py_lib),),
    )
    assert payload['module_owners']['lxml.etree'] == {'owner': 'lxml', 'source': 'pyz'}
    assert payload['cpython_binary_hashes'][libpython]['sha256'] == libpy_sha
    with ZipFile(out_zip) as zf:
        names = set(zf.namelist())
        assert 'licenses/static/qt/icu-73.2/LICENSE' in names
        assert 'licenses/static/qt/qtbase/forkfd/LICENSE' in names
        assert 'licenses/static/qt/qtbase/xcb-xinput/LICENSE' in names
        assert 'licenses/static/qt/qtbase/libdbus-1-headers/LICENSE.LIBDBUS-1.txt' in names
        idx = json.loads(zf.read('index.json').decode('utf-8'))
        assert 'module_owners' in idx and 'cpython_binary_hashes' in idx

    # Missing numpy marker must fail closed.
    (site / 'numpy-2.5.5.dist-info' / 'LICENSE.txt').write_text('BSD only\n', encoding='utf-8')
    with pytest.raises(mod.LinuxNoticeError, match='required marker'):
        mod.collect_linux_notices(
            binary_path=binary,
            output_zip=tmp_path / 'bad_marker.zip',
            requirements_path=req_file,
            repo_root=REPO_ROOT,
            release_ref=head,
            git_commit=head,
            archive_reader=lambda _p: ([libpython], ['numpy'], {libpython: libpy_sha}, {'numpy': {'pyz'}}),
            dpkg_lookup=lambda _m, _sha=None: None,
            dist_lookup=lambda name: dists[name],
            libpython_dirs=(str(py_lib),),
        )

    # Builtin impersonation from carchive-script must fail closed even when base_library.zip/pyz also lists it.
    (site / 'numpy-2.5.5.dist-info' / 'LICENSE.txt').write_text('OpenBLAS GCC\n', encoding='utf-8')
    for bad_sources in ({'carchive-script'}, {'carchive-script', 'base_library.zip'}, {'carchive-module', 'pyz'}):
        with pytest.raises(mod.LinuxNoticeError, match='claims CPython builtin'):
            mod.collect_linux_notices(
                binary_path=binary,
                output_zip=tmp_path / 'bad_builtin.zip',
                requirements_path=req_file,
                repo_root=REPO_ROOT,
                release_ref=head,
                git_commit=head,
                archive_reader=lambda _p, bs=bad_sources: ([libpython], ['sys'], {libpython: libpy_sha}, {'sys': bs}),
                dpkg_lookup=lambda _m, _sha=None: None,
                dist_lookup=lambda name: dists[name],
                libpython_dirs=(str(py_lib),),
            )

    # Truncated/invalid QT_ATTRIBUTION_ENUMERATION.tsv must fail closed on Linux.
    bad_repo = tmp_path / 'bad_qt_repo'
    (bad_repo / 'third_party_licenses').mkdir(parents=True)
    (bad_repo / 'THIRD_PARTY_NOTICES.md').write_text('notices\n', encoding='utf-8')
    (bad_repo / 'LICENSE').write_text('MIT\n', encoding='utf-8')
    (bad_repo / 'third_party_licenses' / 'SOURCES.tsv').write_text(
        'component\tversion\tpath\turl\tarchive_member\tupstream_ref\tsha256\tversion_evidence\n',
        encoding='utf-8',
    )
    fb = bad_repo / 'third_party_licenses' / 'cpython-license-rst-3.12.10'
    fb.mkdir()
    (fb / 'license.rst').write_text('PSF\nSipHash24\nCopyright (c) 2008-2020 Stefan Krah\n', encoding='utf-8')
    real_enum_text = (REPO_ROOT / 'third_party_licenses' / 'QT_ATTRIBUTION_ENUMERATION.tsv').read_text(encoding='utf-8')
    full_header = '\t'.join(mod.QT_ATTRIBUTION_COLUMNS)
    forkfd_row = next(
        ln for ln in real_enum_text.splitlines()[1:]
        if ln.startswith('qtbase\t') and '\tforkfd\t' in ln
    )
    flipped_forkfd_lines = [
        ln.replace('\tout\t\tin\tlibQt6Core.so.6\t', '\tout\t\tout\tlibQt6Core.so.6\t', 1)
        if ln == forkfd_row else ln
        for ln in real_enum_text.splitlines()
    ]
    assert '\n'.join(flipped_forkfd_lines) != real_enum_text.rstrip('\n')
    def _mutate_enum_row(target_id, mutate_fn):
        lines = []
        changed = False
        for ln in real_enum_text.splitlines():
            cols = ln.split('\t')
            if len(cols) == 12 and cols[0] == 'qtbase' and cols[2] == target_id:
                mutate_fn(cols)
                changed = True
            lines.append('\t'.join(cols))
        assert changed, f'Row {target_id} not found'
        return '\n'.join(lines) + '\n'

    blank_md4_lic = _mutate_enum_row('md4', lambda c: c.__setitem__(5, ''))
    blank_d3d_host = _mutate_enum_row('d3d12memoryallocator', lambda c: c.__setitem__(7, ''))
    blank_d3d_lic = _mutate_enum_row('d3d12memoryallocator', lambda c: c.__setitem__(5, ''))
    semi_d3d_lic = _mutate_enum_row('d3d12memoryallocator', lambda c: c.__setitem__(5, ';'))
    sentinel_d3d_lic = _mutate_enum_row(
        'd3d12memoryallocator', lambda c: c.__setitem__(5, mod.QT_ATTRIBUTION_PD_LICENSE_SENTINEL)
    )
    semi_d3d_host = _mutate_enum_row('d3d12memoryallocator', lambda c: c.__setitem__(7, ';'))
    nonempty_forkfd_host = _mutate_enum_row('forkfd', lambda c: c.__setitem__(7, 'Qt6Core.dll'))

    for bad_enum, expected_msg in (
        (
            'repo\tjson_path\tid\tlicense_files\tdecision\thost_dlls\tlinux_decision\tlinux_host_libs\tevidence_kind\n'
            'qtbase\ta\tb\tLICENSE\tin\tQt6Core.dll\tin\tlibQt6Core.so.6\tstring\n',
            'header mismatch',
        ),
        (
            full_header + '\n' + forkfd_row + '\n',
            'missing 60 expected Qt 6.9.2',
        ),
        (
            full_header + '\n'
            'qtbase\tsrc/3rdparty/forkfd/qt_attribution.json\tforkfd\tforkfd\tMIT\tLICENSE\tout\t\tbogus\tlibQt6Core.so.6\tstring\tevidence\n',
            'invalid linux_decision',
        ),
        (
            '\n'.join(flipped_forkfd_lines) + '\n',
            'unexpected linux_decision',
        ),
        (blank_md4_lic, 'public-domain row requires'),
        (blank_d3d_host, 'missing or invalid host_dlls for decision=in'),
        (semi_d3d_host, 'missing or invalid host_dlls for decision=in'),
        (blank_d3d_lic, 'invalid or empty license_files'),
        (semi_d3d_lic, 'invalid or empty license_files'),
        (sentinel_d3d_lic, 'public-domain sentinel is only valid on pd-in rows'),
        (nonempty_forkfd_host, 'unexpected host_dlls for decision=out'),
    ):
        (bad_repo / 'third_party_licenses' / 'QT_ATTRIBUTION_ENUMERATION.tsv').write_text(
            bad_enum, encoding='utf-8',
        )
        with pytest.raises(mod.LinuxNoticeError, match=expected_msg):
            mod.collect_linux_notices(
                binary_path=binary,
                output_zip=tmp_path / 'bad_qt_enum.zip',
                requirements_path=req_file,
                repo_root=bad_repo,
                release_ref=head,
                git_commit=head,
                archive_reader=lambda _p: (['PySide6/Qt/lib/libQt6Core.so.6', libpython], [], {'PySide6/Qt/lib/libQt6Core.so.6': 'a' * 64, libpython: libpy_sha}, {}),
                dpkg_lookup=lambda _m, _sha=None: sys_copy,
                dist_lookup=lambda name: dists[name],
                libpython_dirs=(str(py_lib),),
            )

    # Qt fallback licences (pyside6-essentials, shiboken6) require SOURCES.tsv rows and matching SHA-256.
    real_sources_by_path, _ = mod._load_sources_tsv(REPO_ROOT)
    for qt_dist in ('pyside6-essentials', 'shiboken6'):
        empty_dist = _Dist('6.9.2', [])
        items_ok, errs_ok = mod._collect_dist_licences(
            qt_dist, empty_dist, REPO_ROOT, sources_by_path=real_sources_by_path,
        )
        assert not errs_ok and {name for name, _ in items_ok} == {'LGPL-3.0-only.txt', 'GPL-3.0-only.txt'}
        for missing_rel in mod.REPO_FALLBACK_LICENCES[qt_dist]:
            reduced = {k: v for k, v in real_sources_by_path.items() if k != missing_rel}
            _items, errs_missing = mod._collect_dist_licences(
                qt_dist, empty_dist, REPO_ROOT, sources_by_path=reduced,
            )
            assert any('missing SOURCES.tsv entry for fallback licence' in e for e in errs_missing)
            tampered = dict(real_sources_by_path)
            tampered[missing_rel] = {**tampered[missing_rel], 'sha256': '0' * 64}
            _items2, errs_sha = mod._collect_dist_licences(
                qt_dist, empty_dist, REPO_ROOT, sources_by_path=tampered,
            )
            assert any('SHA-256 mismatch against SOURCES.tsv' in e for e in errs_sha)


def _make_base_library_zip(members):
    import importlib.util
    import io
    import marshal
    from zipfile import ZipFile

    valid_pyc = importlib.util.MAGIC_NUMBER + (b'\x00' * 12) + marshal.dumps(compile('', '<test>', 'exec'))
    buf = io.BytesIO()
    with ZipFile(buf, 'w') as zf:
        for entry in members:
            if isinstance(entry, tuple):
                name, data = entry
            else:
                name, data = entry, valid_pyc
            zf.writestr(name, data)
    return buf.getvalue()


def _corrupt_zip_crc(zip_bytes):
    # Flip a byte inside the first local file payload to trigger CRC mismatch on read().
    from zipfile import ZipFile
    import io

    with ZipFile(io.BytesIO(zip_bytes), 'r') as zf:
        info = zf.infolist()[0]
        raw = bytearray(zip_bytes)
        payload_offset = info.header_offset + 30 + len(info.filename.encode('utf-8')) + len(info.extra)
        raw[payload_offset] ^= 0xFF
        return bytes(raw)


def test_onedir_windows_inventory_options_base_library_and_guards(tmp_path, monkeypatch):
    import hashlib
    import importlib.util
    import io
    import marshal
    import os
    import sys
    import types
    from zipfile import ZipFile

    rel_text, ns = _extract_release_provenance_helpers()
    assert 'Verify LGPL v3 §4(d)(1) user-replaceable Qt library' in rel_text
    assert 'PySide6-Essentials==6.9.3' in rel_text
    assert "assert rep['qt_version'] == '6.9.3'" in rel_text
    assert 'labelImg-windows-x86_64.zip' in rel_text

    inv_fn = ns['inventory_with_sources']
    inspect_base = ns['_inspect_base_library_zip']
    ns['metadata'] = types.SimpleNamespace(files=lambda _pkg: ())
    fake_pefile = types.ModuleType('pefile')
    fake_pefile.PEFormatError = ValueError
    fake_pefile.DIRECTORY_ENTRY = {'IMAGE_DIRECTORY_ENTRY_RESOURCE': 2}

    def _fake_pe(*_a, **_kw):
        raise ValueError('stub PE')

    fake_pefile.PE = _fake_pe
    monkeypatch.setitem(sys.modules, 'pefile', fake_pefile)
    valid_pyc = importlib.util.MAGIC_NUMBER + (b'\x00' * 12) + marshal.dumps(compile('', '<test>', 'exec'))

    # Build synthetic valid Windows onedir bundle.
    bundle = tmp_path / 'labelImg'
    internal = bundle / '_internal'
    (internal / 'PySide6').mkdir(parents=True)
    (bundle / 'labelImg.exe').write_bytes(b'EXE')
    (internal / 'PySide6' / 'Qt6Core.dll').write_bytes(_synthetic_pe(0x8664))
    base_bytes = _make_base_library_zip(['json/__init__.pyc'])
    (internal / 'base_library.zip').write_bytes(base_bytes)
    (internal / 'extra_mod.py').write_text('x = 1\n', encoding='utf-8')

    def _install_fake_reader(toc=None, options=None, pyz_mods=(), *, raw_records=None, raw_bytes=None):
        eff_toc = {} if toc is None else toc
        eff_opts = ['pyi-contents-directory _internal'] if options is None else list(options)
        if raw_bytes is not None:
            (bundle / 'labelImg.exe').write_bytes(raw_bytes)
        else:
            if raw_records is None:
                raw_records = [
                    (
                        n,
                        e[4].decode('ascii') if isinstance(e[4], bytes) else str(e[4]),
                    )
                    for n, e in eff_toc.items()
                ]
            (bundle / 'labelImg.exe').write_bytes(_make_synthetic_carchive(records=raw_records, options=eff_opts))

        class _FakePYZ:
            def __init__(self):
                self.toc = dict.fromkeys(pyz_mods, (0, 0, 0))

        class _FakeCArchive:
            def __init__(self, _path):
                self.toc = eff_toc
                self.options = eff_opts

            def extract(self, _name):
                return b''

            def open_embedded_archive(self, _name):
                return _FakePYZ()

        fake_readers = types.ModuleType('PyInstaller.archive.readers')
        fake_readers.CArchiveReader = _FakeCArchive
        monkeypatch.setitem(sys.modules, 'PyInstaller', types.ModuleType('PyInstaller'))
        monkeypatch.setitem(sys.modules, 'PyInstaller.archive', types.ModuleType('PyInstaller.archive'))
        monkeypatch.setitem(sys.modules, 'PyInstaller.archive.readers', fake_readers)

    _install_fake_reader(
        toc={'PYZ-00.pyz': (0, 0, 0, 0, 'z')},
        pyz_mods=('demo_mod',),
    )
    entries, native, sources, base_sha = inv_fn(bundle)
    assert base_sha == hashlib.sha256(base_bytes).hexdigest()
    assert 'PySide6/Qt6Core.dll' in native
    assert 'base_library.zip' in entries
    assert sources['json'] == {'base_library.zip'}
    assert sources['extra_mod'] == {'onedir-py-data'}
    assert sources['demo_mod'] == {'pyz'}

    # CPython builtin impersonation via onedir-py-data must fail closed.
    _owners, o_errs = ns['collect_module_owners'](
        {'sys': {'onedir-py-data'}},
        {'CPython': ['stdlib/sys']},
    )
    assert any('builtin' in e for e in o_errs)

    # CArchiveReader.options separation: extra/missing/duplicate options must fail closed.
    for bad_opts in (
        ['pyi-contents-directory _internal', 'pyi-runtime-tmpdir /tmp'],
        [],
        ['pyi-contents-directory _internal', 'pyi-contents-directory _internal'],
    ):
        _install_fake_reader(options=bad_opts)
        with pytest.raises(ValueError, match='Unexpected CArchive options'):
            inv_fn(bundle)

    # Defense-in-depth: typecode 'o' inside toc must also fail closed.
    _install_fake_reader(toc={'pyi-runtime-tmpdir /tmp': (0, 0, 0, 0, 'o')}, raw_records=[])
    with pytest.raises(ValueError, match='option entry in toc'):
        inv_fn(bundle)

    # Duplicate raw TOC name with disallowed first entry + allowed second entry must fail closed
    # even when CArchiveReader.toc dict collapses to the allowed second entry.
    for raw_pair, collapsed_name, collapsed_tc in (
        ([('shadow.dll', 'b'), ('shadow.dll', 's')], 'shadow.dll', 's'),
        ([('shadow.dat', 'x'), ('shadow.dat', 'm')], 'shadow.dat', 'm'),
    ):
        _install_fake_reader(
            toc={collapsed_name: (0, 0, 0, 0, collapsed_tc)},
            raw_records=raw_pair,
        )
        with pytest.raises(ValueError, match='Unexpected extractable/disallowed CArchive entry in onedir launcher'):
            inv_fn(bundle)

    # Duplicate raw TOC name with two allowed entries must also fail closed.
    _install_fake_reader(
        toc={'dup_mod': (0, 0, 0, 0, 'm')},
        raw_records=[('dup_mod', 's'), ('dup_mod', 'm')],
    )
    with pytest.raises(ValueError, match='Duplicate raw CArchive TOC entry'):
        inv_fn(bundle)

    # Malformed raw CArchive (missing cookie, embedded NUL in name, truncated TOC entry) must fail closed.
    _install_fake_reader(raw_bytes=b'NOT_A_PYINSTALLER_ARCHIVE')
    with pytest.raises(ValueError, match='Missing PyInstaller CArchive cookie'):
        inv_fn(bundle)
    _install_fake_reader(
        toc={'good': (0, 0, 0, 0, 's')},
        raw_records=[(b'good\x00evil', 's')],
    )
    with pytest.raises(ValueError, match='NUL-containing CArchive TOC entry name'):
        inv_fn(bundle)
    trunc_toc = struct.pack('!IIIIBc', 64, 0, 0, 0, 0, b's') + b'x' * 10
    trunc_cookie = struct.pack('!8sIIII64s', b'MEI\x0c\x0b\x0a\x0b\x0e', len(trunc_toc) + 88, 0, len(trunc_toc), 312, b'python312.dll')
    _install_fake_reader(raw_bytes=b'STUB' + trunc_toc + trunc_cookie)
    with pytest.raises(ValueError, match='Invalid PyInstaller CArchive TOC entry length'):
        inv_fn(bundle)

    # Disallowed/extractable CArchive entries inside onedir launcher must fail closed.
    for bad_name, tc in (
        ('PySide6/Qt6Core.dll', 'b'),
        ('unique_approved.dll', 'b'),
        ('extra.dat', 'x'),
        ('liblink.dll', 'n'),
        ('extra.zip', 'Z'),
        ('dep:foo', 'd'),
    ):
        _install_fake_reader(toc={bad_name: (0, 0, 0, 0, tc)})
        with pytest.raises(ValueError, match='Unexpected extractable/disallowed CArchive entry in onedir launcher'):
            inv_fn(bundle)

    # base_library.zip embedded inside the launcher CArchive must fail closed (regardless of typecode).
    for tc in ('x', 'b', 'm', 's'):
        _install_fake_reader(toc={'base_library.zip': (0, 0, 0, 0, tc)})
        with pytest.raises(ValueError, match='Unexpected base_library.zip inside onedir launcher CArchive'):
            inv_fn(bundle)

    # Missing base_library.zip must fail closed.
    _install_fake_reader()
    base_file = internal / 'base_library.zip'
    base_file.unlink()
    try:
        with pytest.raises(ValueError, match='Missing required base_library.zip'):
            inv_fn(bundle)
    finally:
        base_file.write_bytes(base_bytes)

    # Stray top-level file must fail closed.
    _install_fake_reader()
    stray = bundle / 'stray.txt'
    stray.write_text('no', encoding='utf-8')
    with pytest.raises(ValueError, match='Unexpected top-level entries'):
        inv_fn(bundle)
    stray.unlink()

    # Symlink/reparse point inside _internal must fail closed (simulated lstat).
    real_lstat = os.lstat
    target_dll = internal / 'PySide6' / 'Qt6Core.dll'
    monkeypatch.setattr(
        os, 'lstat',
        lambda p, *args, **kwargs: types.SimpleNamespace(st_mode=0o100644, st_file_attributes=0x400)
        if isinstance(p, (str, os.PathLike)) and Path(p) == target_dll else real_lstat(p, *args, **kwargs),
    )
    with pytest.raises(ValueError, match='symlink/reparse point'):
        inv_fn(bundle)
    monkeypatch.setattr(os, 'lstat', real_lstat)

    # os.walk onerror scan failure must fail closed.
    def _failing_walk(_root, followlinks=False, onerror=None):
        assert followlinks is False
        assert onerror is not None
        onerror(PermissionError('unreadable _internal'))
        return iter(())

    monkeypatch.setattr(os, 'walk', _failing_walk)
    with pytest.raises(ValueError, match='failed to scan onedir directory'):
        inv_fn(bundle)
    monkeypatch.undo()

    # base_library.zip strict checks on Windows helper.
    for bad_zip, expected in (
        (_make_base_library_zip(['json/__init__.py']), 'unexpected non-bytecode entry'),
        (_make_base_library_zip(['payload.bin']), 'unexpected non-bytecode entry'),
        (_make_base_library_zip([('payload.bin/', b'evil')]), 'non-empty directory entry'),
        (_make_base_library_zip([('json/', b''), ('json/', b'')]), 'duplicate base_library.zip entry'),
        (_make_base_library_zip([('../evil/', b'')]), 'unsafe base_library.zip directory entry'),
        (_make_base_library_zip([('json/__init__.pyc', b'not-bytecode-bytes')]), 'invalid bytecode'),
        (_make_base_library_zip([('json/__init__.pyc', valid_pyc + b'EXTRA')]), 'invalid bytecode'),
        (_make_base_library_zip(['json/__init__.pyc', 'json/__init__.pyc']), 'duplicate base_library.zip entry'),
        (_corrupt_zip_crc(base_bytes), 'corrupt base_library.zip'),
    ):
        with pytest.raises(ValueError, match=expected):
            inspect_base(bad_zip)

    # ZipInfo.orig_filename NUL-truncation check (Windows).
    class _FakeNulInfo:
        filename = 'json/__init__.pyc'
        orig_filename = 'json/__init__.pyc\x00../../evil'

        def is_dir(self):
            return False

    class _FakeNulZip:
        def __init__(self, *_a, **_kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def infolist(self):
            return [_FakeNulInfo()]

    old_zf = ns['ZipFile']
    ns['ZipFile'] = _FakeNulZip
    try:
        with pytest.raises(ValueError, match='NUL-truncated'):
            inspect_base(b'PK')
    finally:
        ns['ZipFile'] = old_zf


def test_onedir_linux_inventory_options_base_library_and_data_provenance(tmp_path, monkeypatch):
    import hashlib
    import importlib.util
    import json
    import marshal
    import os
    import sys
    import types
    from zipfile import ZipFile

    mod = _load_collect_linux_notices()
    valid_pyc = importlib.util.MAGIC_NUMBER + (b'\x00' * 12) + marshal.dumps(compile('', '<test>', 'exec'))

    repo_root = tmp_path / 'repo'
    (repo_root / 'data').mkdir(parents=True)
    classes_file = repo_root / 'data' / 'predefined_classes.txt'
    classes_file.write_text('cat\ndog\n', encoding='utf-8')
    (repo_root / 'THIRD_PARTY_NOTICES.md').write_text('notices\n', encoding='utf-8')
    (repo_root / 'LICENSE').write_text('MIT\n', encoding='utf-8')
    fb = repo_root / 'third_party_licenses' / 'cpython-license-rst-3.12.10'
    fb.mkdir(parents=True)
    (fb / 'license.rst').write_text('PSF\nSipHash24\nCopyright (c) 2008-2020 Stefan Krah\n', encoding='utf-8')

    req_file = tmp_path / 'reqs.txt'
    req_file.write_text('demo-pkg==1.0.0\n', encoding='utf-8')
    site = tmp_path / 'site'
    lic = site / 'demo_pkg-1.0.0.dist-info' / 'LICENSE'
    lic.parent.mkdir(parents=True)
    lic.write_text('MIT\n', encoding='utf-8')
    wheel_so = site / 'demo_pkg' / 'mod.so'
    wheel_so.parent.mkdir(parents=True)
    wheel_so.write_bytes(b'\x7fELFwheel-so')
    wheel_dat = site / 'demo_pkg' / 'asset.dat'
    wheel_dat.write_bytes(b'wheel-data')

    class _FP:
        def __init__(self, rel):
            self._rel = rel

        def as_posix(self):
            return self._rel

    class _Dist:
        version = '1.0.0'
        files = [
            _FP('demo_pkg-1.0.0.dist-info/LICENSE'),
            _FP('demo_pkg/mod.so'),
            _FP('demo_pkg/asset.dat'),
        ]

        def locate_file(self, entry):
            return site / entry.as_posix()

    bundle = tmp_path / 'labelImg'
    internal = bundle / '_internal'
    (internal / 'demo_pkg').mkdir(parents=True)
    (internal / 'data').mkdir(parents=True)
    launcher = bundle / 'labelImg'
    launcher.write_bytes(b'\x7fELFlauncher')
    (internal / 'demo_pkg' / 'mod.so').write_bytes(b'\x7fELFwheel-so')
    (internal / 'demo_pkg' / 'asset.dat').write_bytes(b'wheel-data')
    (internal / 'data' / 'predefined_classes.txt').write_text('cat\ndog\n', encoding='utf-8')
    base_bytes = _make_base_library_zip(['json/__init__.pyc'])
    (internal / 'base_library.zip').write_bytes(base_bytes)

    def _install_fake_reader(toc=None, options=None, pyz_mods=(), *, raw_records=None, raw_bytes=None):
        eff_toc = {} if toc is None else toc
        eff_opts = ['pyi-contents-directory _internal'] if options is None else list(options)
        if raw_bytes is not None:
            launcher.write_bytes(raw_bytes)
        else:
            if raw_records is None:
                raw_records = [
                    (
                        n,
                        e[4].decode('ascii') if isinstance(e[4], bytes) else str(e[4]),
                    )
                    for n, e in eff_toc.items()
                ]
            launcher.write_bytes(_make_synthetic_carchive(records=raw_records, options=eff_opts))

        class _FakePYZ:
            def __init__(self):
                self.toc = dict.fromkeys(pyz_mods, (0, 0, 0))

        class _FakeCArchive:
            def __init__(self, _path):
                self.toc = eff_toc
                self.options = eff_opts

            def extract(self, _name):
                return b''

            def open_embedded_archive(self, _name):
                return _FakePYZ()

        fake_readers = types.ModuleType('PyInstaller.archive.readers')
        fake_readers.CArchiveReader = _FakeCArchive
        monkeypatch.setitem(sys.modules, 'PyInstaller', types.ModuleType('PyInstaller'))
        monkeypatch.setitem(sys.modules, 'PyInstaller.archive', types.ModuleType('PyInstaller.archive'))
        monkeypatch.setitem(sys.modules, 'PyInstaller.archive.readers', fake_readers)

    head = 'a' * 40
    _install_fake_reader(toc={'PYZ-00.pyz': (0, 0, 0, 0, 'z')}, pyz_mods=('json',))
    out_zip = tmp_path / 'linux-onedir.zip'
    payload = mod.collect_linux_notices(
        bundle_dir=bundle,
        output_zip=out_zip,
        requirements_path=req_file,
        repo_root=repo_root,
        release_ref=head,
        git_commit=head,
        dpkg_lookup=lambda _m, _sha=None: None,
        dist_lookup=lambda _name: _Dist(),
    )
    assert payload['bundle_mode'] == 'onedir'
    assert payload['base_library_sha256'] == hashlib.sha256(base_bytes).hexdigest()
    with ZipFile(out_zip, 'r') as zf:
        idx = json.loads(zf.read('index.json').decode('utf-8'))
        assert idx['bundle_mode'] == 'onedir'
        assert idx['base_library_sha256'] == payload['base_library_sha256']

    # Passing both bundle_dir and binary_path must fail closed.
    other_dir = tmp_path / 'other_bundle'
    other_dir.mkdir()
    other_launcher = other_dir / 'labelImg'
    other_launcher.write_bytes(b'\x7fELFother-launcher')
    with pytest.raises(mod.LinuxNoticeError, match='only one of binary_path or bundle_dir'):
        mod.collect_linux_notices(
            binary_path=other_launcher,
            bundle_dir=bundle,
            output_zip=tmp_path / 'both-args.zip',
            requirements_path=req_file,
            repo_root=repo_root,
            release_ref=head,
            git_commit=head,
            dpkg_lookup=lambda _m, _sha=None: None,
            dist_lookup=lambda _name: _Dist(),
        )

    # Unmapped module embedded in launcher PYZ must fail closed.
    _install_fake_reader(toc={'PYZ-00.pyz': (0, 0, 0, 0, 'z')}, pyz_mods=('rogue_launcher_mod',))
    with pytest.raises(mod.LinuxNoticeError, match='unmapped bundled Python module: rogue_launcher_mod'):
        mod.collect_linux_notices(
            bundle_dir=bundle,
            output_zip=tmp_path / 'bad-launcher-mod.zip',
            requirements_path=req_file,
            repo_root=repo_root,
            release_ref=head,
            git_commit=head,
            dpkg_lookup=lambda _m, _sha=None: None,
            dist_lookup=lambda _name: _Dist(),
        )

    # CArchiveReader.options separation: extra/missing/duplicate options must fail closed.
    for bad_opts in (
        ['pyi-contents-directory _internal', 'pyi-runtime-tmpdir /tmp'],
        [],
        ['pyi-contents-directory _internal', 'pyi-contents-directory _internal'],
    ):
        _install_fake_reader(options=bad_opts)
        with pytest.raises(mod.LinuxNoticeError, match='unexpected CArchive options'):
            mod.read_onedir_contents_with_sources(bundle)

    # Defense-in-depth: typecode 'o' inside toc must also fail closed.
    _install_fake_reader(toc={'pyi-runtime-tmpdir /tmp': (0, 0, 0, 0, 'o')}, raw_records=[])
    with pytest.raises(mod.LinuxNoticeError, match='option entry in toc'):
        mod.read_onedir_contents_with_sources(bundle)

    # Duplicate raw TOC name with disallowed first entry + allowed second entry must fail closed
    # even when CArchiveReader.toc dict collapses to the allowed second entry.
    for raw_pair, collapsed_name, collapsed_tc in (
        ([('shadow.so', 'b'), ('shadow.so', 's')], 'shadow.so', 's'),
        ([('shadow.dat', 'x'), ('shadow.dat', 'm')], 'shadow.dat', 'm'),
    ):
        _install_fake_reader(
            toc={collapsed_name: (0, 0, 0, 0, collapsed_tc)},
            raw_records=raw_pair,
        )
        with pytest.raises(mod.LinuxNoticeError, match='unexpected extractable/disallowed CArchive entry in onedir launcher'):
            mod.read_onedir_contents_with_sources(bundle)

    # Duplicate raw TOC name with two allowed entries must also fail closed.
    _install_fake_reader(
        toc={'dup_mod': (0, 0, 0, 0, 'm')},
        raw_records=[('dup_mod', 's'), ('dup_mod', 'm')],
    )
    with pytest.raises(mod.LinuxNoticeError, match='duplicate raw CArchive TOC entry'):
        mod.read_onedir_contents_with_sources(bundle)

    # Malformed raw CArchive (missing cookie, embedded NUL in name, truncated TOC entry) must fail closed.
    _install_fake_reader(raw_bytes=b'NOT_A_PYINSTALLER_ARCHIVE')
    with pytest.raises(mod.LinuxNoticeError, match='missing PyInstaller CArchive cookie'):
        mod.read_onedir_contents_with_sources(bundle)
    _install_fake_reader(
        toc={'good': (0, 0, 0, 0, 's')},
        raw_records=[(b'good\x00evil', 's')],
    )
    with pytest.raises(mod.LinuxNoticeError, match='NUL-containing CArchive TOC entry name'):
        mod.read_onedir_contents_with_sources(bundle)
    trunc_toc = struct.pack('!IIIIBc', 64, 0, 0, 0, 0, b's') + b'x' * 10
    trunc_cookie = struct.pack('!8sIIII64s', b'MEI\x0c\x0b\x0a\x0b\x0e', len(trunc_toc) + 88, 0, len(trunc_toc), 312, b'libpython3.12.so.1.0')
    _install_fake_reader(raw_bytes=b'STUB' + trunc_toc + trunc_cookie)
    with pytest.raises(mod.LinuxNoticeError, match='invalid PyInstaller CArchive TOC entry length'):
        mod.read_onedir_contents_with_sources(bundle)

    # Unmapped non-binary _internal data file must fail closed.
    _install_fake_reader()
    mystery = internal / 'mystery.dat'
    mystery.write_bytes(b'unknown')
    with pytest.raises(mod.LinuxNoticeError, match='unmapped onedir data file: mystery.dat'):
        mod.collect_linux_notices(
            bundle_dir=bundle,
            output_zip=tmp_path / 'bad-data.zip',
            requirements_path=req_file,
            repo_root=repo_root,
            release_ref=head,
            git_commit=head,
            dpkg_lookup=lambda _m, _sha=None: None,
            dist_lookup=lambda _name: _Dist(),
        )
    mystery.unlink()

    # External .py/.pyc/.pyo files (onedir-py-data) must match wheel/repo SHA-256 provenance
    # in addition to module ownership.
    wheel_helper_py = site / 'demo_pkg' / 'helper.py'
    wheel_helper_py.write_bytes(b'VALUE = 1\n')
    bundle_helper_py = internal / 'demo_pkg' / 'helper.py'
    bundle_helper_pyc = internal / 'demo_pkg' / 'helper.pyc'
    bundle_helper_pyo = internal / 'demo_pkg' / 'helper.pyo'

    class _DistWithHelperPy(_Dist):
        files = _Dist.files + [_FP('demo_pkg/helper.py')]

    try:
        # 1) Unmodified wheel .py passes and records onedir-py-data ownership.
        bundle_helper_py.write_bytes(b'VALUE = 1\n')
        py_ok_payload = mod.collect_linux_notices(
            bundle_dir=bundle,
            output_zip=tmp_path / 'ok-py-data.zip',
            requirements_path=req_file,
            repo_root=repo_root,
            release_ref=head,
            git_commit=head,
            dpkg_lookup=lambda _m, _sha=None: None,
            dist_lookup=lambda _name: _DistWithHelperPy(),
        )
        assert py_ok_payload['module_owners']['demo_pkg.helper'] == {
            'owner': 'demo-pkg',
            'source': 'onedir-py-data',
        }

        # 2) Modified wheel .py passes module ownership yet fails SHA-256 provenance.
        bundle_helper_py.write_bytes(b'VALUE = 999  # tampered\n')
        with pytest.raises(mod.LinuxNoticeError, match='unmapped onedir data file: demo_pkg/helper.py'):
            mod.collect_linux_notices(
                bundle_dir=bundle,
                output_zip=tmp_path / 'bad-py-data.zip',
                requirements_path=req_file,
                repo_root=repo_root,
                release_ref=head,
                git_commit=head,
                dpkg_lookup=lambda _m, _sha=None: None,
                dist_lookup=lambda _name: _DistWithHelperPy(),
            )
        bundle_helper_py.unlink()

        # 3) Added .pyc / .pyo under a recognized package without matching wheel file fail closed.
        for extra_file, expected_name in (
            (bundle_helper_pyc, 'demo_pkg/helper.pyc'),
            (bundle_helper_pyo, 'demo_pkg/helper.pyo'),
        ):
            extra_file.write_bytes(valid_pyc)
            try:
                with pytest.raises(mod.LinuxNoticeError, match=f'unmapped onedir data file: {expected_name}'):
                    mod.collect_linux_notices(
                        bundle_dir=bundle,
                        output_zip=tmp_path / f'bad-{extra_file.suffix.lstrip(".")}.zip',
                        requirements_path=req_file,
                        repo_root=repo_root,
                        release_ref=head,
                        git_commit=head,
                        dpkg_lookup=lambda _m, _sha=None: None,
                        dist_lookup=lambda _name: _DistWithHelperPy(),
                    )
            finally:
                extra_file.unlink()
    finally:
        for p in (bundle_helper_py, bundle_helper_pyc, bundle_helper_pyo, wheel_helper_py):
            if p.exists():
                p.unlink()

    # Disallowed/extractable CArchive entries inside onedir launcher must fail closed.
    for bad_name, tc in (
        ('demo_pkg/mod.so', 'b'),
        ('unique_approved.so', 'b'),
        ('extra.dat', 'x'),
        ('libevil.so', 'n'),
        ('extra.zip', 'Z'),
        ('dep:foo', 'd'),
    ):
        _install_fake_reader(toc={bad_name: (0, 0, 0, 0, tc)})
        with pytest.raises(mod.LinuxNoticeError, match='unexpected extractable/disallowed CArchive entry in onedir launcher'):
            mod.read_onedir_contents_with_sources(bundle)

    # base_library.zip embedded inside the launcher CArchive must fail closed (regardless of typecode).
    for tc in ('x', 'b', 'm', 's'):
        _install_fake_reader(toc={'base_library.zip': (0, 0, 0, 0, tc)})
        with pytest.raises(mod.LinuxNoticeError, match='unexpected base_library.zip inside onedir launcher CArchive'):
            mod.read_onedir_contents_with_sources(bundle)

    # Valid same-stem shared-library symlink alias is preserved in index.json and passes provenance.
    _install_fake_reader()
    real_lstat = os.lstat
    real_readlink = os.readlink
    soname_alias = internal / 'demo_pkg' / 'mod.so.1'
    soname_alias.write_bytes(b'placeholder')
    try:
        monkeypatch.setattr(
            os, 'lstat',
            lambda p, *args, **kwargs: types.SimpleNamespace(st_mode=0o120777)
            if isinstance(p, (str, os.PathLike)) and Path(p) == soname_alias else real_lstat(p, *args, **kwargs),
        )
        monkeypatch.setattr(
            os, 'readlink',
            lambda p: 'mod.so' if Path(p) == soname_alias else real_readlink(p),
        )
        alias_zip = tmp_path / 'linux-onedir-alias.zip'
        alias_payload = mod.collect_linux_notices(
            bundle_dir=bundle,
            output_zip=alias_zip,
            requirements_path=req_file,
            repo_root=repo_root,
            release_ref=head,
            git_commit=head,
            dpkg_lookup=lambda _m, _sha=None: None,
            dist_lookup=lambda _name: _Dist(),
        )
        assert alias_payload['bundled_symlink_aliases'] == {'demo_pkg/mod.so.1': 'demo_pkg/mod.so'}
        with ZipFile(alias_zip, 'r') as zf:
            idx_alias = json.loads(zf.read('index.json').decode('utf-8'))
            assert idx_alias['bundled_symlink_aliases'] == {'demo_pkg/mod.so.1': 'demo_pkg/mod.so'}
    finally:
        monkeypatch.setattr(os, 'lstat', real_lstat)
        monkeypatch.setattr(os, 'readlink', real_readlink)
        soname_alias.unlink()

    # Same-stem shared-library symlink whose alias is in wheel_file_hashes with DIFFERENT bytes must fail closed.
    conflicting_soname = site / 'demo_pkg' / 'mod.so.1'
    conflicting_soname.write_bytes(b'\x7fELFconflicting-soname-bytes')

    class _DistWithConflictingSoname(_Dist):
        files = _Dist.files + [_FP('demo_pkg/mod.so.1')]

    soname_conflict_alias = internal / 'demo_pkg' / 'mod.so.1'
    soname_conflict_alias.write_bytes(b'placeholder')
    try:
        monkeypatch.setattr(
            os, 'lstat',
            lambda p, *args, **kwargs: types.SimpleNamespace(st_mode=0o120777)
            if isinstance(p, (str, os.PathLike)) and Path(p) == soname_conflict_alias else real_lstat(p, *args, **kwargs),
        )
        monkeypatch.setattr(
            os, 'readlink',
            lambda p: 'mod.so' if Path(p) == soname_conflict_alias else real_readlink(p),
        )
        with pytest.raises(mod.LinuxNoticeError, match='conflicting wheel hash for shared-library symlink alias'):
            mod.collect_linux_notices(
                bundle_dir=bundle,
                output_zip=tmp_path / 'bad-soname-hash.zip',
                requirements_path=req_file,
                repo_root=repo_root,
                release_ref=head,
                git_commit=head,
                dpkg_lookup=lambda _m, _sha=None: None,
                dist_lookup=lambda _name: _DistWithConflictingSoname(),
            )
    finally:
        monkeypatch.setattr(os, 'lstat', real_lstat)
        monkeypatch.setattr(os, 'readlink', real_readlink)
        soname_conflict_alias.unlink()
        conflicting_soname.unlink()

    # Cross-name shared-library symlink whose alias is in wheel_file_hashes with DIFFERENT bytes must fail closed.
    other_wheel_so = site / 'demo_pkg' / 'libother.so'
    other_wheel_so.write_bytes(b'\x7fELFdifferent-so')

    class _DistWithOther(_Dist):
        files = _Dist.files + [_FP('demo_pkg/libother.so')]

    other_alias = internal / 'demo_pkg' / 'libother.so'
    other_alias.write_bytes(b'placeholder')
    try:
        monkeypatch.setattr(
            os, 'lstat',
            lambda p, *args, **kwargs: types.SimpleNamespace(st_mode=0o120777)
            if isinstance(p, (str, os.PathLike)) and Path(p) == other_alias else real_lstat(p, *args, **kwargs),
        )
        monkeypatch.setattr(
            os, 'readlink',
            lambda p: 'mod.so' if Path(p) == other_alias else real_readlink(p),
        )
        with pytest.raises(mod.LinuxNoticeError, match='conflicting wheel hash for shared-library symlink alias'):
            mod.collect_linux_notices(
                bundle_dir=bundle,
                output_zip=tmp_path / 'bad-alias-hash.zip',
                requirements_path=req_file,
                repo_root=repo_root,
                release_ref=head,
                git_commit=head,
                dpkg_lookup=lambda _m, _sha=None: None,
                dist_lookup=lambda _name: _DistWithOther(),
            )
    finally:
        monkeypatch.setattr(os, 'lstat', real_lstat)
        monkeypatch.setattr(os, 'readlink', real_readlink)
        other_alias.unlink()
        other_wheel_so.unlink()

    # Cross-name shared-library symlink resolved via dpkg_lookup archives copyright and records component.
    sys_alias_copy = tmp_path / 'usr' / 'share' / 'doc' / 'libaliaspkg' / 'copyright'
    sys_alias_copy.parent.mkdir(parents=True, exist_ok=True)
    sys_alias_copy.write_text('BSD-2-Clause alias copyright\n', encoding='utf-8')
    dpkg_alias = internal / 'demo_pkg' / 'libdpkgalias.so'
    dpkg_alias.write_bytes(b'placeholder')
    try:
        monkeypatch.setattr(
            os, 'lstat',
            lambda p, *args, **kwargs: types.SimpleNamespace(st_mode=0o120777)
            if isinstance(p, (str, os.PathLike)) and Path(p) == dpkg_alias else real_lstat(p, *args, **kwargs),
        )
        monkeypatch.setattr(
            os, 'readlink',
            lambda p: 'mod.so' if Path(p) == dpkg_alias else real_readlink(p),
        )
        dpkg_zip = tmp_path / 'linux-onedir-dpkg-alias.zip'
        dpkg_payload = mod.collect_linux_notices(
            bundle_dir=bundle,
            output_zip=dpkg_zip,
            requirements_path=req_file,
            repo_root=repo_root,
            release_ref=head,
            git_commit=head,
            dpkg_lookup=lambda m, _sha=None: sys_alias_copy if m == 'demo_pkg/libdpkgalias.so' else None,
            dist_lookup=lambda _name: _Dist(),
        )
        assert dpkg_payload['bundled_symlink_aliases'] == {'demo_pkg/libdpkgalias.so': 'demo_pkg/mod.so'}
        with ZipFile(dpkg_zip, 'r') as zf:
            assert zf.read('licenses/system/libaliaspkg/copyright') == sys_alias_copy.read_bytes()
            idx_dpkg = json.loads(zf.read('index.json').decode('utf-8'))
            sys_comp = next(c for c in idx_dpkg['components'] if c['component'] == 'system:libaliaspkg')
            assert sys_comp['matched_binaries'] == ['demo_pkg/libdpkgalias.so']
            assert sys_comp['files'] == ['licenses/system/libaliaspkg/copyright']
    finally:
        monkeypatch.setattr(os, 'lstat', real_lstat)
        monkeypatch.setattr(os, 'readlink', real_readlink)
        dpkg_alias.unlink()

    # Unlisted cross-name shared-library symlink alias must fail closed.
    evil_alias = internal / 'demo_pkg' / 'libevil.so'
    evil_alias.write_bytes(b'placeholder')
    try:
        monkeypatch.setattr(
            os, 'lstat',
            lambda p, *args, **kwargs: types.SimpleNamespace(st_mode=0o120777)
            if isinstance(p, (str, os.PathLike)) and Path(p) == evil_alias else real_lstat(p, *args, **kwargs),
        )
        monkeypatch.setattr(
            os, 'readlink',
            lambda p: 'mod.so' if Path(p) == evil_alias else real_readlink(p),
        )
        with pytest.raises(mod.LinuxNoticeError, match='unmapped shared-library symlink alias'):
            mod.collect_linux_notices(
                bundle_dir=bundle,
                output_zip=tmp_path / 'bad-alias.zip',
                requirements_path=req_file,
                repo_root=repo_root,
                release_ref=head,
                git_commit=head,
                dpkg_lookup=lambda _m, _sha=None: None,
                dist_lookup=lambda _name: _Dist(),
            )
    finally:
        monkeypatch.setattr(os, 'lstat', real_lstat)
        monkeypatch.setattr(os, 'readlink', real_readlink)
        evil_alias.unlink()

    # Missing base_library.zip must fail closed.
    _install_fake_reader()
    base_file = internal / 'base_library.zip'
    base_file.unlink()
    try:
        with pytest.raises(mod.LinuxNoticeError, match='missing required base_library.zip'):
            mod.read_onedir_contents_with_sources(bundle)
    finally:
        base_file.write_bytes(base_bytes)

    # Dangling symlink under _internal pointing to a non-existent library must fail closed.
    _install_fake_reader()
    real_lstat = os.lstat
    real_readlink = os.readlink
    fake_link = internal / 'libalias.so'
    fake_link.write_bytes(b'placeholder')
    try:
        monkeypatch.setattr(
            os, 'lstat',
            lambda p, *args, **kwargs: types.SimpleNamespace(st_mode=0o120777)
            if isinstance(p, (str, os.PathLike)) and Path(p) == fake_link else real_lstat(p, *args, **kwargs),
        )
        monkeypatch.setattr(
            os, 'readlink',
            lambda p: 'libmissing_target.so' if Path(p) == fake_link else real_readlink(p),
        )
        with pytest.raises(mod.LinuxNoticeError, match='dangling archive symlink'):
            mod.read_onedir_contents_with_sources(bundle)
    finally:
        monkeypatch.setattr(os, 'lstat', real_lstat)
        monkeypatch.setattr(os, 'readlink', real_readlink)
        fake_link.unlink()

    # Stray top-level file must fail closed.
    stray = bundle / 'extra.txt'
    stray.write_text('no', encoding='utf-8')
    with pytest.raises(mod.LinuxNoticeError, match='unexpected top-level entries'):
        mod.read_onedir_contents_with_sources(bundle)
    stray.unlink()

    # onedir-py-data CPython builtin impersonation must fail closed.
    (internal / 'sys.py').write_text('bad\n', encoding='utf-8')
    with pytest.raises(mod.LinuxNoticeError, match='claims CPython builtin'):
        mod.collect_linux_notices(
            bundle_dir=bundle,
            output_zip=tmp_path / 'bad-builtin.zip',
            requirements_path=req_file,
            repo_root=repo_root,
            release_ref=head,
            git_commit=head,
            dpkg_lookup=lambda _m, _sha=None: None,
            dist_lookup=lambda _name: _Dist(),
        )
    (internal / 'sys.py').unlink()

    # os.walk onerror scan failure must fail closed.
    real_walk = os.walk

    def _failing_walk(_root, followlinks=False, onerror=None):
        assert followlinks is False
        assert onerror is not None
        onerror(PermissionError('unreadable _internal'))
        return iter(())

    monkeypatch.setattr(os, 'walk', _failing_walk)
    with pytest.raises(mod.LinuxNoticeError, match='failed to scan onedir directory'):
        mod.read_onedir_contents_with_sources(bundle)
    monkeypatch.setattr(os, 'walk', real_walk)

    # Symlink under _internal/sys.py pointing to an inventoried data file must fail closed.
    _install_fake_reader()
    real_lstat = os.lstat
    real_readlink = os.readlink
    fake_sys = internal / 'sys.py'
    fake_sys.write_bytes(b'placeholder')
    try:
        monkeypatch.setattr(
            os, 'lstat',
            lambda p, *args, **kwargs: types.SimpleNamespace(st_mode=0o120777)
            if isinstance(p, (str, os.PathLike)) and Path(p) == fake_sys else real_lstat(p, *args, **kwargs),
        )
        monkeypatch.setattr(
            os, 'readlink',
            lambda p: 'demo_pkg/asset.dat' if Path(p) == fake_sys else real_readlink(p),
        )
        with pytest.raises(mod.LinuxNoticeError, match='unsafe Python/archive symlink'):
            mod.read_onedir_contents_with_sources(bundle)
    finally:
        monkeypatch.setattr(os, 'lstat', real_lstat)
        monkeypatch.setattr(os, 'readlink', real_readlink)
        fake_sys.unlink()

    # Literal backslash in filesystem entry name must fail closed before normalization.
    real_walk = os.walk
    try:
        monkeypatch.setattr(
            os, 'walk',
            lambda root, followlinks=False, onerror=None: iter([(str(root), [], ['demo_pkg\\asset.dat'])]),
        )
        with pytest.raises(mod.LinuxNoticeError, match='unsafe backslash'):
            mod.read_onedir_contents_with_sources(bundle)
    finally:
        monkeypatch.setattr(os, 'walk', real_walk)

    # Literal backslash in symlink target must fail closed instead of normalizing to '/'.
    fake_bs_link = internal / 'bs_alias.dat'
    fake_bs_link.write_bytes(b'placeholder')
    try:
        monkeypatch.setattr(
            os, 'lstat',
            lambda p, *args, **kwargs: types.SimpleNamespace(st_mode=0o120777)
            if isinstance(p, (str, os.PathLike)) and Path(p) == fake_bs_link else real_lstat(p, *args, **kwargs),
        )
        monkeypatch.setattr(
            os, 'readlink',
            lambda p: 'demo_pkg\\asset.dat' if Path(p) == fake_bs_link else real_readlink(p),
        )
        with pytest.raises(mod.LinuxNoticeError, match='unsafe archive symlink'):
            mod.read_onedir_contents_with_sources(bundle)
    finally:
        monkeypatch.setattr(os, 'lstat', real_lstat)
        monkeypatch.setattr(os, 'readlink', real_readlink)
        fake_bs_link.unlink()

    # Symlink traversing a non-existent directory (missing/../...) must fail closed.
    fake_miss_dir = internal / 'libmiss.so'
    fake_miss_dir.write_bytes(b'placeholder')
    try:
        monkeypatch.setattr(
            os, 'lstat',
            lambda p, *args, **kwargs: types.SimpleNamespace(st_mode=0o120777)
            if isinstance(p, (str, os.PathLike)) and Path(p) == fake_miss_dir else real_lstat(p, *args, **kwargs),
        )
        monkeypatch.setattr(
            os, 'readlink',
            lambda p: 'missing/../demo_pkg/mod.so' if Path(p) == fake_miss_dir else real_readlink(p),
        )
        with pytest.raises(mod.LinuxNoticeError, match='missing directory'):
            mod.read_onedir_contents_with_sources(bundle)
    finally:
        monkeypatch.setattr(os, 'lstat', real_lstat)
        monkeypatch.setattr(os, 'readlink', real_readlink)
        fake_miss_dir.unlink()

    # Directory symlink under _internal (e.g. other_pkg -> demo_pkg) must fail closed.
    fake_dir_link = internal / 'other_pkg'
    fake_dir_link.write_bytes(b'placeholder')
    try:
        monkeypatch.setattr(
            os, 'lstat',
            lambda p, *args, **kwargs: types.SimpleNamespace(st_mode=0o120777)
            if isinstance(p, (str, os.PathLike)) and Path(p) == fake_dir_link else real_lstat(p, *args, **kwargs),
        )
        monkeypatch.setattr(
            os, 'readlink',
            lambda p: 'demo_pkg' if Path(p) == fake_dir_link else real_readlink(p),
        )
        with pytest.raises(mod.LinuxNoticeError, match='unexpected directory symlink'):
            mod.read_onedir_contents_with_sources(bundle)
    finally:
        monkeypatch.setattr(os, 'lstat', real_lstat)
        monkeypatch.setattr(os, 'readlink', real_readlink)
        fake_dir_link.unlink()

    # Non-library data symlink without wheel/repo provenance must fail closed.
    fake_alias = internal / 'unmapped_alias.dat'
    fake_alias.write_bytes(b'placeholder')
    try:
        monkeypatch.setattr(
            os, 'lstat',
            lambda p, *args, **kwargs: types.SimpleNamespace(st_mode=0o120777)
            if isinstance(p, (str, os.PathLike)) and Path(p) == fake_alias else real_lstat(p, *args, **kwargs),
        )
        monkeypatch.setattr(
            os, 'readlink',
            lambda p: 'demo_pkg/asset.dat' if Path(p) == fake_alias else real_readlink(p),
        )
        with pytest.raises(mod.LinuxNoticeError, match='unmapped onedir data file: unmapped_alias.dat'):
            mod.collect_linux_notices(
                bundle_dir=bundle,
                output_zip=tmp_path / 'bad-data-symlink.zip',
                requirements_path=req_file,
                repo_root=repo_root,
                release_ref=head,
                git_commit=head,
                dpkg_lookup=lambda _m, _sha=None: None,
                dist_lookup=lambda _name: _Dist(),
            )
    finally:
        monkeypatch.setattr(os, 'lstat', real_lstat)
        monkeypatch.setattr(os, 'readlink', real_readlink)
        fake_alias.unlink()

    # base_library.zip strict checks on Linux helper.
    for bad_zip, expected in (
        (_make_base_library_zip(['json/__init__.py']), 'unexpected non-bytecode entry'),
        (_make_base_library_zip(['payload.bin']), 'unexpected non-bytecode entry'),
        (_make_base_library_zip([('payload.bin/', b'evil')]), 'non-empty directory entry'),
        (_make_base_library_zip([('json/', b''), ('json/', b'')]), 'duplicate base_library.zip entry'),
        (_make_base_library_zip([('../evil/', b'')]), 'unsafe base_library.zip directory entry'),
        (_make_base_library_zip([('json/__init__.pyc', b'not-bytecode-bytes')]), 'invalid bytecode'),
        (_make_base_library_zip([('json/__init__.pyc', valid_pyc + b'EXTRA')]), 'invalid bytecode'),
        (_make_base_library_zip(['json/__init__.pyc', 'json/__init__.pyc']), 'duplicate base_library.zip entry'),
        (_corrupt_zip_crc(base_bytes), 'corrupt base_library.zip'),
    ):
        with pytest.raises(mod.LinuxNoticeError, match=expected):
            mod._inspect_base_library_zip(bad_zip)

    # ZipInfo.orig_filename NUL-truncation check (Linux).
    class _FakeNulInfo:
        filename = 'json/__init__.pyc'
        orig_filename = 'json/__init__.pyc\x00../../evil'

        def is_dir(self):
            return False

    class _FakeNulZip:
        def __init__(self, *_a, **_kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def infolist(self):
            return [_FakeNulInfo()]

    monkeypatch.setattr(mod, 'ZipFile', _FakeNulZip)
    with pytest.raises(mod.LinuxNoticeError, match='NUL-truncated'):
        mod._inspect_base_library_zip(b'PK')


def test_verify_publish_eligibility_guard(tmp_path):
    import json
    import re
    from zipfile import ZipFile

    rel_text = (REPO_ROOT / '.github' / 'workflows' / 'release.yml').read_text(encoding='utf-8')
    marker = '      - name: Verify publication eligibility and release-hold lift\n'
    assert marker in rel_text
    block = rel_text.split(marker, 1)[1].split('\n      - name: Attest release build provenance', 1)[0]
    py_src = '\n'.join(line[10:] for line in block.split("        run: |\n          python - <<'EOF'\n", 1)[1].split('\n          EOF', 1)[0].splitlines())
    ns = {'re': re, 'json': json, 'os': __import__('os'), 'Path': Path, 'ZipFile': ZipFile}
    tree = ast.parse(py_src)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.Assign)):
            exec(compile(ast.Module(body=[node], type_ignores=[]), 'release.yml', 'exec'), ns)
    fn = ns['verify_publish_eligibility']

    h2 = 'b' * 40
    other = 'c' * 40

    def _make_notices(
        path,
        notices_text,
        *,
        bundle_mode='onedir',
        release_ref='v1.8.6-fork.15',
        git_commit=h2,
        base_library_sha256='0' * 64,
    ):
        with ZipFile(path, 'w') as zf:
            zf.writestr('THIRD_PARTY_NOTICES.md', notices_text)
            idx = {
                'bundle_mode': bundle_mode,
                'release_ref': release_ref,
                'git_commit': git_commit,
            }
            if base_library_sha256 is not None:
                idx['base_library_sha256'] = base_library_sha256
            zf.writestr('index.json', json.dumps(idx))
        return path

    lift_text = 'Public release-tag hold lifted by repository owner youngunghan.\n'
    win_ok = _make_notices(
        tmp_path / 'win_ok.zip',
        f'See <https://www.freetype.org/> and `<release_ref>`.\n\n{lift_text}',
    )
    win_crlf = _make_notices(tmp_path / 'win_crlf.zip', 'Header\r\n\r\n' + lift_text.replace('\n', '\r\n'))
    lin_ok = _make_notices(tmp_path / 'lin_ok.zip', lift_text)
    win_hold = _make_notices(tmp_path / 'win_hold.zip', 'Note: the public release-tag hold remains active.\n')
    win_empty = _make_notices(tmp_path / 'win_empty.zip', '')
    win_unrelated = _make_notices(tmp_path / 'win_unrelated.zip', 'Unrelated notice text.\n')
    win_reserved = _make_notices(
        tmp_path / 'win_reserved.zip',
        "The phrase 'public release-tag hold lifted by repository owner' is reserved for future approval.\n",
    )
    win_fenced = _make_notices(
        tmp_path / 'win_fenced.zip',
        f"Example:\n```\n{lift_text}```\n",
    )
    win_comment_closed = _make_notices(
        tmp_path / 'win_comment_closed.zip',
        f"<!--\n{lift_text}-->\n",
    )
    win_comment_unclosed = _make_notices(
        tmp_path / 'win_comment_unclosed.zip',
        f"<!--\n{lift_text}",
    )
    win_pre_multiline = _make_notices(
        tmp_path / 'win_pre_multiline.zip',
        f'<pre\nclass="example">\n\n{lift_text}\n</pre>\n',
    )
    win_pre_tight = _make_notices(
        tmp_path / 'win_pre_tight.zip',
        f"<pre>\n{lift_text}</pre>\n",
    )
    win_pre_spaced = _make_notices(
        tmp_path / 'win_pre_spaced.zip',
        f"<pre>\n\n{lift_text}\n</pre>\n",
    )
    win_pre_unclosed = _make_notices(
        tmp_path / 'win_pre_unclosed.zip',
        f"<pre>\n\n{lift_text}",
    )
    win_code_html = _make_notices(
        tmp_path / 'win_code_html.zip',
        f"<code>\n\n{lift_text}\n</code>\n",
    )
    win_wrapped_hold = _make_notices(
        tmp_path / 'win_wrapped_hold.zip',
        f"Public release-tag hold\nremains active.\n\n{lift_text}",
    )
    win_conflict = _make_notices(
        tmp_path / 'win_conflict.zip',
        'Public release-tag hold remains active. Public release-tag hold lifted by repository owner.\n',
    )
    win_onefile = _make_notices(tmp_path / 'win_onefile.zip', lift_text, bundle_mode='onefile')
    win_other = _make_notices(tmp_path / 'win_other.zip', lift_text, git_commit=other)
    lin_other = _make_notices(tmp_path / 'lin_other.zip', lift_text, git_commit=other)
    win_no_base = _make_notices(tmp_path / 'win_no_base.zip', lift_text, base_library_sha256=None)
    win_bad_base = _make_notices(tmp_path / 'win_bad_base.zip', lift_text, base_library_sha256='bad-sha')

    # Valid owner-approved tag targeting H2 passes (including autolink, placeholder, and CRLF).
    fn('push', 'refs/tags/v1.8.6-fork.15', h2, 'v1.8.6-fork.15', h2, win_ok, lin_ok)
    fn('push', 'refs/tags/v1.8.6-fork.15', h2, 'v1.8.6-fork.15', h2, win_crlf, lin_ok)

    # Branch dispatch rejected.
    with pytest.raises(ValueError, match='tag push event'):
        fn('workflow_dispatch', 'refs/heads/feat/pyside6-onedir-release', h2, 'v1.8.6-fork.15', h2, win_ok, lin_ok)

    # Missing / invalid approved vars rejected.
    for bad_tag, bad_sha in (('', h2), ('v1.8.6-fork.15', ''), ('v1.8.6-fork.15', 'not-a-sha')):
        with pytest.raises(ValueError, match='Invalid or missing APPROVED_RELEASE_'):
            fn('push', 'refs/tags/v1.8.6-fork.15', h2, bad_tag, bad_sha, win_ok, lin_ok)

    # Unapproved tag rejected.
    with pytest.raises(ValueError, match='does not match APPROVED_RELEASE_TAG'):
        fn('push', 'refs/tags/v1.8.6-fork.99', h2, 'v1.8.6-fork.15', h2, win_ok, lin_ok)

    # Unreviewed descendant commit with matching indexes and no hold phrase rejected.
    with pytest.raises(ValueError, match='does not match APPROVED_RELEASE_SHA'):
        fn('push', 'refs/tags/v1.8.6-fork.15', other, 'v1.8.6-fork.15', h2, win_other, lin_other)

    # Tag targeting H1 with active hold phrase rejected.
    with pytest.raises(ValueError, match='hold phrase is still active'):
        fn('push', 'refs/tags/v1.8.6-fork.15', h2, 'v1.8.6-fork.15', h2, win_hold, lin_ok)

    # Missing, unrelated, or conflicting hold declarations rejected.
    for bad_win, expected in (
        (win_empty, 'missing explicit owner release-hold lift'),
        (win_unrelated, 'missing explicit owner release-hold lift'),
        (win_reserved, 'missing explicit owner release-hold lift'),
        (win_fenced, 'disallowed code fence, HTML comment, or raw HTML'),
        (win_comment_closed, 'disallowed code fence, HTML comment, or raw HTML'),
        (win_comment_unclosed, 'disallowed code fence, HTML comment, or raw HTML'),
        (win_pre_tight, 'disallowed code fence, HTML comment, or raw HTML'),
        (win_pre_spaced, 'disallowed code fence, HTML comment, or raw HTML'),
        (win_pre_unclosed, 'disallowed code fence, HTML comment, or raw HTML'),
        (win_pre_multiline, 'disallowed code fence, HTML comment, or raw HTML'),
        (win_code_html, 'disallowed code fence, HTML comment, or raw HTML'),
        (win_wrapped_hold, 'hold phrase is still active'),
        (win_conflict, 'hold phrase is still active'),
    ):
        with pytest.raises(ValueError, match=expected):
            fn('push', 'refs/tags/v1.8.6-fork.15', h2, 'v1.8.6-fork.15', h2, bad_win, lin_ok)

    # Non-onedir bundle rejected.
    with pytest.raises(ValueError, match="bundle_mode='onedir'"):
        fn('push', 'refs/tags/v1.8.6-fork.15', h2, 'v1.8.6-fork.15', h2, win_onefile, lin_ok)

    # Missing or invalid base_library_sha256 rejected.
    for bad_win in (win_no_base, win_bad_base):
        with pytest.raises(ValueError, match='base_library_sha256'):
            fn('push', 'refs/tags/v1.8.6-fork.15', h2, 'v1.8.6-fork.15', h2, bad_win, lin_ok)
