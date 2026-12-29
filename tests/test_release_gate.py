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

    # Ancestor symlink/reparse point above install/CRT/qt_bin must fail closed.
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
        qt_dummy = tmp_path / 'qt_dummy'
        qt_dummy.mkdir()
        with pytest.raises(mod.MsvcRedistError, match='symlink/reparse point'):
            mod.clean_pyqt5_msvc_dlls(qt_dummy, dlls, selected_dir=expected_crt)
    finally:
        _os.lstat = old_lstat


def test_select_msvc_redist_clean_pyqt5_and_github_env(tmp_path, monkeypatch):
    mod = _load_select_msvc()
    vs_root = tmp_path / 'vs'
    crt, all_versions = _write_crt_dir(vs_root, '14.44.35211', _default_dll_specs((14, 44, 35211, 0)))

    qt_bin = tmp_path / 'qt_bin'
    qt_bin.mkdir()
    # Add an extra runtime DLL with no counterpart in crt -> must fail closed BEFORE deleting anything.
    (qt_bin / 'msvcp140.dll').write_bytes(b'old')
    (qt_bin / 'msvcp140_atomic_wait.dll').write_bytes(b'old-extra')
    with pytest.raises(mod.MsvcRedistError, match='msvcp140_atomic_wait.dll'):
        mod.clean_pyqt5_msvc_dlls(qt_bin, {'msvcp140.dll': crt / 'msvcp140.dll'})
    assert (qt_bin / 'msvcp140.dll').exists()
    assert (qt_bin / 'msvcp140_atomic_wait.dll').exists()

    # --pyqt5-bin pointing to the selected Redist directory itself must fail closed.
    with pytest.raises(mod.MsvcRedistError, match='matches selected MSVC Redist directory'):
        mod.clean_pyqt5_msvc_dlls(crt, {'msvcp140.dll': crt / 'msvcp140.dll'}, selected_dir=crt)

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

    # Now add the counterpart and verify clean + env export.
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
        '--clean-pyqt5',
        '--pyqt5-bin', str(qt_bin),
    ])
    assert rc == 0
    assert not (qt_bin / 'msvcp140.dll').exists()
    assert not (qt_bin / 'msvcp140_atomic_wait.dll').exists()
    env_text = gh_env.read_text(encoding='utf-8')
    assert f'LABELIMG_MSVC_REDIST_DIR={crt}' in env_text
    assert 'msvcp140_atomic_wait.dll' in env_text
    assert 'vcruntime140_1.dll' in env_text
    assert gh_path.read_text(encoding='utf-8').strip() == str(crt)

    # Default --clean-pyqt5 route (without --pyqt5-bin) must preserve unresolved
    # PyQt5.__file__ path so symlink/reparse ancestors are refused before deletion.
    import os as _os
    import sys as _sys
    import types as _types
    fake_pkg_dir = tmp_path / 'fake_pyqt5_parent' / 'PyQt5'
    fake_qt_bin = fake_pkg_dir / 'Qt5' / 'bin'
    fake_qt_bin.mkdir(parents=True)
    fake_dll = fake_qt_bin / 'msvcp140.dll'
    fake_dll.write_bytes(b'old')
    fake_mod = _types.SimpleNamespace(__file__=str(fake_pkg_dir / '__init__.py'))
    monkeypatch.setitem(_sys.modules, 'PyQt5', fake_mod)
    assert mod._default_pyqt5_qt_bin() == fake_qt_bin

    real_lstat = _os.lstat
    monkeypatch.setattr(
        _os,
        'lstat',
        lambda path: _types.SimpleNamespace(st_file_attributes=0x400)
        if Path(path) == fake_pkg_dir.parent
        else real_lstat(path),
    )
    rc_redirected = mod.main([
        '--vswhere', str(vswhere),
        '--clean-pyqt5',
    ])
    assert rc_redirected == 1
    assert fake_dll.exists()


def _load_spec_policy():
    spec_path = REPO_ROOT / 'labelImg.spec'
    source = spec_path.read_text(encoding='utf-8')
    tree = ast.parse(source, filename=str(spec_path))
    wanted_names = {
        '_SELECT_MSVC_PATH', '_SELECT_MSVC_SPEC', '_select_msvc',
        '_MSVC_RUNTIME_RE', '_CORE_MSVC_DLLS', '_PE_MACHINE_AMD64', '_QT_BIN',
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
        ('PyQt5\\Qt5\\bin\\msvcp140.dll', str(tmp_path / 'old_msvcp140.dll'), 'BINARY'),
        ('numpy.libs/msvcp140-0123456789abcdef0123456789abcdef.dll', str(numpy_mangled), 'BINARY'),
    ]

    # Pinned CI build preserves delvewheel-mangled numpy DLL and injects required + core DLLs from pinned dir.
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
    assert 'PyQt5\\Qt5\\bin\\msvcp140.dll' not in out_map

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
    marker = '      - name: Inventory the final exe and collect licences\n'
    block = rel_text.split(marker, 1)[1].split("          '@ | python -", 1)[0]
    py_src = '\n'.join(line[10:] for line in block.split("        run: |\n          @'\n", 1)[1].splitlines())
    ns = {'re': __import__('re'), 'subprocess': __import__('subprocess')}
    tree = ast.parse(py_src)
    wanted = {'SHA40_RE', 'RELEASE_TAG_RE', 'resolve_release_ref', 'expand_and_validate_urls'}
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
    (fallback_py / 'license.rst').write_text('PSF\n', encoding='utf-8')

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
    assert 'Install Qt runtime libraries (Linux)' in build_dist
    assert 'pip install dist/python/*.whl' in build_dist
    assert '--no-deps --no-index dist/python/*.whl' not in build_dist
    assert 'LABELIMG_SELF_TEST: ${{ runner.temp }}/selftest-wheel.json' in build_dist
    assert '"$venv/bin/labelImg"' in build_dist
    assert "d['frozen'] is False" in build_dist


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

    binaries, modules, hashes = mod.read_carchive_contents(tmp_path / 'dummy-bin')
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
        return mod.read_carchive_contents(tmp_path / 'dummy-bin')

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
    import io
    import sys
    import types
    from zipfile import ZipFile

    mod = _load_collect_linux_notices()

    def _make_zip(members):
        buf = io.BytesIO()
        with ZipFile(buf, 'w') as zf:
            for member in members:
                zf.writestr(member, b'bytecode')
        return buf.getvalue()

    def _run_toc(toc, payloads):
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
        return mod.read_carchive_contents(tmp_path / 'dummy-bin')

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

    # Unexpected non-bytecode file in base_library.zip fails closed.
    with pytest.raises(mod.LinuxNoticeError, match='unexpected non-bytecode entry'):
        _run_toc(
            {'base_library.zip': (0, 0, 0, 0, 'x', 'base_library.zip')},
            {'base_library.zip': _make_zip(['payload.bin'])},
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
    (fb / 'license.rst').write_text('PSF\n', encoding='utf-8')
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
    (fb / 'license.rst').write_text('PSF\n', encoding='utf-8')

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
