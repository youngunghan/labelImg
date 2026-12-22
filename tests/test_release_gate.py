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
