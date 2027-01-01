"""Packaging, AST import audit, release checksum, and workflow tests."""

import ast
import email.parser
import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import venv
from zipfile import ZipFile

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
STDLIB_NAMES = getattr(sys, 'stdlib_module_names', None)
_STDLIB_DIRS = tuple(
    os.path.normcase(os.path.realpath(p))
    for p in (sysconfig.get_path('stdlib'), sysconfig.get_path('platstdlib'), os.path.join(sys.base_prefix, 'DLLs'))
    if p
)
_SITE_DIRS = tuple(
    os.path.normcase(os.path.realpath(p))
    for p in (sysconfig.get_path('purelib'), sysconfig.get_path('platlib'))
    if p
)


def _is_stdlib_module(mod):
    if STDLIB_NAMES is not None:
        return mod in STDLIB_NAMES
    if mod in sys.builtin_module_names:
        return True
    spec = importlib.util.find_spec(mod)
    if spec is None:
        return False
    if spec.origin in ('built-in', 'frozen'):
        return True
    if not spec.origin:
        return False
    origin_real = os.path.normcase(os.path.realpath(spec.origin))
    if any(origin_real.startswith(s + os.sep) for s in _SITE_DIRS):
        return False
    return any(origin_real.startswith(s + os.sep) for s in _STDLIB_DIRS)
OPTIONAL_NON_BASE = frozenset({'onnxruntime', 'numpy', 'pandas'})
BUILD_BLOCKED_PACKAGES = ('lxml', 'numpy', 'onnxruntime', 'pandas', 'pytest', 'docutils')


def _top_level_imports(path):
    """Yield imported top-level module names from module-level statements."""
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name.split('.', 1)[0]
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                yield node.module.split('.', 1)[0]


def _all_imports(path):
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name.split('.', 1)[0]
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                yield node.module.split('.', 1)[0]


def test_is_stdlib_module_fallback_without_stdlib_module_names(monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], 'STDLIB_NAMES', None)
    assert _is_stdlib_module('os') is True
    assert _is_stdlib_module('unicodedata') is True
    assert _is_stdlib_module('PySide6') is False
    assert _is_stdlib_module('libs') is False


def test_ast_import_audit_matches_declared_dependencies():
    build_resources = REPO_ROOT / 'libs' / 'build_resources.py'
    build_top_imports = set(_top_level_imports(build_resources))
    assert 'PySide6' not in build_top_imports, 'build_resources.py must import PySide6 lazily'

    build_imports = set(_all_imports(build_resources))
    pyproject_text = (REPO_ROOT / 'pyproject.toml').read_text(encoding='utf-8')
    assert 'pyside6' in pyproject_text.lower()
    # Cross-check every non-stdlib import inside build_resources.py (including lazy imports).
    for mod in build_imports:
        if _is_stdlib_module(mod):
            continue
        assert mod == 'PySide6', f'build_resources.py has undeclared non-stdlib import {mod!r}'

    # Also ensure build_resources.py only imports the top-level PySide6 package.
    tree = ast.parse(build_resources.read_text(encoding='utf-8'), filename=str(build_resources))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith('PySide6'):
            raise AssertionError(f'Unexpected PySide6 submodule import: {node.module}')

    allowed_non_stdlib = {'PySide6', 'shiboken6', 'lxml', 'libs', 'labelImg', 'resources'}
    py_files = [REPO_ROOT / 'labelImg.py'] + sorted((REPO_ROOT / 'libs').rglob('*.py'))
    for py_file in py_files:
        if py_file.name == 'resources.py':
            continue
        for mod in _top_level_imports(py_file):
            assert mod not in OPTIONAL_NON_BASE, (
                f'{py_file.relative_to(REPO_ROOT)} imports optional {mod} at module top level'
            )
            if not _is_stdlib_module(mod):
                assert mod in allowed_non_stdlib, (
                    f'{py_file.relative_to(REPO_ROOT)} has unexpected top-level import {mod!r}'
                )


def _copy_package_source(dst):
    dst.mkdir(parents=True, exist_ok=True)
    for name in (
        '__init__.py', 'labelImg.py', 'setup.py', 'pyproject.toml', 'MANIFEST.in',
        'LICENSE', 'README.rst', 'HISTORY.rst', 'CONTRIBUTING.rst', 'SECURITY.md',
        'CODE_OF_CONDUCT.md', 'THIRD_PARTY_NOTICES.md', 'resources.qrc',
    ):
        shutil.copy2(REPO_ROOT / name, dst / name)
    for directory in ('data', 'resources'):
        shutil.copytree(REPO_ROOT / directory, dst / directory)
    shutil.copytree(
        REPO_ROOT / 'libs', dst / 'libs',
        ignore=shutil.ignore_patterns('resources.py', '__pycache__', '*.pyc'),
    )
    # Seed representative excluded files so sdist/wheel exclusion assertions
    # actually exercise MANIFEST.in and setup.py find_packages(exclude=...).
    (dst / 'libs' / 'resources.py').write_text('# stale generated resources\n', encoding='utf-8')
    (dst / 'tests').mkdir()
    (dst / 'tests' / '__init__.py').write_text('', encoding='utf-8')
    (dst / 'tests' / 'test_dummy.py').write_text('def test_dummy(): pass\n', encoding='utf-8')
    (dst / 'build-tools').mkdir()
    (dst / 'build-tools' / 'README.md').write_text('deprecated\n', encoding='utf-8')


def test_sdist_to_extracted_wheel_and_offline_clean_venv(tmp_path):
    pytest.importorskip('setuptools')
    # setuptools >= 70.1 bundles bdist_wheel directly; older versions need `wheel`.
    from setuptools import __version__ as st_version

    parts = tuple(int(p) for p in st_version.split('.')[:2] if p.isdigit())
    if parts < (70, 1):
        pytest.importorskip('wheel')

    src = tmp_path / 'src'
    sdist_out = tmp_path / 'sdist_out'
    unpacked = tmp_path / 'sdist_unpacked'
    wheel_out = tmp_path / 'wheel_out'
    blocker_dir = tmp_path / 'blocker'
    for d in (sdist_out, unpacked, wheel_out, blocker_dir):
        d.mkdir()
    _copy_package_source(src)

    # Step 1: build sdist.
    subprocess.run(
        [sys.executable, '-c',
         f"import setuptools.build_meta as m; print(m.build_sdist({str(sdist_out)!r}))"],
        cwd=str(src), check=True, capture_output=True, text=True,
    )
    sdists = list(sdist_out.glob('*.tar.gz'))
    assert len(sdists) == 1

    # Step 2: inspect sdist members and extract into a clean directory.
    with tarfile.open(sdists[0], 'r:gz') as tf:
        names = [m.name.split('/', 1)[1] for m in tf.getmembers() if '/' in m.name]
        for expected in (
            'pyproject.toml', 'setup.py', 'MANIFEST.in', 'LICENSE', 'README.rst',
            'HISTORY.rst', 'CONTRIBUTING.rst', 'SECURITY.md', 'CODE_OF_CONDUCT.md',
            'THIRD_PARTY_NOTICES.md', 'resources.qrc', 'data/predefined_classes.txt', 'libs/build_resources.py',
        ):
            assert expected in names, f'Missing from sdist: {expected}'
        assert 'libs/resources.py' not in names
        assert not any(n.startswith('tests/') for n in names)
        assert not any(n.startswith('build-tools/') for n in names)
        if sys.version_info >= (3, 12):
            tf.extractall(unpacked, filter='data')
        else:
            tf.extractall(unpacked)

    sdist_roots = [p for p in unpacked.iterdir() if p.is_dir()]
    assert len(sdist_roots) == 1
    extracted_src = sdist_roots[0]

    # Step 3: build wheel exclusively from the extracted sdist with an import blocker
    # rejecting non-build-system third-party packages.
    blocker = blocker_dir / 'sitecustomize.py'
    blocker.write_text(
        "import sys\n"
        f"BLOCKED = {BUILD_BLOCKED_PACKAGES!r}\n"
        "class _Blocker:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        top = fullname.split('.', 1)[0]\n"
        "        if top in BLOCKED:\n"
        "            raise ImportError(f'Blocked non-build dependency during wheel build: {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Blocker())\n",
        encoding='utf-8',
    )
    env = dict(os.environ)
    env['PYTHONPATH'] = str(blocker_dir)
    subprocess.run(
        [sys.executable, '-c',
         f"import setuptools.build_meta as m; print(m.build_wheel({str(wheel_out)!r}))"],
        cwd=str(extracted_src), env=env, check=True, capture_output=True, text=True,
    )
    wheels = list(wheel_out.glob('*.whl'))
    assert len(wheels) == 1

    # Step 4: inspect wheel archive contents and metadata.
    with ZipFile(wheels[0]) as zf:
        wnames = set(zf.namelist())
        assert 'libs/resources.py' in wnames
        assert 'labelImg/data/predefined_classes.txt' in wnames
        assert 'labelImg/labelImg.py' in wnames
        assert not any(n.startswith('tests/') for n in wnames)
        resources_src = zf.read('libs/resources.py').decode('utf-8')
        assert '# LABELIMG_RESOURCES_SHA256: ' in resources_src
        assert 'qt_resource_data' in resources_src
        entry_points = next(n for n in wnames if n.endswith('.dist-info/entry_points.txt'))
        assert 'labelImg = labelImg.labelImg:main' in zf.read(entry_points).decode('utf-8')
        meta_path = next(n for n in wnames if n.endswith('.dist-info/METADATA'))
        meta = email.parser.Parser().parsestr(zf.read(meta_path).decode('utf-8'))
        assert meta['Requires-Python'] == '>=3.8'
        assert meta['Home-page'] == 'https://github.com/youngunghan/labelImg'
        requires = meta.get_all('Requires-Dist', [])
        assert any(r.lower().replace(' ', '') == 'pyside6>=6.5' for r in requires)
        assert any(r.lower().startswith('lxml') for r in requires)
        assert 'ai' in meta.get_all('Provides-Extra', [])

    # Step 5: offline install into a clean venv (no --system-site-packages).
    venv_dir = tmp_path / 'venv'
    venv.EnvBuilder(clear=True, with_pip=True, system_site_packages=False).create(venv_dir)
    venv_bin = venv_dir / ('Scripts' if os.name == 'nt' else 'bin')
    venv_py = venv_bin / ('python.exe' if os.name == 'nt' else 'python')
    subprocess.run(
        [str(venv_py), '-m', 'pip', 'install', '--no-deps', '--no-index', str(wheels[0])],
        check=True, capture_output=True, text=True,
    )
    check_script = (
        "import importlib, importlib.metadata as md, pathlib, sys\n"
        "assert sys.prefix != sys.base_prefix\n"
        "dist = md.distribution('labelImg')\n"
        "assert dist.metadata['Name'].lower() == 'labelimg'\n"
        "assert any(ep.name == 'labelImg' and ep.value == 'labelImg.labelImg:main' for ep in dist.entry_points)\n"
        "for mod in ('libs.build_resources', 'libs.settings', 'libs.yolo_io', 'libs.create_ml_io',\n"
        "            'libs.inference.types', 'libs.inference.registry'):\n"
        "    importlib.import_module(mod)\n"
        "res_path = pathlib.Path(dist.locate_file('libs/resources.py'))\n"
        "res_text = res_path.read_text(encoding='utf-8')\n"
        "assert '# LABELIMG_RESOURCES_SHA256: ' in res_text and 'qt_resource_data' in res_text\n"
        "classes = pathlib.Path(dist.locate_file('labelImg/data/predefined_classes.txt'))\n"
        "assert classes.is_file() and classes.read_text(encoding='utf-8').strip()\n"
    )
    venv_env = {k: v for k, v in os.environ.items() if k.upper() in {'PATH', 'SYSTEMROOT', 'TEMP', 'TMP'}}
    subprocess.run(
        [str(venv_py), '-c', check_script],
        cwd=str(tmp_path), env=venv_env, check=True, capture_output=True, text=True,
    )
    console_candidates = [venv_bin / 'labelImg.exe', venv_bin / 'labelImg']
    assert any(p.is_file() for p in console_candidates)


def test_release_checksums_helper_positive_and_negative(tmp_path):
    script = REPO_ROOT / 'tools' / 'release_checksums.py'
    exe = tmp_path / 'labelImg.exe'
    notices = tmp_path / 'labelImg-third-party-notices.zip'
    exe.write_bytes(b'EXE_BYTES')
    notices.write_bytes(b'ZIP_BYTES')

    def run(*args):
        return subprocess.run(
            [sys.executable, str(script), *args],
            capture_output=True, text=True, check=False,
        )

    assert run('write', str(exe), str(notices)).returncode == 0
    assert run('verify', str(exe), str(notices)).returncode == 0

    exe_sha = tmp_path / 'labelImg.exe.sha256'
    valid_digest = exe_sha.read_text(encoding='ascii').strip()
    assert re.fullmatch(r'[a-f0-9]{64}', valid_digest)

    # Uppercase hex must fail strict lowercase check.
    exe_sha.write_text(valid_digest.upper() + '\n', encoding='ascii')
    assert run('verify', str(exe)).returncode != 0

    # Truncated / non-hex / whitespace-padded / missing-newline / extra-line digests must fail.
    for bad_content in (
        'abc123\n',
        'z' * 64 + '\n',
        ' ' + valid_digest + '\n',
        valid_digest + ' \n',
        valid_digest,
        valid_digest + '\n\n',
    ):
        exe_sha.write_text(bad_content, encoding='ascii')
        assert run('verify', str(exe)).returncode != 0, f'Expected rejection for {bad_content!r}'

    # Restore valid digest, then tamper with target file bytes.
    exe_sha.write_text(valid_digest + '\n', encoding='ascii')
    exe.write_bytes(b'TAMPERED!')
    assert run('verify', str(exe)).returncode != 0

    # Missing target or missing checksum file must fail.
    assert run('verify', str(tmp_path / 'missing.exe')).returncode != 0
    exe_sha.unlink()
    exe.write_bytes(b'EXE_BYTES')
    assert run('verify', str(exe)).returncode != 0


def test_publish_checksum_bash_snippet_and_workflow_structure(tmp_path):
    assert not (REPO_ROOT / '.github' / 'workflows' / 'package.yml').exists()
    ci_text = (REPO_ROOT / '.github' / 'workflows' / 'ci.yml').read_text(encoding='utf-8')
    rel_text = (REPO_ROOT / '.github' / 'workflows' / 'release.yml').read_text(encoding='utf-8')

    assert 'permissions:\n  contents: read' in ci_text
    assert not re.search(r'uses:\s*actions/[^@\s]+@v\d+', ci_text)
    expected_pins = {
        'actions/checkout': '3d3c42e5aac5ba805825da76410c181273ba90b1',
        'actions/setup-python': '6d4fd22b20465ccc0f7354476588e8df7c9ca0e0',
        'actions/upload-artifact': 'cf430e030ddbb5b0abf93d22962f4752f3646cd9',
        'actions/download-artifact': '9000827ccba6bdab643e8b6fd33ac0654aef8333',
        'actions/attest-build-provenance': '4d101475d8b20a2381f78447822ac1eab6504dd8',
        'softprops/action-gh-release': '4b16ca36ffa01f3b44351ceb81325d21f48602d5',
    }
    for wf_name, wf_text, expected_actions in (
        ('ci.yml', ci_text, {'actions/checkout', 'actions/setup-python'}),
        ('release.yml', rel_text, set(expected_pins.keys())),
    ):
        uses_refs = re.findall(r'^\s*(?:-\s+)?uses:\s*([^\s#]+)', wf_text, re.MULTILINE)
        assert uses_refs, f'No uses: entries found in {wf_name}'
        seen_actions = set()
        for ref in uses_refs:
            assert '@' in ref, f'Unpinned action ref in {wf_name}: {ref!r}'
            action, sha = ref.split('@', 1)
            assert action in expected_pins, f'Unexpected action in {wf_name}: {action!r}'
            assert sha == expected_pins[action], (
                f'{wf_name} {action} pinned to {sha!r}, expected {expected_pins[action]!r}'
            )
            seen_actions.add(action)
        assert seen_actions == expected_actions
    assert "'3.13'" in ci_text
    assert 'python -m build --sdist' in ci_text
    assert 'python -m build --wheel' in ci_text
    assert 'python -m libs.build_resources --force' in ci_text
    banned_cmd = 'pip install ' + 'labelImg[ai]'
    assert banned_cmd not in ci_text
    assert 'docutils' in ci_text
    assert 'pygments' in ci_text
    assert 'pip install pyqt5 ' not in ci_text
    assert ci_text.count("'PySide6>=6.5'") == 2
    assert 'PySide6>=6.5' in (REPO_ROOT / 'setup.py').read_text(encoding='utf-8')
    assert 'PySide6>=6.5' in (REPO_ROOT / 'pyproject.toml').read_text(encoding='utf-8')
    assert 'PySide6>=6.5' in (REPO_ROOT / 'requirements' / 'requirements-linux-python3.txt').read_text(encoding='utf-8')

    for expected_path in (
        'resources/**', 'requirements/**', 'third_party_licenses/**',
        'THIRD_PARTY_NOTICES.md', 'LICENSE', 'tools/check_release_version.py',
        'tools/collect_linux_notices.py', 'tools/release_checksums.py', 'tests/**',
    ):
        assert expected_path in rel_text
    assert 'python tools/release_checksums.py write' in rel_text
    assert 'python tools/release_checksums.py verify' in rel_text
    assert 'build-linux:' in rel_text
    assert 'build-dist:' in rel_text
    assert 'id-token: write' in rel_text
    assert 'attestations: write' in rel_text
    assert 'WINDOWS_SIGNING_CERT_PFX_BASE64' in rel_text
    assert 'WINDOWS_SIGNING_CERT_PASSWORD' in rel_text
    assert 'signtool.exe' in rel_text
    assert 'dist/labelImg-windows-x86_64.zip' in rel_text
    assert 'dist/labelImg-windows-x86_64.zip.sha256' in rel_text
    assert 'dist/labelImg-third-party-notices.zip.sha256' in rel_text
    assert 'dist/labelImg-linux-x86_64.tar.gz' in rel_text
    assert 'dist/labelImg-linux-x86_64-third-party-notices.zip' in rel_text
    assert 'WHEEL_PATH' in rel_text
    assert 'SDIST_PATH' in rel_text
    assert '${{ env.WHEEL_PATH }}' in rel_text
    assert '${{ env.SDIST_PATH }}' in rel_text

    # Extract exact bash snippet from publish job.
    marker = '      - name: Check downloaded release files for corruption\n'
    assert marker in rel_text
    after = rel_text.split(marker, 1)[1].split('\n      - name: Verify publication eligibility and release-hold lift', 1)[0]
    run_block = after.split('        run: |\n', 1)[1]
    snippet = '\n'.join(line[10:] for line in run_block.splitlines())

    bash_exe = shutil.which('bash')
    sha256sum_exe = shutil.which('sha256sum')
    if bash_exe and sha256sum_exe:
        dist = tmp_path / 'dist'
        py_dist = dist / 'python'
        py_dist.mkdir(parents=True)
        win_zip = dist / 'labelImg-windows-x86_64.zip'
        notices = dist / 'labelImg-third-party-notices.zip'
        linux_tar = dist / 'labelImg-linux-x86_64.tar.gz'
        linux_notices = dist / 'labelImg-linux-x86_64-third-party-notices.zip'
        whl = py_dist / 'labelImg-1.8.6+fork.15-py3-none-any.whl'
        sdist = py_dist / 'labelimg-1.8.6+fork.15.tar.gz'
        targets = (win_zip, notices, linux_tar, linux_notices, whl, sdist)
        for target in targets:
            target.write_bytes(target.name.encode('ascii'))
        subprocess.run(
            [sys.executable, str(REPO_ROOT / 'tools' / 'release_checksums.py'),
             'write', *(str(t) for t in targets)],
            check=True,
        )
        ok = subprocess.run([bash_exe, '-eo', 'pipefail', '-c', snippet], cwd=str(tmp_path), capture_output=True, text=True)
        assert ok.returncode == 0, ok.stderr

        # Embedded NUL byte in checksum file must be rejected.
        win_sha_path = dist / 'labelImg-windows-x86_64.zip.sha256'
        win_good = win_sha_path.read_bytes()
        win_sha_path.write_bytes(win_good[:10] + b'\x00' + win_good[10:])
        bad_nul = subprocess.run([bash_exe, '-eo', 'pipefail', '-c', snippet], cwd=str(tmp_path), capture_output=True, text=True)
        assert bad_nul.returncode != 0

        # Corrupt first artifact (labelImg-windows-x86_64.zip) must be rejected.
        win_sha_path.write_bytes(win_good)
        win_zip.write_bytes(b'CORRUPT_ZIP')
        bad_exe = subprocess.run([bash_exe, '-eo', 'pipefail', '-c', snippet], cwd=str(tmp_path), capture_output=True, text=True)
        assert bad_exe.returncode != 0
        win_zip.write_bytes(win_zip.name.encode('ascii'))

        # Double-newline digest (66 bytes) must be rejected by the publish snippet.
        sha_path = dist / 'labelImg-third-party-notices.zip.sha256'
        good = sha_path.read_text(encoding='ascii')
        sha_path.write_text(good + '\n', encoding='ascii')
        bad_nl = subprocess.run([bash_exe, '-eo', 'pipefail', '-c', snippet], cwd=str(tmp_path), capture_output=True, text=True)
        assert bad_nl.returncode != 0

        # Uppercase digest on Linux tarball must be rejected.
        sha_path.write_text(good, encoding='ascii')
        linux_sha_path = dist / 'labelImg-linux-x86_64.tar.gz.sha256'
        linux_good = linux_sha_path.read_text(encoding='ascii')
        linux_sha_path.write_text(linux_good.upper(), encoding='ascii')
        bad_case = subprocess.run([bash_exe, '-eo', 'pipefail', '-c', snippet], cwd=str(tmp_path), capture_output=True, text=True)
        assert bad_case.returncode != 0
        linux_sha_path.write_text(linux_good, encoding='ascii')

        # Corrupt wheel bytes must be rejected.
        whl.write_bytes(b'CORRUPT_WHEEL')
        bad_whl = subprocess.run([bash_exe, '-eo', 'pipefail', '-c', snippet], cwd=str(tmp_path), capture_output=True, text=True)
        assert bad_whl.returncode != 0
        whl.write_bytes(whl.name.encode('ascii'))

        # Extra wheel must fail exact-count check.
        extra_whl = py_dist / 'extra-1.0.0-py3-none-any.whl'
        extra_whl.write_bytes(b'EXTRA')
        bad_count = subprocess.run([bash_exe, '-eo', 'pipefail', '-c', snippet], cwd=str(tmp_path), capture_output=True, text=True)
        assert bad_count.returncode != 0
        extra_whl.unlink()

        # Orphan checksum file in dist/python must fail exact-count check.
        orphan_sha = py_dist / 'orphan.whl.sha256'
        orphan_sha.write_text('0' * 64 + '\n', encoding='ascii')
        bad_orphan = subprocess.run([bash_exe, '-eo', 'pipefail', '-c', snippet], cwd=str(tmp_path), capture_output=True, text=True)
        assert bad_orphan.returncode != 0
    else:
        assert "tr -d '\\0'" in snippet
        assert '^[a-f0-9]{64}$' in snippet
        assert 'sha256sum --check' in snippet
        assert 'dist/labelImg-windows-x86_64.zip' in snippet
        assert 'dist/labelImg-third-party-notices.zip' in snippet
        assert 'dist/labelImg-linux-x86_64.tar.gz' in snippet
        assert 'dist/python/*.whl' in snippet


def test_rst_documents_valid_with_docutils():
    docutils_core = pytest.importorskip('docutils.core')
    import io

    errors = []
    for name in ('README.rst', 'CONTRIBUTING.rst'):
        stream = io.StringIO()
        docutils_core.publish_parts(
            (REPO_ROOT / name).read_text(encoding='utf-8'),
            writer_name='html',
            settings_overrides={
                'report_level': 2,
                'halt_level': 5,
                'warning_stream': stream,
            },
        )
        output = stream.getvalue().strip()
        if output:
            errors.append(f'{name}:\n{output}')
    assert not errors, '\n\n'.join(errors)
