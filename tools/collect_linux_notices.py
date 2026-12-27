#!/usr/bin/env python
"""Collect and verify third-party licence notices for the Linux PyInstaller build.

Inspects the PyInstaller binary's CArchive, collects licence/notice texts for
every pinned runtime distribution (failing closed if any runtime component has
zero licence files), maps any bundled system shared libraries to Debian package
copyright files via ``dpkg -S``, and writes an indexed notices ZIP with strict
git/tag provenance in ``index.json``.

Scope note: this script enforces third-party licence-notice completeness,
binary SHA-256 ownership, and exact dotted module-name ownership within the
pinned CI build environment (matching the Windows licence gate in
``.github/workflows/release.yml``). End-to-end build-artifact integrity
attestation is performed by ``actions/attest-build-provenance`` in the
``publish`` job.
"""

from __future__ import annotations

import argparse
import hashlib
from importlib import metadata
import io
import json
import os
from pathlib import Path
import posixpath
import re
import subprocess
import sys
import sysconfig
import tempfile
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile


SHA40_RE = re.compile(r'^[0-9a-f]{40}$')
RELEASE_TAG_RE = re.compile(r'^[Vv][0-9A-Za-z._+-]+$')
HEAD_REF_RE = re.compile(r'^refs/heads/[A-Za-z0-9._/-]+$')
PULL_REF_RE = re.compile(r'^refs/pull/\d+/merge$')
BUILD_ONLY_PINS = frozenset({
    'altgraph',
    'flatbuffers',
    'packaging',
    'protobuf',
    'pyinstaller-hooks-contrib',
    'setuptools',
})
BUILD_ONLY_IMPORT_PREFIXES: Dict[str, Tuple[str, ...]] = {
    'altgraph': ('altgraph',),
    'flatbuffers': ('flatbuffers',),
    'packaging': ('packaging',),
    'protobuf': ('google.protobuf',),
    'pyinstaller-hooks-contrib': ('_pyinstaller_hooks_contrib',),
    'setuptools': ('setuptools', 'pkg_resources'),
}
LICENCE_NAME_RE = re.compile(
    r'^(license|licence|copying|notice|third[_ -]?party[_ -]?notices)([._-][a-z0-9._-]+)?$',
    re.IGNORECASE,
)
REPO_FALLBACK_LICENCES: Dict[str, Tuple[str, ...]] = {
    'pyqt5': ('third_party_licenses/PyQt5-5.15.11/LICENSE',),
    'cpython': ('third_party_licenses/cpython-license-rst-3.12.10/license.rst',),
}
SYSTEM_LIB_SEARCH_DIRS = (
    '/usr/lib/x86_64-linux-gnu',
    '/lib/x86_64-linux-gnu',
    '/usr/lib',
    '/lib',
)
DPKG_DIVERSION_FROM_RE = re.compile(r'^diversion by (\S+) from: (.+)$')
DPKG_DIVERSION_TO_RE = re.compile(r'^diversion by (\S+) to: (.+)$')


class LinuxNoticeError(RuntimeError):
    """Raised when Linux notice collection or provenance validation fails."""


def normalize_distribution(name: str) -> str:
    return re.sub(r'[-_.]+', '-', name).casefold()


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def git_rev_parse(target: str, repo_root: Path) -> str:
    proc = subprocess.run(
        ['git', 'rev-parse', '--verify', target],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise LinuxNoticeError(f'git rev-parse failed for {target}: {proc.stderr.strip()}')
    return proc.stdout.strip().lower()


def resolve_release_ref(
    raw_ref: str,
    raw_sha: str,
    head_sha: str,
    resolve_tag_commit: Callable[[str], str],
) -> Tuple[str, str]:
    sha = (raw_sha or '').strip().lower()
    head = (head_sha or '').strip().lower()
    if not SHA40_RE.fullmatch(sha):
        raise LinuxNoticeError(f'Invalid GITHUB_SHA: {raw_sha!r}')
    if not SHA40_RE.fullmatch(head):
        raise LinuxNoticeError(f'Invalid HEAD SHA: {head_sha!r}')
    if sha != head:
        raise LinuxNoticeError(f'GITHUB_SHA ({sha}) does not match checked-out HEAD ({head})')
    ref = (raw_ref or '').strip()
    if not ref:
        raise LinuxNoticeError('Missing RELEASE_REF')
    if ref.startswith('refs/tags/'):
        tag = ref[len('refs/tags/'):]
        if not RELEASE_TAG_RE.fullmatch(tag):
            raise LinuxNoticeError(f'Invalid release tag: {tag!r}')
        tag_commit = (resolve_tag_commit(ref) or '').strip().lower()
        if not SHA40_RE.fullmatch(tag_commit):
            raise LinuxNoticeError(f'Could not resolve commit SHA for tag {ref}')
        if tag_commit != head:
            raise LinuxNoticeError(f'Tag {ref} resolves to {tag_commit}, expected HEAD {head}')
        return tag, head
    if HEAD_REF_RE.fullmatch(ref) and '..' not in ref and not ref.endswith('/'):
        return head, head
    if PULL_REF_RE.fullmatch(ref):
        return head, head
    raise LinuxNoticeError(f'Invalid RELEASE_REF: {raw_ref!r}')


def parse_requirements_pins(path: Path) -> Dict[str, str]:
    pins: Dict[str, str] = {}
    for raw_line in path.read_text(encoding='utf-8').splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#'):
            continue
        if '==' not in line:
            raise LinuxNoticeError(f'Expected pinned requirement (name==version), found {line!r}')
        name, version = line.split('==', 1)
        pins[normalize_distribution(name.strip())] = version.strip()
    return pins


def _module_name_from_carchive_entry(norm: str) -> str:
    mod = norm
    for ext in ('.pyc', '.pyo', '.py'):
        if mod.endswith(ext):
            mod = mod[:-len(ext)]
            break
    if mod.endswith('/__init__'):
        mod = mod[:-len('/__init__')]
    return mod.replace('/', '.')


def _module_names_from_relative_path(posix: str) -> set:
    if (
        '.dist-info/' in posix
        or '.data/' in posix
        or '__pycache__/' in posix
        or posix.startswith('__pycache__')
    ):
        return set()
    top = posix.split('/', 1)[0]
    if top.endswith('.libs'):
        return set()
    if posix.startswith('lib-dynload/'):
        base = posix[len('lib-dynload/'):]
        if '/' not in base and base.endswith(('.so', '.pyd')):
            stem = base.split('.', 1)[0]
            return {stem} if stem else set()
        return set()
    if posix.endswith(('.py', '.pyc', '.pyo')):
        mod = _module_name_from_carchive_entry(posix)
    elif posix.endswith(('.so', '.pyd')):
        parent, base = posix.rsplit('/', 1) if '/' in posix else ('', posix)
        stem = base.split('.', 1)[0]
        if not stem:
            return set()
        mod = f"{parent.replace('/', '.')}.{stem}" if parent else stem
    else:
        return set()
    if not mod:
        return set()
    parts = [p for p in mod.split('.') if p]
    return {'.'.join(parts[:i]) for i in range(1, len(parts) + 1)}


def _collect_dist_modules(norm_name: str, dist: metadata.Distribution) -> set:
    modules = set()
    for file_entry in dist.files or ():
        posix = _normalize_archive_path(file_entry.as_posix())
        if posix is None:
            continue
        modules.update(_module_names_from_relative_path(posix))
        if norm_name == 'pyinstaller':
            for pyi_prefix in (
                'PyInstaller/loader/',
                'PyInstaller/hooks/rthooks/',
                'PyInstaller/fake-modules/',
            ):
                if posix.startswith(pyi_prefix):
                    modules.update(_module_names_from_relative_path(posix[len(pyi_prefix):]))
                    break
    return modules


def _collect_stdlib_modules() -> set:
    modules = set(sys.builtin_module_names) | {
        '_frozen_importlib',
        '_frozen_importlib_external',
    }
    seen_roots = set()
    for key in ('stdlib', 'platstdlib'):
        raw = sysconfig.get_path(key)
        if not raw:
            continue
        root = Path(raw)
        try:
            resolved = root.resolve()
        except OSError:
            continue
        if resolved in seen_roots or not resolved.is_dir():
            continue
        seen_roots.add(resolved)
        for dirpath, dirnames, filenames in os.walk(resolved):
            dirnames[:] = [
                d for d in dirnames
                if d not in {'site-packages', 'dist-packages', '__pycache__'}
            ]
            rel_dir = Path(dirpath).relative_to(resolved)
            for fname in filenames:
                if not fname.endswith(('.py', '.pyc', '.pyo', '.so', '.pyd')):
                    continue
                rel = (rel_dir / fname).as_posix() if rel_dir != Path('.') else fname
                modules.update(_module_names_from_relative_path(rel))
    return modules


def _collect_repo_modules(repo_root: Path) -> set:
    modules = {'labelImg'}
    libs_dir = repo_root / 'libs'
    if libs_dir.is_dir():
        for dirpath, dirnames, filenames in os.walk(libs_dir):
            dirnames[:] = [d for d in dirnames if d != '__pycache__']
            rel_dir = Path(dirpath).relative_to(repo_root)
            for fname in filenames:
                if not fname.endswith('.py'):
                    continue
                rel = (rel_dir / fname).as_posix()
                modules.update(_module_names_from_relative_path(rel))
    return modules


def read_carchive_contents(binary_path: Path) -> Tuple[List[str], List[str], Dict[str, str]]:
    """Return sorted ``(bundled_binaries, bundled_modules, binary_hashes)`` from a PyInstaller binary."""
    from PyInstaller.archive.readers import CArchiveReader

    reader = CArchiveReader(str(binary_path))
    binaries = []
    binary_hashes: Dict[str, str] = {}
    all_entries = set()
    symlinks: Dict[str, str] = {}
    modules = set()
    for name, entry in reader.toc.items():
        # PyInstaller 6 CArchive TOC tuple: (pos, dlen, ulen, flag, typcd, name)
        typcd = entry[4] if len(entry) > 4 else ''
        norm = name.replace('\\', '/')
        if typcd in ('b', b'b'):
            all_entries.add(norm)
            binaries.append(norm)
            data = reader.extract(name)
            if data is None:
                raise LinuxNoticeError(f'unreadable CArchive binary entry: {norm!r}')
            binary_hashes[norm] = hashlib.sha256(data).hexdigest()
        elif typcd in ('z', b'z'):
            all_entries.add(norm)
            pyz = reader.open_embedded_archive(name)
            modules.update(str(mod) for mod in pyz.toc.keys())
        elif typcd in ('n', b'n'):
            norm_link = _normalize_archive_path(norm)
            if norm_link is None:
                raise LinuxNoticeError(f'unsafe archive symlink path: {norm!r}')
            data = reader.extract(name)
            if data is None:
                raise LinuxNoticeError(f'unreadable archive symlink: {norm_link!r}')
            if isinstance(data, (bytes, bytearray)):
                target_str = bytes(data).rstrip(b'\x00').decode('utf-8', errors='surrogateescape')
            else:
                target_str = str(data).rstrip('\x00')
            symlinks[norm_link] = target_str
        elif typcd in ('m', b'm', 'M', b'M'):
            all_entries.add(norm)
            modules.add(_module_name_from_carchive_entry(norm))
        elif typcd in ('s', b's'):
            all_entries.add(norm)
            modules.add(_module_name_from_carchive_entry(norm))
        elif typcd in ('o', b'o'):
            all_entries.add(norm)
        else:
            all_entries.add(norm)
            data = reader.extract(name)
            if data is None:
                raise LinuxNoticeError(f'unreadable CArchive data entry: {norm!r}')
            if norm == 'base_library.zip':
                if data is None:
                    raise LinuxNoticeError('unreadable base_library.zip in CArchive')
                try:
                    with ZipFile(io.BytesIO(data), 'r') as zf:
                        for member in zf.infolist():
                            if member.is_dir():
                                continue
                            m_norm = _normalize_archive_path(member.filename)
                            if m_norm is None:
                                raise LinuxNoticeError(
                                    f'unsafe base_library.zip entry: {member.filename!r}'
                                )
                            if m_norm.endswith(('.pyc', '.pyo', '.py')):
                                modules.add(_module_name_from_carchive_entry(m_norm))
                            else:
                                raise LinuxNoticeError(
                                    f'unexpected non-bytecode entry in base_library.zip: {m_norm!r}'
                                )
                except BadZipFile as exc:
                    raise LinuxNoticeError('corrupt base_library.zip in CArchive') from exc
            elif (data is not None and data.startswith(b'\x7fELF')) or is_shared_library_name(norm):
                binaries.append(norm)
                if data is not None:
                    binary_hashes[norm] = hashlib.sha256(data).hexdigest()
            elif norm.endswith(('.py', '.pyc', '.pyo')):
                norm_py = _normalize_archive_path(norm)
                if norm_py is None:
                    raise LinuxNoticeError(f'unsafe bundled Python data entry: {norm!r}')
                modules.add(_module_name_from_carchive_entry(norm_py))

    binaries_set = set(binaries)
    for link_name, raw_target in sorted(symlinks.items()):
        cur = link_name
        target = raw_target
        visited = {link_name}
        while True:
            if not target or '\x00' in target:
                raise LinuxNoticeError(f'unsafe archive symlink {link_name!r} -> {raw_target!r}')
            norm_target = target.replace('\\', '/')
            if norm_target.startswith('/') or (len(norm_target) >= 2 and norm_target[1] == ':'):
                raise LinuxNoticeError(f'unsafe archive symlink {link_name!r} -> {raw_target!r}')
            joined = posixpath.normpath(posixpath.join(posixpath.dirname(cur), norm_target))
            if joined in ('', '.', '..') or joined.startswith('../') or joined.startswith('/'):
                raise LinuxNoticeError(f'unsafe archive symlink {link_name!r} -> {raw_target!r}')
            if joined in visited:
                raise LinuxNoticeError(f'cyclic archive symlink {link_name!r} -> {raw_target!r}')
            if joined in symlinks:
                visited.add(joined)
                cur = joined
                target = symlinks[joined]
                continue
            resolved = joined
            break
        if resolved not in all_entries or (is_shared_library_name(link_name) and resolved not in binaries_set):
            raise LinuxNoticeError(f'dangling archive symlink {link_name!r} -> {raw_target!r}')

    return sorted(binaries_set), sorted(modules), binary_hashes


def read_carchive_binaries(binary_path: Path) -> List[str]:
    """Return sorted archive member names of bundled binary entries."""
    binaries, _modules, _hashes = read_carchive_contents(binary_path)
    return binaries


def find_bundled_build_only_modules(bundled_modules: Iterable[str]) -> List[str]:
    """Return errors for any build-only distribution modules found in PYZ."""
    hits = []
    for mod in sorted(set(bundled_modules)):
        for dist_name, prefixes in sorted(BUILD_ONLY_IMPORT_PREFIXES.items()):
            if any(mod == prefix or mod.startswith(prefix + '.') for prefix in prefixes):
                hits.append(f'build-only distribution {dist_name} is bundled in PYZ: {mod}')
                break
    return hits


def is_shared_library_name(name: str) -> bool:
    base = name.replace('\\', '/').rsplit('/', 1)[-1]
    return base.endswith('.so') or '.so.' in base


def _normalize_archive_path(raw: str) -> Optional[str]:
    if not raw or '\x00' in raw:
        return None
    norm = raw.replace('\\', '/')
    if norm.startswith('/') or (len(norm) >= 2 and norm[1] == ':'):
        return None
    while norm.startswith('./'):
        norm = norm[2:]
    if not norm or norm.endswith('/'):
        return None
    parts = norm.split('/')
    if any(part in ('', '.', '..') for part in parts):
        return None
    return norm


def is_wheel_bundled_binary(
    member_name: str,
    wheel_file_hashes: Dict[str, str],
    expected_sha256: Optional[str],
    *,
    stdlib_dynload_dir: Optional[Path] = None,
    libpython_dirs: Optional[Sequence[str]] = None,
) -> bool:
    if not expected_sha256:
        return False
    norm = _normalize_archive_path(member_name)
    if norm is None:
        return False
    if norm in wheel_file_hashes:
        return wheel_file_hashes[norm] == expected_sha256
    if '/' not in norm and re.fullmatch(
        rf'libpython{sys.version_info.major}\.{sys.version_info.minor}\.so(?:\.[0-9]+)*',
        norm,
    ):
        if libpython_dirs is not None:
            candidates = list(libpython_dirs)
        else:
            base_prefix = Path(sys.base_prefix).resolve()
            candidates = [str(base_prefix / 'lib')]
            libdir = sysconfig.get_config_var('LIBDIR')
            if libdir:
                try:
                    resolved_libdir = Path(libdir).resolve()
                    if _is_within(resolved_libdir, base_prefix):
                        candidates.append(str(resolved_libdir))
                except OSError:
                    pass
        for directory in dict.fromkeys(candidates):
            candidate = Path(directory) / norm
            if candidate.is_file():
                try:
                    if sha256_file(candidate) == expected_sha256:
                        return True
                except OSError:
                    continue
        return False
    base = norm.rsplit('/', 1)[-1]
    dynload_prefixes = (
        'lib-dynload/',
        f'python{sys.version_info.major}.{sys.version_info.minor}/lib-dynload/',
    )
    if any(norm.startswith(prefix) and '/' not in norm[len(prefix):] for prefix in dynload_prefixes):
        if stdlib_dynload_dir is not None:
            dynload_dirs = [stdlib_dynload_dir]
        else:
            dynload_dirs = [
                Path(sys.base_prefix) / 'lib' / f'python{sys.version_info.major}.{sys.version_info.minor}' / 'lib-dynload',
            ]
            platstdlib = sysconfig.get_path('platstdlib')
            if platstdlib:
                dynload_dirs.append(Path(platstdlib) / 'lib-dynload')
        for dynload_dir in dict.fromkeys(dynload_dirs):
            candidate = dynload_dir / base
            if candidate.is_file():
                try:
                    if sha256_file(candidate) == expected_sha256:
                        return True
                except OSError:
                    continue
        return False
    return False


def _is_repo_data_file(
    norm_member: str,
    expected_sha256: Optional[str],
    repo_root: Path,
) -> bool:
    if not expected_sha256 or not norm_member.startswith('data/') or is_shared_library_name(norm_member):
        return False
    try:
        data_root = (repo_root / 'data').resolve()
        candidate = (repo_root / norm_member).resolve()
        if not _is_within(candidate, data_root) or not candidate.is_file():
            return False
        return sha256_file(candidate) == expected_sha256
    except OSError:
        return False


def _parse_dpkg_s_owners(
    stdout: str,
    *,
    expected_basename: Optional[str] = None,
    allowed_realpaths: Optional[set] = None,
) -> set:
    """Parse ``dpkg -S`` output preserving all comma-separated arch-qualified owners."""
    pkgs = set()
    lines = stdout.splitlines()
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        m_from = DPKG_DIVERSION_FROM_RE.match(line)
        if m_from and idx + 1 < len(lines):
            m_to = DPKG_DIVERSION_TO_RE.match(lines[idx + 1])
            if (
                m_to
                and m_to.group(1) == m_from.group(1)
                and m_to.group(2) == m_from.group(2) + '.usr-is-merged'
            ):
                idx += 2
                continue
        idx += 1
        if ': ' not in line:
            continue
        pkg_part, path_part = line.split(': ', 1)
        reported_path = path_part.strip()
        if expected_basename is not None and reported_path.rsplit('/', 1)[-1] != expected_basename:
            continue
        if allowed_realpaths is not None and os.path.realpath(reported_path) not in allowed_realpaths:
            continue
        for pkg in pkg_part.split(','):
            pkg = pkg.strip()
            if pkg:
                pkgs.add(pkg)
    return pkgs


def _default_dpkg_lookup(
    member_name: str,
    expected_sha256: Optional[str] = None,
    *,
    search_dirs: Sequence[str] = SYSTEM_LIB_SEARCH_DIRS,
    doc_root: Path = Path('/usr/share/doc'),
    runner: Optional[Callable[..., subprocess.CompletedProcess]] = None,
) -> Optional[Path]:
    base = member_name.replace('\\', '/').rsplit('/', 1)[-1]
    verified_candidates = []
    for directory in search_dirs:
        candidate = os.path.join(directory, base)
        if not os.path.isfile(candidate):
            continue
        if expected_sha256 is not None:
            try:
                if sha256_file(Path(candidate)) != expected_sha256:
                    continue
            except OSError:
                continue
        verified_candidates.append(candidate)
    if not verified_candidates:
        return None

    verified_realpaths = {os.path.realpath(c) for c in verified_candidates}
    run_fn = subprocess.run if runner is None else runner
    query_targets = []
    for candidate in verified_candidates:
        candidate_real = os.path.realpath(candidate)
        for path in dict.fromkeys((candidate, candidate_real)):
            query_targets.append(path)
            alt = None
            if path.startswith('/usr/lib/'):
                alt = '/lib/' + path[len('/usr/lib/'):]
            elif path.startswith('/lib/'):
                alt = '/usr/lib/' + path[len('/lib/'):]
            if alt is not None and os.path.exists(alt) and os.path.realpath(alt) == candidate_real:
                query_targets.append(alt)

    pkgs = set()
    for target in dict.fromkeys(query_targets):
        proc = run_fn(
            ['dpkg', '-S', target],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            continue
        pkgs.update(_parse_dpkg_s_owners(proc.stdout, allowed_realpaths=verified_realpaths))
    if len(pkgs) != 1:
        return None
    pkg = next(iter(pkgs))
    pkg_base = pkg.split(':', 1)[0]
    for doc_name in (pkg, pkg_base):
        copyright_path = doc_root / doc_name / 'copyright'
        if copyright_path.is_file():
            return copyright_path
    return None


def _collect_dist_licences(
    dist_name: str,
    dist: metadata.Distribution,
    repo_root: Path,
) -> Tuple[List[Tuple[str, bytes]], List[str]]:
    collected: List[Tuple[str, bytes]] = []
    errors: List[str] = []
    seen = set()

    def add(rel_name: str, content: bytes) -> None:
        safe_rel = _normalize_archive_path(rel_name)
        if safe_rel is None:
            errors.append(f'{dist_name}: unsafe licence/notice path: {rel_name!r}')
            return
        if safe_rel not in seen:
            seen.add(safe_rel)
            collected.append((safe_rel, content))

    files = list(dist.files or ())
    for file_entry in files:
        posix = file_entry.as_posix()
        base = posix.rsplit('/', 1)[-1]
        in_dist_info = '.dist-info/' in posix
        in_licenses_dir = '.dist-info/licenses/' in posix
        is_pkg_notice = (
            posix.count('/') <= 2
            and LICENCE_NAME_RE.match(base) is not None
        )
        if in_licenses_dir or (in_dist_info and LICENCE_NAME_RE.match(base)) or is_pkg_notice:
            try:
                located = Path(dist.locate_file(file_entry))
            except OSError as exc:
                errors.append(f'{dist_name}: unreadable licence/notice path {posix}: {exc}')
                continue
            if located.is_dir():
                continue
            if not located.is_file():
                errors.append(f'{dist_name}: licence/notice file missing on disk: {posix}')
                continue
            try:
                data = located.read_bytes()
            except OSError as exc:
                errors.append(f'{dist_name}: unreadable licence/notice file {posix}: {exc}')
                continue
            if not data.strip():
                errors.append(f'{dist_name}: empty licence/notice file: {posix}')
                continue
            add(posix, data)

    for rel_fallback in REPO_FALLBACK_LICENCES.get(normalize_distribution(dist_name), ()):
        fallback_path = repo_root / rel_fallback
        if fallback_path.is_file():
            try:
                data = fallback_path.read_bytes()
            except OSError as exc:
                errors.append(f'{dist_name}: unreadable fallback licence file {rel_fallback}: {exc}')
                continue
            if not data.strip():
                errors.append(f'{dist_name}: empty fallback licence file: {rel_fallback}')
                continue
            add(fallback_path.name, data)
    return collected, errors


def _collect_cpython_licences(repo_root: Path) -> Tuple[List[Tuple[str, bytes]], List[str]]:
    collected: List[Tuple[str, bytes]] = []
    errors: List[str] = []
    candidates = [
        Path(sys.base_prefix) / 'LICENSE.txt',
        Path('/usr/lib') / f'python{sys.version_info.major}.{sys.version_info.minor}' / 'LICENSE.txt',
        repo_root / 'third_party_licenses' / 'cpython-license-rst-3.12.10' / 'license.rst',
    ]
    seen = set()
    for path in candidates:
        if path.is_file() and path.name not in seen:
            try:
                data = path.read_bytes()
            except OSError as exc:
                errors.append(f'CPython: unreadable licence file {path}: {exc}')
                continue
            if not data.strip():
                errors.append(f'CPython: empty licence file {path}')
                continue
            seen.add(path.name)
            collected.append((path.name, data))
    return collected, errors


def collect_linux_notices(
    *,
    binary_path: Path,
    output_zip: Path,
    requirements_path: Path,
    repo_root: Path,
    release_ref: str,
    git_commit: str,
    archive_reader: Optional[Callable[[Path], Sequence[str]]] = None,
    module_reader: Optional[Callable[[Path], Sequence[str]]] = None,
    dpkg_lookup: Optional[Callable[[str, Optional[str]], Optional[Path]]] = None,
    dist_lookup: Optional[Callable[[str], metadata.Distribution]] = None,
    libpython_dirs: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    if not binary_path.is_file():
        raise LinuxNoticeError(f'Missing built Linux binary: {binary_path}')
    notices_md = repo_root / 'THIRD_PARTY_NOTICES.md'
    root_license = repo_root / 'LICENSE'
    if not notices_md.is_file() or not root_license.is_file():
        raise LinuxNoticeError('Missing THIRD_PARTY_NOTICES.md or LICENSE in repo root')
    try:
        notices_md_bytes = notices_md.read_bytes()
        root_license_bytes = root_license.read_bytes()
    except OSError as exc:
        raise LinuxNoticeError(f'Unreadable THIRD_PARTY_NOTICES.md or LICENSE in repo root: {exc}') from exc
    if not notices_md_bytes.strip():
        raise LinuxNoticeError('Empty THIRD_PARTY_NOTICES.md in repo root')
    if not root_license_bytes.strip():
        raise LinuxNoticeError('Empty LICENSE in repo root')

    pins = parse_requirements_pins(requirements_path)
    runtime_pins = {k: v for k, v in pins.items() if k not in BUILD_ONLY_PINS}
    build_only = {k: v for k, v in pins.items() if k in BUILD_ONLY_PINS}

    dpkg_fn = _default_dpkg_lookup if dpkg_lookup is None else dpkg_lookup
    get_dist = metadata.distribution if dist_lookup is None else dist_lookup

    binary_hashes: Dict[str, str] = {}
    if archive_reader is None:
        bundled_binaries, scanned_modules, binary_hashes = read_carchive_contents(binary_path)
    else:
        raw_archive = archive_reader(binary_path)
        if isinstance(raw_archive, tuple) and len(raw_archive) == 3:
            bundled_binaries, scanned_modules, binary_hashes = list(raw_archive[0]), list(raw_archive[1]), dict(raw_archive[2])
        elif isinstance(raw_archive, tuple) and len(raw_archive) == 2:
            bundled_binaries, scanned_modules = list(raw_archive[0]), list(raw_archive[1])
        else:
            bundled_binaries, scanned_modules = list(raw_archive), []
    if module_reader is not None:
        scanned_modules = list(module_reader(binary_path))
    wheel_file_hashes: Dict[str, str] = {}
    allowed_modules = (
        _collect_stdlib_modules()
        | _collect_repo_modules(repo_root)
        | {
            'pyiboot01_bootstrap',
            'pyimod01_archive',
            'pyimod02_importers',
            'pyimod03_ctypes',
            'pyimod04_pywin32',
        }
    )
    bundled_binary_set = {
        norm for norm in (_normalize_archive_path(m) for m in bundled_binaries) if norm is not None
    }
    components: List[Dict[str, object]] = []
    errors: List[str] = list(find_bundled_build_only_modules(scanned_modules))
    if not bundled_binaries:
        errors.append('archive binary inventory is empty')

    with tempfile.TemporaryDirectory() as tmp_dir:
        staging = Path(tmp_dir)

        def write_licences(component: str, items: List[Tuple[str, bytes]]) -> List[str]:
            paths = []
            for rel, content in items:
                safe_rel = _normalize_archive_path(rel)
                if safe_rel is None:
                    errors.append(f'{component}: unsafe licence output path: {rel!r}')
                    continue
                dest = staging / 'licenses' / component / safe_rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(content)
                paths.append(dest.relative_to(staging).as_posix())
            return sorted(paths)

        # 1. labelImg itself.
        labelimg_files = write_licences('labelImg', [('LICENSE', root_license_bytes)])
        components.append({
            'component': 'labelImg',
            'version': release_ref,
            'source_kind': 'repo',
            'files': labelimg_files,
        })

        # 2. CPython runtime.
        cpython_items, cpython_errors = _collect_cpython_licences(repo_root)
        errors.extend(cpython_errors)
        if not cpython_items:
            errors.append('CPython: no licence file found')
        else:
            components.append({
                'component': 'CPython',
                'version': sys.version.split()[0],
                'source_kind': 'cpython',
                'files': write_licences('CPython', cpython_items),
            })

        # 3. Every pinned runtime Python distribution.
        for norm_name, expected_version in sorted(runtime_pins.items()):
            try:
                dist = get_dist(norm_name)
            except metadata.PackageNotFoundError:
                errors.append(f'{norm_name}: distribution not installed')
                continue
            if dist.version != expected_version:
                errors.append(
                    f'{norm_name}: expected version {expected_version}, found {dist.version}'
                )
                continue
            allowed_modules.update(_collect_dist_modules(norm_name, dist))
            for file_entry in dist.files or ():
                posix = _normalize_archive_path(file_entry.as_posix())
                if posix is None:
                    continue
                if is_shared_library_name(posix) or posix in bundled_binary_set:
                    try:
                        located = Path(dist.locate_file(file_entry))
                        if located.is_file():
                            wheel_file_hashes[posix] = sha256_file(located)
                    except OSError:
                        continue
            items, dist_errors = _collect_dist_licences(norm_name, dist, repo_root)
            errors.extend(dist_errors)
            if not items:
                errors.append(f'{norm_name}=={expected_version}: no licence/notice file collected')
                continue
            components.append({
                'component': norm_name,
                'version': dist.version,
                'source_kind': 'dist-info',
                'files': write_licences(norm_name, items),
            })

        # 3b. Enforce exact dotted module ownership allowlist on all bundled Python modules.
        build_only_prefixes = tuple(
            prefix for prefixes in BUILD_ONLY_IMPORT_PREFIXES.values() for prefix in prefixes
        )
        for mod in sorted(set(scanned_modules)):
            if mod not in allowed_modules and not any(
                mod == prefix or mod.startswith(prefix + '.') for prefix in build_only_prefixes
            ):
                errors.append(f'unmapped bundled Python module: {mod}')

        # 4. Verify provenance for every bundled binary entry (not just .so files).
        system_mapped: Dict[str, List[str]] = {}
        for member in bundled_binaries:
            norm_member = _normalize_archive_path(member)
            if norm_member is None:
                errors.append(f'unsafe bundled binary path: {member!r}')
                continue
            expected_sha = binary_hashes.get(member)
            if not expected_sha:
                errors.append(f'missing binary hash: {member}')
                continue
            if is_wheel_bundled_binary(
                norm_member,
                wheel_file_hashes,
                expected_sha,
                libpython_dirs=libpython_dirs,
            ):
                continue
            if _is_repo_data_file(norm_member, expected_sha, repo_root):
                continue
            copyright_path = dpkg_fn(member, expected_sha)
            if copyright_path is None or not copyright_path.is_file():
                errors.append(f'unmapped bundled binary: {member}')
                continue
            try:
                copyright_bytes = copyright_path.read_bytes()
            except OSError as exc:
                errors.append(f'{member}: unreadable dpkg copyright file {copyright_path}: {exc}')
                continue
            if not copyright_bytes.strip():
                errors.append(f'{member}: empty dpkg copyright file {copyright_path}')
                continue
            pkg_name = copyright_path.parent.name
            system_mapped.setdefault(pkg_name, []).append(member)
            dest = staging / 'licenses' / 'system' / pkg_name / 'copyright'
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(copyright_bytes)

        for pkg_name, libs in sorted(system_mapped.items()):
            components.append({
                'component': f'system:{pkg_name}',
                'version': 'distro',
                'source_kind': 'dpkg-copyright',
                'matched_binaries': sorted(libs),
                'files': [f'licenses/system/{pkg_name}/copyright'],
            })

        if errors:
            raise LinuxNoticeError(
                'Linux licence gate failed with %d unresolved item(s):\n%s'
                % (len(errors), '\n'.join(errors))
            )

        index_payload: Dict[str, object] = {
            'platform': 'linux-x86_64',
            'cpython': sys.version,
            'git_commit': git_commit,
            'release_ref': release_ref,
            'binary_name': binary_path.name,
            'binary_sha256': sha256_file(binary_path),
            'build_only_pins': build_only,
            'bundled_binaries': bundled_binaries,
            'bundled_binary_hashes': binary_hashes,
            'components': components,
        }
        index_path = staging / 'index.json'
        index_path.write_text(json.dumps(index_payload, indent=2) + '\n', encoding='utf-8')

        output_zip.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(output_zip, 'w', ZIP_DEFLATED) as zf:
            zf.writestr('THIRD_PARTY_NOTICES.md', notices_md_bytes)
            zf.writestr('LICENSE', root_license_bytes)
            zf.write(index_path, 'index.json')
            for path in sorted((staging / 'licenses').rglob('*')):
                if path.is_file():
                    zf.write(path, path.relative_to(staging).as_posix())

    # Readback verification.
    with ZipFile(output_zip, 'r') as zf:
        parsed = json.loads(zf.read('index.json').decode('utf-8'))
        if parsed.get('platform') != 'linux-x86_64':
            raise LinuxNoticeError('index.json platform mismatch')
        if parsed.get('release_ref') != release_ref or parsed.get('git_commit') != git_commit:
            raise LinuxNoticeError('index.json provenance mismatch')
        if '{release_ref}' in zf.read('index.json').decode('utf-8'):
            raise LinuxNoticeError('index.json contains unexpanded {release_ref}')
    return index_payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description='Collect Linux PyInstaller third-party licence notices.')
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--requirements', type=Path, required=True)
    parser.add_argument('--repo-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--release-ref', default=None)
    parser.add_argument('--git-commit', default=None)
    args = parser.parse_args(argv)

    try:
        head_sha = git_rev_parse('HEAD', args.repo_root)
        raw_ref = args.release_ref if args.release_ref is not None else os.environ.get('RELEASE_REF', '')
        raw_sha = args.git_commit if args.git_commit is not None else os.environ.get('GITHUB_SHA', '')
        release_ref, git_commit = resolve_release_ref(
            raw_ref,
            raw_sha,
            head_sha,
            lambda tag_ref: git_rev_parse(f'{tag_ref}^{{commit}}', args.repo_root),
        )
        payload = collect_linux_notices(
            binary_path=args.binary,
            output_zip=args.output,
            requirements_path=args.requirements,
            repo_root=args.repo_root,
            release_ref=release_ref,
            git_commit=git_commit,
        )
    except LinuxNoticeError as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1

    print(
        f"Linux licence gate passed: {len(payload['components'])} component(s), "
        f"{len(payload['bundled_binaries'])} bundled binary entry(ies) -> {args.output}"
    )
    return 0


if __name__ == '__main__':
    sys.exit(main())
