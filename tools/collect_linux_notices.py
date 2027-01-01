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
import csv
import hashlib
from importlib import metadata
import importlib.util
import io
import json
import marshal
import os
from pathlib import Path
import posixpath
import re
import stat
import struct
import subprocess
import sys
import sysconfig
import tempfile
import types
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile
import zlib


def _strip_uncertain_suffix(value: str) -> str:
    stripped = value.strip()
    suffix = ' (uncertain)'
    if stripped.endswith(suffix):
        return stripped[:-len(suffix)].strip()
    return stripped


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
    r'^(licen[cs]es?|copying|notice|third[_ -]?party[_ -]?notices)([._-][a-z0-9._-]+)?$',
    re.IGNORECASE,
)
REPO_FALLBACK_LICENCES: Dict[str, Tuple[str, ...]] = {
    'pyside6-essentials': (
        'third_party_licenses/pyside6-6.9.2/LGPL-3.0-only.txt',
        'third_party_licenses/pyside6-6.9.2/GPL-3.0-only.txt',
    ),
    'shiboken6': (
        'third_party_licenses/pyside6-6.9.2/LGPL-3.0-only.txt',
        'third_party_licenses/pyside6-6.9.2/GPL-3.0-only.txt',
    ),
    'cpython': ('third_party_licenses/cpython-license-rst-3.12.10/license.rst',),
}
COMPONENT_NOTICE_MARKERS: Dict[str, Tuple[str, ...]] = {
    'lxml': ('libxml2', 'libxslt', 'zlib'),
    'numpy': ('openblas', 'gcc'),
}
CPYTHON_NOTICE_MARKERS: Tuple[str, ...] = ('siphash24', 'stefan krah')
EXEC_ARCHIVE_SOURCES = frozenset({'carchive-script', 'carchive-module', 'carchive-py-data', 'onedir-py-data'})
ONEDIR_CONTENTS_DIR = '_internal'
ONEDIR_EXPECTED_OPTIONS = ('pyi-contents-directory _internal',)
QT_ATTRIBUTION_COLUMNS: Tuple[str, ...] = (
    'repo', 'json_path', 'id', 'name', 'license_id', 'license_files',
    'decision', 'host_dlls', 'linux_decision', 'linux_host_libs',
    'evidence_kind', 'evidence',
)
QT_ATTRIBUTION_EMPTY_LICENSE_ALLOWED = frozenset({('qtbase', 'sqlite')})
QT_ATTRIBUTION_PD_LICENSE_SENTINEL = '(none; the qt_attribution.json itself)'
EXPECTED_QT692_DECISIONS: Dict[Tuple[str, str], Tuple[str, str]] = {
    ('qtbase', 'extra-cmake-modules'): ('out', 'out'),
    ('qtbase', 'kwin'): ('out', 'out'),
    ('qtbase', 'd3d12memoryallocator'): ('in', 'out'),
    ('qtbase', 'vulkanmemoryallocator'): ('in', 'in'),
    ('qtbase', 'android-native-style'): ('out', 'out'),
    ('qtbase', 'blake2'): ('in', 'in'),
    ('qtbase', 'doubleconversion'): ('in', 'in'),
    ('qtbase', 'easing'): ('in', 'in'),
    ('qtbase', 'emoji-segmenter'): ('in', 'in'),
    ('qtbase', 'forkfd'): ('out', 'in'),
    ('qtbase', 'freetype'): ('in', 'out'),
    ('qtbase', 'freetype-zlib'): ('in', 'out'),
    ('qtbase', 'freetype-bdf'): ('in', 'out'),
    ('qtbase', 'freetype-pcf'): ('in', 'out'),
    ('qtbase', 'android-gradle-wrapper'): ('out', 'out'),
    ('qtbase', 'harfbuzz-ng'): ('in', 'in'),
    ('qtbase', 'icc-srgb-color-profile'): ('in', 'in'),
    ('qtbase', 'libjpeg'): ('in', 'in'),
    ('qtbase', 'libpng'): ('in', 'in'),
    ('qtbase', 'psl-data'): ('out', 'out'),
    ('qtbase', 'libpsl'): ('out', 'out'),
    ('qtbase', 'md4'): ('pd-in', 'pd-in'),
    ('qtbase', 'md4c'): ('in', 'in'),
    ('qtbase', 'md5'): ('pd-in', 'pd-in'),
    ('qtbase', 'pcre2'): ('in', 'in'),
    ('qtbase', 'pcre2-sljit'): ('in', 'in'),
    ('qtbase', 'pixman'): ('out', 'out'),
    ('qtbase', 'rfc6234'): ('in', 'in'),
    ('qtbase', 'sha1'): ('in', 'in'),
    ('qtbase', 'sha3_endian'): ('in', 'in'),
    ('qtbase', 'sha3_keccak'): ('in', 'in'),
    ('qtbase', 'siphash'): ('in', 'in'),
    ('qtbase', 'sqlite'): ('out', 'out'),
    ('qtbase', 'tinycbor'): ('in', 'in'),
    ('qtbase', 'dejayvu'): ('out', 'out'),
    ('qtbase', 'wintab'): ('in', 'out'),
    ('qtbase', 'xcb-xinput'): ('out', 'in'),
    ('qtbase', 'zlib'): ('in', 'out'),
    ('qtbase', 'qeventdispatcher_cf'): ('out', 'out'),
    ('qtbase', 'tika-mimetypes'): ('in', 'in'),
    ('qtbase', 'unicode-character-database'): ('in', 'in'),
    ('qtbase', 'unicode-cldr'): ('in', 'in'),
    ('qtbase', 'libdbus-1-headers'): ('out', 'in'),
    ('qtbase', 'opengl-headers'): ('in', 'in'),
    ('qtbase', 'opengl-es2-headers'): ('in', 'in'),
    ('qtbase', 'grayraster'): ('in', 'in'),
    ('qtbase', 'smooth-scaling-algorithm'): ('in', 'in'),
    ('qtbase', 'xserverhelper'): ('in', 'in'),
    ('qtbase', 'rhi-miniengine-d3d12-mipmap'): ('in', 'out'),
    ('qtbase', 'aglfn'): ('in', 'in'),
    ('qtbase', 'vulkan-xml-spec'): ('in', 'in'),
    ('qtbase', 'cocoa-platform-plugin'): ('out', 'out'),
    ('qtbase', 'cmake-runcmake-test-modules'): ('out', 'out'),
    ('qtbase', 'catch2'): ('out', 'out'),
    ('qtbase', 'cycle'): ('out', 'out'),
    ('qtbase', 'linuxperf'): ('out', 'out'),
    ('qtbase', 'valgrind'): ('out', 'out'),
    ('qtbase', 'webgradients'): ('in', 'in'),
    ('qtsvg', 'xsvg'): ('in', 'in'),
    ('qtimageformats', 'libtiff'): ('in', 'in'),
    ('qtimageformats', 'libwebp'): ('in', 'in'),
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


def _raise_walk_error(exc: OSError) -> None:
    raise LinuxNoticeError(f'failed to scan onedir directory: {exc}') from exc


def _inspect_base_library_zip(data: bytes) -> Tuple[List[str], str]:
    """Validate base_library.zip integrity and interpreter bytecode strictly."""
    modules: List[str] = []
    seen_members = set()
    seen_dirs = set()
    magic = importlib.util.MAGIC_NUMBER
    try:
        with ZipFile(io.BytesIO(data), 'r') as zf:
            for member in zf.infolist():
                orig_name = getattr(member, 'orig_filename', member.filename)
                if '\x00' in orig_name or orig_name != member.filename:
                    raise LinuxNoticeError(
                        f'unsafe NUL-truncated base_library.zip entry: {orig_name!r}'
                    )
                if member.is_dir():
                    d_norm = _normalize_archive_path(member.filename.rstrip('/'))
                    if d_norm is None:
                        raise LinuxNoticeError(
                            f'unsafe base_library.zip directory entry: {member.filename!r}'
                        )
                    d_key = d_norm + '/'
                    if d_key in seen_dirs:
                        raise LinuxNoticeError(
                            f'duplicate base_library.zip entry: {d_key!r}'
                        )
                    seen_dirs.add(d_key)
                    if zf.read(member) != b'':
                        raise LinuxNoticeError(
                            f'unexpected non-empty directory entry in base_library.zip: {member.filename!r}'
                        )
                    continue
                m_norm = _normalize_archive_path(member.filename)
                if m_norm is None:
                    raise LinuxNoticeError(
                        f'unsafe base_library.zip entry: {member.filename!r}'
                    )
                if m_norm in seen_members:
                    raise LinuxNoticeError(
                        f'duplicate base_library.zip entry: {m_norm!r}'
                    )
                seen_members.add(m_norm)
                if not m_norm.endswith(('.pyc', '.pyo')):
                    raise LinuxNoticeError(
                        f'unexpected non-bytecode entry in base_library.zip: {m_norm!r}'
                    )
                payload = zf.read(member)
                if len(payload) < 16 or payload[:4] != magic:
                    raise LinuxNoticeError(
                        f'invalid bytecode in base_library.zip: {m_norm!r}'
                    )
                body = payload[16:]
                bio = io.BytesIO(body)
                try:
                    code = marshal.load(bio)
                except (EOFError, ValueError, TypeError, OverflowError, RecursionError) as exc:
                    raise LinuxNoticeError(
                        f'invalid bytecode in base_library.zip: {m_norm!r}: {exc}'
                    ) from exc
                if not isinstance(code, types.CodeType) or bio.tell() != len(body):
                    raise LinuxNoticeError(
                        f'invalid bytecode in base_library.zip: {m_norm!r}'
                    )
                modules.append(_module_name_from_carchive_entry(m_norm))
    except LinuxNoticeError:
        raise
    except (BadZipFile, zlib.error, EOFError, ValueError) as exc:
        raise LinuxNoticeError(f'corrupt base_library.zip: {exc}') from exc
    return modules, hashlib.sha256(data).hexdigest()


def _validate_archive_symlinks(
    symlinks: Dict[str, str],
    all_entries: set,
    binaries_set: set,
    *,
    all_dirs: Optional[set] = None,
) -> Dict[str, str]:
    if all_dirs is None:
        valid_dirs = set()
        for entry in all_entries | set(symlinks):
            parent = posixpath.dirname(entry)
            while parent and parent not in ('.', '/'):
                valid_dirs.add(parent)
                parent = posixpath.dirname(parent)
    else:
        valid_dirs = all_dirs
    resolved_targets: Dict[str, str] = {}
    for link_name, raw_target in sorted(symlinks.items()):
        if link_name == 'base_library.zip' or link_name.endswith(('.py', '.pyc', '.pyo')):
            raise LinuxNoticeError(f'unsafe Python/archive symlink {link_name!r} -> {raw_target!r}')
        cur = link_name
        target = raw_target
        visited = {link_name}
        while True:
            if not target or '\x00' in target or '\\' in target:
                raise LinuxNoticeError(f'unsafe archive symlink {link_name!r} -> {raw_target!r}')
            if target.startswith('/') or (len(target) >= 2 and target[1] == ':'):
                raise LinuxNoticeError(f'unsafe archive symlink {link_name!r} -> {raw_target!r}')
            cur_dir = posixpath.dirname(cur)
            parts = target.split('/')
            for idx, seg in enumerate(parts):
                is_last = (idx == len(parts) - 1)
                if seg in ('', '.'):
                    continue
                if seg == '..':
                    if not cur_dir:
                        raise LinuxNoticeError(f'unsafe archive symlink {link_name!r} -> {raw_target!r}')
                    cur_dir = posixpath.dirname(cur_dir)
                    continue
                candidate = f'{cur_dir}/{seg}' if cur_dir else seg
                if not is_last:
                    if candidate not in valid_dirs:
                        if candidate in symlinks:
                            raise LinuxNoticeError(
                                f'unsupported intermediate symlink {candidate!r} in {link_name!r} -> {raw_target!r}'
                            )
                        raise LinuxNoticeError(
                            f'dangling archive symlink {link_name!r} -> {raw_target!r} (missing directory {candidate!r})'
                        )
                    cur_dir = candidate
                else:
                    cur_dir = candidate
            joined = cur_dir
            if not joined or joined in ('.', '..') or joined.startswith('../') or joined.startswith('/'):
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
        if is_shared_library_name(link_name):
            if resolved not in binaries_set:
                raise LinuxNoticeError(f'dangling archive symlink {link_name!r} -> {raw_target!r}')
        elif resolved not in all_entries and resolved not in valid_dirs:
            raise LinuxNoticeError(f'dangling archive symlink {link_name!r} -> {raw_target!r}')
        resolved_targets[link_name] = resolved
    return resolved_targets


ONEDIR_LAUNCHER_ALLOWED_TYPECODES = frozenset({'m', 'M', 's', 'z'})


def _read_raw_carchive_toc(binary_path: Path) -> Tuple[List[str], List[Tuple[str, str]]]:
    """Parse raw PyInstaller CArchive TOC records before dict deduplication."""
    cookie_magic = b'MEI\x0c\x0b\x0a\x0b\x0e'
    cookie_fmt = '!8sIIII64s'
    cookie_len = struct.calcsize(cookie_fmt)
    toc_fmt = '!IIIIBc'
    toc_len = struct.calcsize(toc_fmt)
    with open(binary_path, 'rb') as fp:
        fp.seek(0, os.SEEK_END)
        end_pos = fp.tell()
        cookie_start = -1
        while end_pos >= len(cookie_magic):
            start_pos = max(end_pos - 8192, 0)
            chunk_size = end_pos - start_pos
            if chunk_size < len(cookie_magic):
                break
            fp.seek(start_pos, os.SEEK_SET)
            buf = fp.read(chunk_size)
            pos = buf.rfind(cookie_magic)
            if pos != -1:
                cookie_start = start_pos + pos
                break
            end_pos = start_pos + len(cookie_magic) - 1
        if cookie_start == -1:
            raise LinuxNoticeError(f'missing PyInstaller CArchive cookie in {binary_path}')
        fp.seek(cookie_start, os.SEEK_SET)
        cookie_data = fp.read(cookie_len)
        if len(cookie_data) != cookie_len:
            raise LinuxNoticeError(f'truncated PyInstaller CArchive cookie in {binary_path}')
        magic, archive_length, toc_offset, toc_length, _pyvers, pylib_name = struct.unpack(
            cookie_fmt, cookie_data,
        )
        if magic != cookie_magic or archive_length < cookie_len:
            raise LinuxNoticeError(f'invalid PyInstaller CArchive cookie in {binary_path}')
        start_offset = (cookie_start + cookie_len) - archive_length
        if start_offset < 0 or toc_offset + toc_length > archive_length - cookie_len:
            raise LinuxNoticeError(f'out-of-bounds PyInstaller CArchive TOC in {binary_path}')
        if not pylib_name.rstrip(b'\x00'):
            raise LinuxNoticeError(f'missing Python shared library name in CArchive cookie: {binary_path}')
        fp.seek(start_offset + toc_offset, os.SEEK_SET)
        toc_data = fp.read(toc_length)
        if len(toc_data) != toc_length:
            raise LinuxNoticeError(f'truncated PyInstaller CArchive TOC in {binary_path}')
    raw_options: List[str] = []
    raw_entries: List[Tuple[str, str]] = []
    cur_pos = 0
    while cur_pos < len(toc_data):
        if cur_pos + toc_len > len(toc_data):
            raise LinuxNoticeError(f'truncated PyInstaller CArchive TOC entry header in {binary_path}')
        entry_length, _entry_offset, _data_len, _uncomp_len, _comp_flag, typecode_b = struct.unpack(
            toc_fmt, toc_data[cur_pos:cur_pos + toc_len],
        )
        if entry_length < toc_len or cur_pos + entry_length > len(toc_data):
            raise LinuxNoticeError(f'invalid PyInstaller CArchive TOC entry length in {binary_path}')
        raw_name_bytes = toc_data[cur_pos + toc_len:cur_pos + entry_length]
        cur_pos += entry_length
        stripped = raw_name_bytes.rstrip(b'\x00')
        if not stripped or b'\x00' in stripped:
            raise LinuxNoticeError(f'invalid or NUL-containing CArchive TOC entry name in {binary_path}')
        try:
            name = stripped.decode('utf-8')
            tc = typecode_b.decode('ascii')
        except UnicodeDecodeError as exc:
            raise LinuxNoticeError(f'invalid CArchive TOC entry encoding in {binary_path}: {exc}') from exc
        if tc == 'o':
            raw_options.append(name)
        else:
            raw_entries.append((name, tc))
    return raw_options, raw_entries


def read_carchive_contents_full(
    binary_path: Path,
    *,
    expected_options: Sequence[str] = (),
    onedir_launcher: bool = False,
    forbid_base_library: bool = False,
    forbid_symlinks: bool = False,
    data_hashes_out: Optional[Dict[str, str]] = None,
) -> Tuple[List[str], List[str], Dict[str, str], Dict[str, set], Optional[str]]:
    """Return ``(bundled_binaries, bundled_modules, binary_hashes, module_sources, base_library_sha256)``."""
    from PyInstaller.archive.readers import CArchiveReader

    reader = CArchiveReader(str(binary_path))
    raw_options, raw_entries = _read_raw_carchive_toc(binary_path)
    actual_options = list(getattr(reader, 'options', ()))
    expected_opts_list = list(expected_options)
    if raw_options != expected_opts_list or actual_options != expected_opts_list:
        raise LinuxNoticeError(
            f'unexpected CArchive options: raw={raw_options!r}, reader={actual_options!r} '
            f'(expected {expected_opts_list!r})'
        )
    seen_raw_names = set()
    seen_raw_norms = set()
    raw_map: Dict[str, str] = {}
    for raw_name, raw_tc in raw_entries:
        raw_norm = raw_name.replace('\\', '/')
        if (onedir_launcher or forbid_base_library) and raw_norm.casefold() == 'base_library.zip':
            raise LinuxNoticeError(f'unexpected base_library.zip inside onedir launcher CArchive: {raw_norm!r}')
        if onedir_launcher and raw_tc not in ONEDIR_LAUNCHER_ALLOWED_TYPECODES:
            raise LinuxNoticeError(
                f'unexpected extractable/disallowed CArchive entry in onedir launcher: '
                f'{raw_norm!r} (typecode={raw_tc!r})'
            )
        if forbid_symlinks and raw_tc == 'n':
            raise LinuxNoticeError(f'unexpected symlink entry in onedir launcher CArchive: {raw_norm!r}')
        if raw_name in seen_raw_names or raw_norm in seen_raw_norms:
            raise LinuxNoticeError(f'duplicate raw CArchive TOC entry: {raw_norm!r}')
        seen_raw_names.add(raw_name)
        seen_raw_norms.add(raw_norm)
        raw_map[raw_name] = raw_tc
    binaries = []
    binary_hashes: Dict[str, str] = {}
    all_entries = set()
    symlinks: Dict[str, str] = {}
    modules = set()
    module_sources: Dict[str, set] = {}
    base_library_sha256: Optional[str] = None

    def record_module(mod_name: str, source_kind: str) -> None:
        if mod_name:
            modules.add(mod_name)
            module_sources.setdefault(mod_name, set()).add(source_kind)

    for name, entry in reader.toc.items():
        # PyInstaller 6 CArchive TOC tuple: (pos, dlen, ulen, flag, typcd) or legacy 6-tuple.
        typcd = entry[4] if len(entry) > 4 else ''
        tc = typcd.decode('ascii', errors='replace') if isinstance(typcd, bytes) else str(typcd)
        norm = name.replace('\\', '/')
        if tc == 'o':
            raise LinuxNoticeError(f'unexpected CArchive option entry in toc: {norm!r}')
        if name not in raw_map or raw_map[name] != tc:
            raise LinuxNoticeError(f'CArchiveReader.toc mismatch with raw CArchive TOC: {norm!r}')
        if (onedir_launcher or forbid_base_library) and norm.casefold() == 'base_library.zip':
            raise LinuxNoticeError(f'unexpected base_library.zip inside onedir launcher CArchive: {norm!r}')
        if onedir_launcher and tc not in ONEDIR_LAUNCHER_ALLOWED_TYPECODES:
            raise LinuxNoticeError(
                f'unexpected extractable/disallowed CArchive entry in onedir launcher: {norm!r} (typecode={tc!r})'
            )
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
            for mod in pyz.toc.keys():
                record_module(str(mod), 'pyz')
        elif typcd in ('n', b'n'):
            if forbid_symlinks:
                raise LinuxNoticeError(f'unexpected symlink entry in onedir launcher CArchive: {norm!r}')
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
            record_module(_module_name_from_carchive_entry(norm), 'carchive-module')
        elif typcd in ('s', b's'):
            all_entries.add(norm)
            record_module(_module_name_from_carchive_entry(norm), 'carchive-script')
        else:
            all_entries.add(norm)
            data = reader.extract(name)
            if data is None:
                raise LinuxNoticeError(f'unreadable CArchive data entry: {norm!r}')
            if norm == 'base_library.zip':
                if base_library_sha256 is not None:
                    raise LinuxNoticeError('duplicate base_library.zip entry in CArchive')
                base_mods, base_library_sha256 = _inspect_base_library_zip(data)
                for mod in base_mods:
                    record_module(mod, 'base_library.zip')
            elif data.startswith(b'\x7fELF') or is_shared_library_name(norm):
                binaries.append(norm)
                binary_hashes[norm] = hashlib.sha256(data).hexdigest()
            elif norm.endswith(('.py', '.pyc', '.pyo')):
                norm_py = _normalize_archive_path(norm)
                if norm_py is None:
                    raise LinuxNoticeError(f'unsafe bundled Python data entry: {norm!r}')
                record_module(_module_name_from_carchive_entry(norm_py), 'carchive-py-data')
                if data_hashes_out is not None:
                    if norm_py in data_hashes_out:
                        raise LinuxNoticeError(f'duplicate CArchive data entry: {norm_py!r}')
                    data_hashes_out[norm_py] = hashlib.sha256(data).hexdigest()
            elif data_hashes_out is not None:
                norm_data = _normalize_archive_path(norm)
                if norm_data is None:
                    raise LinuxNoticeError(f'unsafe CArchive data entry path: {norm!r}')
                if norm_data in data_hashes_out:
                    raise LinuxNoticeError(f'duplicate CArchive data entry: {norm_data!r}')
                data_hashes_out[norm_data] = hashlib.sha256(data).hexdigest()

    if len(reader.toc) != len(raw_map):
        raise LinuxNoticeError('CArchiveReader.toc mismatch with raw CArchive TOC')
    binaries_set = set(binaries)
    _validate_archive_symlinks(symlinks, all_entries, binaries_set)
    return sorted(binaries_set), sorted(modules), binary_hashes, module_sources, base_library_sha256


def read_carchive_contents_with_sources(
    binary_path: Path,
    *,
    expected_options: Sequence[str] = (),
) -> Tuple[List[str], List[str], Dict[str, str], Dict[str, set]]:
    """Return ``(bundled_binaries, bundled_modules, binary_hashes, module_sources)``."""
    binaries, modules, binary_hashes, module_sources, _base_sha = read_carchive_contents_full(
        binary_path, expected_options=expected_options,
    )
    return binaries, modules, binary_hashes, module_sources


def _shared_lib_stem(name: str) -> str:
    return Path(name).name.partition('.so')[0]


def read_onedir_contents_with_sources(
    bundle_dir: Path,
    binary_name: str = 'labelImg',
    *,
    symlink_aliases_out: Optional[Dict[str, str]] = None,
) -> Tuple[List[str], List[str], Dict[str, str], Dict[str, set], Dict[str, str], Optional[str]]:
    """Inventory a PyInstaller onedir bundle (launcher CArchive/PYZ + _internal/)."""
    try:
        root_st = os.lstat(bundle_dir)
    except OSError as exc:
        raise LinuxNoticeError(f'missing onedir bundle directory {bundle_dir}: {exc}') from exc
    if stat.S_ISLNK(root_st.st_mode) or not stat.S_ISDIR(root_st.st_mode):
        raise LinuxNoticeError(f'invalid onedir bundle directory (symlink or non-dir): {bundle_dir}')

    try:
        top_entries = sorted(os.listdir(bundle_dir))
    except OSError as exc:
        raise LinuxNoticeError(f'failed to list onedir bundle directory {bundle_dir}: {exc}') from exc
    expected_top = sorted((binary_name, ONEDIR_CONTENTS_DIR))
    if top_entries != expected_top:
        raise LinuxNoticeError(
            f'unexpected top-level entries in onedir bundle {bundle_dir}: '
            f'{top_entries!r} (expected {expected_top!r})'
        )

    binary_path = bundle_dir / binary_name
    internal_dir = bundle_dir / ONEDIR_CONTENTS_DIR
    bin_st = os.lstat(binary_path)
    if stat.S_ISLNK(bin_st.st_mode) or not stat.S_ISREG(bin_st.st_mode):
        raise LinuxNoticeError(f'onedir launcher is not a regular file: {binary_path}')
    int_st = os.lstat(internal_dir)
    if stat.S_ISLNK(int_st.st_mode) or not stat.S_ISDIR(int_st.st_mode):
        raise LinuxNoticeError(f'onedir contents directory is not a regular directory: {internal_dir}')

    # 1. Inventory the launcher executable's embedded CArchive/PYZ and validate options.
    c_binaries, c_modules, binary_hashes, module_sources, base_library_sha256 = (
        read_carchive_contents_full(
            binary_path,
            expected_options=ONEDIR_EXPECTED_OPTIONS,
            onedir_launcher=True,
        )
    )
    binaries_set = set(c_binaries)
    modules_set = set(c_modules)
    all_entries = set(c_binaries)
    internal_entries = set()
    internal_binaries = set()
    all_dirs = set()
    symlinks: Dict[str, str] = {}
    data_hashes: Dict[str, str] = {}

    def record_module(mod_name: str, source_kind: str) -> None:
        if mod_name:
            modules_set.add(mod_name)
            module_sources.setdefault(mod_name, set()).add(source_kind)

    # 2. Walk _internal/ strictly without following symlinks and aborting on any scan error.
    for dirpath, dirnames, filenames in os.walk(
        internal_dir, followlinks=False, onerror=_raise_walk_error,
    ):
        dir_p = Path(dirpath)
        rel_dir = dir_p.relative_to(internal_dir)
        kept_dirs = []
        for dname in sorted(dirnames):
            full_d = dir_p / dname
            rel_d = (rel_dir / dname).as_posix() if rel_dir != Path('.') else dname
            if '\\' in dname:
                raise LinuxNoticeError(f'unsafe backslash in onedir directory path: {rel_d!r}')
            norm_d = _normalize_archive_path(rel_d)
            if norm_d is None:
                raise LinuxNoticeError(f'unsafe onedir directory path: {rel_d!r}')
            if norm_d in all_dirs or norm_d in symlinks or norm_d in internal_entries:
                raise LinuxNoticeError(f'duplicate onedir entry: {norm_d!r}')
            st = os.lstat(full_d)
            if stat.S_ISLNK(st.st_mode):
                raise LinuxNoticeError(f'unexpected directory symlink in _internal: {norm_d!r}')
            if not stat.S_ISDIR(st.st_mode):
                raise LinuxNoticeError(f'unexpected non-directory entry in _internal: {norm_d!r}')
            all_dirs.add(norm_d)
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            full_f = dir_p / fname
            rel_f = (rel_dir / fname).as_posix() if rel_dir != Path('.') else fname
            if '\\' in fname:
                raise LinuxNoticeError(f'unsafe backslash in onedir file path: {rel_f!r}')
            norm_f = _normalize_archive_path(rel_f)
            if norm_f is None:
                raise LinuxNoticeError(f'unsafe onedir file path: {rel_f!r}')
            if norm_f in internal_entries or norm_f in symlinks or norm_f in all_dirs:
                raise LinuxNoticeError(f'duplicate onedir entry: {norm_f!r}')
            st = os.lstat(full_f)
            if stat.S_ISLNK(st.st_mode):
                symlinks[norm_f] = os.readlink(full_f)
                continue
            if not stat.S_ISREG(st.st_mode):
                raise LinuxNoticeError(f'unexpected non-regular entry in _internal: {norm_f!r}')
            all_entries.add(norm_f)
            internal_entries.add(norm_f)
            try:
                data = full_f.read_bytes()
            except OSError as exc:
                raise LinuxNoticeError(f'unreadable onedir file {norm_f!r}: {exc}') from exc
            digest = hashlib.sha256(data).hexdigest()
            if norm_f == 'base_library.zip':
                if base_library_sha256 is not None:
                    raise LinuxNoticeError('duplicate base_library.zip across launcher and _internal')
                base_mods, base_library_sha256 = _inspect_base_library_zip(data)
                for mod in base_mods:
                    record_module(mod, 'base_library.zip')
            elif data.startswith(b'\x7fELF') or is_shared_library_name(norm_f):
                if norm_f in binary_hashes or norm_f in data_hashes:
                    raise LinuxNoticeError(f'duplicate binary entry across launcher and _internal: {norm_f!r}')
                binaries_set.add(norm_f)
                internal_binaries.add(norm_f)
                binary_hashes[norm_f] = digest
            elif norm_f.endswith(('.py', '.pyc', '.pyo')):
                if norm_f in data_hashes or norm_f in binary_hashes:
                    raise LinuxNoticeError(f'duplicate data entry across launcher and _internal: {norm_f!r}')
                record_module(_module_name_from_carchive_entry(norm_f), 'onedir-py-data')
                data_hashes[norm_f] = digest
            else:
                if norm_f in data_hashes or norm_f in binary_hashes:
                    raise LinuxNoticeError(f'duplicate data entry across launcher and _internal: {norm_f!r}')
                data_hashes[norm_f] = digest

    if base_library_sha256 is None:
        raise LinuxNoticeError('missing required base_library.zip in onedir bundle')

    resolved_links = _validate_archive_symlinks(
        symlinks, internal_entries, internal_binaries, all_dirs=all_dirs,
    )
    for link_name, resolved in sorted(resolved_links.items()):
        if resolved in all_dirs:
            raise LinuxNoticeError(f'unexpected directory symlink in _internal: {link_name!r} -> {resolved!r}')
        if not is_shared_library_name(link_name):
            if link_name in data_hashes or link_name in binary_hashes:
                raise LinuxNoticeError(f'duplicate data entry across launcher and symlink: {link_name!r}')
            if resolved in data_hashes:
                data_hashes[link_name] = data_hashes[resolved]
            elif resolved in binary_hashes:
                data_hashes[link_name] = binary_hashes[resolved]
            else:
                raise LinuxNoticeError(f'unmapped non-library symlink {link_name!r} -> {resolved!r}')
        else:
            if link_name in binary_hashes or link_name in data_hashes:
                raise LinuxNoticeError(
                    f'duplicate symlink alias across launcher and _internal: {link_name!r}'
                )
            if symlink_aliases_out is not None:
                symlink_aliases_out[link_name] = resolved
    return (
        sorted(binaries_set),
        sorted(modules_set),
        binary_hashes,
        module_sources,
        data_hashes,
        base_library_sha256,
    )


def read_carchive_contents(binary_path: Path) -> Tuple[List[str], List[str], Dict[str, str]]:
    """Return sorted ``(bundled_binaries, bundled_modules, binary_hashes)`` from a PyInstaller binary."""
    binaries, modules, binary_hashes, _sources = read_carchive_contents_with_sources(binary_path)
    return binaries, modules, binary_hashes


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
    cpython_binary_hashes: Optional[Dict[str, Dict[str, str]]] = None,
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
                        if cpython_binary_hashes is not None:
                            cpython_binary_hashes[norm] = {
                                'path': str(candidate),
                                'sha256': expected_sha256,
                            }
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
                        if cpython_binary_hashes is not None:
                            cpython_binary_hashes[norm] = {
                                'path': str(candidate),
                                'sha256': expected_sha256,
                            }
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


def _load_sources_tsv(repo_root: Path) -> Tuple[Dict[str, Dict[str, str]], Dict[str, Dict[str, str]]]:
    sources_path = repo_root / 'third_party_licenses' / 'SOURCES.tsv'
    if not sources_path.is_file():
        return {}, {}
    with sources_path.open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle, delimiter='\t'))
    return (
        {row['path']: row for row in rows if row.get('path')},
        {row['url']: row for row in rows if row.get('url')},
    )


def _resolve_qt_v692_url(repo: str, json_path: str, file_entry: str) -> str:
    clean = file_entry.strip()
    root = f'https://raw.githubusercontent.com/qt/{repo}/v6.9.2/'
    if clean.startswith('LICENSES/'):
        return root + clean
    folder = posixpath.dirname(json_path)
    return root + posixpath.normpath(posixpath.join(folder, clean))


def _collect_linux_qt_attributions(
    repo_root: Path,
    bundled_binaries: Sequence[str],
    staging: Path,
) -> Tuple[List[Dict[str, object]], List[str]]:
    qt_binaries = [
        b for b in bundled_binaries
        if b.replace('\\', '/').casefold().startswith('pyside6/')
    ]
    icu_binaries = sorted(
        b for b in bundled_binaries
        if re.fullmatch(r'libicu[a-z0-9]+\.so\.73(?:\.[0-9]+)*', b.replace('\\', '/').rsplit('/', 1)[-1], re.IGNORECASE)
    )
    if not qt_binaries and not icu_binaries:
        return [], []

    errors: List[str] = []
    components: List[Dict[str, object]] = []
    enum_path = repo_root / 'third_party_licenses' / 'QT_ATTRIBUTION_ENUMERATION.tsv'
    sources_path = repo_root / 'third_party_licenses' / 'SOURCES.tsv'
    if not sources_path.is_file():
        return [], ['third_party_licenses/SOURCES.tsv is missing for Linux Qt/ICU notice verification']
    sources_by_path, sources_by_url = _load_sources_tsv(repo_root)

    if qt_binaries:
        if not enum_path.is_file():
            return [], ['third_party_licenses/QT_ATTRIBUTION_ENUMERATION.tsv is missing for Linux Qt notice verification']
        qt_basenames = {b.replace('\\', '/').rsplit('/', 1)[-1].casefold() for b in qt_binaries}
        valid_decisions = {'in', 'pd-in', 'out'}
        with enum_path.open(encoding='utf-8', newline='') as handle:
            reader = csv.DictReader(handle, delimiter='\t')
            actual_columns = tuple(reader.fieldnames or ())
            if actual_columns != QT_ATTRIBUTION_COLUMNS:
                return [], [
                    f'QT_ATTRIBUTION_ENUMERATION.tsv header mismatch: expected {list(QT_ATTRIBUTION_COLUMNS)!r}, '
                    f'got {list(actual_columns)!r}'
                ]
            enum_rows = list(reader)
        if not enum_rows:
            return [], ['QT_ATTRIBUTION_ENUMERATION.tsv is empty']
        seen_ids = set()
        included_linux_rows = 0
        for row in enum_rows:
            if None in row or any(v is None for v in row.values()):
                errors.append(f'QT_ATTRIBUTION_ENUMERATION.tsv malformed row: {row!r}')
                continue
            repo = row['repo'].strip()
            cid = row['id'].strip()
            json_path = row['json_path'].strip()
            name = row['name'].strip()
            license_id = row['license_id'].strip()
            evidence_kind = row['evidence_kind'].strip()
            evidence = row['evidence'].strip()
            decision = row['decision'].strip()
            linux_decision = row['linux_decision'].strip()
            if not all((repo, cid, json_path, name, license_id, evidence_kind, evidence)):
                errors.append(f'QT_ATTRIBUTION_ENUMERATION.tsv row missing required metadata field(s): {row!r}')
                continue
            key = (repo, cid)
            if key in seen_ids:
                errors.append(f'QT_ATTRIBUTION_ENUMERATION.tsv duplicate entry: {repo}/{cid}')
                continue
            seen_ids.add(key)
            if key not in EXPECTED_QT692_DECISIONS:
                errors.append(f'QT_ATTRIBUTION_ENUMERATION.tsv unexpected entry: {repo}/{cid}')
                continue
            license_files = row['license_files'].strip()
            host_dlls = row['host_dlls'].strip()
            linux_host_libs = row['linux_host_libs'].strip()
            if decision not in valid_decisions:
                errors.append(f'static/qt/{repo}/{cid}: invalid decision {decision!r}')
                continue
            if linux_decision not in valid_decisions:
                errors.append(f'static/qt/{repo}/{cid}: invalid linux_decision {linux_decision!r}')
                continue
            expected_win, expected_linux = EXPECTED_QT692_DECISIONS[key]
            if decision != expected_win:
                errors.append(
                    f'static/qt/{repo}/{cid}: unexpected decision {decision!r} '
                    f'(expected {expected_win!r})'
                )
                continue
            if linux_decision != expected_linux:
                errors.append(
                    f'static/qt/{repo}/{cid}: unexpected linux_decision {linux_decision!r} '
                    f'(expected {expected_linux!r})'
                )
                continue
            parsed_license_files: List[str] = []
            if key in QT_ATTRIBUTION_EMPTY_LICENSE_ALLOWED:
                if license_files:
                    errors.append(f'static/qt/{repo}/{cid}: expected empty license_files, got {license_files!r}')
                    continue
            elif decision == 'pd-in' or linux_decision == 'pd-in':
                if license_files != QT_ATTRIBUTION_PD_LICENSE_SENTINEL:
                    errors.append(
                        f'static/qt/{repo}/{cid}: public-domain row requires '
                        f'{QT_ATTRIBUTION_PD_LICENSE_SENTINEL!r}, got {license_files!r}'
                    )
                    continue
            else:
                if QT_ATTRIBUTION_PD_LICENSE_SENTINEL in license_files:
                    errors.append(
                        f'static/qt/{repo}/{cid}: public-domain sentinel is only valid on pd-in rows'
                    )
                    continue
                parsed_license_files = [f.strip() for f in license_files.split(';')]
                if not parsed_license_files or any(not f for f in parsed_license_files):
                    errors.append(
                        f'static/qt/{repo}/{cid}: invalid or empty license_files: {license_files!r}'
                    )
                    continue
            if decision in {'in', 'pd-in'}:
                parsed_host_dlls = [
                    _strip_uncertain_suffix(h)
                    for h in host_dlls.split(';')
                ]
                if not parsed_host_dlls or any(not h for h in parsed_host_dlls):
                    errors.append(f'static/qt/{repo}/{cid}: missing or invalid host_dlls for decision={decision}: {host_dlls!r}')
                    continue
            elif host_dlls:
                errors.append(f'static/qt/{repo}/{cid}: unexpected host_dlls for decision=out: {host_dlls!r}')
                continue
            parsed_linux_hosts: List[str] = []
            if linux_decision in {'in', 'pd-in'}:
                parsed_linux_hosts = [
                    _strip_uncertain_suffix(h)
                    for h in linux_host_libs.split(';')
                ]
                if not parsed_linux_hosts or any(not h for h in parsed_linux_hosts):
                    errors.append(f'static/qt/{repo}/{cid}: missing or invalid linux_host_libs for linux_decision={linux_decision}: {linux_host_libs!r}')
                    continue
            elif linux_host_libs:
                errors.append(f'static/qt/{repo}/{cid}: unexpected linux_host_libs for linux_decision=out: {linux_host_libs!r}')
                continue
            if linux_decision not in {'in', 'pd-in'}:
                continue
            included_linux_rows += 1
            comp_name = f'static/qt/{repo}/{cid}'
            host_list = parsed_linux_hosts
            missing_hosts = [h for h in host_list if h.casefold() not in qt_basenames]
            if missing_hosts:
                errors.append(f'{comp_name}: missing Linux Qt host lib(s) in archive: {missing_hosts}')
                continue
            if linux_decision == 'pd-in':
                file_entries = ['qt_attribution.json']
            else:
                file_entries = parsed_license_files
            copied_files: List[str] = []
            for file_entry in file_entries:
                url = _resolve_qt_v692_url(repo, row['json_path'], file_entry)
                srow = sources_by_url.get(url)
                if not srow:
                    errors.append(f'{comp_name}: missing SOURCES.tsv entry for {url}')
                    continue
                src_path = repo_root / srow['path']
                if not src_path.is_file():
                    errors.append(f'{comp_name}: missing committed licence file {srow["path"]}')
                    continue
                data = src_path.read_bytes()
                actual_sha = hashlib.sha256(data).hexdigest()
                if actual_sha != (srow.get('sha256') or '').lower():
                    errors.append(f'{comp_name}: SHA-256 mismatch for {srow["path"]}')
                    continue
                dest = staging / 'licenses' / 'static' / 'qt' / repo / cid / src_path.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
                copied_files.append(dest.relative_to(staging).as_posix())
            if copied_files:
                components.append({
                    'component': comp_name,
                    'version': 'via Qt 6.9.2',
                    'source_kind': 'public-domain' if linux_decision == 'pd-in' else 'fetched',
                    'host_libs': host_list,
                    'evidence_kind': row.get('evidence_kind', ''),
                    'files': sorted(copied_files),
                })
        missing_keys = sorted(set(EXPECTED_QT692_DECISIONS) - seen_ids)
        if missing_keys:
            errors.append(
                f'QT_ATTRIBUTION_ENUMERATION.tsv missing {len(missing_keys)} expected Qt 6.9.2 entry(ies): '
                + ', '.join(f'{r}/{c}' for r, c in missing_keys[:5])
            )
        if included_linux_rows == 0:
            errors.append('QT_ATTRIBUTION_ENUMERATION.tsv has no linux_decision in/pd-in entries for bundled Qt libraries')

    if icu_binaries:
        icu_rel = 'third_party_licenses/icu-73.2/LICENSE'
        icu_src = repo_root / icu_rel
        srow = sources_by_path.get(icu_rel)
        if not srow or not icu_src.is_file():
            errors.append(f'static/qt/icu-73.2: missing committed file or SOURCES.tsv row for {icu_rel}')
        else:
            data = icu_src.read_bytes()
            if hashlib.sha256(data).hexdigest() != (srow.get('sha256') or '').lower():
                errors.append(f'static/qt/icu-73.2: SHA-256 mismatch for {icu_rel}')
            else:
                dest = staging / 'licenses' / 'static' / 'qt' / 'icu-73.2' / 'LICENSE'
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
                components.append({
                    'component': 'static/qt/icu-73.2',
                    'version': '73.2',
                    'source_kind': 'fetched',
                    'host_libs': icu_binaries,
                    'files': ['licenses/static/qt/icu-73.2/LICENSE'],
                })

    return components, errors


def _collect_dist_licences(
    dist_name: str,
    dist: metadata.Distribution,
    repo_root: Path,
    *,
    sources_by_path: Optional[Dict[str, Dict[str, str]]] = None,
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
        if not fallback_path.is_file():
            errors.append(f'{dist_name}: missing fallback licence file {rel_fallback}')
            continue
        try:
            data = fallback_path.read_bytes()
        except OSError as exc:
            errors.append(f'{dist_name}: unreadable fallback licence file {rel_fallback}: {exc}')
            continue
        if not data.strip():
            errors.append(f'{dist_name}: empty fallback licence file: {rel_fallback}')
            continue
        if sources_by_path is None or rel_fallback not in sources_by_path:
            errors.append(f'{dist_name}: missing SOURCES.tsv entry for fallback licence {rel_fallback}')
            continue
        expected_sha = (sources_by_path[rel_fallback].get('sha256') or '').lower()
        if not expected_sha or hashlib.sha256(data).hexdigest() != expected_sha:
            errors.append(f'{dist_name}: SHA-256 mismatch against SOURCES.tsv for {rel_fallback}')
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
    binary_path: Optional[Path] = None,
    bundle_dir: Optional[Path] = None,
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
    if bundle_dir is not None:
        if binary_path is not None:
            raise LinuxNoticeError('Specify only one of binary_path or bundle_dir, not both')
        actual_bundle_dir: Optional[Path] = bundle_dir
        binary_path = bundle_dir / 'labelImg'
        is_onedir = True
    else:
        if binary_path is None:
            raise LinuxNoticeError('Either binary_path or bundle_dir is required')
        is_onedir = (
            archive_reader is None
            and (binary_path.parent / ONEDIR_CONTENTS_DIR).is_dir()
        )
        actual_bundle_dir = binary_path.parent if is_onedir else None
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
    module_sources: Dict[str, set] = {}
    data_hashes: Dict[str, str] = {}
    symlink_aliases: Dict[str, str] = {}
    base_library_sha256: Optional[str] = None
    if archive_reader is None:
        if is_onedir and actual_bundle_dir is not None:
            (
                bundled_binaries,
                scanned_modules,
                binary_hashes,
                module_sources,
                data_hashes,
                base_library_sha256,
            ) = read_onedir_contents_with_sources(
                actual_bundle_dir,
                binary_name=binary_path.name,
                symlink_aliases_out=symlink_aliases,
            )
        else:
            (
                bundled_binaries,
                scanned_modules,
                binary_hashes,
                module_sources,
                base_library_sha256,
            ) = read_carchive_contents_full(binary_path)
    else:
        raw_archive = archive_reader(binary_path)
        if isinstance(raw_archive, tuple) and len(raw_archive) == 4:
            bundled_binaries, scanned_modules, binary_hashes, module_sources = (
                list(raw_archive[0]), list(raw_archive[1]), dict(raw_archive[2]), dict(raw_archive[3])
            )
        elif isinstance(raw_archive, tuple) and len(raw_archive) == 3:
            bundled_binaries, scanned_modules, binary_hashes = list(raw_archive[0]), list(raw_archive[1]), dict(raw_archive[2])
        elif isinstance(raw_archive, tuple) and len(raw_archive) == 2:
            bundled_binaries, scanned_modules = list(raw_archive[0]), list(raw_archive[1])
        else:
            bundled_binaries, scanned_modules = list(raw_archive), []
    if module_reader is not None:
        scanned_modules = list(module_reader(binary_path))
    wheel_file_hashes: Dict[str, str] = {}
    sources_by_path, _sources_by_url = _load_sources_tsv(repo_root)

    stdlib_modules = _collect_stdlib_modules()
    repo_modules = _collect_repo_modules(repo_root)
    pyi_bootstrap_modules = {
        'pyiboot01_bootstrap',
        'pyimod01_archive',
        'pyimod02_importers',
        'pyimod03_ctypes',
        'pyimod04_pywin32',
    }
    mod_to_owners: Dict[str, set] = {}

    def register_owner(owner: str, mods: Iterable[str]) -> None:
        for mod in mods:
            mod_to_owners.setdefault(mod, set()).add(owner)

    register_owner('CPython', stdlib_modules)
    register_owner('labelImg', repo_modules)
    register_owner('pyinstaller', pyi_bootstrap_modules)
    allowed_modules = set(stdlib_modules) | set(repo_modules) | set(pyi_bootstrap_modules)

    bundled_binary_set = {
        norm for norm in (_normalize_archive_path(m) for m in bundled_binaries) if norm is not None
    }
    components: List[Dict[str, object]] = []
    errors: List[str] = list(find_bundled_build_only_modules(scanned_modules))
    if not bundled_binaries:
        errors.append('archive binary inventory is empty')
    cpython_binary_hashes: Dict[str, Dict[str, str]] = {}
    module_owners: Dict[str, Dict[str, str]] = {}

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
            for item_name, item_bytes in cpython_items:
                if item_name == 'license.rst':
                    lower_rst = item_bytes.decode('utf-8', errors='replace').casefold()
                    for marker in CPYTHON_NOTICE_MARKERS:
                        if marker not in lower_rst:
                            errors.append(f'CPython: license.rst lacks required marker {marker!r}')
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
            dist_mods = _collect_dist_modules(norm_name, dist)
            allowed_modules.update(dist_mods)
            register_owner(norm_name, dist_mods)
            for file_entry in dist.files or ():
                posix = _normalize_archive_path(file_entry.as_posix())
                if posix is None:
                    continue
                if is_shared_library_name(posix) or posix in bundled_binary_set or posix in data_hashes:
                    try:
                        located = Path(dist.locate_file(file_entry))
                        if located.is_file():
                            wheel_file_hashes[posix] = sha256_file(located)
                    except OSError:
                        continue
            items, dist_errors = _collect_dist_licences(
                norm_name, dist, repo_root, sources_by_path=sources_by_path,
            )
            errors.extend(dist_errors)
            if not items:
                errors.append(f'{norm_name}=={expected_version}: no licence/notice file collected')
                continue
            required_markers = COMPONENT_NOTICE_MARKERS.get(norm_name, ())
            if required_markers:
                combined_text = '\n'.join(
                    data.decode('utf-8', errors='replace') for _, data in items
                ).casefold()
                for marker in required_markers:
                    if marker not in combined_text:
                        errors.append(f'{norm_name}: collected notices lack required marker {marker!r}')
            components.append({
                'component': norm_name,
                'version': dist.version,
                'source_kind': 'dist-info',
                'files': write_licences(norm_name, items),
            })

        # 3b. Enforce exact dotted module ownership allowlist and record module_owners.
        build_only_prefixes = tuple(
            prefix for prefixes in BUILD_ONLY_IMPORT_PREFIXES.values() for prefix in prefixes
        )
        builtin_set = set(sys.builtin_module_names)
        for mod in sorted(set(scanned_modules)):
            if any(mod == prefix or mod.startswith(prefix + '.') for prefix in build_only_prefixes):
                continue
            owners = sorted(mod_to_owners.get(mod, set()))
            if mod not in allowed_modules or not owners:
                errors.append(f'unmapped bundled Python module: {mod}')
                continue
            if len(owners) > 1:
                errors.append(f'ambiguous bundled Python module owner for {mod}: {owners}')
                continue
            owner = owners[0]
            src_kinds = set(module_sources.get(mod, ()))
            top = mod.partition('.')[0]
            if (
                owner == 'CPython'
                and top in builtin_set
                and (src_kinds & EXEC_ARCHIVE_SOURCES)
            ):
                errors.append(
                    f'bundled Python module {mod} claims CPython builtin from executable archive source {sorted(src_kinds)}'
                )
                continue
            module_owners[mod] = {
                'owner': owner,
                'source': ','.join(sorted(src_kinds)) if src_kinds else 'unspecified',
            }

        # 3c. Collect Qt 6.9.2 static attributions and ICU 73.2 notice when bundled on Linux.
        qt_components, qt_errors = _collect_linux_qt_attributions(
            repo_root, bundled_binaries, staging,
        )
        errors.extend(qt_errors)
        components.extend(qt_components)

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
                cpython_binary_hashes=cpython_binary_hashes,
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

        # 4b. Verify provenance for every onedir non-binary, non-base_library data file.
        for member, expected_sha in sorted(data_hashes.items()):
            if wheel_file_hashes.get(member) == expected_sha:
                continue
            if _is_repo_data_file(member, expected_sha, repo_root):
                continue
            errors.append(f'unmapped onedir data file: {member}')

        # 4c. Verify provenance for every shared-library symlink alias.
        for alias, target in sorted(symlink_aliases.items()):
            target_sha = binary_hashes.get(target)
            if not target_sha:
                errors.append(f'unmapped shared-library symlink alias (missing target hash): {alias} -> {target}')
                continue
            alias_wheel_sha = wheel_file_hashes.get(alias)
            if alias_wheel_sha is not None:
                if alias_wheel_sha != target_sha:
                    errors.append(f'conflicting wheel hash for shared-library symlink alias: {alias} -> {target}')
                continue
            if _shared_lib_stem(alias) == _shared_lib_stem(target):
                continue
            copyright_path = dpkg_fn(alias, target_sha)
            if copyright_path is None or not copyright_path.is_file():
                errors.append(f'unmapped shared-library symlink alias: {alias} -> {target}')
                continue
            try:
                copyright_bytes = copyright_path.read_bytes()
            except OSError as exc:
                errors.append(f'{alias}: unreadable dpkg copyright file {copyright_path}: {exc}')
                continue
            if not copyright_bytes.strip():
                errors.append(f'{alias}: empty dpkg copyright file {copyright_path}')
                continue
            pkg_name = copyright_path.parent.name
            system_mapped.setdefault(pkg_name, []).append(alias)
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

        if is_onedir and (
            not isinstance(base_library_sha256, str)
            or not re.fullmatch(r'[0-9a-f]{64}', base_library_sha256)
        ):
            raise LinuxNoticeError('missing or invalid base_library_sha256 for onedir bundle')

        index_payload: Dict[str, object] = {
            'platform': 'linux-x86_64',
            'bundle_mode': 'onedir' if is_onedir else 'onefile',
            'cpython': sys.version,
            'git_commit': git_commit,
            'release_ref': release_ref,
            'binary_name': binary_path.name,
            'binary_sha256': sha256_file(binary_path),
            'base_library_sha256': base_library_sha256,
            'build_only_pins': build_only,
            'bundled_binaries': bundled_binaries,
            'bundled_binary_hashes': binary_hashes,
            'bundled_symlink_aliases': symlink_aliases,
            'cpython_binary_hashes': cpython_binary_hashes,
            'module_owners': module_owners,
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
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument('--binary', type=Path, default=None)
    source_group.add_argument('--bundle-dir', type=Path, default=None)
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
            bundle_dir=args.bundle_dir,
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
