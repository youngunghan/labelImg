"""Fail-closed Visual Studio x64 MSVC Redistributable selector for release CI.

Locates MSVC CRT DLL directories via ``vswhere.exe`` only (no ``System32``
fallback), validates PE COFF x64 architecture (``0x8664``) and file version
(``>= 14.40``) across every matching unmangled MSVC runtime DLL, and optionally
removes stale Qt private runtime copies after verifying replacements exist.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
from typing import Callable, Dict, List, Optional, Sequence, Tuple


MIN_MSVC_VERSION = (14, 40)
PE_MACHINE_AMD64 = 0x8664

# Matches unmangled MSVC runtime DLLs (excludes delvewheel hash-mangled
# numpy.libs/msvcp140-<hex>.dll, which remains private to its wheel directory).
MSVC_RUNTIME_RE = re.compile(
    r'^(msvcp140(_[a-z0-9_]+)?|vcruntime140(_[a-z0-9_]+)?|concrt140|vccorlib140(_[a-z0-9_]+)?)\.dll$',
    re.IGNORECASE,
)

CORE_MSVC_DLLS: Tuple[str, ...] = (
    'msvcp140.dll',
    'msvcp140_1.dll',
    'msvcp140_2.dll',
    'vcruntime140.dll',
    'vcruntime140_1.dll',
)

EXCLUDED_PATH_PARTS = frozenset({'onecore', 'debug_nonredist', 'spectre', 'arm64', 'x86'})


class MsvcRedistError(RuntimeError):
    """Raised when no valid Visual Studio x64 MSVC Redistributable is found."""


def is_unmangled_msvc_runtime(filename: str) -> bool:
    return bool(MSVC_RUNTIME_RE.fullmatch(filename))


def read_pe_machine(path: Path) -> Optional[int]:
    """Return the COFF Machine field from a PE file, or None if invalid."""
    try:
        with path.open('rb') as handle:
            dos = handle.read(64)
            if len(dos) < 64 or dos[:2] != b'MZ':
                return None
            (pe_offset,) = struct.unpack_from('<I', dos, 0x3C)
            handle.seek(pe_offset)
            header = handle.read(6)
            if len(header) < 6 or header[:4] != b'PE\x00\x00':
                return None
            (machine,) = struct.unpack_from('<H', header, 4)
            return machine
    except OSError:
        return None


def read_windows_file_version(path: Path) -> Optional[Tuple[int, int, int, int]]:
    """Return (major, minor, build, rev) via Windows version.dll, or None."""
    if os.name != 'nt':
        return None
    import ctypes

    version = ctypes.WinDLL('version')
    file_path = str(path)
    size = version.GetFileVersionInfoSizeW(file_path, None)
    if not size:
        return None
    buffer = ctypes.create_string_buffer(size)
    if not version.GetFileVersionInfoW(file_path, 0, size, buffer):
        return None
    info = ctypes.c_void_p()
    length = ctypes.c_uint()
    if not version.VerQueryValueW(buffer, '\\', ctypes.byref(info), ctypes.byref(length)):
        return None
    words = ctypes.cast(info, ctypes.POINTER(ctypes.c_uint32 * 4)).contents
    return (words[2] >> 16, words[2] & 0xFFFF, words[3] >> 16, words[3] & 0xFFFF)


def _default_vswhere_path() -> Path:
    program_files_x86 = os.environ.get('ProgramFiles(x86)') or r'C:\Program Files (x86)'
    return Path(program_files_x86) / 'Microsoft Visual Studio' / 'Installer' / 'vswhere.exe'


def _parse_version_tuple(text: str) -> Tuple[int, ...]:
    parts = [int(p) for p in re.findall(r'\d+', text)]
    return tuple(parts) if parts else (0,)


def _is_excluded_candidate(candidate: Path, redist_root: Path) -> bool:
    try:
        rel_parts = candidate.relative_to(redist_root).parts
    except ValueError:
        rel_parts = candidate.parts
    return any(part.lower() in EXCLUDED_PATH_PARTS for part in rel_parts)


def _is_symlink_or_reparse(path: Path) -> bool:
    if path.is_symlink():
        return True
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return bool(getattr(st, 'st_file_attributes', 0) & 0x400)


def _has_symlink_or_reparse_ancestor(path: Path) -> Optional[Path]:
    """Return ``path`` or its first symlink/reparse prefix or ancestor.

    Checks raw components BEFORE collapsing ``..`` so ``symlink/..`` cannot
    evade refusal on POSIX.
    """
    raw_str = os.fspath(path)
    full_unnormalized = raw_str if os.path.isabs(raw_str) else os.path.join(os.getcwd(), raw_str)
    drive, tail = os.path.splitdrive(full_unnormalized)
    prefix = drive + (os.sep if tail.startswith(('/', '\\')) else '')
    if prefix and _is_symlink_or_reparse(Path(prefix)):
        return Path(prefix)
    current = prefix
    for part in tail.replace('\\', '/').split('/'):
        if not part:
            continue
        current = os.path.join(current, part) if current else part
        if part in ('.', '..'):
            continue
        node = Path(current)
        if _is_symlink_or_reparse(node):
            return node
    abs_path = Path(os.path.abspath(raw_str))
    for node in (abs_path, *abs_path.parents):
        if _is_symlink_or_reparse(node):
            return node
    return None


def validate_redist_dir(
    candidate: Path,
    *,
    min_version: Tuple[int, int] = MIN_MSVC_VERSION,
    version_reader: Optional[Callable[[Path], Optional[Tuple[int, ...]]]] = None,
) -> Dict[str, Path]:
    """Validate a candidate CRT directory and return ``{lower_name: path}``."""
    reader = read_windows_file_version if version_reader is None else version_reader
    redirected = _has_symlink_or_reparse_ancestor(candidate)
    if redirected is not None:
        raise MsvcRedistError(f'Refusing symlink/reparse point in Redist path: {redirected}')
    if not candidate.is_dir():
        raise MsvcRedistError(f'Not a regular directory: {candidate}')

    matched: Dict[str, Path] = {}
    for entry in sorted(candidate.iterdir(), key=lambda p: (p.name.lower(), p.name)):
        if not is_unmangled_msvc_runtime(entry.name):
            continue
        if _is_symlink_or_reparse(entry) or not entry.is_file():
            raise MsvcRedistError(f'Invalid MSVC runtime entry (symlink or non-file): {entry}')
        key = entry.name.lower()
        if key in matched:
            raise MsvcRedistError(
                f'{candidate}: case-colliding MSVC runtime DLLs: {matched[key].name}, {entry.name}'
            )
        matched[key] = entry

    missing_core = [name for name in CORE_MSVC_DLLS if name not in matched]
    if missing_core:
        raise MsvcRedistError(f'{candidate}: missing core DLL(s): {", ".join(missing_core)}')

    for name, dll_path in sorted(matched.items()):
        machine = read_pe_machine(dll_path)
        if machine != PE_MACHINE_AMD64:
            found = f'0x{machine:04x}' if machine is not None else 'invalid'
            raise MsvcRedistError(f'{dll_path}: expected PE x64 (0x8664), found {found}')
        ver = reader(dll_path)
        if ver is None or len(ver) < 2 or ver[:2] < min_version:
            raise MsvcRedistError(
                f'{dll_path}: expected MSVC runtime >= {min_version[0]}.{min_version[1]}, found {ver}'
            )

    return matched


def discover_vs_installations(
    vswhere_path: Path,
    *,
    runner: Optional[Callable[..., subprocess.CompletedProcess]] = None,
) -> List[Path]:
    run_fn = subprocess.run if runner is None else runner
    redirected = _has_symlink_or_reparse_ancestor(vswhere_path)
    if redirected is not None:
        raise MsvcRedistError(f'Refusing symlink/reparse point in vswhere path: {redirected}')
    if not vswhere_path.is_file():
        raise MsvcRedistError(
            f'vswhere.exe not found at {vswhere_path}; failing closed (no System32 fallback).'
        )
    cmd = [
        str(vswhere_path),
        '-all',
        '-products',
        '*',
        '-requires',
        'Microsoft.VisualStudio.Component.VC.Tools.x86.x64',
        '-property',
        'installationPath',
    ]
    proc = run_fn(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise MsvcRedistError(f'vswhere.exe failed with exit {proc.returncode}: {proc.stderr.strip()}')
    installs = [Path(line.strip()) for line in proc.stdout.splitlines() if line.strip()]
    if not installs:
        raise MsvcRedistError('vswhere.exe reported no Visual Studio installation with VC x64 tools.')
    return installs


def select_msvc_redist(
    *,
    vswhere_path: Optional[Path] = None,
    install_paths: Optional[Sequence[Path]] = None,
    min_version: Tuple[int, int] = MIN_MSVC_VERSION,
    version_reader: Optional[Callable[[Path], Optional[Tuple[int, ...]]]] = None,
    runner: Optional[Callable[..., subprocess.CompletedProcess]] = None,
) -> Tuple[Path, Dict[str, Path]]:
    """Select the highest-version valid VS x64 MSVC CRT directory."""
    reader = read_windows_file_version if version_reader is None else version_reader
    if install_paths is None:
        vswhere = vswhere_path if vswhere_path is not None else _default_vswhere_path()
        installs = discover_vs_installations(vswhere, runner=runner)
    else:
        installs = list(install_paths)

    valid: List[Tuple[Tuple[Tuple[int, ...], Tuple[int, ...], str], Path, Dict[str, Path]]] = []
    reasons: List[str] = []

    for install in installs:
        redirected_install = _has_symlink_or_reparse_ancestor(install)
        if redirected_install is not None:
            reasons.append(f'Refusing symlink/reparse point in VS install path: {redirected_install}')
            continue
        redist_root = install / 'VC' / 'Redist' / 'MSVC'
        if _has_symlink_or_reparse_ancestor(redist_root) is not None:
            reasons.append(f'Refusing symlink/reparse point in Redist root: {redist_root}')
            continue
        if not redist_root.is_dir():
            reasons.append(f'{redist_root}: missing')
            continue
        for crt_dir in sorted(redist_root.glob('*/x64/Microsoft.VC14*.CRT')):
            if _is_excluded_candidate(crt_dir, redist_root):
                continue
            try:
                dlls = validate_redist_dir(
                    crt_dir,
                    min_version=min_version,
                    version_reader=version_reader,
                )
            except MsvcRedistError as exc:
                reasons.append(str(exc))
                continue
            rel_ver_dir = crt_dir.relative_to(redist_root).parts[0]
            dir_ver = _parse_version_tuple(rel_ver_dir)
            versions = [reader(p) or (0,) for p in dlls.values()]
            min_dll_ver = min(versions)
            key = (dir_ver, min_dll_ver, str(crt_dir).lower())
            valid.append((key, crt_dir, dlls))

    if not valid:
        detail = '; '.join(reasons) if reasons else 'no candidate CRT directories found'
        raise MsvcRedistError(f'No valid Visual Studio x64 MSVC Redistributable found: {detail}')

    valid.sort(key=lambda item: item[0], reverse=True)
    _, best_dir, best_dlls = valid[0]
    return best_dir, best_dlls


def clean_pyqt5_msvc_dlls(
    qt_bin: Path,
    validated_dlls: Dict[str, Path],
    *,
    selected_dir: Optional[Path] = None,
) -> List[str]:
    """Verify replacements exist in ``validated_dlls`` before removing Qt's copies."""
    redirected_qt = _has_symlink_or_reparse_ancestor(qt_bin)
    if redirected_qt is not None:
        raise MsvcRedistError(f'Refusing symlink/reparse point in PyQt5/Qt5/bin path: {redirected_qt}')
    if not qt_bin.is_dir():
        raise MsvcRedistError(f'Could not locate regular PyQt5/Qt5/bin directory: {qt_bin}')

    protected_dirs = set()
    if selected_dir is not None:
        protected_dirs.add(selected_dir)
    for dll_path in validated_dlls.values():
        protected_dirs.add(dll_path.parent)
    qt_norm = os.path.normcase(os.path.realpath(str(qt_bin)))
    for prot in protected_dirs:
        if os.path.normcase(os.path.realpath(str(prot))) == qt_norm:
            raise MsvcRedistError(
                f'Refusing to clean Qt directory because it matches selected MSVC Redist directory: {qt_bin}'
            )
        try:
            if os.path.samefile(str(qt_bin), str(prot)):
                raise MsvcRedistError(
                    f'Refusing to clean Qt directory because it matches selected MSVC Redist directory: {qt_bin}'
                )
        except OSError:
            pass

    to_remove: List[Path] = []
    for entry in sorted(qt_bin.iterdir(), key=lambda p: p.name.lower()):
        if not is_unmangled_msvc_runtime(entry.name):
            continue
        if _is_symlink_or_reparse(entry) or not entry.is_file():
            raise MsvcRedistError(f'Unexpected non-regular MSVC entry in PyQt5/Qt5/bin: {entry}')
        to_remove.append(entry)

    missing = sorted(entry.name.lower() for entry in to_remove if entry.name.lower() not in validated_dlls)
    if missing:
        raise MsvcRedistError(
            'Refusing to remove PyQt5/Qt5/bin MSVC DLL(s) with no validated Redist counterpart: '
            + ', '.join(missing)
        )

    removed: List[str] = []
    for entry in to_remove:
        entry.unlink()
        removed.append(entry.name.lower())
    return sorted(set(removed))


def _default_pyqt5_qt_bin() -> Path:
    import PyQt5

    return Path(os.path.abspath(PyQt5.__file__)).parent / 'Qt5' / 'bin'


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description='Select a pinned VS x64 MSVC Redistributable CRT directory.')
    parser.add_argument('--vswhere', type=Path, default=None, help='Override path to vswhere.exe.')
    parser.add_argument('--github-env', type=Path, default=None, help='Append env vars to GITHUB_ENV file.')
    parser.add_argument('--github-path', type=Path, default=None, help='Append CRT directory to GITHUB_PATH file.')
    parser.add_argument('--clean-pyqt5', action='store_true', help='Remove stale MSVC DLLs from PyQt5/Qt5/bin.')
    parser.add_argument('--pyqt5-bin', type=Path, default=None, help='Override path to PyQt5/Qt5/bin.')
    args = parser.parse_args(argv)

    try:
        selected_dir, validated_dlls = select_msvc_redist(vswhere_path=args.vswhere)
        required_dlls = set(CORE_MSVC_DLLS)
        if args.clean_pyqt5:
            qt_bin = args.pyqt5_bin if args.pyqt5_bin is not None else _default_pyqt5_qt_bin()
            removed = clean_pyqt5_msvc_dlls(qt_bin, validated_dlls, selected_dir=selected_dir)
            required_dlls.update(removed)
            if removed:
                print(f'Removed stale PyQt5/Qt5/bin MSVC DLLs: {", ".join(removed)}')
            else:
                print('No stale MSVC DLLs found in PyQt5/Qt5/bin.')
    except MsvcRedistError as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1

    sorted_required = sorted(required_dlls)
    print(f'Selected MSVC Redist CRT: {selected_dir}')
    for name in sorted_required:
        ver = read_windows_file_version(validated_dlls[name])
        print(f'  {name}: version={ver}, path={validated_dlls[name]}')

    selected_text = str(selected_dir)
    if '\r' in selected_text or '\n' in selected_text:
        print(f'ERROR: Invalid newline in selected MSVC Redist path: {selected_text!r}', file=sys.stderr)
        return 1

    if args.github_env is not None:
        with args.github_env.open('a', encoding='utf-8') as handle:
            handle.write(f'LABELIMG_MSVC_REDIST_DIR={selected_text}\n')
            handle.write(f'LABELIMG_MSVC_REQUIRED_DLLS={",".join(sorted_required)}\n')

    if args.github_path is not None:
        with args.github_path.open('a', encoding='utf-8') as handle:
            handle.write(f'{selected_text}\n')

    return 0


if __name__ == '__main__':
    sys.exit(main())
