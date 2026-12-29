"""Build helper for compiling the Qt resource collection.

Trust boundary: this module is a single-user developer/CI build helper running
in a trusted local workspace (``repo_root``, ``output`` parent directory) and
trusted OS temporary directory. It is not a multi-user privilege-boundary
sandbox and assumes no hostile account has write access to those directories
or their ancestors.
"""

import argparse
import hashlib
import io
import json
import ntpath
import os
from pathlib import Path
import posixpath
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import unicodedata
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape as _xml_escape
from xml.sax.saxutils import quoteattr as _xml_quoteattr


DIGEST_PREFIX = '# LABELIMG_RESOURCES_SHA256: '
_DIGEST_RE = re.compile(r'^# LABELIMG_RESOURCES_SHA256: ([0-9a-f]{64})$')
_XML_DECL_RE = re.compile(
    r'^<\?xml\s+version\s*=\s*(?:"1\.0"|\'1\.0\')'
    r'(?:\s+encoding\s*=\s*(?:"([^"]*)"|\'([^\']*)\'))?'
    r'(?:\s+standalone\s*=\s*(?:"(?:yes|no)"|\'(?:yes|no)\'))?\s*\?>'
)
_DOCTYPE_RE = re.compile(r'<!DOCTYPE\s+RCC\s*>')
_RESERVED_DEVICE_NAMES = frozenset({'CON', 'PRN', 'AUX', 'NUL', 'CONIN$', 'CONOUT$'})
_RESERVED_PORT_RE = re.compile(r'^(?:COM|LPT)[0-9\u00b9\u00b2\u00b3]$')
_NON_UTF8_BOMS = (b'\x00\x00\xfe\xff', b'\xff\xfe\x00\x00', b'\xff\xfe', b'\xfe\xff')
_UTF8_BOM = b'\xef\xbb\xbf'
_FILE_ATTRIBUTE_REPARSE_POINT = 0x0400


def _validate_relative_qrc_path(raw_entry):
    """Validate a relative POSIX-style resource path before opening any file."""
    if not isinstance(raw_entry, str) or not raw_entry:
        raise RuntimeError(f'Qt resource build failed: invalid resource path {raw_entry!r}')
    if any(unicodedata.category(ch) == 'Cc' for ch in raw_entry):
        raise RuntimeError(f'Qt resource build failed: control character in resource path {raw_entry!r}')
    if ':' in raw_entry:
        raise RuntimeError(f'Qt resource build failed: colon/drive/ADS not allowed in resource path {raw_entry!r}')
    if '\\' in raw_entry:
        raise RuntimeError(f'Qt resource build failed: backslash not allowed in resource path {raw_entry!r}')
    if posixpath.isabs(raw_entry) or ntpath.isabs(raw_entry) or os.path.isabs(raw_entry):
        raise RuntimeError(f'Qt resource build failed: absolute path not allowed in resource path {raw_entry!r}')
    if ntpath.splitdrive(raw_entry)[0]:
        raise RuntimeError(f'Qt resource build failed: drive-qualified path not allowed in resource path {raw_entry!r}')

    parts = raw_entry.split('/')
    for seg in parts:
        if seg in ('', '.', '..'):
            raise RuntimeError(f'Qt resource build failed: invalid path segment in resource path {raw_entry!r}')
        if seg != seg.rstrip(' .'):
            raise RuntimeError(f'Qt resource build failed: trailing space or dot in resource path {raw_entry!r}')
        stem = seg.split('.', 1)[0].rstrip(' ').upper()
        if stem in _RESERVED_DEVICE_NAMES or _RESERVED_PORT_RE.match(stem):
            raise RuntimeError(f'Qt resource build failed: reserved Windows device name in resource path {raw_entry!r}')
    return tuple(parts)


def _is_reparse_point(st):
    attrs = getattr(st, 'st_file_attributes', 0)
    return bool(attrs & _FILE_ATTRIBUTE_REPARSE_POINT)


def _check_exact_under_root(candidate_real, root_real):
    """Exact case-sensitive containment check under a canonical root."""
    if candidate_real == root_real:
        return False
    prefix = root_real if root_real.endswith(os.sep) else root_real + os.sep
    return candidate_real.startswith(prefix)


def _reject_symlink_chain(root_abs, rel_parts):
    """Reject symlinks/reparse points at root and every component of rel_parts."""
    try:
        root_st = os.lstat(root_abs)
    except OSError as exc:
        raise RuntimeError(f'Qt resource build failed: cannot access repository root {root_abs!r}: {exc}') from exc
    if stat.S_ISLNK(root_st.st_mode) or _is_reparse_point(root_st):
        raise RuntimeError(f'Qt resource build failed: repository root must not be a symlink/reparse point: {root_abs!r}')
    if not stat.S_ISDIR(root_st.st_mode):
        raise RuntimeError(f'Qt resource build failed: repository root is not a directory: {root_abs!r}')

    current = root_abs
    for part in rel_parts:
        try:
            dir_entries = os.listdir(current)
        except OSError as exc:
            raise RuntimeError(f'Qt resource build failed: missing resource file {"/".join(rel_parts)!r}') from exc
        if part not in dir_entries:
            raise RuntimeError(f'Qt resource build failed: resource path mismatch: {"/".join(rel_parts)!r}')
        current = os.path.join(current, part)
        try:
            st = os.lstat(current)
        except OSError as exc:
            raise RuntimeError(f'Qt resource build failed: missing resource file {"/".join(rel_parts)!r}') from exc
        if stat.S_ISLNK(st.st_mode) or _is_reparse_point(st):
            raise RuntimeError(f'Qt resource build failed: symlink/reparse point not allowed: {"/".join(rel_parts)!r}')
    return current


def _read_regular_under_root(rel_parts, repo_root):
    """Validate and read a regular file strictly inside repo_root."""
    root_abs = os.path.abspath(repo_root)
    root_real = os.path.realpath(root_abs)
    target = _reject_symlink_chain(root_abs, rel_parts)
    target_real = os.path.realpath(target)
    if not _check_exact_under_root(target_real, root_real):
        raise RuntimeError(f'Qt resource build failed: resource escapes repository root: {"/".join(rel_parts)!r}')

    expected_real = os.path.join(root_real, *rel_parts)
    if target_real != expected_real:
        raise RuntimeError(f'Qt resource build failed: resource path mismatch: {"/".join(rel_parts)!r}')

    if os.name == 'posix':
        flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
        try:
            fd = os.open(target, flags)
        except OSError as exc:
            raise RuntimeError(f'Qt resource build failed: cannot open resource {"/".join(rel_parts)!r}: {exc}') from exc
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise RuntimeError(f'Qt resource build failed: non-regular resource file {"/".join(rel_parts)!r}')
            chunks = []
            while True:
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                chunks.append(chunk)
            return b''.join(chunks)
        finally:
            os.close(fd)

    st = os.lstat(target)
    if _is_reparse_point(st) or not stat.S_ISREG(st.st_mode):
        raise RuntimeError(f'Qt resource build failed: non-regular resource file {"/".join(rel_parts)!r}')
    flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0)
    try:
        fd = os.open(target, flags)
    except OSError as exc:
        raise RuntimeError(f'Qt resource build failed: cannot open resource {"/".join(rel_parts)!r}: {exc}') from exc
    try:
        fst = os.fstat(fd)
        if _is_reparse_point(fst) or not stat.S_ISREG(fst.st_mode):
            raise RuntimeError(f'Qt resource build failed: non-regular resource file {"/".join(rel_parts)!r}')
        chunks = []
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        return b''.join(chunks)
    finally:
        os.close(fd)


def _decode_and_validate_qrc_text(qrc_bytes):
    """Strictly decode UTF-8 and enforce an unambiguous QRC XML subset."""
    if any(qrc_bytes.startswith(bom) for bom in _NON_UTF8_BOMS):
        raise RuntimeError('Qt resource build failed: non-UTF-8 BOM in resources.qrc')
    if b'\x00' in qrc_bytes:
        raise RuntimeError('Qt resource build failed: NUL byte / non-UTF-8 encoding in resources.qrc')
    if qrc_bytes.startswith(_UTF8_BOM):
        qrc_bytes = qrc_bytes[len(_UTF8_BOM):]
    try:
        text = qrc_bytes.decode('utf-8')
    except UnicodeDecodeError as exc:
        raise RuntimeError('Qt resource build failed: resources.qrc must be valid UTF-8') from exc

    pos = 0
    if text.startswith('<?xml'):
        match = _XML_DECL_RE.match(text)
        if match is None:
            raise RuntimeError('Qt resource build failed: unsupported XML declaration in resources.qrc')
        encoding = match.group(1) or match.group(2)
        if encoding is not None and encoding.casefold() != 'utf-8':
            raise RuntimeError(f'Qt resource build failed: unsupported XML encoding {encoding!r} in resources.qrc')
        pos = match.end()

    body = text[pos:]
    if '<!--' in body or '<![CDATA[' in body or '<?' in body:
        raise RuntimeError('Qt resource build failed: comments, CDATA, and processing instructions are not allowed in resources.qrc')
    for forbidden in ('<!ENTITY', '<!ELEMENT', '<!ATTLIST'):
        if forbidden in body:
            raise RuntimeError('Qt resource build failed: DTD declarations are not allowed in resources.qrc')
    stripped = body.lstrip()
    if stripped.startswith('<!DOCTYPE'):
        match = _DOCTYPE_RE.match(stripped)
        if match is None:
            raise RuntimeError('Qt resource build failed: unsupported DOCTYPE in resources.qrc')
        rest = stripped[match.end():]
        if '<!DOCTYPE' in rest:
            raise RuntimeError('Qt resource build failed: duplicate DOCTYPE in resources.qrc')
    elif '<!DOCTYPE' in body or '<!' in body:
        raise RuntimeError('Qt resource build failed: unsupported markup declaration in resources.qrc')

    return text


def _parse_qrc_document(qrc_text):
    """Parse validated QRC XML string into ordered resource entry descriptors."""
    try:
        for _event, _ns in ET.iterparse(io.StringIO(qrc_text), events=('start-ns',)):
            raise RuntimeError('Qt resource build failed: XML namespaces are not allowed in resources.qrc')
        root = ET.fromstring(qrc_text)
    except ET.ParseError as exc:
        raise RuntimeError(f'Qt resource build failed: invalid XML in resources.qrc: {exc}') from exc

    if root.tag != 'RCC':
        raise RuntimeError(f'Qt resource build failed: root element must be RCC, got {root.tag!r}')
    if set(root.attrib) - {'version'}:
        raise RuntimeError('Qt resource build failed: unsupported attribute on RCC element')
    if 'version' in root.attrib and root.attrib['version'] != '1.0':
        raise RuntimeError(f'Qt resource build failed: unsupported RCC version {root.attrib["version"]!r}')
    if root.text and root.text.strip():
        raise RuntimeError('Qt resource build failed: unexpected character data under RCC')

    entries = []
    for qres in root:
        if qres.tag != 'qresource':
            raise RuntimeError(f'Qt resource build failed: unexpected element {qres.tag!r} under RCC')
        if set(qres.attrib) - {'prefix', 'lang'}:
            raise RuntimeError('Qt resource build failed: unsupported attribute on qresource element')
        if qres.text and qres.text.strip():
            raise RuntimeError('Qt resource build failed: unexpected character data under qresource')
        if qres.tail and qres.tail.strip():
            raise RuntimeError('Qt resource build failed: unexpected character data after qresource')
        prefix = qres.attrib.get('prefix', '')
        lang = qres.attrib.get('lang', '')
        for elem in qres:
            if elem.tag != 'file':
                raise RuntimeError(f'Qt resource build failed: unexpected element {elem.tag!r} under qresource')
            if len(elem) != 0:
                raise RuntimeError('Qt resource build failed: child elements are not allowed inside <file>')
            if set(elem.attrib) - {'alias'}:
                raise RuntimeError('Qt resource build failed: unsupported attribute on <file> element')
            if elem.tail and elem.tail.strip():
                raise RuntimeError('Qt resource build failed: unexpected character data after <file>')
            raw_path = '' if elem.text is None else elem.text
            rel_parts = _validate_relative_qrc_path(raw_path)
            rel_posix = '/'.join(rel_parts)
            alias = elem.attrib.get('alias', '')
            effective_alias = alias if alias else rel_posix
            entries.append((prefix, lang, effective_alias, rel_parts, rel_posix))

    if not entries:
        raise RuntimeError('Qt resource build failed: resources.qrc contains no <file> entries')
    return entries


def _resolve_qrc_rel_parts(qrc, repo_root):
    root_abs = os.path.abspath(repo_root)
    root_real = os.path.realpath(root_abs)
    qrc_abs = os.path.abspath(qrc)
    if not os.path.isfile(qrc_abs):
        raise RuntimeError('Qt resource build failed: resources.qrc was not found')
    try:
        rel_str = os.path.relpath(qrc_abs, root_abs)
    except ValueError as exc:
        raise RuntimeError('Qt resource build failed: resources.qrc must reside inside repo_root') from exc
    if rel_str == '.' or rel_str.startswith('..' + os.sep) or rel_str == '..':
        raise RuntimeError('Qt resource build failed: resources.qrc must reside inside repo_root')
    rel_posix = rel_str.replace(os.sep, '/')
    rel_parts = _validate_relative_qrc_path(rel_posix)
    qrc_real = os.path.realpath(qrc_abs)
    if not _check_exact_under_root(qrc_real, root_real):
        raise RuntimeError('Qt resource build failed: resources.qrc escapes repository root')
    return rel_parts


def _compute_digest(qrc_bytes, records):
    hasher = hashlib.sha256()
    meta = {
        'qt_binding': 'PySide6',
        'qrc_sha256': hashlib.sha256(qrc_bytes).hexdigest(),
        'entries': records,
    }
    hasher.update(json.dumps(meta, separators=(',', ':'), ensure_ascii=True).encode('ascii'))
    return hasher.hexdigest()


def _capture_snapshot(qrc, repo_root):
    """Capture QRC and every unique referenced payload strictly once."""
    qrc_rel_parts = _resolve_qrc_rel_parts(qrc, repo_root)
    qrc_bytes = _read_regular_under_root(qrc_rel_parts, repo_root)
    qrc_sha = hashlib.sha256(qrc_bytes).hexdigest()
    qrc_text = _decode_and_validate_qrc_text(qrc_bytes)
    entries = _parse_qrc_document(qrc_text)
    qrc_dir_parts = qrc_rel_parts[:-1]

    captured_by_source = {}
    ordered_payloads = []
    digest_records = []
    canonical_entries = []

    for prefix, lang, effective_alias, rel_parts, rel_posix in entries:
        source_parts = qrc_dir_parts + rel_parts
        if source_parts not in captured_by_source:
            if source_parts == qrc_rel_parts:
                data = qrc_bytes
                sha = qrc_sha
            else:
                data = _read_regular_under_root(source_parts, repo_root)
                sha = hashlib.sha256(data).hexdigest()
            staged_rel = f'payloads/{len(ordered_payloads):04d}.bin'
            captured_by_source[source_parts] = (data, sha, staged_rel)
            ordered_payloads.append((staged_rel, data))
        _, file_sha, staged_rel = captured_by_source[source_parts]
        digest_records.append([prefix, lang, effective_alias, rel_posix, file_sha])
        canonical_entries.append((prefix, lang, effective_alias, staged_rel))

    digest = _compute_digest(qrc_bytes, digest_records)
    root_abs = os.path.abspath(repo_root)
    input_paths = [os.path.join(root_abs, *qrc_rel_parts)]
    for source_parts in captured_by_source:
        input_paths.append(os.path.join(root_abs, *source_parts))
    return digest, ordered_payloads, canonical_entries, tuple(dict.fromkeys(input_paths))


def _build_canonical_qrc(canonical_entries):
    """Synthesize a clean, comment-free canonical QRC preserving group order."""
    lines = ['<!DOCTYPE RCC><RCC version="1.0">']
    current_key = None
    for prefix, lang, effective_alias, staged_rel in canonical_entries:
        key = (prefix, lang)
        if key != current_key:
            if current_key is not None:
                lines.append('</qresource>')
            attrs = []
            if prefix:
                attrs.append(f'prefix={_xml_quoteattr(prefix)}')
            if lang:
                attrs.append(f'lang={_xml_quoteattr(lang)}')
            lines.append('<qresource' + ((' ' + ' '.join(attrs)) if attrs else '') + '>')
            current_key = key
        lines.append(f'<file alias={_xml_quoteattr(effective_alias)}>{_xml_escape(staged_rel)}</file>')
    if current_key is not None:
        lines.append('</qresource>')
    lines.append('</RCC>')
    return ('\n'.join(lines) + '\n').encode('utf-8')


def _is_disjoint(path_a, path_b):
    real_a = os.path.realpath(path_a)
    real_b = os.path.realpath(path_b)
    if real_a == real_b:
        return False
    return not _check_exact_under_root(real_a, real_b) and not _check_exact_under_root(real_b, real_a)


def compute_resources_digest(qrc, repo_root):
    """Compute the deterministic SHA-256 digest of qrc and all referenced files."""
    if not os.path.isfile(qrc):
        raise RuntimeError('Qt resource build failed: resources.qrc was not found')
    digest, _, _, _ = _capture_snapshot(qrc, repo_root)
    return digest


def read_embedded_digest(output):
    """Return the embedded 64-hex digest from output, or None if invalid/missing."""
    if not os.path.isfile(output):
        return None
    try:
        text = Path(output).read_text(encoding='utf-8')
    except (OSError, UnicodeDecodeError):
        return None
    if 'qt_resource_data' not in text or 'from PySide6 import QtCore' not in text or 'PyQt5' in text:
        return None
    for line in text.splitlines()[:5]:
        match = _DIGEST_RE.match(line.strip())
        if match:
            return match.group(1)
    return None


def is_resources_up_to_date(qrc, output, repo_root, expected_digest=None):
    """Return True iff output exists and matches the current resource digest."""
    embedded = read_embedded_digest(output)
    if embedded is None:
        return False
    expected = expected_digest if expected_digest is not None else compute_resources_digest(qrc, repo_root)
    return embedded == expected


def _stamp_generated_module(raw_bytes, digest):
    try:
        text = raw_bytes.decode('utf-8')
    except UnicodeDecodeError as exc:
        raise RuntimeError('Qt resource build failed: generated resources.py is not valid UTF-8') from exc
    if 'qt_resource_data' not in text:
        raise RuntimeError('Qt resource build failed: no resources.py was generated')
    newline = '\r\n' if '\r\n' in text else '\n'
    lines = text.splitlines(keepends=True)
    digest_line = DIGEST_PREFIX + digest + newline
    if lines:
        stamped = lines[0] + digest_line + ''.join(lines[1:])
    else:
        stamped = digest_line
    return stamped.encode('utf-8')


def _publish_atomically(output_abs, stamped_bytes):
    output_dir = os.path.dirname(output_abs)
    os.makedirs(output_dir, exist_ok=True)
    pub_tmp = None
    try:
        fd, pub_tmp = tempfile.mkstemp(prefix='.resources-', suffix='.tmp', dir=output_dir)
        try:
            view = memoryview(stamped_bytes)
            written = 0
            while written < len(view):
                written += os.write(fd, view[written:])
            os.fsync(fd)
        finally:
            os.close(fd)
        if os.name == 'posix':
            os.chmod(pub_tmp, 0o644)
        os.replace(pub_tmp, output_abs)
        pub_tmp = None
    finally:
        if pub_tmp is not None and os.path.exists(pub_tmp):
            try:
                os.unlink(pub_tmp)
            except OSError:
                pass


def _is_qt6_rcc(exe_path):
    """Return True iff exe_path reports itself as a Qt 6.x rcc tool."""
    try:
        proc = subprocess.run(
            [str(exe_path), '--version'],
            capture_output=True, text=True, check=False, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if proc.returncode != 0:
        return False
    output = (proc.stdout or '') + (proc.stderr or '')
    return bool(re.search(r'(?:\brcc\s+|version\s+)6\.', output, re.IGNORECASE))


def _find_qt6_rcc():
    """Locate a Qt6 rcc executable (or pyside6-rcc wrapper)."""
    try:
        import PySide6
    except ImportError as exc:
        raise RuntimeError('Qt resource build failed: PySide6 is required') from exc
    pkg_dir = Path(PySide6.__file__).resolve().parent
    prefix = Path(sys.exec_prefix)
    candidates = [
        pkg_dir / 'rcc.exe',
        pkg_dir / 'rcc',
        pkg_dir / 'Qt' / 'libexec' / 'rcc',
        pkg_dir / 'libexec' / 'rcc',
        prefix / 'Library' / 'bin' / 'rcc.exe',
        prefix / 'Library' / 'lib' / 'qt6' / 'rcc.exe',
        prefix / 'lib' / 'qt6' / 'rcc',
        prefix / 'libexec' / 'rcc',
    ]
    for cand in candidates:
        if cand.is_file() and _is_qt6_rcc(cand):
            return str(cand), True
    exe_dir = Path(sys.executable).resolve().parent
    for name in ('pyside6-rcc.exe', 'pyside6-rcc'):
        sib = exe_dir / name
        if sib.is_file():
            return str(sib), False
    found = shutil.which('pyside6-rcc')
    if found:
        return found, False
    raise RuntimeError('Qt resource build failed: Qt6 rcc executable not found')


def _run_rcc(canonical_qrc_path, generated_path):
    """Compile canonical_qrc_path into a PySide6 resource module."""
    rcc_exe, is_raw_rcc = _find_qt6_rcc()
    if is_raw_rcc:
        cmd = [rcc_exe, '-g', 'python', canonical_qrc_path, '-o', generated_path]
    else:
        cmd = [rcc_exe, canonical_qrc_path, '-o', generated_path]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or '').strip()
        raise RuntimeError(
            'Qt resource build failed: rcc returned %s%s' % (
                proc.returncode, (': ' + detail) if detail else ''
            )
        )


def compile_qt_resources(qrc, output, repo_root, *, skip_if_current=False):
    """Compile resources.qrc into output with an embedded SHA-256 content digest.

    Returns True when output was rebuilt, or False when skip_if_current was True
    and the existing output already matched the current snapshot digest.
    """
    if not os.path.isfile(qrc):
        raise RuntimeError('Qt resource build failed: resources.qrc was not found')

    digest, ordered_payloads, canonical_entries, input_paths = _capture_snapshot(qrc, repo_root)
    output_abs = os.path.abspath(output)
    output_real = os.path.realpath(output_abs)
    output_key = os.path.normcase(output_real)
    for inp in input_paths:
        inp_real = os.path.realpath(inp)
        same = (os.path.normcase(inp_real) == output_key)
        if not same and os.path.exists(output_abs) and os.path.exists(inp):
            try:
                same = os.path.samefile(output_abs, inp)
            except OSError:
                same = False
        if same:
            raise RuntimeError('Qt resource build failed: output path must not overwrite an input resource')
    if skip_if_current and is_resources_up_to_date(qrc, output_abs, repo_root, expected_digest=digest):
        return False

    canonical_qrc_bytes = _build_canonical_qrc(canonical_entries)
    with tempfile.TemporaryDirectory(prefix='labelimg-qrc-') as stage_root:
        if not _is_disjoint(stage_root, repo_root):
            raise RuntimeError('Qt resource build failed: staging directory must be disjoint from repository root')

        payloads_dir = os.path.join(stage_root, 'payloads')
        os.makedirs(payloads_dir, exist_ok=False)
        for staged_rel, data in ordered_payloads:
            target = os.path.join(stage_root, *staged_rel.split('/'))
            payloads_real = os.path.realpath(payloads_dir)
            target_real = os.path.realpath(target)
            if os.path.commonpath([payloads_real, target_real]) != payloads_real:
                raise RuntimeError('Qt resource build failed: staged payload path escaped staging root')
            with open(target, 'wb') as handle:
                handle.write(data)

        canonical_qrc_path = os.path.join(stage_root, 'canonical.qrc')
        with open(canonical_qrc_path, 'wb') as handle:
            handle.write(canonical_qrc_bytes)

        generated_path = os.path.join(stage_root, 'resources.out.py')
        _run_rcc(canonical_qrc_path, generated_path)

        if not os.path.isfile(generated_path):
            raise RuntimeError('Qt resource build failed: no resources.py was generated')
        raw_bytes = Path(generated_path).read_bytes()

    stamped_bytes = _stamp_generated_module(raw_bytes, digest)

    # Best-effort live freshness check before publishing into output_dir.
    if compute_resources_digest(qrc, repo_root) != digest:
        raise RuntimeError('Qt resource build failed: resource inputs changed during compilation')

    _publish_atomically(output_abs, stamped_bytes)
    return True


def main(argv=None):
    default_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description='Compile Qt resources with SHA-256 content stamping.')
    parser.add_argument('--qrc', default=str(default_root / 'resources.qrc'))
    parser.add_argument('--output', default=str(default_root / 'libs' / 'resources.py'))
    parser.add_argument('--repo-root', default=str(default_root))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='Exit 0 if resources.py matches current inputs, else 1.')
    mode.add_argument('--force', action='store_true', help='Always rebuild resources.py even if up to date.')
    args = parser.parse_args(argv)

    try:
        if args.check:
            current = is_resources_up_to_date(args.qrc, args.output, args.repo_root)
            if not current:
                print('Qt resources are stale or missing.', file=sys.stderr)
                return 1
            return 0
        rebuilt = compile_qt_resources(
            args.qrc, args.output, args.repo_root, skip_if_current=not args.force)
        if rebuilt:
            print(f'Compiled {args.output}')
        return 0
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
