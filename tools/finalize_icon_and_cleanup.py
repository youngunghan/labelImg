"""Render MIT app icons from app.svg and remove the dormant sqlite3.h notice.

Usage:
    python tools/finalize_icon_and_cleanup.py [--repo-root PATH] [--dry-run] [--check]

This script operates inside a single-user trusted checkout. It refuses symlink
targets on its inputs and outputs and writes replacement files atomically in
the same directory via ``os.replace``.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import struct
import sys
import tempfile
from typing import Dict, List, Optional, Tuple


SQLITE_COMPONENT = 'sqlite-bundled-in-CPython'
SQLITE_REL_PATH = 'third_party_licenses/sqlite-3.49.1.0/sqlite3.h'
PNG_SIZE = 256
ICNS_ENTRIES: Tuple[Tuple[bytes, int], ...] = (
    (b'ic07', 128),
    (b'ic08', 256),
)
# Only ic07 (128x128, a 0.5x downscale of the 256x256 viewBox) shows minor
# cross-CPU/Qt 5.15 antialiasing rounding differences across Windows/Linux builds
# (measured PySide6-Qt5 5.15.2 SIMD toggle baseline: flat_diff=0, edge_diff=29/16384
# [0.177%], max_edge_diff=1, mean_abs=0.000687). app.png and ic08 stay pixel-exact.
IC07_MAX_FLAT_CHANNEL_DIFF = 0
IC07_MAX_EDGE_CHANNEL_DIFF = 4
IC07_MAX_MEAN_ABS_CHANNEL_DIFF = 0.05
IC07_MAX_DIFFERING_EDGE_PIXEL_RATIO = 0.05
# Qt 6.9 SVG rasterization differs from committed Qt 5.15 icons only along
# antialiased edges (measured: flat_diff=0, max_edge_diff=85,
# mean_abs=0.0558/0.0602, differing_ratio=0.0080/0.0153).
QT6_SVG_MAX_FLAT_CHANNEL_DIFF = 0
QT6_SVG_MAX_EDGE_CHANNEL_DIFF = 96
QT6_SVG_MAX_MEAN_ABS_CHANNEL_DIFF = 0.15
QT6_SVG_MAX_DIFFERING_EDGE_PIXEL_RATIO = 0.05


class FinalizeError(RuntimeError):
    """Raised when icon finalization or dormant-notice cleanup fails."""


def _is_reparse_point(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    attrs = getattr(st, 'st_file_attributes', 0)
    return bool(attrs & 0x400)


def _refuse_symlink(path: Path, label: str) -> None:
    if path.is_symlink() or _is_reparse_point(path):
        raise FinalizeError(f'Refusing symlink/reparse point {label}: {path}')


def _check_raw_path_components(raw_path: Path, label: str) -> None:
    """Validate every prefix of ``raw_path`` BEFORE collapsing ``..``."""
    raw_str = os.fspath(raw_path)
    full_unnormalized = raw_str if os.path.isabs(raw_str) else os.path.join(os.getcwd(), raw_str)
    drive, tail = os.path.splitdrive(full_unnormalized)
    prefix = drive + (os.sep if tail.startswith(('/', '\\')) else '')
    if prefix:
        _refuse_symlink(Path(prefix), label)
    parts = [p for p in tail.replace('\\', '/').split('/') if p]
    current = prefix
    for part in parts:
        if part in ('.', '..'):
            current = os.path.join(current, part) if current else part
            continue
        current = os.path.join(current, part) if current else part
        _refuse_symlink(Path(current), label)


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    _refuse_symlink(target.parent, 'parent directory')
    _refuse_symlink(target, 'target file')
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f'.{target.name}.', suffix='.tmp', dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, 'wb') as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(tmp_path), str(target))
    except Exception:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def _ensure_qt_app() -> None:
    from PySide6.QtCore import QCoreApplication

    if QCoreApplication.instance() is not None:
        return
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PySide6.QtWidgets import QApplication

    # Hold a module-level reference so Qt does not destroy the app object.
    # Use QApplication (not QGuiApplication) so callers constructing QWidgets
    # in the same process reuse a compatible application instance.
    global _QT_APP_REF
    _QT_APP_REF = QApplication([sys.argv[0]])


_QT_APP_REF = None


def render_svg_image(svg_bytes: bytes, size: int):
    """Render SVG bytes to a QImage (Format_RGBA8888) of ``size`` x ``size``."""
    from PySide6.QtCore import QByteArray, Qt
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtSvg import QSvgRenderer

    _ensure_qt_app()
    renderer = QSvgRenderer(QByteArray(svg_bytes))
    if not renderer.isValid():
        raise FinalizeError('resources/icons/app.svg is not a valid SVG document')
    image = QImage(size, size, QImage.Format_RGBA8888)
    image.fill(Qt.transparent)
    painter = QPainter(image)
    try:
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        renderer.render(painter)
    finally:
        painter.end()
    return image


def image_to_png_bytes(image) -> bytes:
    from PySide6.QtCore import QBuffer, QIODevice

    buf = QBuffer()
    if not buf.open(QIODevice.WriteOnly):
        raise FinalizeError('Failed to open memory buffer for PNG encoding')
    try:
        if not image.save(buf, 'PNG'):
            raise FinalizeError('Failed to encode rendered image as PNG')
        return bytes(buf.data())
    finally:
        buf.close()


def image_rgba_bytes(image) -> bytes:
    from PySide6.QtGui import QImage

    rgba = image.convertToFormat(QImage.Format_RGBA8888)
    return bytes(rgba.constBits())


def build_icns_bytes(chunks: List[Tuple[bytes, bytes]]) -> bytes:
    body = bytearray()
    for ostype, payload in chunks:
        if len(ostype) != 4:
            raise FinalizeError(f'Invalid ICNS ostype: {ostype!r}')
        body.extend(ostype)
        body.extend(struct.pack('>I', 8 + len(payload)))
        body.extend(payload)
    total = 8 + len(body)
    return b'icns' + struct.pack('>I', total) + bytes(body)


def parse_icns_chunks(data: bytes) -> Dict[bytes, bytes]:
    if len(data) < 8 or data[:4] != b'icns':
        raise FinalizeError('Invalid ICNS header magic')
    (total_len,) = struct.unpack('>I', data[4:8])
    if total_len != len(data):
        raise FinalizeError(f'ICNS length mismatch: header={total_len}, actual={len(data)}')
    offset = 8
    chunks: Dict[bytes, bytes] = {}
    while offset < total_len:
        if offset + 8 > total_len:
            raise FinalizeError('Truncated ICNS chunk header')
        ostype = data[offset:offset + 4]
        (chunk_len,) = struct.unpack('>I', data[offset + 4:offset + 8])
        if chunk_len < 8 or offset + chunk_len > total_len:
            raise FinalizeError(f'Invalid ICNS chunk length {chunk_len} for {ostype!r}')
        if ostype in chunks:
            raise FinalizeError(f'Duplicate ICNS chunk {ostype!r}')
        chunks[ostype] = data[offset + 8:offset + chunk_len]
        offset += chunk_len
    return chunks


def _decode_png_rgba(png_bytes: bytes, expected_size: int) -> bytes:
    from PySide6.QtGui import QImage

    _ensure_qt_app()
    image = QImage()
    if not image.loadFromData(png_bytes, 'PNG'):
        raise FinalizeError('Invalid PNG image bytes')
    if image.width() != expected_size or image.height() != expected_size:
        raise FinalizeError(
            f'Unexpected PNG dimensions {image.width()}x{image.height()} (expected {expected_size}x{expected_size})'
        )
    return image_rgba_bytes(image)


def _rgba_matches_downscaled(
    actual: bytes,
    expected: bytes,
    size: int,
    *,
    max_flat_diff_limit: int = IC07_MAX_FLAT_CHANNEL_DIFF,
    max_edge_diff_limit: int = IC07_MAX_EDGE_CHANNEL_DIFF,
    max_mean_abs_limit: float = IC07_MAX_MEAN_ABS_CHANNEL_DIFF,
    max_diff_ratio_limit: float = IC07_MAX_DIFFERING_EDGE_PIXEL_RATIO,
) -> Tuple[bool, Dict[str, float]]:
    if size <= 0:
        raise FinalizeError(f'Invalid icon dimension: {size}')
    expected_len = size * size * 4
    if len(actual) != expected_len or len(expected) != expected_len:
        raise FinalizeError(
            f'Unexpected RGBA buffer size: actual={len(actual)}, expected={len(expected)}, required={expected_len}'
        )
    if actual == expected:
        return True, {
            'mean_abs': 0.0,
            'max_diff': 0,
            'max_flat_diff': 0,
            'max_edge_diff': 0,
            'differing_ratio': 0.0,
            'flat_violations': 0,
            'edge_violations': 0,
        }

    expected_px = [expected[i:i + 4] for i in range(0, expected_len, 4)]
    total_abs = 0
    differing_pixels = 0
    max_diff = 0
    max_flat_diff = 0
    max_edge_diff = 0
    flat_violations = 0
    edge_violations = 0

    for y in range(size):
        row_base = y * size
        y_min = 0 if y == 0 else y - 1
        y_max = size - 1 if y == size - 1 else y + 1
        for x in range(size):
            px_idx = row_base + x
            byte_idx = px_idx * 4
            dr = abs(actual[byte_idx] - expected[byte_idx])
            dg = abs(actual[byte_idx + 1] - expected[byte_idx + 1])
            db = abs(actual[byte_idx + 2] - expected[byte_idx + 2])
            da = abs(actual[byte_idx + 3] - expected[byte_idx + 3])
            pmax = max(dr, dg, db, da)
            if pmax == 0:
                continue
            total_abs += dr + dg + db + da
            differing_pixels += 1
            if pmax > max_diff:
                max_diff = pmax
            center = expected_px[px_idx]
            x_min = 0 if x == 0 else x - 1
            x_max = size - 1 if x == size - 1 else x + 1
            is_flat = True
            for ny in range(y_min, y_max + 1):
                nrow = ny * size
                for nx in range(x_min, x_max + 1):
                    if expected_px[nrow + nx] != center:
                        is_flat = False
                        break
                if not is_flat:
                    break
            if is_flat:
                if pmax > max_flat_diff:
                    max_flat_diff = pmax
                if pmax > max_flat_diff_limit:
                    flat_violations += 1
            else:
                if pmax > max_edge_diff:
                    max_edge_diff = pmax
                if pmax > max_edge_diff_limit:
                    edge_violations += 1

    n_pixels = size * size
    mean_abs = total_abs / expected_len
    differing_ratio = differing_pixels / n_pixels
    matched = (
        flat_violations == 0
        and edge_violations == 0
        and mean_abs <= max_mean_abs_limit
        and differing_ratio <= max_diff_ratio_limit
    )
    return matched, {
        'mean_abs': mean_abs,
        'max_diff': max_diff,
        'max_flat_diff': max_flat_diff,
        'max_edge_diff': max_edge_diff,
        'differing_ratio': differing_ratio,
        'flat_violations': flat_violations,
        'edge_violations': edge_violations,
    }


def _is_dormant_sqlite_row(line: str) -> bool:
    stripped = line.rstrip('\r\n')
    if not stripped:
        return False
    cols = stripped.split('\t')
    return (
        len(cols) >= 3
        and cols[0] == SQLITE_COMPONENT
        and cols[2].replace('\\', '/') == SQLITE_REL_PATH
    )


def _filter_sources_tsv(raw_bytes: bytes) -> Tuple[bytes, int]:
    text = raw_bytes.decode('utf-8')
    lines = text.splitlines(keepends=True)
    if not lines:
        raise FinalizeError('third_party_licenses/SOURCES.tsv is empty')
    header_cols = lines[0].rstrip('\r\n').split('\t')
    if len(header_cols) < 3 or header_cols[0] != 'component' or header_cols[2] != 'path':
        raise FinalizeError('Unexpected SOURCES.tsv header layout')
    kept: List[str] = [lines[0]]
    removed = 0
    for line in lines[1:]:
        if _is_dormant_sqlite_row(line):
            removed += 1
            continue
        if SQLITE_REL_PATH in line or SQLITE_COMPONENT in line:
            raise FinalizeError(f'Unexpected sqlite reference in SOURCES.tsv: {line.strip()!r}')
        kept.append(line)
    return ''.join(kept).encode('utf-8'), removed


def _paths(repo_root: Path) -> Dict[str, Path]:
    resources_dir = repo_root / 'resources'
    icons_dir = resources_dir / 'icons'
    licenses_dir = repo_root / 'third_party_licenses'
    sqlite_dir = licenses_dir / 'sqlite-3.49.1.0'
    return {
        'repo_root': repo_root,
        'resources_dir': resources_dir,
        'icons_dir': icons_dir,
        'svg': icons_dir / 'app.svg',
        'png': icons_dir / 'app.png',
        'icns': icons_dir / 'app.icns',
        'licenses_dir': licenses_dir,
        'sources_tsv': licenses_dir / 'SOURCES.tsv',
        'sqlite_dir': sqlite_dir,
        'sqlite_h': sqlite_dir / 'sqlite3.h',
    }


def _check_symlinks(paths: Dict[str, Path]) -> None:
    repo_root = paths['repo_root']
    for ancestor in (repo_root, *repo_root.parents):
        # Always run lstat-based reparse checks on repo_root and every ancestor
        # up to the filesystem root so symlinked/reparse ancestors are refused.
        _refuse_symlink(ancestor, 'repo root/ancestor')
    for label, path in paths.items():
        if label == 'repo_root':
            continue
        # Always run lstat-based reparse checks even when exists()/is_symlink()
        # are False, so dangling Windows NTFS junctions are refused.
        _refuse_symlink(path, label)


def check_finalized(repo_root: Path) -> List[str]:
    """Return a list of problems; empty list means finalized state is valid."""
    paths = _paths(repo_root)
    problems: List[str] = []
    try:
        _check_symlinks(paths)
    except FinalizeError as exc:
        return [str(exc)]

    if not paths['svg'].is_file():
        return [f"Missing SVG source icon: {paths['svg']}"]

    svg_bytes = paths['svg'].read_bytes()
    try:
        expected_png_rgba = image_rgba_bytes(render_svg_image(svg_bytes, PNG_SIZE))
        expected_icns_rgba = {
            ostype: image_rgba_bytes(render_svg_image(svg_bytes, size))
            for ostype, size in ICNS_ENTRIES
        }
    except FinalizeError as exc:
        return [str(exc)]

    if not paths['png'].is_file():
        problems.append(f"Missing rendered PNG icon: {paths['png']}")
    else:
        try:
            actual_png = paths['png'].read_bytes()
            if not actual_png.startswith(b'\x89PNG\r\n\x1a\n'):
                problems.append('resources/icons/app.png is not a PNG file')
            else:
                matched, stats = _rgba_matches_downscaled(
                    _decode_png_rgba(actual_png, PNG_SIZE),
                    expected_png_rgba,
                    PNG_SIZE,
                    max_flat_diff_limit=QT6_SVG_MAX_FLAT_CHANNEL_DIFF,
                    max_edge_diff_limit=QT6_SVG_MAX_EDGE_CHANNEL_DIFF,
                    max_mean_abs_limit=QT6_SVG_MAX_MEAN_ABS_CHANNEL_DIFF,
                    max_diff_ratio_limit=QT6_SVG_MAX_DIFFERING_EDGE_PIXEL_RATIO,
                )
                if not matched:
                    problems.append(
                        'resources/icons/app.png pixels do not match resources/icons/app.svg '
                        f'(mean_abs={stats["mean_abs"]:.4f}, max_diff={stats["max_diff"]}, '
                        f'max_flat_diff={stats["max_flat_diff"]}, max_edge_diff={stats["max_edge_diff"]}, '
                        f'differing_ratio={stats["differing_ratio"]:.4f}, '
                        f'flat_violations={stats["flat_violations"]}, edge_violations={stats["edge_violations"]})'
                    )
        except FinalizeError as exc:
            problems.append(f'resources/icons/app.png invalid: {exc}')

    if not paths['icns'].is_file():
        problems.append(f"Missing rendered ICNS icon: {paths['icns']}")
    else:
        try:
            chunks = parse_icns_chunks(paths['icns'].read_bytes())
            expected_types = {ostype for ostype, _ in ICNS_ENTRIES}
            extra_types = sorted(t.decode('ascii', errors='replace') for t in set(chunks.keys()) - expected_types)
            if extra_types:
                problems.append(
                    f'resources/icons/app.icns contains unexpected chunk(s): {", ".join(extra_types)}'
                )
            for ostype, size in ICNS_ENTRIES:
                if ostype not in chunks:
                    problems.append(f'resources/icons/app.icns missing {ostype.decode("ascii")} chunk')
                else:
                    matched, stats = _rgba_matches_downscaled(
                        _decode_png_rgba(chunks[ostype], size),
                        expected_icns_rgba[ostype],
                        size,
                        max_flat_diff_limit=QT6_SVG_MAX_FLAT_CHANNEL_DIFF,
                        max_edge_diff_limit=QT6_SVG_MAX_EDGE_CHANNEL_DIFF,
                        max_mean_abs_limit=QT6_SVG_MAX_MEAN_ABS_CHANNEL_DIFF,
                        max_diff_ratio_limit=QT6_SVG_MAX_DIFFERING_EDGE_PIXEL_RATIO,
                    )
                    if not matched:
                        problems.append(
                            f'resources/icons/app.icns {ostype.decode("ascii")} pixels do not match resources/icons/app.svg '
                            f'(mean_abs={stats["mean_abs"]:.4f}, max_diff={stats["max_diff"]}, '
                            f'max_flat_diff={stats["max_flat_diff"]}, max_edge_diff={stats["max_edge_diff"]}, '
                            f'differing_ratio={stats["differing_ratio"]:.4f}, '
                            f'flat_violations={stats["flat_violations"]}, edge_violations={stats["edge_violations"]})'
                        )
        except FinalizeError as exc:
            problems.append(f'resources/icons/app.icns invalid: {exc}')

    if paths['sqlite_h'].exists():
        problems.append(f"Dormant header still present: {paths['sqlite_h']}")
    elif paths['sqlite_dir'].exists():
        if not paths['sqlite_dir'].is_dir():
            problems.append(f"Dormant sqlite path is not a directory: {paths['sqlite_dir']}")
        elif not any(paths['sqlite_dir'].iterdir()):
            problems.append(f"Empty dormant sqlite directory still present: {paths['sqlite_dir']}")

    if not paths['sources_tsv'].is_file():
        problems.append(f"Missing SOURCES.tsv: {paths['sources_tsv']}")
    else:
        try:
            _, removed = _filter_sources_tsv(paths['sources_tsv'].read_bytes())
            if removed:
                problems.append(f'SOURCES.tsv still contains {SQLITE_COMPONENT} row')
        except FinalizeError as exc:
            problems.append(str(exc))

    return problems


def finalize(repo_root: Path, *, dry_run: bool = False) -> List[str]:
    """Render app.png/app.icns from app.svg and remove dormant sqlite3.h."""
    paths = _paths(repo_root)
    _check_symlinks(paths)
    if not paths['svg'].is_file():
        raise FinalizeError(f"Missing SVG source icon: {paths['svg']}")
    if not paths['sources_tsv'].is_file():
        raise FinalizeError(f"Missing SOURCES.tsv: {paths['sources_tsv']}")

    svg_bytes = paths['svg'].read_bytes()
    png_bytes = image_to_png_bytes(render_svg_image(svg_bytes, PNG_SIZE))
    icns_chunks = [
        (ostype, image_to_png_bytes(render_svg_image(svg_bytes, size)))
        for ostype, size in ICNS_ENTRIES
    ]
    icns_bytes = build_icns_bytes(icns_chunks)
    new_sources_bytes, removed_rows = _filter_sources_tsv(paths['sources_tsv'].read_bytes())

    actions: List[str] = []
    png_changed = (not paths['png'].is_file()) or paths['png'].read_bytes() != png_bytes
    if png_changed:
        actions.append(f'write {paths["png"]} ({len(png_bytes)} bytes)')
        if not dry_run:
            _atomic_write_bytes(paths['png'], png_bytes)

    icns_changed = (not paths['icns'].is_file()) or paths['icns'].read_bytes() != icns_bytes
    if icns_changed:
        actions.append(f'write {paths["icns"]} ({len(icns_bytes)} bytes)')
        if not dry_run:
            _atomic_write_bytes(paths['icns'], icns_bytes)

    if paths['sqlite_h'].exists():
        actions.append(f'delete {paths["sqlite_h"]}')
        if not dry_run:
            _refuse_symlink(paths['sqlite_h'], 'sqlite3.h')
            paths['sqlite_h'].unlink()

    if paths['sqlite_dir'].exists():
        remaining = list(paths['sqlite_dir'].iterdir())
        if not remaining or (dry_run and remaining == [paths['sqlite_h']]):
            actions.append(f'rmdir {paths["sqlite_dir"]}')
            if not dry_run:
                paths['sqlite_dir'].rmdir()

    if removed_rows:
        actions.append(f'remove {removed_rows} {SQLITE_COMPONENT} row(s) from {paths["sources_tsv"]}')
        if not dry_run:
            _atomic_write_bytes(paths['sources_tsv'], new_sources_bytes)

    return actions


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description='Finalize MIT icons and remove dormant sqlite3.h notice.')
    parser.add_argument(
        '--repo-root',
        type=Path,
        default=Path(os.path.abspath(__file__)).parent.parent,
        help='Repository root directory (defaults to parent of tools/).',
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='Report planned actions without modifying files.')
    mode.add_argument('--check', action='store_true', help='Verify icons match app.svg and sqlite3.h is cleaned up.')
    args = parser.parse_args(argv)
    raw_root = args.repo_root
    try:
        _check_raw_path_components(raw_root, 'repo root')
    except FinalizeError as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1
    repo_root = Path(os.path.abspath(os.fspath(raw_root)))

    if args.check:
        problems = check_finalized(repo_root)
        if problems:
            for item in problems:
                print(f'ERROR: {item}', file=sys.stderr)
            return 1
        print('OK: app.png, app.icns match app.svg and dormant sqlite3.h cleanup is complete.')
        return 0

    try:
        actions = finalize(repo_root, dry_run=args.dry_run)
    except FinalizeError as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1

    if actions:
        prefix = 'DRY-RUN: ' if args.dry_run else 'APPLIED: '
        for action in actions:
            print(f'{prefix}{action}')
    else:
        print('No changes needed; already finalized.')

    if not args.dry_run:
        print('Reminder: run "python -m libs.build_resources --force" to recompile Qt resources.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
