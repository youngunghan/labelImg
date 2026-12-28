#!/usr/bin/env python
# -*- coding: utf8 -*-
import json
import math
import ntpath
import os
import stat
import sys
from copy import copy
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Optional

from libs.atomic_io import atomic_write_bytes
from libs.constants import DEFAULT_ENCODING

_WINDOWS = os.name == 'nt'
_STRICT_REALPATH = sys.version_info >= (3, 10)
_DRIVE_UNKNOWN, _DRIVE_NO_ROOT_DIR, _DRIVE_REMOTE = 0, 1, 4
_ABSENT, _INVALID = object(), object()


@dataclass(frozen=True)
class _UnknownPath:
    reason: str
    dotdot_paths: tuple = ()


_NETWORK = _UnknownPath('network path not probed')
_DRIVE_RELATIVE = _UnknownPath('drive-relative path not probed')
_ASCII_LOWER = str.maketrans('ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz')

JSON_EXT = '.json'
ENCODE_METHOD = DEFAULT_ENCODING

# COCO is a *dataset-level* format: a single json holds images[] + annotations[]
# + categories[] for many images at once. The other formats labelImg supports
# (VOC/YOLO/CreateML) are per-image sidecars whose path is derived from the
# image stem, so COCO cannot be driven that way — every save merges the current
# image into one fixed dataset file. This is the file name used for that target
# when the user has not picked one explicitly (Import/Export COCO...).
COCO_DEFAULT_DATASET_NAME = 'annotations.json'


class COCOParseError(ValueError):
    """Raised when a .json path is not a readable COCO dataset.

    Subclasses ValueError on purpose: save_labels() in labelImg.py already
    treats ValueError from a merge-read as a recoverable "bad existing json"
    and shows an error dialog, so a mis-targeted save (e.g. at a CreateML
    json) reports cleanly instead of crashing or silently clobbering the file.
    """


class COCOBindingError(COCOParseError):
    """The dataset has conflicting image rows or owners."""


def _empty_dataset():
    return {'images': [], 'annotations': [], 'categories': []}


def dataset_relative_name(image_path, dataset_path):
    """The images[] key for one image inside one dataset json: the image's path
    RELATIVE to that json's directory, with forward slashes.

    A bare basename is not enough. labelImg scans a directory tree *recursively*
    (MainWindow.scan_all_images walks with os.walk), so ``train/0001.jpg`` and
    ``val/0001.jpg`` are two different images sharing one basename — and a
    dataset keyed on the basename lets them overwrite each other's images[]
    entry and union each other's annotations on read. Recursive directory + one
    shared dataset file is exactly the workflow this format exists for, so that
    collision is a silent data-corruption path, not a corner case.

    Falls back to the basename when the relation cannot be computed (either path
    is relative, or they sit on different Windows drives): no worse than before,
    and the reader's basename fallback still finds such an entry.
    """
    return _dataset_name(image_path, dataset_path)[0]


def _dataset_name(image_path, dataset_path):
    image_path = str(image_path or '')
    dataset_path = str(dataset_path or '')
    if not image_path or not dataset_path:
        return os.path.basename(image_path), True
    if not (os.path.isabs(image_path) and os.path.isabs(dataset_path)):
        return os.path.basename(image_path), True
    try:
        relative = os.path.relpath(image_path, os.path.dirname(dataset_path))
    except ValueError:
        # Windows: no relative path exists across drives (C: -> D:).
        return os.path.basename(image_path), True
    return _to_posix(relative), False


def _to_posix(path):
    path = str(path).replace(os.sep, '/')
    if os.altsep:
        path = path.replace(os.altsep, '/')
    return path


def _match_key(file_name):
    """Normalise a file_name for comparison: forward slashes, and case-folded on
    the platforms whose paths are case-insensitive (Windows)."""
    return os.path.normcase(_to_posix(file_name))


def _is_bare_name(file_name):
    """True when file_name carries no directory part (the old/other-tool key)."""
    return '/' not in file_name and '\\' not in file_name


def is_coco_dict(data):
    """Sniff already-parsed json content: COCO dataset vs CreateML.

    CreateML writes a top-level list, COCO a top-level dict with the dataset
    sections. Both use the .json extension, so the extension alone cannot pick
    a reader.
    """
    if not isinstance(data, dict):
        return False
    return any(key in data for key in ('images', 'annotations', 'categories'))


def is_coco_json(json_path):
    """Content-sniff a .json file on disk. False for anything unreadable, so
    callers can fall back to the CreateML reader instead of failing."""
    try:
        with open(json_path, 'r', encoding=ENCODE_METHOD) as file:
            data = json.load(file)
    except (ValueError, OSError, RecursionError):
        return False
    return is_coco_dict(data)


def load_coco_dataset(json_path):
    """Read a COCO dataset and validate its sections before use."""
    try:
        with open(json_path, 'r', encoding=ENCODE_METHOD) as file:
            data = json.load(file)
    except (OSError, ValueError, RecursionError) as error:
        raise COCOParseError('Invalid COCO dataset "%s": %s' % (json_path, error)) from error

    return _validate_dataset(data, json_path)


def _safe_finite_float(value):
    if type(value) not in (int, float):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _coerce_points(points):
    if not isinstance(points, (list, tuple)):
        return None
    result = []
    for pt in points:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            return None
        fx = _safe_finite_float(pt[0])
        fy = _safe_finite_float(pt[1])
        if fx is None or fy is None or fx != pt[0] or fy != pt[1]:
            return None
        result.append((fx, fy))
    return result


def _polygon_area_exact(pts):
    n = len(pts)
    if n < 3:
        return Fraction(0)
    fox, foy = Fraction(pts[0][0]), Fraction(pts[0][1])
    exact = Fraction(0)
    for i in range(n):
        x1, y1 = Fraction(pts[i][0]) - fox, Fraction(pts[i][1]) - foy
        x2, y2 = Fraction(pts[(i + 1) % n][0]) - fox, Fraction(pts[(i + 1) % n][1]) - foy
        exact += x1 * y2 - x2 * y1
    return abs(exact) / 2


def _polygon_area_floats(pts):
    try:
        return float(_polygon_area_exact(pts))
    except OverflowError:
        return float('inf')


def polygon_area(points):
    """Return unsigned shoelace area for a sequence of (x, y) points, or 0.0 if invalid."""
    pts = _coerce_points(points)
    if pts is None or len(pts) < 3:
        return 0.0
    area = _polygon_area_floats(pts)
    return area if math.isfinite(area) else 0.0


_shoelace_area = polygon_area


def _orient(a, b, c):
    fux, fuy = Fraction(b[0]) - Fraction(a[0]), Fraction(b[1]) - Fraction(a[1])
    fvx, fvy = Fraction(c[0]) - Fraction(a[0]), Fraction(c[1]) - Fraction(a[1])
    exact = fux * fvy - fuy * fvx
    if exact > 0:
        return 1
    if exact < 0:
        return -1
    return 0


def _on_segment(a, b, p):
    return (min(a[0], b[0]) <= p[0] <= max(a[0], b[0])
            and min(a[1], b[1]) <= p[1] <= max(a[1], b[1]))


def _segments_intersect(a, b, c, d):
    o1 = _orient(a, b, c)
    o2 = _orient(a, b, d)
    o3 = _orient(c, d, a)
    o4 = _orient(c, d, b)
    if o1 != o2 and o3 != o4:
        return True
    if o1 == 0 and _on_segment(a, b, c):
        return True
    if o2 == 0 and _on_segment(a, b, d):
        return True
    if o3 == 0 and _on_segment(c, d, a):
        return True
    if o4 == 0 and _on_segment(c, d, b):
        return True
    return False


def is_simple_polygon(points, *, min_area=0.5):
    """Validate a polygon ring against all six simplicity and finite-bbox invariants."""
    pts = _coerce_points(points)
    if pts is None or len(pts) < 3:
        return False
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    bw = x_max - x_min
    bh = y_max - y_min
    if not (math.isfinite(bw) and math.isfinite(bh)
            and math.isfinite(x_min + bw) and math.isfinite(y_min + bh)
            and bw > 0.0 and bh > 0.0):
        return False
    if _safe_finite_float(min_area) is None:
        return False
    exact_area = _polygon_area_exact(pts)
    if exact_area <= 0 or exact_area < Fraction(min_area):
        return False
    try:
        area = float(exact_area)
    except OverflowError:
        return False
    if not math.isfinite(area):
        return False
    n = len(pts)
    if len(set(pts)) != n:
        return False
    # Reject adjacent 180-degree retracing edges (collinear spikes).
    for i in range(n):
        prev_pt, curr_pt, next_pt = pts[i - 1], pts[i], pts[(i + 1) % n]
        if _orient(prev_pt, curr_pt, next_pt) == 0:
            dx1 = Fraction(curr_pt[0]) - Fraction(prev_pt[0])
            dy1 = Fraction(curr_pt[1]) - Fraction(prev_pt[1])
            dx2 = Fraction(next_pt[0]) - Fraction(curr_pt[0])
            dy2 = Fraction(next_pt[1]) - Fraction(curr_pt[1])
            if dx1 * dx2 + dy1 * dy2 < 0:
                return False
    # Sorted x-interval sweep pruning for non-adjacent edge intersections.
    edges = []
    for i in range(n):
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        lo_x = p1[0] if p1[0] <= p2[0] else p2[0]
        hi_x = p2[0] if p1[0] <= p2[0] else p1[0]
        edges.append((lo_x, hi_x, i, p1, p2))
    edges.sort(key=lambda e: e[0])
    active = []
    for lo_x, hi_x, i, p1, p2 in edges:
        next_active = []
        for a_lo, a_hi, j, q1, q2 in active:
            if a_hi < lo_x:
                continue
            next_active.append((a_lo, a_hi, j, q1, q2))
            diff = abs(i - j)
            if diff <= 1 or diff == n - 1:
                continue
            if _segments_intersect(p1, p2, q1, q2):
                return False
        next_active.append((lo_x, hi_x, i, p1, p2))
        active = next_active
    return True


def _validate_dataset(data, json_path):
    if not is_coco_dict(data):
        raise COCOParseError('"%s" is not a COCO dataset json (expected a dict '
                             'with images/annotations/categories).' % json_path)

    for key in ('images', 'annotations', 'categories'):
        section = data.setdefault(key, [])
        if not isinstance(section, list) or not all(isinstance(row, dict) for row in section):
            raise COCOParseError('Invalid COCO dataset "%s": %s must be a list of objects' % (json_path, key))
    for annotation in data['annotations']:
        if 'bbox' not in annotation:
            continue
        bbox = annotation['bbox']
        valid = isinstance(bbox, list) and len(bbox) == 4 and all(
            _safe_finite_float(value) is not None for value in bbox)
        if not valid:
            raise COCOParseError('Invalid COCO dataset "%s": bbox must be a list of four numbers' % json_path)
    return data


def _numeric_id(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _usable_id(value):
    return isinstance(value, str) or _numeric_id(value)


def _same_id(value, expected):
    return _usable_id(value) and _usable_id(expected) and value == expected


def _next_id(*sources):
    values = (row.get(key) for rows, key in sources for row in rows)
    largest = max((value for value in values if _numeric_id(value)), default=0)
    return math.floor(max(0, largest)) + 1


def _same_json(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same_json(value, right[key]) for key, value in left.items())
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(_same_json(a, b) for a, b in zip(left, right))
    if isinstance(left, float) and math.isnan(left):
        return math.isnan(right)
    return left == right


@dataclass(frozen=True, eq=False)
class COCOEntry:
    id: object
    snapshot: tuple

    def __eq__(self, other):
        if not isinstance(other, COCOEntry):
            return NotImplemented
        return _same_json(self.snapshot, other.snapshot)


def _entry(dataset, image):
    image_id = image['id']
    annotations = [row for row in dataset['annotations'] if _same_id(row.get('image_id'), image_id)]
    category_ids = {row['category_id'] for row in annotations if _usable_id(row.get('category_id'))}
    categories = [row for row in dataset['categories'] if _usable_id(row.get('id')) and row['id'] in category_ids]
    return COCOEntry(image_id, (image, annotations, categories))


def _absolute_path(path):
    return os.path.abspath(os.path.normpath(path) if _WINDOWS else path)


def _row_names(rows):
    return ', '.join('%r (%s)' % (row.get('file_name'),
                                  'id %r' % row['id'] if _usable_id(row.get('id')) else 'unusable id')
                     for row in rows)


def _extended(path):
    return path.startswith(('\\\\?\\', '//?/'))


def _strip_extended(path):
    if _WINDOWS and _extended(path):
        tail = path[4:]
        if tail[:4].lower() in ('unc\\', 'unc/'):
            return path[:2] + tail[4:]
        return tail
    return path


def _unc_share(path):
    if path.startswith(('\\\\', '//', '\\/', '/\\')) and (_WINDOWS or not _extended(path)):
        path = _strip_extended(path).replace('/', '\\')
        if path.startswith('\\\\'):
            return ntpath.splitdrive(path)[0].casefold()
    return None


def _cpath_key(path):
    if _WINDOWS:
        root, tail = ntpath.splitdrive(path)
        if (len(root) == 2 and root.endswith(':')) or root.startswith(('\\\\', '//')):
            return root.translate(_ASCII_LOWER) + tail
    return path


def _drive_type(drive):
    import ctypes
    try:
        return ctypes.windll.kernel32.GetDriveTypeW(ctypes.c_wchar_p(drive + '\\'))
    except (AttributeError, OSError):
        return _DRIVE_UNKNOWN


def _spellings(name):
    if '\\' not in name or (_WINDOWS and _extended(name)):
        return (name,)
    return name, name.replace('\\', '/')


def _basename_keys(name):
    portable = name.replace('\\', '/')
    if _WINDOWS:
        portable = ntpath.splitdrive(portable)[1]
    keys = {_match_key(os.path.basename(os.path.normpath(name)))}
    if portable != name:
        keys.add(_match_key(os.path.basename(os.path.normpath(portable))))
    return keys


def _may_have_basename(path, keys):
    # Any spelling that can change its last component during normalization
    # goes through the exact filter.
    if _WINDOWS:
        slash = max(path.rfind('/'), path.rfind('\\'))
        if path.startswith(('\\\\', '//', '\\/', '/\\')) or (slash < 0 and path[1:2] == ':'):
            return True
        leaf = path[slash + 1:]
        return not leaf or leaf.endswith(('.', ' ')) or _match_key(leaf) in keys
    if '\\' in path:
        return True
    leaf = path.rpartition('/')[2]
    return leaf in ('', '.', '..') or leaf in keys


def _present(state):
    return state is not _ABSENT and state is not _INVALID and not isinstance(state, _UnknownPath)


class _ImageBinding:
    """Resolve one opened image against a dataset, with per-resolution path probes."""

    def __init__(self, dataset_path, image_path, scan_images):
        self.dataset_path = dataset_path
        self.directory = os.path.dirname(_absolute_path(os.fspath(dataset_path)))
        self.parent_directory = os.path.dirname(self.directory)
        self.current = _absolute_path(image_path)
        self.current_key = _match_key(self.current)
        self.current_basename = _match_key(os.path.basename(self.current))
        self.scan = dict.fromkeys(map(os.fspath, (*scan_images, image_path)))
        self.scan_keys = None
        self.lex_paths = {}
        self.stats = {}
        self.canons = {}
        self.drive_types = {}
        self.directory_share = _unc_share(self.directory)
        canon = self.canon(self.current)
        self.basename_keys = {self.current_basename}
        if canon is not None:
            self.basename_keys.add(_match_key(os.path.basename(canon)))

    def path_access(self, path):
        share = _unc_share(path)
        if share is not None:
            return None if share == self.directory_share else _NETWORK
        if _WINDOWS:
            drive = ntpath.splitdrive(_strip_extended(path))[0].upper()
            if drive not in self.drive_types:
                self.drive_types[drive] = _drive_type(drive)
            drive_type = self.drive_types[drive]
            if drive_type == _DRIVE_NO_ROOT_DIR:
                return _ABSENT
            dataset_drive = ntpath.splitdrive(_strip_extended(self.directory))[0].upper()
            if drive_type in (_DRIVE_REMOTE, _DRIVE_UNKNOWN) and drive != dataset_drive:
                return _NETWORK
        return None

    def regular_stat(self, path, *, from_row=False):
        if from_row:
            access = self.path_access(path)
            if access is not None:
                return access
        state = self.stats.get(path)
        if state is None:
            try:
                info = os.stat(path)
                state = info if stat.S_ISREG(info.st_mode) else _ABSENT
            except (FileNotFoundError, NotADirectoryError):
                state = _ABSENT
            except OSError as error:
                state = _UnknownPath('inaccessible: %s' % type(error).__name__)
            except ValueError:
                state = _INVALID
            self.stats[path] = state
        return state

    def canon(self, path, *, from_row=False):
        if from_row and self.path_access(path) is not None:
            return None
        if path not in self.canons:
            self.canons[path] = None
            if _present(self.regular_stat(path)):
                try:
                    resolved = os.path.realpath(path, strict=True) if _STRICT_REALPATH else os.path.realpath(path)
                    self.canons[path] = _strip_extended(resolved)
                except (OSError, ValueError):
                    pass
        return self.canons[path]

    def identity(self, left, right, *, right_from_row=False, absent_owner_is_distinct=False):
        first = self.regular_stat(left, from_row=True)
        if absent_owner_is_distinct and first is _ABSENT:
            return False
        second = self.regular_stat(right, from_row=right_from_row)
        if not (_present(first) and _present(second)):
            return None
        if first.st_dev and first.st_ino and second.st_dev and second.st_ino and not os.path.samestat(first, second):
            return False
        # The successful stats above already checked the applicable row access.
        left_canon = self.canon(left)
        right_canon = self.canon(right)
        if left_canon is not None and right_canon is not None and _cpath_key(left_canon) == _cpath_key(right_canon):
            return True
        return None

    def scanned_lexically(self, lex):
        if self.scan_keys is None:
            self.scan_keys = {_match_key(_absolute_path(path)) for path in self.scan}
        return _match_key(lex) in self.scan_keys

    def lex_path(self, path):
        lex = self.lex_paths.get(path)
        if lex is None:
            lex = self.lex_paths[path] = _absolute_path(path)
        return lex

    def join_owner(self, raw, tier, *, use_presence_table):
        access = self.path_access(raw)
        if access is not None:
            return access
        raw_state = self.regular_stat(raw)
        if raw_state is _INVALID:
            return raw_state
        lex = self.lex_path(_strip_extended(raw) if _WINDOWS else raw)
        if not use_presence_table:
            if _present(raw_state) or (tier == 1 and self.scanned_lexically(lex)):
                return lex
            return raw_state

        lex_state = self.regular_stat(lex, from_row=True)
        for state in (raw_state, lex_state):
            if isinstance(state, _UnknownPath):
                return _UnknownPath(state.reason, (raw, lex))
        if lex_state is _INVALID:
            return _UnknownPath('`..` identity could not be resolved', (raw, lex))
        if raw_state is _ABSENT and lex_state is _ABSENT:
            return _ABSENT
        if raw_state is _ABSENT:
            return lex if tier == 1 else _ABSENT
        if lex_state is _ABSENT:
            return raw
        matches = self.identity(raw, lex, right_from_row=True)
        if matches is True:
            return lex
        reason = ('`..` resolves to two different files' if matches is False
                  else '`..` identity could not be resolved')
        return _UnknownPath(reason, (raw, lex))

    def row_owner(self, name):
        for tier, base in ((1, self.directory), (3, self.parent_directory)):
            for spelling in _spellings(name):
                drive, tail = ntpath.splitdrive(_strip_extended(spelling)) if _WINDOWS else ('', spelling)
                share = _unc_share(spelling)
                if drive and share is None and not tail.startswith(('\\', '/')):
                    return _DRIVE_RELATIVE, tier
                rooted = _WINDOWS and spelling.startswith(('\\', '/'))
                extended = _extended(spelling)
                absolute = bool(drive or share or rooted or (os.path.isabs(spelling) and not extended))
                if tier == 3 and (absolute or _is_bare_name(name)):
                    continue
                if rooted and not drive and share is None:
                    raw = ntpath.splitdrive(self.directory)[0] + spelling
                else:
                    raw = spelling if absolute else os.path.join(base, spelling.lstrip('/'))
                use_presence_table = (_WINDOWS and extended) or (
                    '..' in spelling and '..' in spelling.replace('\\', '/').split('/'))
                owner = self.join_owner(raw, tier, use_presence_table=use_presence_table)
                if owner is not _ABSENT:
                    return owner, tier
        return _ABSENT, None

    def owns_current(self, owner, tier):
        if tier == 1:
            if not _WINDOWS and owner == self.current:
                return True
            if _WINDOWS and _match_key(owner) == self.current_key and owner == self.lex_path(_strip_extended(owner)):
                return True
        # A tier-1 scan entry can reserve a row even after the file vanished.
        return self.identity(owner, self.current, absent_owner_is_distinct=True)

    def scan_aliases(self, owner):
        if self.canon(owner, from_row=True) is None:
            return ()
        return tuple(spelling for spelling in self.scan
                     if _may_have_basename(spelling, self.basename_keys)
                     and _match_key(os.path.basename(self.lex_path(spelling))) in self.basename_keys
                     and self.identity(owner, spelling) is True)

    def check_aliases(self, owner, row):
        aliases = self.scan_aliases(owner)
        if len(aliases) >= 2:
            entry = 'new row %r' % row['file_name'] if 'id' not in row else _row_names([row])
            raise COCOBindingError('Ambiguous COCO image entry in "%s": %s has multiple scanned spellings: %s.'
                                   % (self.dataset_path, entry, ', '.join(map(repr, aliases))))

    def _image_for_name(self, dataset, *, reader=False):
        images = dataset['images']
        own, bare, fallback, unknown, unresolved = [], [], [], [], []
        for row in images:
            name = str(row.get('file_name', ''))
            if not _may_have_basename(name, self.basename_keys) or not _usable_id(row.get('id')):
                continue
            keys = _basename_keys(name)
            if not keys & self.basename_keys:
                continue
            owner, tier = self.row_owner(name)
            if isinstance(owner, _UnknownPath):
                unknown.append((row, owner))
            elif owner is _INVALID:
                continue
            elif owner is not _ABSENT:
                matches = self.owns_current(owner, tier)
                if matches is True:
                    own.append((row, owner, tier))
                elif matches is None:
                    unresolved.append(row)
            elif self.current_basename in keys:
                if _is_bare_name(name):
                    bare.append(row)
                elif reader:
                    fallback.append(row)

        if len(own) >= 2:
            self.ambiguous([row for row, _, _ in own])
        if own:
            targeted = [(row, state) for row, state in unknown
                        if any(self.identity(path, self.current) is True for path in state.dotdot_paths)]
            if targeted:
                self.refuse_unknown(targeted)
        if unresolved:
            raise COCOBindingError('In "%s", alias could not be verified for %s.'
                                   % (self.dataset_path, _row_names(unresolved)))
        if own:
            row, owner, tier = own[0]
            self.check_aliases(owner, row)
            return self.unique_id(images, row), tier
        if unknown:
            self.refuse_unknown(unknown)
        rows = bare or fallback
        if not rows:
            return None, None
        if len(rows) != 1:
            self.ambiguous(rows)
        return self.unique_id(images, rows[0]), 2 if bare else None

    def ambiguous(self, rows):
        raise COCOBindingError('Ambiguous COCO image entry in "%s": %s.' % (self.dataset_path, _row_names(rows)))

    def refuse_unknown(self, rows):
        details = ', '.join('%s (%s)' % (_row_names([row]), state.reason) for row, state in rows)
        raise COCOBindingError('In "%s", ownership of row %s cannot be verified.' % (self.dataset_path, details))

    def unique_id(self, images, row):
        conflicts = [other for other in images if _same_id(other.get('id'), row['id'])]
        if len(conflicts) != 1:
            self.ambiguous(conflicts)
        return row

    def check_name(self, name, bare_fallback):
        if not _basename_keys(name) & self.basename_keys:
            raise COCOBindingError('the generated name does not resolve to the opened image')
        owner, tier = self.row_owner(name)
        if isinstance(owner, _UnknownPath):
            raise COCOBindingError('ownership cannot be verified (%s)' % owner.reason)
        if owner is _ABSENT and bare_fallback and _is_bare_name(name) and _match_key(name) == self.current_basename:
            return
        if owner is not _ABSENT and owner is not _INVALID:
            matches = self.owns_current(owner, tier)
            if matches is True:
                self.check_aliases(owner, {'file_name': name})
                return
            if matches is None:
                raise COCOBindingError('alias could not be verified')
        raise COCOBindingError('the generated name does not resolve to the opened image')



def resolve_coco_output(dataset, image_id):
    images = [row for row in dataset['images'] if _same_id(row.get('id'), image_id)]
    return _entry(dataset, images[0]) if len(images) == 1 else None


def _category_names(dataset):
    names = {}
    for row in dataset['categories']:
        if _usable_id(row.get('id')):
            names[row['id']] = row.get('name')
    return {key: name for key, name in names.items() if isinstance(name, str) and name}


def _classify(row, names):
    crowd_value = row.get('iscrowd')
    crowd = not (crowd_value is None or crowd_value is False
                 or (_numeric_id(crowd_value) and crowd_value == 0))
    category_id = row.get('category_id')
    label = names.get(category_id) if _usable_id(category_id) else None
    if label is None or 'bbox' not in row or not _usable_id(row.get('image_id')):
        return crowd, None, None, 'rectangle', None
    bbox = row['bbox']
    if not isinstance(bbox, list) or len(bbox) != 4:
        return crowd, None, None, 'rectangle', None
    bx = _safe_finite_float(bbox[0])
    by = _safe_finite_float(bbox[1])
    bw = _safe_finite_float(bbox[2])
    bh = _safe_finite_float(bbox[3])
    if bx is None or by is None or bw is None or bh is None:
        return crowd, None, None, 'rectangle', None
    x_max, y_max = bx + bw, by + bh
    if not (math.isfinite(x_max) and math.isfinite(y_max)):
        return crowd, None, None, 'rectangle', None

    # 1. Native single-ring polygon (positive finite bbox, no keypoints).
    if (not crowd and bw > 0.0 and bh > 0.0
            and 'keypoints' not in row and 'num_keypoints' not in row):
        seg = row.get('segmentation')
        if isinstance(seg, list) and len(seg) == 1:
            ring = seg[0]
            if isinstance(ring, list) and len(ring) >= 6 and len(ring) % 2 == 0:
                f_ring = [_safe_finite_float(v) for v in ring]
                if all(fv is not None and fv == v for fv, v in zip(f_ring, ring)):
                    pts = [(f_ring[i], f_ring[i + 1]) for i in range(0, len(f_ring), 2)]
                    xs = [p[0] for p in pts]
                    ys = [p[1] for p in pts]
                    r_min_x, r_min_y = min(xs), min(ys)
                    rbw, rbh = max(xs) - r_min_x, max(ys) - r_min_y
                    if (rbw > 0.0 and rbh > 0.0
                            and math.isfinite(rbw) and math.isfinite(rbh)
                            and math.isfinite(r_min_x + rbw) and math.isfinite(r_min_y + rbh)
                            and math.isfinite(_polygon_area_floats(pts))):
                        return False, label, pts, 'polygon', None

    # 2. Native single keypoint/point (zero-size bbox at [kx, ky], v in (1, 2)).
    if (not crowd and bw == 0.0 and bh == 0.0
            and 'segmentation' not in row
            and type(row.get('num_keypoints')) is int and row.get('num_keypoints') == 1):
        kps = row.get('keypoints')
        if isinstance(kps, list) and len(kps) == 3:
            fkx = _safe_finite_float(kps[0])
            fky = _safe_finite_float(kps[1])
            vis = kps[2]
            if (fkx is not None and fky is not None
                    and type(vis) is int and vis in (1, 2)
                    and kps[0] == bbox[0] and kps[1] == bbox[1]
                    and fkx == kps[0] and fky == kps[1]):
                return False, label, [(fkx, fky)], 'point', vis

    # 3. Fallback: preserve existing rectangle representation untouched.
    x_min, y_min, width, height = bbox
    try:
        rx_max, ry_max = x_min + width, y_min + height
        if math.isfinite(rx_max) and math.isfinite(ry_max):
            return crowd, label, [(x_min, y_min), (rx_max, y_min), (rx_max, ry_max), (x_min, ry_max)], 'rectangle', None
    except OverflowError:
        pass
    return crowd, None, None, 'rectangle', None


@dataclass(frozen=True)
class COCOBoxEdit:
    entry_id: object
    ordinal: int
    geometry_changed: bool
    label_changed: bool


@dataclass(frozen=True)
class COCOSaveRequest:
    entry: Optional[COCOEntry]
    bound: bool
    crowd_ordinals: tuple
    check_observation: Callable[[], None]
    destination_exists: bool
    scan_images: Optional[tuple] = None


@dataclass(frozen=True)
class COCOSaveResult:
    entry: COCOEntry
    box_ordinals: tuple
    crowd_ordinals: dict
    lost_spatial_data: int
    records_written: tuple


class COCOWriter:

    def __init__(self, folder_name, filename, img_size, database_src='Unknown', local_img_path=None, *, scan_images=()):
        self.folder_name = folder_name
        self.filename = filename
        self.database_src = database_src
        self.img_size = img_size
        self.box_list = []
        self.local_img_path = local_img_path
        self.scan_images = scan_images
        self.verified = False

    def add_bnd_box(self, x_min, y_min, x_max, y_max, name, difficult):
        bnd_box = {'xmin': x_min, 'ymin': y_min, 'xmax': x_max, 'ymax': y_max, 'shape_type': 'rectangle'}
        bnd_box['name'] = name
        # Caveat: COCO has no per-annotation difficult flag, so this is
        # discarded when saved as coco format (same as yolo format) and reads
        # back as False.
        bnd_box['difficult'] = difficult
        self.box_list.append(bnd_box)

    def add_polygon(self, points, name, difficult):
        self.box_list.append({
            'shape_type': 'polygon',
            'points': list(points),
            'name': name,
            'difficult': difficult,
        })

    def add_point(self, x, y, name, difficult, *, existing_visibility=None):
        self.box_list.append({
            'shape_type': 'point',
            'x': x,
            'y': y,
            'name': name,
            'difficult': difficult,
            'existing_visibility': existing_visibility,
        })

    def sync_categories(self, dataset, class_list):
        """Map class names to existing IDs and append only requested new names."""
        names = _category_names(dataset)
        name_to_id = {row['name']: row['id'] for row in dataset['categories']
                      if _usable_id(row.get('id')) and isinstance(row.get('name'), str)
                      and names.get(row['id']) == row['name']}
        next_id = _next_id((dataset['categories'], 'id'), (dataset['annotations'], 'category_id'))
        for name in class_list:
            if name not in name_to_id:
                name_to_id[name] = next_id
                dataset['categories'].append({'id': next_id, 'name': name, 'supercategory': ''})
                next_id += 1
        return name_to_id

    def file_name_for(self, target_file):
        """This image's images[] key in ``target_file``'s dataset.

        Dataset-relative (see dataset_relative_name), so two images with the same
        basename in different subfolders get one entry each. `self.filename` (a
        basename) is only the fallback for a writer built without an image path.
        """
        return self._name_for(target_file)[0]

    def _name_for(self, target_file):
        if self.local_img_path:
            return _dataset_name(self.local_img_path, target_file)
        return self.filename, True

    def entry_for(self, dataset, target_file):
        image, _ = self._binding(target_file)._image_for_name(dataset)
        return None if image is None else _entry(dataset, image)

    def _binding(self, target_file):
        dataset_path = target_file or COCO_DEFAULT_DATASET_NAME
        image_path = self.local_img_path or os.path.join(os.path.dirname(dataset_path), self.filename)
        return _ImageBinding(dataset_path, image_path, self.scan_images)

    def sync_image(self, dataset, target_file=None):
        """Reuse an owned image row, or append a new one."""
        height, width = self.img_size[:2]
        binding = self._binding(target_file)
        image, tier = binding._image_for_name(dataset)
        file_name, bare_fallback = self._name_for(target_file)
        if image is None or tier == 2:
            if image is None:
                action = 'append COCO image %r' % file_name
            elif image['file_name'] == file_name:
                action = 'reuse COCO image %s' % _row_names([image])
            else:
                action = 'rename COCO image %s to %r' % (_row_names([image]), file_name)
            message = 'Cannot %s in "%s": ' % (action, target_file)
            collisions = [row for row in dataset['images'] if row is not image
                          and _match_key(row.get('file_name', '')) == _match_key(file_name)]
            if collisions:
                raise COCOBindingError(message + 'existing %s.' % _row_names(collisions))
            try:
                binding.check_name(file_name, bare_fallback)
            except COCOBindingError as error:
                raise COCOBindingError(message + str(error)) from error
        if image is None:
            if any('id' in row and row['id'] is None for row in dataset['images']):
                raise COCOParseError('Cannot allocate a COCO image ID with an existing NoneType image ID.')
            image_id = _next_id((dataset['images'], 'id'), (dataset['annotations'], 'image_id'))
            image = {'id': image_id, 'file_name': file_name}
            dataset['images'].append(image)
        elif tier == 2 and (not bare_fallback or _match_key(image['file_name']) != _match_key(file_name)):
            image['file_name'] = file_name
        image.update(width=width, height=height)
        return image['id']

    def prepare_image(self, dataset, target_file):
        scratch = {'images': [row.copy() for row in dataset['images']], 'annotations': dataset['annotations']}
        image_id = self.sync_image(scratch, target_file)
        return scratch['images'], image_id, resolve_coco_output(dataset, image_id)

    @staticmethod
    def _set_geometry(row, box, *, existing_visibility=None):
        shape_type = box.get('shape_type', 'rectangle')
        if shape_type == 'polygon':
            pts = _coerce_points(box['points'])
            if pts is None or not is_simple_polygon(pts, min_area=0.5):
                raise ValueError('Polygon annotation must be a simple ring with finite positive bbox and area >= 0.5.')
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            x_min, y_min = min(xs), min(ys)
            width, height = max(xs) - x_min, max(ys) - y_min
            flat_ring = [coord for x, y in pts for coord in (x, y)]
            area = _polygon_area_floats(pts)
            row.update(bbox=[x_min, y_min, width, height], segmentation=[flat_ring], area=area, iscrowd=0)
            return
        if shape_type == 'point':
            fx = _safe_finite_float(box['x'])
            fy = _safe_finite_float(box['y'])
            if fx is None or fy is None or fx != box['x'] or fy != box['y']:
                raise ValueError('Point annotation coordinates must be lossless finite numbers.')
            box_vis = box.get('existing_visibility')
            if type(box_vis) is int and box_vis in (1, 2):
                vis = box_vis
            elif type(existing_visibility) is int and existing_visibility in (1, 2):
                vis = existing_visibility
            else:
                vis = 2
            row.update(bbox=[fx, fy, 0, 0], area=0, keypoints=[fx, fy, vis], num_keypoints=1, iscrowd=0)
            return
        if shape_type != 'rectangle':
            raise ValueError('Unsupported shape type %r for COCO annotation.' % (shape_type,))
        x_min, y_min = box['xmin'], box['ymin']
        width, height = box['xmax'] - x_min, box['ymax'] - y_min
        row.update(bbox=[x_min, y_min, width, height], area=width * height, iscrowd=0)

    def _merge(self, dataset, entry, image_id, class_list, bound, crowd_ordinals):
        target_rows = entry.snapshot[1] if entry is not None else []
        names = _category_names(dataset)
        classified = [_classify(row, names) for row in target_rows]
        editable = {i for i, (crowd, label, _, _, _) in enumerate(classified) if not crowd and label is not None}
        patches = {}
        fresh = []
        requested_names = [] if bound else list(class_list or [])
        for index, box in enumerate(self.box_list):
            edit = box.get('edit')
            if edit is None:
                fresh.append((index, box))
            elif (not bound or not _same_id(edit.entry_id, image_id)
                  or type(edit.ordinal) is not int or edit.ordinal not in editable or edit.ordinal in patches):
                raise COCOParseError('Invalid COCO annotation identity in save request.')
            else:
                patches[edit.ordinal] = index, box, edit
            if edit is None or edit.label_changed:
                requested_names.append(box['name'])

        name_to_id = self.sync_categories(dataset, requested_names)
        next_id = _next_id((dataset['annotations'], 'id'))
        output = []
        box_ordinals = [None] * len(self.box_list)
        rebased_crowd = {}
        mapped_crowd = set(crowd_ordinals)
        lost_spatial_data = 0
        ordinal = -1
        output_ordinal = 0
        for row in dataset['annotations']:
            if not _same_id(row.get('image_id'), image_id):
                output.append(row)
                continue
            ordinal += 1
            if ordinal in editable:
                if ordinal not in patches:
                    continue
                index, box, edit = patches[ordinal]
                box_ordinals[index] = output_ordinal
                if edit.geometry_changed:
                    shape_type = box.get('shape_type', 'rectangle')
                    if shape_type == 'polygon':
                        lost_spatial_data += any(key in row for key in ('keypoints', 'num_keypoints'))
                        for key in ('keypoints', 'num_keypoints', 'score'):
                            row.pop(key, None)
                        self._set_geometry(row, box)
                    elif shape_type == 'point':
                        orig_kps = row.get('keypoints')
                        orig_v = (orig_kps[2] if isinstance(orig_kps, list) and len(orig_kps) == 3
                                  and type(orig_kps[2]) is int and orig_kps[2] in (1, 2) else None)
                        lost_spatial_data += ('segmentation' in row)
                        for key in ('segmentation', 'score'):
                            row.pop(key, None)
                        self._set_geometry(row, box, existing_visibility=orig_v)
                    else:
                        lost_spatial_data += any(key in row for key in ('segmentation', 'keypoints', 'num_keypoints'))
                        for key in ('segmentation', 'keypoints', 'num_keypoints', 'score'):
                            row.pop(key, None)
                        self._set_geometry(row, box)
                if edit.label_changed:
                    row['category_id'] = name_to_id[box['name']]
            elif ordinal in mapped_crowd:
                rebased_crowd[ordinal] = output_ordinal
            output.append(row)
            output_ordinal += 1

        for index, box in fresh:
            row = {'id': next_id, 'image_id': image_id, 'category_id': name_to_id[box['name']]}
            self._set_geometry(row, box)
            output.append(row)
            box_ordinals[index] = output_ordinal
            output_ordinal += 1
            next_id += 1
        dataset['annotations'] = output
        return tuple(box_ordinals), rebased_crowd, lost_spatial_data

    def save(self, class_list=None, target_file=None, *, request=None):
        if target_file is None:
            raise COCOParseError('COCO needs an explicit dataset json target.')

        if request is not None:
            request.check_observation()
        exists = os.path.isfile(target_file) if request is None else request.destination_exists
        dataset = load_coco_dataset(target_file) if exists else _empty_dataset()
        if request is not None:
            request.check_observation()

        writer = self
        if request is not None and request.scan_images is not None:
            writer = copy(self)
            writer.scan_images = request.scan_images
        images, image_id, entry = writer.prepare_image(dataset, target_file)
        if request is not None and (request.entry != entry or (request.bound and entry is None)):
            raise COCOParseError('"%s" changed while saving. Review it and try again.' % target_file)

        dataset['images'] = images
        bound = request is not None and request.bound
        mapped_crowd = request.crowd_ordinals if bound else ()
        ordinals, crowd_ordinals, lost = self._merge(dataset, entry, image_id, class_list, bound, mapped_crowd)

        # Use the bytes to be published as the baseline for readback verification.
        try:
            data = json.dumps(dataset, ensure_ascii=False, indent=2)
            data = data.replace('\n', os.linesep).encode(ENCODE_METHOD)
            output = _validate_dataset(json.loads(data), target_file)
        except (TypeError, ValueError) as error:
            raise COCOParseError('Could not serialize "%s": %s' % (target_file, error)) from error
        output_entry = resolve_coco_output(output, image_id)
        if output_entry is None:
            raise COCOParseError('Could not resolve the serialized COCO image entry in "%s".' % target_file)
        counts = tuple(len(output[key]) for key in ('images', 'annotations', 'categories'))
        if request is not None:
            request.check_observation()
        atomic_write_bytes(target_file, data)
        return COCOSaveResult(output_entry, ordinals, crowd_ordinals, lost, counts)


class COCOReader:

    def __init__(self, json_path, file_path, *, dataset=None, scan_images=()):
        self.shapes = []
        self.shape_metadata = []
        self.shape_types = []
        self.point_visibilities = []
        self.hidden_rows = 0
        self.crowd_rows = 0
        self.json_path = json_path
        self.filename = os.path.basename(file_path)
        self.file_path = file_path
        self.scan_images = scan_images
        # COCO has no verified flag.
        self.verified = False
        self.found_image = False
        self.entry = None
        self.owned_entry = None
        self.binding_error = None
        self.parse_json(dataset)

    def parse_json(self, dataset=None):
        if dataset is None:
            dataset = load_coco_dataset(self.json_path)
        try:
            binding = _ImageBinding(self.json_path, self.file_path, self.scan_images)
            image, tier = binding._image_for_name(dataset, reader=True)
        except COCOBindingError as error:
            self.binding_error = str(error)
            return
        if image is None:
            return
        self.found_image = True
        self.entry = _entry(dataset, image)
        if tier:
            self.owned_entry = self.entry
        names = _category_names(dataset)
        for ordinal, row in enumerate(self.entry.snapshot[1]):
            crowd, label, points, shape_type, point_visibility = _classify(row, names)
            self.crowd_rows += crowd
            if points is None:
                self.hidden_rows += 1
            else:
                # Preserve the five-tuple API. COCO has no difficult flag.
                self.shapes.append((label, points, None, None, False))
                self.shape_metadata.append((ordinal, crowd))
                self.shape_types.append(shape_type)
                self.point_visibilities.append(point_visibility)

    def get_shapes(self):
        return self.shapes
