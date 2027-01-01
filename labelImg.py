#!/usr/bin/env python
# -*- coding: utf-8 -*-
import argparse
import errno
import hashlib
import json
import math
import os.path
import platform
import re
import shutil
import stat
import sys
import webbrowser as wb
from collections import namedtuple
from dataclasses import dataclass, field
from functools import partial
from html import escape
from itertools import chain

import libs.msvc_runtime  # noqa: F401  # Bind current msvcp140.dll before Qt.
if __name__ == '__main__' and os.environ.get('LABELIMG_SELF_TEST'):
    from libs.self_test import probe_qt_imports
    probe_qt_imports(os.environ['LABELIMG_SELF_TEST'])
import shiboken6
from PySide6.QtGui import *
from PySide6.QtCore import *
from PySide6.QtWidgets import *

from libs.combobox import ComboBox
from libs.default_label_combobox import DefaultLabelComboBox
from libs.resources import *
from libs.constants import *
from libs.utils import *
from libs.settings import Settings
from libs.atomic_io import atomic_write_bytes
from libs.shape import Shape, DEFAULT_LINE_COLOR, DEFAULT_FILL_COLOR
from libs.stringBundle import StringBundle
from libs.canvas import Canvas
from libs.zoomWidget import ZoomWidget
from libs.lightWidget import LightWidget
from libs.labelDialog import LabelDialog
from libs.colorDialog import ColorDialog
from libs.labelFile import LabelFile, LabelFileError, LabelFileFormat
from libs.toolBar import ToolBar
from libs.pascal_voc_io import PascalVocReader
from libs.pascal_voc_io import XML_EXT
from libs.yolo_io import YoloReader, YoloParseError, parse_yolo_classes, parse_yolo_row
from libs.yolo_io import ANNOTATION_READ_ENCODING
from libs.yolo_io import TXT_EXT
from libs.create_ml_io import CreateMLReader, load_create_ml_annotations
from libs.create_ml_io import JSON_EXT
from libs.coco_io import (COCOBindingError, COCOBoxEdit, COCOReader, COCOSaveRequest, COCOWriter, COCO_DEFAULT_DATASET_NAME,
                          _safe_finite_float, is_coco_json, is_simple_polygon, load_coco_dataset, resolve_coco_output)
from libs.inference.service import InferenceService
from libs.assist.controller import AssistController
from libs.hashableQListWidgetItem import HashableQListWidgetItem

__appname__ = 'labelImg'

SIDECAR_EXTENSIONS = {
    LabelFileFormat.PASCAL_VOC: XML_EXT,
    LabelFileFormat.YOLO: TXT_EXT,
    LabelFileFormat.CREATE_ML: JSON_EXT,
}

_AnnotationScan = namedtuple('_AnnotationScan',
                             'image_keys stem_index shared_stem_index dictionaries orphans governed_orphans sidecar_stems')
_AnnotationRead = namedtuple('_AnnotationRead', 'shapes verified skipped_lines found_image coco', defaults=(None,))
_AnnotationObservation = namedtuple('_AnnotationObservation', 'key version')
_AnnotationProvenance = namedtuple('_AnnotationProvenance', 'image_key key format kind version entry')
_COCORead = namedtuple('_COCORead',
                       'source observed entry shape_metadata hidden_rows crowd_rows binding_error shape_types point_visibilities',
                       defaults=(None, (), ()))
_COCOApproval = namedtuple('_COCOApproval', 'observed entry')
_COCOContext = namedtuple('_COCOContext', 'observed image_key entry records')
_COCOShapeRecord = namedtuple('_COCOShapeRecord', 'ordinal label geometry_key')
_COCO_ERRORS = (OSError, TypeError, ValueError, OverflowError)
_READ_ERRORS = _COCO_ERRORS + (YoloParseError,)
_COCO_STALE = ('The COCO entry changed after it was loaded. Use Export COCO… to save to a new file, '
               'or reload the image and discard edits.')

_FORMAT_NAMES = {
    LabelFileFormat.PASCAL_VOC: FORMAT_PASCALVOC,
    LabelFileFormat.YOLO: FORMAT_YOLO,
    LabelFileFormat.CREATE_ML: FORMAT_CREATEML,
    LabelFileFormat.COCO: FORMAT_COCO,
}


@dataclass
class _AnnotationCandidate:
    path: str
    format: LabelFileFormat
    location: str
    version: tuple
    error: Exception = None
    read: _AnnotationRead = None
    key: str = None

    @property
    def state(self):
        if self.read is not None:
            return 'readable with skips' if self.read.skipped_lines else 'readable'
        if self.error is None:
            return 'not read'
        return 'uninspectable' if isinstance(self.error, _UninspectableAnnotation) else 'unreadable'


class _UninspectableAnnotation(OSError):
    pass


_AnnotationLookup = namedtuple('_AnnotationLookup', 'selected candidates masked notices')


def _path_key(path):
    return os.path.normcase(os.path.abspath(path))


def _annotation_key(path):
    return os.path.normcase(os.path.realpath(os.path.abspath(path)))


def _file_version(info):
    return info.st_dev, info.st_ino, info.st_size, getattr(info, 'st_mtime_ns', None)


def _probe_annotation(path):
    """Return presence, version and inspection error for a candidate slot."""
    try:
        info = os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return False, None, None
    except OSError as error:
        try:
            info = os.lstat(path)
        except OSError:
            return True, None, _UninspectableAnnotation(str(error))
        if stat.S_ISREG(info.st_mode):
            return True, None, None
        if stat.S_ISLNK(info.st_mode):
            return True, None, _UninspectableAnnotation(str(error))
        return False, None, None
    if not stat.S_ISREG(info.st_mode):
        return False, None, None
    return True, _file_version(info), None


def _observe_annotation_target(path):
    """Observe a regular destination or a path that can be created."""
    key = _annotation_key(path)
    try:
        info = os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        if os.path.lexists(path):
            raise _UninspectableAnnotation('Cannot inspect "%s".' % path)
        return _AnnotationObservation(key, None)
    if not stat.S_ISREG(info.st_mode):
        raise _UninspectableAnnotation('Cannot inspect "%s" as a regular file.' % path)
    return _AnnotationObservation(key, _file_version(info))


def _path_is_within(path, root):
    root_key = _path_key(root)
    try:
        return os.path.commonpath([root_key, _path_key(path)]) == root_key
    except ValueError:
        return False


def annotation_stems(image_path, image_root, save_dir):
    """Return the primary stem and any distinct flat legacy stem."""
    image_path = os.path.abspath(image_path)
    if not save_dir:
        return os.path.splitext(image_path)[0], None

    save_dir = os.path.abspath(save_dir)
    flat = os.path.join(save_dir, os.path.splitext(os.path.basename(image_path))[0])
    if not image_root or not _path_is_within(image_path, image_root):
        return flat, None

    try:
        relative = os.path.relpath(image_path, os.path.abspath(image_root))
    except ValueError:
        return flat, None
    primary = os.path.join(save_dir, os.path.splitext(relative)[0])
    return primary, flat if _path_key(primary) != _path_key(flat) else None


def _image_extensions():
    return tuple('.%s' % fmt.data().decode('ascii').lower()
                 for fmt in QImageReader.supportedImageFormats())


def _is_annotation_sidecar(path):
    return os.path.normcase(os.path.basename(path)) != 'classes.txt' and os.path.isfile(path)


_ClassifySidecars = namedtuple('_ClassifySidecars', 'labels retained confirmations coco_target refusal')


@dataclass(frozen=True)
class _SharedSidecarConfirmation:
    reason: str
    image_keys: frozenset
    image_paths: dict = field(compare=False)


MAX_PERSISTED_CLASSIFY_HISTORY = 200
_FILE_ATTRIBUTE_REPARSE_POINT = 0x0400
_IO_REPARSE_TAG_NAME_SURROGATE = 0x20000000
_SHA256_RE = re.compile(r'^[0-9a-f]{64}$')
_CLASSIFY_WAL_STATES = ('in_progress', 'committed', 'undoing')


class _MoveHaltError(Exception):
    """Raised when a move encounters a state requiring immediate halt with no further moves."""


def _is_symlink_or_reparse_stat(info, *, from_fstat=False):
    if stat.S_ISLNK(info.st_mode):
        return True
    attrs = getattr(info, 'st_file_attributes', 0)
    if not (attrs & _FILE_ATTRIBUTE_REPARSE_POINT):
        return False
    tag = getattr(info, 'st_reparse_tag', None)
    if tag:
        return bool(tag & _IO_REPARSE_TAG_NAME_SURROGATE)
    # On Windows os.fstat(fd) leaves st_reparse_tag == 0 even for non-surrogate
    # cloud placeholders, whereas os.lstat(path) populates the real tag.
    return not from_fstat


def _is_symlink_or_reparse(path):
    try:
        info = os.lstat(path)
    except OSError:
        return False
    return _is_symlink_or_reparse_stat(info)


def _relative_chain_has_symlink_or_reparse(path, root):
    abs_root = os.path.normcase(os.path.abspath(root))
    current = os.path.abspath(path)
    while os.path.normcase(current) != abs_root:
        if os.path.lexists(current) and _is_symlink_or_reparse(current):
            return current
        parent = os.path.dirname(current)
        if parent == current:
            return current
        current = parent
    return None


def _is_regular_non_symlink(path):
    try:
        info = os.lstat(path)
    except OSError:
        return False
    if _is_symlink_or_reparse_stat(info):
        return False
    return stat.S_ISREG(info.st_mode)


def _file_fingerprint(path):
    if not _is_regular_non_symlink(path):
        raise OSError('Not a regular non-symlink file: %s' % path)
    digest = hashlib.sha256()
    size = 0
    flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0)
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or _is_symlink_or_reparse_stat(st, from_fstat=True):
            raise OSError('Not a regular non-symlink file: %s' % path)
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            size += len(chunk)
            digest.update(chunk)
    finally:
        os.close(fd)
    return {'size': size, 'sha256': digest.hexdigest()}


def _matches_fingerprint(path, fp):
    if not fp or not _is_regular_non_symlink(path):
        return False
    try:
        live = _file_fingerprint(path)
    except OSError:
        return False
    return live['size'] == fp['size'] and live['sha256'] == fp['sha256']


def _path_match_keys(path):
    abs_p = os.path.abspath(path)
    return (os.path.normcase(abs_p), os.path.normcase(os.path.realpath(abs_p)))


def _is_abs_path(value):
    return isinstance(value, str) and '\x00' not in value and os.path.isabs(value)


def _lexically_within(path, root):
    abs_path = os.path.normcase(os.path.abspath(path))
    abs_root = os.path.normcase(os.path.abspath(root))
    if abs_path == abs_root:
        return False
    try:
        return os.path.commonpath([abs_root, abs_path]) == abs_root
    except ValueError:
        return False


def _validate_dir_binding(path, root, *, forbid_root_link=False):
    """Return error string if root/path escape or traverse symlinks/reparse points, else None."""
    if not os.path.isabs(root) or not os.path.isabs(path):
        return 'Non-absolute path binding: %s / %s' % (path, root)
    if '..' in path.replace('\\', '/').split('/'):
        return 'Relative parent segment in path: %s' % path
    if forbid_root_link and os.path.lexists(root) and _is_symlink_or_reparse(root):
        return 'Symlink or reparse point at bound directory: %s' % root
    if not os.path.isdir(root):
        return 'Directory missing or not a directory: %s' % root
    if not _lexically_within(path, root):
        return 'Path escapes bound directory "%s": %s' % (root, path)
    bad_path = _relative_chain_has_symlink_or_reparse(path, root)
    if bad_path is not None:
        return 'Symlink or reparse point in path chain: %s' % bad_path
    real_root = os.path.normcase(os.path.realpath(root))
    real_path = os.path.normcase(os.path.realpath(path))
    if real_path == real_root:
        return 'Path equals root directory: %s' % path
    try:
        if os.path.commonpath([real_root, real_path]) != real_root:
            return 'Path escapes bound directory "%s": %s' % (root, path)
    except ValueError:
        return 'Path escapes bound directory "%s": %s' % (root, path)
    return None


def _is_valid_fp(fp):
    return (isinstance(fp, dict)
            and type(fp.get('size')) is int and fp['size'] >= 0
            and isinstance(fp.get('sha256'), str) and bool(_SHA256_RE.match(fp['sha256'])))


def _move_file_exclusive(src, dst, expected_fp=None):
    """Collision-safe, non-overwriting file move with owned-only failure cleanup.

    Trust boundary: single-user local desktop workspace (matches libs/build_resources.py).
    Raises _MoveHaltError if symlink/reparse is detected or owned cleanup fails.
    """
    if _is_symlink_or_reparse(src):
        raise _MoveHaltError('Symlink or reparse point detected at source path: %s' % src)
    if os.path.lexists(dst) and _is_symlink_or_reparse(dst):
        raise _MoveHaltError('Symlink or reparse point detected at destination path: %s' % dst)
    if not _is_regular_non_symlink(src):
        raise OSError('Source is missing or not a regular file: %s' % src)
    if expected_fp is not None and not _matches_fingerprint(src, expected_fp):
        raise ValueError('Source content no longer matches recorded fingerprint: %s' % src)
    if os.path.lexists(dst):
        raise FileExistsError('Destination already exists: %s' % dst)

    src_fp = expected_fp if expected_fp is not None else _file_fingerprint(src)
    created_dst = False
    created_dst_id = None
    expected_dst_fp = None
    src_id = None
    try:
        try:
            src_stat = os.lstat(src)
            src_id = (src_stat.st_dev, src_stat.st_ino)
            os.link(src, dst)
            created_dst = True
            created_dst_id = src_id
            expected_dst_fp = src_fp
        except OSError as link_err:
            if link_err.errno == errno.EEXIST or os.path.lexists(dst):
                raise FileExistsError('Destination already exists: %s' % dst) from link_err
            # Cross-filesystem or filesystem without hardlinks: exclusive-create chunked copy.
            src_flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0)
            dst_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_BINARY', 0)
            src_fd = os.open(src, src_flags)
            try:
                s_st = os.fstat(src_fd)
                src_id = (s_st.st_dev, s_st.st_ino)
                dst_fd = os.open(dst, dst_flags, 0o666)
                created_dst = True
                dst_hasher = hashlib.sha256()
                dst_written = 0
                try:
                    dst_st = os.fstat(dst_fd)
                    created_dst_id = (dst_st.st_dev, dst_st.st_ino)
                    while True:
                        chunk = os.read(src_fd, 65536)
                        if not chunk:
                            break
                        view = memoryview(chunk)
                        written = 0
                        while written < len(view):
                            n = os.write(dst_fd, view[written:])
                            if n <= 0:
                                raise OSError('No progress writing copy: %s' % dst)
                            dst_hasher.update(view[written:written + n])
                            dst_written += n
                            written += n
                    os.fsync(dst_fd)
                finally:
                    expected_dst_fp = {'size': dst_written, 'sha256': dst_hasher.hexdigest()}
                    os.close(dst_fd)
            finally:
                os.close(src_fd)
            if not _matches_fingerprint(dst, src_fp):
                raise _MoveHaltError(
                    'Copied destination failed content verification: %s; preserving both files.' % dst
                )
        try:
            pre_src_st = os.lstat(src)
            pre_dst_st = os.lstat(dst)
        except OSError as verify_err:
            raise _MoveHaltError(
                'Source or destination "%s" became inaccessible before removal: %s' % (dst, verify_err)
            ) from verify_err
        if not _matches_fingerprint(src, src_fp) or not _matches_fingerprint(dst, src_fp):
            raise _MoveHaltError(
                'File content for "%s" changed before removing "%s"; refusing to unlink source.'
                % (dst, src)
            )
        try:
            cur_st = os.lstat(dst)
        except OSError as verify_err:
            raise _MoveHaltError(
                'Destination "%s" became inaccessible before removing "%s": %s'
                % (dst, src, verify_err)
            ) from verify_err
        if (not stat.S_ISREG(cur_st.st_mode)
                or created_dst_id is None or not created_dst_id[1]
                or (os.name == 'nt' and not created_dst_id[0])
                or (cur_st.st_dev, cur_st.st_ino) != created_dst_id
                or cur_st.st_size != src_fp['size']
                or cur_st.st_mtime_ns != pre_dst_st.st_mtime_ns):
            raise _MoveHaltError(
                'Destination "%s" was replaced before removing "%s"; refusing to unlink source or competing file.'
                % (dst, src)
            )
        try:
            cur_src_st = os.lstat(src)
        except OSError as verify_err:
            raise _MoveHaltError(
                'Source "%s" became inaccessible before removal: %s' % (src, verify_err)
            ) from verify_err
        if (not stat.S_ISREG(cur_src_st.st_mode)
                or src_id is None or not src_id[1]
                or (os.name == 'nt' and not src_id[0])
                or (cur_src_st.st_dev, cur_src_st.st_ino) != src_id
                or cur_src_st.st_size != pre_src_st.st_size
                or cur_src_st.st_mtime_ns != pre_src_st.st_mtime_ns):
            raise _MoveHaltError(
                'Source "%s" was replaced or modified before removal; refusing to unlink competing file.' % src
            )
        os.unlink(src)
    except _MoveHaltError:
        raise
    except Exception:
        if created_dst:
            try:
                cur_src = os.lstat(src)
            except OSError as src_err:
                raise _MoveHaltError(
                    'Move failed and source "%s" could not be verified (%s); preserving destination "%s".'
                    % (src, src_err, dst)
                ) from src_err
            if (not stat.S_ISREG(cur_src.st_mode)
                    or src_id is None or not src_id[1]
                    or (os.name == 'nt' and not src_id[0])
                    or (cur_src.st_dev, cur_src.st_ino) != src_id
                    or not _matches_fingerprint(src, src_fp)):
                raise _MoveHaltError(
                    'Move failed and source "%s" no longer matches original; preserving destination "%s".'
                    % (src, dst)
                )
            try:
                cur_st = os.lstat(dst)
            except FileNotFoundError:
                raise
            except OSError as stat_err:
                raise _MoveHaltError(
                    'Move failed and could not inspect "%s" before cleanup: %s' % (dst, stat_err)
                ) from stat_err
            if (not stat.S_ISREG(cur_st.st_mode)
                    or created_dst_id is None or not created_dst_id[1]
                    or (os.name == 'nt' and not created_dst_id[0])
                    or (cur_st.st_dev, cur_st.st_ino) != created_dst_id):
                raise _MoveHaltError(
                    'Move failed and "%s" was replaced before cleanup; refusing to delete competing file.' % dst
                )
            if expected_dst_fp is None or not _matches_fingerprint(dst, expected_dst_fp):
                raise _MoveHaltError(
                    'Move failed and destination "%s" content changed before cleanup; preserving both files.'
                    % dst
                )
            try:
                cur_src2 = os.lstat(src)
            except OSError as src_err:
                raise _MoveHaltError(
                    'Move failed and source "%s" could not be re-verified (%s); preserving destination "%s".'
                    % (src, src_err, dst)
                ) from src_err
            if (not stat.S_ISREG(cur_src2.st_mode)
                    or (cur_src2.st_dev, cur_src2.st_ino) != src_id
                    or cur_src2.st_size != cur_src.st_size
                    or cur_src2.st_mtime_ns != cur_src.st_mtime_ns
                    or (created_dst_id != src_id and not _matches_fingerprint(src, src_fp))):
                raise _MoveHaltError(
                    'Move failed and source "%s" changed before cleanup; preserving destination "%s".'
                    % (src, dst)
                )
            try:
                cur_st2 = os.lstat(dst)
            except FileNotFoundError:
                raise
            except OSError as stat_err:
                raise _MoveHaltError(
                    'Move failed and could not re-inspect "%s" before cleanup: %s' % (dst, stat_err)
                ) from stat_err
            if (not stat.S_ISREG(cur_st2.st_mode)
                    or (cur_st2.st_dev, cur_st2.st_ino) != created_dst_id
                    or cur_st2.st_size != cur_st.st_size
                    or cur_st2.st_mtime_ns != cur_st.st_mtime_ns):
                raise _MoveHaltError(
                    'Move failed and "%s" was replaced before cleanup; refusing to delete competing file.' % dst
                )
            try:
                os.unlink(dst)
            except OSError as cleanup_err:
                raise _MoveHaltError(
                    'Move failed and cleanup of newly created "%s" (from "%s") failed: %s'
                    % (dst, src, cleanup_err)
                ) from cleanup_err
        raise
    return src_fp


def _validate_copied_dict_live(dict_info, dest_dir, move_paths=()):
    if not dest_dir or not isinstance(dict_info, dict):
        return 'Invalid copied dictionary metadata.'
    path = dict_info.get('path')
    if not path:
        return 'Missing copied dictionary path.'
    expected = os.path.join(os.path.abspath(dest_dir), 'classes.txt')
    if os.path.normcase(os.path.abspath(path)) != os.path.normcase(expected):
        return 'Copied dictionary path is not bound to "%s": %s' % (expected, path)
    err = _validate_dir_binding(path, dest_dir, forbid_root_link=True)
    if err is not None:
        return err
    expected_real = os.path.normcase(os.path.join(os.path.realpath(dest_dir), 'classes.txt'))
    if os.path.normcase(os.path.realpath(path)) != expected_real:
        return 'Copied dictionary real path is not bound to "%s": %s' % (expected_real, path)
    dict_key = os.path.normcase(os.path.realpath(path))
    for mp in move_paths:
        if os.path.normcase(os.path.realpath(mp)) == dict_key:
            return 'Copied dictionary overlaps a move path: %s' % path
    return None


class _ClassifyMoves(list):
    """WAL-backed pairs of (destination, original) paths plus recovery metadata."""

    def __init__(self, pairs=(), *, state='committed', target='', source_dir='',
                 dest_dir='', src_roots=None, image_count=1, image_destinations=None,
                 fingerprints=None, undo_attempted=None, unresolved=None,
                 copied_dictionary=None, is_batch=False, partial_recovery=False):
        super().__init__(pairs)
        self.state = state if state in _CLASSIFY_WAL_STATES else 'committed'
        self.target = target
        self.source_dir = source_dir
        self.dest_dir = dest_dir
        self.src_roots = dict(src_roots) if src_roots is not None else {}
        self.image_count = image_count
        self.image_destinations = list(image_destinations) if image_destinations is not None else (
            [pairs[0][0]] if pairs else [])
        self.fingerprints = dict(fingerprints) if fingerprints is not None else {}
        self.undo_attempted = set(undo_attempted) if undo_attempted is not None else set()
        self.unresolved = list(unresolved) if unresolved is not None else []
        self.copied_dictionary = dict(copied_dictionary) if copied_dictionary is not None else None
        self.is_batch = bool(is_batch)
        self.partial_recovery = bool(partial_recovery)
        self._triage_counted = 0
        self._triage_epoch = None
        self._undo_synced_originals = set()

    def source_root_for(self, src):
        return self.src_roots.get(src, self.source_dir)

    @property
    def is_protected(self):
        return self.state in ('in_progress', 'undoing') or bool(self.unresolved)

    def all_move_paths(self):
        paths = []
        for dst, src in self:
            paths.append(dst)
            paths.append(src)
        for item in self.unresolved:
            paths.append(item['dest'])
            paths.append(item['src'])
        return paths

    def clone(self):
        copy = _ClassifyMoves(
            list(self), state=self.state, target=self.target,
            source_dir=self.source_dir, dest_dir=self.dest_dir,
            src_roots=dict(self.src_roots), image_count=self.image_count,
            image_destinations=list(self.image_destinations),
            fingerprints={k: dict(v) for k, v in self.fingerprints.items()},
            undo_attempted=set(self.undo_attempted),
            unresolved=[dict(u) for u in self.unresolved],
            copied_dictionary=dict(self.copied_dictionary) if self.copied_dictionary is not None else None,
            is_batch=self.is_batch, partial_recovery=self.partial_recovery,
        )
        copy._triage_counted = self._triage_counted
        copy._triage_epoch = self._triage_epoch
        copy._undo_synced_originals = set(self._undo_synced_originals)
        return copy

    def to_record(self):
        dict_rec = None
        if self.copied_dictionary is not None:
            dict_rec = {
                'path': str(self.copied_dictionary['path']),
                'sha256': str(self.copied_dictionary['sha256']),
                'size': int(self.copied_dictionary['size']),
                'dict_owned': bool(self.copied_dictionary.get('dict_owned', False)),
            }
            if self.copied_dictionary.get('dict_pending', False):
                dict_rec['dict_pending'] = True
            ident = self.copied_dictionary.get('_identity')
            if isinstance(ident, (tuple, list)) and len(ident) == 2:
                dict_rec['identity'] = [int(ident[0]), int(ident[1])]
            mtime_ns = self.copied_dictionary.get('mtime_ns')
            if type(mtime_ns) is int and mtime_ns >= 0:
                dict_rec['mtime_ns'] = mtime_ns
        rec = {
            'state': self.state,
            'moves': [[dst, src] for dst, src in self],
            'target': str(self.target),
            'source_dir': str(self.source_dir),
            'dest_dir': str(self.dest_dir),
            'src_roots': {str(k): str(v) for k, v in self.src_roots.items()},
            'image_count': int(self.image_count),
            'image_destinations': [str(p) for p in self.image_destinations],
            'fingerprints': {
                str(dst): {'size': int(fp['size']), 'sha256': str(fp['sha256'])}
                for dst, fp in self.fingerprints.items()
            },
            'undo_attempted': sorted(str(p) for p in self.undo_attempted),
            'unresolved': [
                {'dest': str(u['dest']), 'src': str(u['src']), 'reason': str(u.get('reason', ''))}
                for u in self.unresolved
            ],
            'copied_dictionary': dict_rec,
            'is_batch': bool(self.is_batch),
        }
        if self.partial_recovery:
            rec['partial_recovery'] = True
        return rec

    @classmethod
    def from_record(cls, record):
        """Pure structural/lexical validator — never drops entries for live FS state."""
        if not isinstance(record, dict):
            return None
        state = record.get('state')
        if state not in _CLASSIFY_WAL_STATES:
            return None
        source_dir = record.get('source_dir')
        dest_dir = record.get('dest_dir')
        target = record.get('target', '')
        image_count = record.get('image_count', 0)
        if (not _is_abs_path(source_dir) or not _is_abs_path(dest_dir)
                or not isinstance(target, str)
                or type(image_count) is not int or image_count < 0):
            return None
        raw_moves = record.get('moves')
        raw_unresolved = record.get('unresolved', [])
        if not isinstance(raw_moves, list) or not isinstance(raw_unresolved, list):
            return None

        raw_fps = record.get('fingerprints')
        if not isinstance(raw_fps, dict):
            return None
        raw_src_roots = record.get('src_roots', {})
        if not isinstance(raw_src_roots, dict) or not all(
                _is_abs_path(k) and _is_abs_path(v)
                for k, v in raw_src_roots.items()):
            return None

        valid_img_exts = _image_extensions()
        valid_sidecar_exts = set(SIDECAR_EXTENSIONS.values())
        seen_dst = set()
        seen_src = set()
        dst_to_src = {}
        dst_key_to_dst = {}
        pairs = []
        fingerprints = {}
        src_roots = dict(raw_src_roots)
        for item in raw_moves:
            if (not isinstance(item, (list, tuple)) or len(item) != 2
                    or not _is_abs_path(item[0]) or not _is_abs_path(item[1])):
                return None
            dst, src = item
            dst_ext = os.path.splitext(dst)[1].lower()
            src_ext = os.path.splitext(src)[1].lower()
            if dst_ext != src_ext or (dst_ext not in valid_img_exts and dst_ext not in valid_sidecar_exts):
                return None
            dst_key = os.path.normcase(os.path.abspath(dst))
            src_key = os.path.normcase(os.path.abspath(src))
            if dst_key == src_key or dst_key in seen_dst or src_key in seen_src:
                return None
            bound_src_root = src_roots.get(src, source_dir)
            if not _lexically_within(dst, dest_dir) or not _lexically_within(src, bound_src_root):
                return None
            fp = raw_fps.get(dst)
            if not _is_valid_fp(fp):
                return None
            seen_dst.add(dst_key)
            seen_src.add(src_key)
            dst_to_src[dst_key] = src
            dst_key_to_dst[dst_key] = dst
            pairs.append((dst, src))
            fingerprints[dst] = {'size': fp['size'], 'sha256': fp['sha256']}

        unresolved = []
        for entry in raw_unresolved:
            if (not isinstance(entry, dict)
                    or not _is_abs_path(entry.get('dest'))
                    or not _is_abs_path(entry.get('src'))
                    or not isinstance(entry.get('reason', ''), str)):
                return None
            dst, src = entry['dest'], entry['src']
            bound_src_root = src_roots.get(src, source_dir)
            if not _lexically_within(dst, dest_dir) or not _lexically_within(src, bound_src_root):
                return None
            dst_key = os.path.normcase(os.path.abspath(dst))
            src_key = os.path.normcase(os.path.abspath(src))
            if dst_key not in dst_to_src or os.path.normcase(os.path.abspath(dst_to_src[dst_key])) != src_key:
                return None
            fp = raw_fps.get(dst)
            if fp is not None:
                if not _is_valid_fp(fp):
                    return None
                fingerprints[dst] = {'size': fp['size'], 'sha256': fp['sha256']}
            unresolved.append({'dest': dst, 'src': src, 'reason': entry.get('reason', '')})

        raw_img_dests = record.get('image_destinations', [])
        if not isinstance(raw_img_dests, list) or not all(isinstance(p, str) for p in raw_img_dests):
            return None
        valid_img_exts = _image_extensions()
        seen_img_dests = set()
        canonical_img_dests = []
        for p in raw_img_dests:
            if not _is_abs_path(p):
                return None
            pkey = os.path.normcase(os.path.abspath(p))
            if pkey not in dst_to_src or pkey in seen_img_dests:
                return None
            dst_ext = os.path.splitext(p)[1].lower()
            src_ext = os.path.splitext(dst_to_src[pkey])[1].lower()
            if dst_ext not in valid_img_exts or src_ext not in valid_img_exts or dst_ext != src_ext:
                return None
            seen_img_dests.add(pkey)
            canonical_img_dests.append(dst_key_to_dst[pkey])
        expected_img_dests = {
            os.path.normcase(os.path.abspath(d))
            for d, s in pairs
            if os.path.splitext(d)[1].lower() in valid_img_exts
            and os.path.splitext(s)[1].lower() == os.path.splitext(d)[1].lower()
        }
        if seen_img_dests != expected_img_dests or image_count != len(raw_img_dests):
            return None
        raw_attempted = record.get('undo_attempted', [])
        if not isinstance(raw_attempted, list) or not all(isinstance(p, str) for p in raw_attempted):
            return None
        canonical_attempted = set()
        for p in raw_attempted:
            if not _is_abs_path(p):
                return None
            pkey = os.path.normcase(os.path.abspath(p))
            if pkey not in dst_key_to_dst:
                return None
            canonical_attempted.add(dst_key_to_dst[pkey])

        raw_dict = record.get('copied_dictionary')
        copied_dictionary = None
        if raw_dict is not None:
            if (not isinstance(raw_dict, dict)
                    or not _is_abs_path(raw_dict.get('path'))
                    or type(raw_dict.get('dict_owned')) is not bool
                    or not _is_valid_fp(raw_dict)):
                return None
            dpath = raw_dict['path']
            expected = os.path.join(os.path.abspath(dest_dir), 'classes.txt')
            if os.path.normcase(os.path.abspath(dpath)) != os.path.normcase(expected):
                return None
            dkey = os.path.normcase(os.path.abspath(dpath))
            if dkey in seen_dst or dkey in seen_src:
                return None
            for u in unresolved:
                if dkey in (os.path.normcase(os.path.abspath(u['dest'])),
                            os.path.normcase(os.path.abspath(u['src']))):
                    return None
            copied_dictionary = {
                'path': dpath,
                'sha256': raw_dict['sha256'],
                'size': raw_dict['size'],
                'dict_owned': raw_dict['dict_owned'],
            }
            if 'dict_pending' in raw_dict:
                if type(raw_dict['dict_pending']) is not bool:
                    return None
                if raw_dict['dict_pending']:
                    if raw_dict['dict_owned']:
                        return None
                    copied_dictionary['dict_pending'] = True
            if 'identity' in raw_dict:
                raw_ident = raw_dict['identity']
                if (not isinstance(raw_ident, (list, tuple)) or len(raw_ident) != 2
                        or not all(type(v) is int and v >= 0 for v in raw_ident)):
                    return None
                copied_dictionary['_identity'] = (raw_ident[0], raw_ident[1])
            if 'mtime_ns' in raw_dict:
                raw_mtime = raw_dict['mtime_ns']
                if type(raw_mtime) is not int or raw_mtime < 0:
                    return None
                copied_dictionary['mtime_ns'] = raw_mtime

        has_owned_dict = (
            state == 'in_progress'
            and copied_dictionary is not None
            and (copied_dictionary['dict_owned'] is True
                 or copied_dictionary.get('dict_pending', False) is True)
        )
        if not pairs and not has_owned_dict:
            return None

        raw_is_batch = record.get('is_batch', False)
        if type(raw_is_batch) is not bool:
            return None
        raw_partial = record.get('partial_recovery', False)
        if type(raw_partial) is not bool or (raw_partial and state == 'committed'):
            return None
        return cls(
            pairs,
            state=state,
            target=target,
            source_dir=source_dir,
            dest_dir=dest_dir,
            src_roots=src_roots,
            image_count=image_count,
            image_destinations=canonical_img_dests,
            fingerprints=fingerprints,
            undo_attempted=canonical_attempted,
            unresolved=unresolved,
            copied_dictionary=copied_dictionary,
            is_batch=raw_is_batch,
            partial_recovery=raw_partial,
        )


def _parse_classify_dictionary_bytes(data):
    text = data.decode('utf-8-sig').replace('\r\n', '\n').replace('\r', '\n')
    return parse_yolo_classes(text)


def _read_classify_dictionary(path):
    if not os.path.isfile(path):
        raise OSError('Not a readable file: %s' % path)
    with open(path, 'rb') as source:
        data = source.read()
    return data, _parse_classify_dictionary_bytes(data)


def _possible_yolo_orphan(directory):
    for name in os.listdir(directory):
        if os.path.normcase(name) == 'classes.txt' or os.path.splitext(name)[1].lower() != TXT_EXT:
            continue
        path = os.path.join(directory, name)
        if not os.path.isfile(path):
            return path
        try:
            with open(path, encoding=ANNOTATION_READ_ENCODING) as annotation:
                if any(line.strip() for line in annotation):
                    return path
        except (OSError, UnicodeError):
            return path
    return None


def _classify_yolo_dictionary(label_path, dest_dir, image):
    """Return (copy, warning), or raise ValueError with a fix before any writes."""
    source_path = os.path.join(os.path.dirname(os.path.realpath(label_path)), 'classes.txt')
    dest_path = os.path.join(dest_dir, 'classes.txt')
    dest_classes = None
    if os.path.lexists(dest_path):
        try:
            _, dest_classes = _read_classify_dictionary(dest_path)
        except (OSError, ValueError) as error:
            raise ValueError('Cannot move "%s": destination dictionary "%s" is unreadable. '
                             'Replace it with a readable matching UTF-8 classes.txt.'
                             % (label_path, dest_path)) from error

    try:
        indices = set()
        with open(label_path, encoding=ANNOTATION_READ_ENCODING) as annotation:
            first_row = next((line for line in annotation if line.strip()), None)
            if first_row is None:
                return None, ''
            rows = (line.split() for line in chain((first_row,), annotation) if line.strip())
            source_bytes, source_classes = _read_classify_dictionary(source_path)
            for parts in rows:
                if dest_classes is None:
                    try:
                        index, _ = parse_yolo_row(parts, len(source_classes), image.width(), image.height())
                    except (ValueError, OverflowError):
                        continue
                else:
                    index = int(parts[0])
                    if len(parts) != 5 or index < 0 or not all(math.isfinite(float(v)) for v in parts[1:]):
                        raise ValueError('Invalid YOLO row')
                indices.add(index)
        if not indices:
            raise ValueError('No readable YOLO rows')
        if max(indices) >= len(source_classes):
            raise ValueError('Class index outside the source dictionary')
    except (OSError, ValueError) as error:
        if dest_classes is not None:
            raise ValueError('Cannot verify "%s" against "%s". Repair the label or its source '
                             'dictionary "%s" so the used classes match the destination.'
                             % (label_path, dest_path, source_path)) from error
        return None, 'Warning: could not verify "%s" with "%s"; moved without copying classes.txt.' % (
            label_path, source_path)

    if dest_classes is not None:
        if any(i >= len(dest_classes) or source_classes[i] != dest_classes[i] for i in indices):
            raise ValueError('Cannot move "%s": used classes differ between "%s" and "%s". '
                             'Use a destination with a matching classes.txt.'
                             % (label_path, source_path, dest_path))
        return None, ''

    orphan = _possible_yolo_orphan(dest_dir) if os.path.isdir(dest_dir) else None
    if orphan:
        raise ValueError('Cannot move "%s": destination label "%s" may already use class indices. '
                         'Add a matching "%s" after verifying the existing labels.'
                         % (label_path, orphan, dest_path))
    return (dest_path, source_bytes), ''


def _path_maybe_exists(path):
    """Return False ONLY on confirmed FileNotFoundError; True on exists or other OSError."""
    if not path:
        return False
    try:
        os.lstat(path)
        return True
    except FileNotFoundError:
        return False
    except OSError:
        return True


def _classify_move_restored(destination, original, expected_fp=None):
    if _path_maybe_exists(destination):
        return False
    if expected_fp is not None:
        return _matches_fingerprint(original, expected_fp)
    return _is_regular_non_symlink(original)


def _lstat_state(path):
    """Return ('ok', stat_result), ('missing', None), or ('error', OSError)."""
    try:
        return 'ok', os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return 'missing', None
    except OSError as err:
        return 'error', err


def _pair_eviction_blocker(entry, dst, src):
    """Return True iff a committed pair has a live conflict, escape, or unreadable error."""
    bound_src_root = entry.source_root_for(src)
    if not _lexically_within(dst, entry.dest_dir) or not _lexically_within(src, bound_src_root):
        return True
    dst_state, dst_st = _lstat_state(dst)
    src_state, _src_st = _lstat_state(src)
    if dst_state == 'error' or src_state == 'error':
        return True
    if dst_state == 'ok' and src_state == 'ok':
        return True
    if dst_state == 'ok':
        if (_validate_dir_binding(dst, entry.dest_dir, forbid_root_link=True) is not None
                or _is_symlink_or_reparse_stat(dst_st)):
            return True
    return False


def _recheck_occupied_unresolved(entry):
    """Clear unresolved items once live FS state resolves them back to a verified pair."""
    if not entry.unresolved:
        return False
    src_dir_state, _ = _lstat_state(entry.source_dir)
    dst_dir_state, _ = _lstat_state(entry.dest_dir)
    src_dir_ok = os.path.isdir(entry.source_dir)
    dest_absent = not _path_maybe_exists(entry.dest_dir)
    dirs_ok = (
        src_dir_ok
        and os.path.isdir(entry.dest_dir)
        and not _is_symlink_or_reparse(entry.dest_dir)
    )
    move_pairs = {
        (os.path.normcase(os.path.abspath(d)), os.path.normcase(os.path.abspath(s))): (d, s)
        for d, s in entry
    }
    remaining = []
    removed_dst_keys = set()
    cleared = False
    for u in entry.unresolved:
        key = (
            os.path.normcase(os.path.abspath(u['dest'])),
            os.path.normcase(os.path.abspath(u['src'])),
        )
        pair = move_pairs.get(key)
        if pair is not None:
            dst, src = pair
            if (entry.state == 'committed'
                    and u.get('reason') == 'live validation failed before eviction'
                    and src_dir_state != 'error'
                    and dst_dir_state != 'error'
                    and not _pair_eviction_blocker(entry, dst, src)):
                cleared = True
                continue
            fp = entry.fingerprints.get(dst)
            src_ok = _validate_dir_binding(src, entry.source_root_for(src)) is None and _is_valid_fp(fp)
            dst_ok = dirs_ok and _validate_dir_binding(dst, entry.dest_dir, forbid_root_link=True) is None
            if (dst_ok and src_ok
                    and not _path_maybe_exists(src)
                    and os.path.lexists(dst)
                    and _is_regular_non_symlink(dst)
                    and _matches_fingerprint(dst, fp)):
                cleared = True
                continue
            dst_absent_ok = dst_ok or (
                src_dir_ok and dest_absent and _lexically_within(dst, entry.dest_dir)
                and '..' not in dst.replace('\\', '/').split('/')
            )
            if (src_ok and dst_absent_ok
                    and (entry.state == 'in_progress'
                         or (entry.state == 'undoing' and dst in entry.undo_attempted)
                         or (entry.state == 'committed'
                             and u.get('reason') == 'original path occupied while verified destination survives'))
                    and not _path_maybe_exists(dst)
                    and os.path.lexists(src)
                    and _is_regular_non_symlink(src)
                    and _matches_fingerprint(src, fp)):
                removed_dst_keys.add(os.path.normcase(os.path.abspath(dst)))
                cleared = True
                continue
        remaining.append(u)
    if removed_dst_keys:
        if entry.state != 'committed':
            entry.partial_recovery = True
        entry[:] = [
            (d, s) for d, s in entry
            if os.path.normcase(os.path.abspath(d)) not in removed_dst_keys
        ]
        entry.image_destinations = [
            d for d in entry.image_destinations
            if os.path.normcase(os.path.abspath(d)) not in removed_dst_keys
        ]
        entry.image_count = len(entry.image_destinations)
        entry.undo_attempted = {
            p for p in entry.undo_attempted
            if os.path.normcase(os.path.abspath(p)) not in removed_dst_keys
        }
    if cleared:
        entry.unresolved = remaining
    return cleared


def _reconcile_classify_entry(entry):
    """Reconcile an in_progress/undoing WAL entry against live filesystem state.

    Returns (keep_entry, notices). Never deletes files or dictionaries.
    """
    notices = []
    dir_err = None
    if os.path.lexists(entry.dest_dir) and _is_symlink_or_reparse(entry.dest_dir):
        dir_err = 'symlink/reparse at dest_dir "%s"' % entry.dest_dir
    elif not os.path.isdir(entry.source_dir) or not os.path.isdir(entry.dest_dir):
        if os.path.isdir(entry.source_dir) and not _path_maybe_exists(entry.dest_dir):
            _recheck_occupied_unresolved(entry)
            if (not entry.unresolved
                    and not (entry.copied_dictionary
                             and entry.copied_dictionary.get('path')
                             and _path_maybe_exists(entry.copied_dictionary['path']))
                    and all(
                        (entry.state == 'in_progress'
                         or (entry.state == 'undoing' and dst in entry.undo_attempted))
                        and _validate_dir_binding(src, entry.source_root_for(src)) is None
                        and _matches_fingerprint(src, entry.fingerprints.get(dst))
                        for dst, src in entry
                    )):
                return False, notices
        dir_err = 'missing source_dir or dest_dir'
    if dir_err is None and entry.copied_dictionary is not None:
        dict_err = _validate_copied_dict_live(
            entry.copied_dictionary, entry.dest_dir, entry.all_move_paths())
        if dict_err is not None and _path_maybe_exists(entry.copied_dictionary['path']):
            dir_err = dict_err
    if dir_err is not None:
        notices.append('Unresolved classify recovery entry (%s): %s' % (entry.dest_dir, dir_err))
        return True, notices

    original_pair_count = len(entry)
    kept_pairs = []
    reconciled_pair_keys = {
        (os.path.normcase(os.path.abspath(d)), os.path.normcase(os.path.abspath(s)))
        for d, s in entry
    }
    unresolved = [
        u for u in entry.unresolved
        if (
            os.path.normcase(os.path.abspath(u['dest'])),
            os.path.normcase(os.path.abspath(u['src'])),
        ) not in reconciled_pair_keys
    ]
    for dst, src in entry:
        dst_bind_err = _validate_dir_binding(dst, entry.dest_dir, forbid_root_link=True)
        src_bind_err = _validate_dir_binding(src, entry.source_root_for(src))
        if dst_bind_err or src_bind_err:
            kept_pairs.append((dst, src))
            unresolved.append({
                'dest': dst,
                'src': src,
                'reason': dst_bind_err or src_bind_err,
            })
            continue
        fp = entry.fingerprints.get(dst)
        dst_exists = _path_maybe_exists(dst)
        src_exists = _path_maybe_exists(src)
        if dst_exists and not src_exists and _matches_fingerprint(dst, fp):
            kept_pairs.append((dst, src))
        elif src_exists and not dst_exists and _matches_fingerprint(src, fp):
            if entry.state == 'in_progress' or (
                    entry.state == 'undoing' and dst in entry.undo_attempted):
                continue
            kept_pairs.append((dst, src))
            unresolved.append({
                'dest': dst,
                'src': src,
                'reason': 'source matches fingerprint without undo_attempted mark',
            })
        else:
            kept_pairs.append((dst, src))
            if dst_exists and src_exists:
                reason = 'both source and destination exist (non-destructive retention)'
            elif not dst_exists and not src_exists:
                reason = 'both source and destination are missing'
            else:
                reason = 'content fingerprint mismatch or non-regular file'
            unresolved.append({'dest': dst, 'src': src, 'reason': reason})

    kept_dst_keys = {os.path.normcase(os.path.abspath(d)) for d, _ in kept_pairs}
    entry[:] = kept_pairs
    if len(kept_pairs) < original_pair_count:
        entry.partial_recovery = True
    entry.image_destinations = [
        d for d in entry.image_destinations
        if os.path.normcase(os.path.abspath(d)) in kept_dst_keys
    ]
    entry.image_count = len(entry.image_destinations)
    entry.undo_attempted = {
        p for p in entry.undo_attempted
        if os.path.normcase(os.path.abspath(p)) in kept_dst_keys
    }
    deduped_unresolved = []
    seen_unresolved = set()
    for u in unresolved:
        ukey = (
            os.path.normcase(os.path.abspath(u['dest'])),
            os.path.normcase(os.path.abspath(u['src'])),
            u.get('reason', ''),
        )
        if ukey not in seen_unresolved:
            seen_unresolved.add(ukey)
            deduped_unresolved.append(u)
    entry.unresolved = deduped_unresolved
    _recheck_occupied_unresolved(entry)
    if entry.unresolved:
        for u in entry.unresolved:
            notices.append('Unresolved classify item: "%s" / "%s" (%s).'
                           % (u['dest'], u['src'], u['reason']))
        return True, notices
    if kept_pairs:
        if entry.state != 'undoing' and not entry.partial_recovery:
            entry.state = 'committed'
        return True, notices
    dict_path = entry.copied_dictionary.get('path', '') if entry.copied_dictionary else ''
    if dict_path and _path_maybe_exists(dict_path):
        if entry.copied_dictionary.get('dict_owned', False):
            notices.append(
                'Kept copied dictionary at "%s" after startup recovery (remove manually if unused).'
                % dict_path
            )
            entry.state = 'in_progress'
            return True, notices
        if entry.copied_dictionary.get('dict_pending', False):
            try:
                st = os.lstat(dict_path)
                is_empty_created = stat.S_ISREG(st.st_mode) and st.st_size == 0
            except FileNotFoundError:
                return False, notices
            except OSError:
                is_empty_created = True
            if is_empty_created:
                notices.append(
                    'Kept empty/unverified dictionary at "%s" from interrupted creation (inspect or remove manually).'
                    % dict_path
                )
                entry.state = 'in_progress'
                return True, notices
            notices.append(
                'Kept non-empty pre-existing dictionary at "%s" after interrupted classify.' % dict_path
            )
            return False, notices
        notices.append(
            'Kept copied dictionary at "%s" after startup recovery (remove manually if unused).'
            % dict_path
        )
    return False, notices


def _cleanup_classify_dictionary_detailed(moves, restored):
    """Attempt to remove an owned copied classes.txt.

    Returns (notice_message, remove_failed). remove_failed is True only when
    inspection or os.remove fails with OSError on an owned dictionary.
    """
    if moves.copied_dictionary is None:
        return '', False
    path = moves.copied_dictionary.get('path', '')
    if not path:
        return '', False
    owned = (
        bool(moves.copied_dictionary.get('dict_owned', False))
        and not bool(moves.copied_dictionary.get('dict_pending', False))
    )
    try:
        os.lstat(path)
    except FileNotFoundError:
        return '', False
    except OSError:
        return 'Kept copied dictionary at "%s".' % path, owned
    if not owned:
        return 'Kept pre-existing or unowned dictionary at "%s".' % path, False
    if not restored or moves.unresolved:
        return 'Kept copied dictionary at "%s".' % path, False
    live_err = _validate_copied_dict_live(moves.copied_dictionary, moves.dest_dir, moves.all_move_paths())
    if live_err is not None:
        return 'Kept copied dictionary at "%s": %s' % (path, live_err), True
    try:
        if _possible_yolo_orphan(os.path.dirname(path)):
            return 'Kept copied dictionary at "%s".' % path, False
        info = os.lstat(path)
        expected_id = moves.copied_dictionary.get('_identity')
        if (not isinstance(expected_id, (tuple, list)) or len(expected_id) != 2
                or not expected_id[1] or (os.name == 'nt' and not expected_id[0])
                or not stat.S_ISREG(info.st_mode)
                or (info.st_dev, info.st_ino) != tuple(expected_id)):
            return 'Kept copied dictionary at "%s".' % path, False
        expected_mtime = moves.copied_dictionary.get('mtime_ns')
        if type(expected_mtime) is not int or info.st_mtime_ns != expected_mtime:
            return 'Kept copied dictionary at "%s".' % path, False
        actual_fp = _file_fingerprint(path)
        expected_fp = {
            'size': moves.copied_dictionary['size'],
            'sha256': moves.copied_dictionary['sha256'],
        }
        if actual_fp != expected_fp:
            return 'Kept copied dictionary at "%s".' % path, False
        cur_info = os.lstat(path)
        if (not stat.S_ISREG(cur_info.st_mode)
                or (cur_info.st_dev, cur_info.st_ino) != tuple(expected_id)
                or cur_info.st_size != info.st_size
                or cur_info.st_mtime_ns != info.st_mtime_ns):
            return 'Kept copied dictionary at "%s".' % path, False
        try:
            os.remove(path)
        except OSError:
            return 'Kept copied dictionary at "%s".' % path, True
        return '', False
    except FileNotFoundError:
        return '', False
    except OSError:
        return 'Kept copied dictionary at "%s".' % path, True


def _cleanup_classify_dictionary(moves, restored):
    note, _failed = _cleanup_classify_dictionary_detailed(moves, restored)
    return note


def read_legacy_voc_path(xml_path):
    """Return (valid, path), retaining non-absolute paths for diagnostics."""
    try:
        valid, path, _ = PascalVocReader.read_provenance(xml_path)
    except ValueError:
        return False, None
    return valid and (path is None or os.path.isabs(path)), path


def _same_existing_file(left, right):
    """Compare paths, returning None when existing files have unreliable IDs."""
    if _path_key(left) == _path_key(right):
        return True
    try:
        left_info, right_info = os.stat(left), os.stat(right)
    except OSError:
        return False
    if not left_info.st_ino or not right_info.st_ino:
        return None
    if os.name == 'nt' and (not left_info.st_dev or not right_info.st_dev):
        return None
    return os.path.samestat(left_info, right_info)


def _sharing_images(image_path, sidecar, scanned_images, image_root, save_dir):
    """Map the keys of same-stem images sharing this sidecar to their display paths."""
    image_path = os.path.abspath(image_path)
    image = _path_key(image_path)
    directory = os.path.dirname(image_path)
    stem = os.path.splitext(os.path.basename(image))[0].casefold()
    extensions = _image_extensions()
    owners = {image: image_path}
    suffix = os.path.splitext(sidecar)[1]
    target = _annotation_key(sidecar)

    def shares_sidecar(other):
        primary, legacy = annotation_stems(other, image_root, save_dir)
        for slot in (primary, legacy):
            if slot is None:
                continue
            path = slot + suffix
            key = _annotation_key(path)
            if key == target:
                return True
            same = _same_existing_file(path, sidecar)
            # Both spellings exist, but the filesystem could not distinguish them.
            if same or (same is None and key.casefold() == target.casefold()):
                return True
        return False

    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                other_stem, ext = os.path.splitext(entry.name)
                other_stem = other_stem.casefold()
                try:
                    if other_stem == stem and ext.lower() in extensions and entry.is_file():
                        other = _path_key(entry.path)
                        if other not in owners and shares_sidecar(other):
                            owners[other] = entry.path
                except OSError:
                    continue
    except OSError:
        pass

    for other, display_path in scanned_images.items():
        if other in owners:
            continue
        if shares_sidecar(other):
            owners[other] = display_path
    return owners


def _other_sharing_images(owners, image_path):
    image = _path_key(image_path)
    return {key: path for key, path in owners.items() if key != image}


def _sharing_image_notice(other_images):
    paths = ', '.join('"%s"' % other_images[key] for key in sorted(other_images))
    return ' Other images sharing it: %s.' % paths


def _shared_voc_owner(path, image_path, owners):
    try:
        _, recorded, filename = PascalVocReader.read_provenance(path)
    except ValueError as error:
        return None, error
    if (recorded and os.path.isabs(recorded) and '\0' not in recorded
            and (os.name != 'nt' or os.path.splitdrive(recorded)[0])):
        if _same_existing_file(recorded, image_path):
            return image_path, None
        if os.path.isfile(recorded) and os.path.splitext(recorded)[1].lower() in _image_extensions():
            return owners.get(_path_key(recorded), recorded), None
    if filename:
        matches = [owner for owner in owners if os.path.basename(owner) == os.path.normcase(filename)]
        if len(matches) == 1:
            return owners[matches[0]], None
    return None, None


def resolve_annotation_sidecar(image_path, scanned_images, image_root, save_dir, *,
                               stem_index=None, shared_stem_index=None, report_skip=None):
    """Yield candidate groups in location order, probing each tier on demand."""
    if image_path is None:
        return
    primary, legacy = annotation_stems(image_path, image_root, save_dir)
    stem = os.path.basename(primary).casefold()
    scanned_owners = (shared_stem_index.get(stem, {}) if shared_stem_index is not None else
                      {_path_key(path): path for path in scanned_images
                       if os.path.splitext(os.path.basename(_path_key(path)))[0].casefold() == stem})
    eligible = []
    for candidate in _sidecar_slots(primary, 'primary'):
        if candidate.format == LabelFileFormat.PASCAL_VOC and candidate.error is None:
            owners = _sharing_images(image_path, candidate.path, scanned_owners, image_root, save_dir)
            if len(owners) > 1:
                owner, candidate.error = _shared_voc_owner(candidate.path, image_path, owners)
                if candidate.error is None and (owner is None or _path_key(owner) != _path_key(image_path)):
                    if report_skip is not None:
                        reason = 'it belongs to "%s"' % owner if owner else 'its image owner is unknown'
                        if owner is None:
                            reason += '.' + _sharing_image_notice(_other_sharing_images(owners, image_path))
                        report_skip('Shared label %s not loaded: %s' % (candidate.path, reason))
                    continue
        eligible.append(candidate)
    yield eligible
    if legacy is None:
        return

    stem = os.path.normcase(os.path.basename(legacy))
    if stem_index is None:
        owners = {_path_key(path) for path in scanned_images
                  if os.path.normcase(os.path.splitext(os.path.basename(path))[0]) == stem}
    else:
        owners = stem_index.get(stem, set())
    unique_owner = owners == {_path_key(image_path)}
    if len(owners) > 1:
        ownership_reason = '%s is shared by %d images and the file has no image path' % (stem, len(owners))
    else:
        ownership_reason = 'the scan does not establish ownership of %s' % stem
    eligible = []
    for candidate in _sidecar_slots(legacy, 'legacy'):
        reason = ownership_reason
        if candidate.format == LabelFileFormat.PASCAL_VOC:
            valid, path = (read_legacy_voc_path(candidate.path)
                           if candidate.error is None else (False, None))
            if not valid:
                if path:
                    reason = ('its recorded image path (%s) is not a path on this system '
                              '(written on another computer or OS?)') % path
                else:
                    reason = 'it has invalid VOC image provenance'
            elif path is not None:
                if MainWindow.is_same_path(path, image_path):
                    eligible.append(candidate)
                    continue
                reason = 'it records another image path (%s)' % path
            elif unique_owner:
                eligible.append(candidate)
                continue
        elif unique_owner:
            eligible.append(candidate)
            continue
        if report_skip is not None:
            report_skip('Flat label %s not loaded: %s' % (candidate.path, reason))
    yield eligible


def _sidecar_slots(stem, location):
    candidates = []
    for format_, ext in SIDECAR_EXTENSIONS.items():
        path = stem + ext
        if os.path.normcase(os.path.basename(path)) == 'classes.txt':
            continue
        present, version, error = _probe_annotation(path)
        if present:
            candidates.append(_AnnotationCandidate(path, format_, location, version, error))
    return candidates


class WindowMixin(object):

    def menu(self, title, actions=None):
        menu = self.menuBar().addMenu(title)
        if actions:
            add_actions(menu, actions)
        return menu

    def toolbar(self, title, actions=None):
        toolbar = ToolBar(title)
        toolbar.setObjectName(u'%sToolBar' % title)
        # toolbar.setOrientation(Qt.Vertical)
        toolbar.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        if actions:
            add_actions(toolbar, actions)
        self.addToolBar(Qt.LeftToolBarArea, toolbar)
        return toolbar


class MainWindow(QMainWindow, WindowMixin):
    FIT_WINDOW, FIT_WIDTH, MANUAL_ZOOM = list(range(3))

    def __init__(self, default_filename=None, default_prefdef_class_file=None, default_save_dir=None,
                 *, class_file_explicit=None):
        super(MainWindow, self).__init__()
        self.setWindowTitle(__appname__)

        # Load setting in the main thread
        self.settings = Settings()
        self.settings.load()
        settings = self.settings

        self.os_name = platform.system()

        # Load string bundle for i18n
        self.string_bundle = StringBundle.get_bundle()
        get_str = lambda str_id: self.string_bundle.get_string(str_id)

        # Save as Pascal voc xml
        self.default_save_dir = default_save_dir
        # 명령줄 3번째 인자(save_dir). 시작 시 open_dir_dialog가 default_save_dir를
        # 연 폴더로 재설정할 때 이 값이 있으면 유지한다.
        self._cli_save_dir = default_save_dir
        self.label_file_format = settings.get(SETTING_LABEL_FILE_FORMAT, LabelFileFormat.PASCAL_VOC)
        # The format is unpickled from the settings file — a value from another
        # build (or a corrupted one) must not reach the format dispatchers.
        if not isinstance(self.label_file_format, LabelFileFormat):
            self.label_file_format = LabelFileFormat.PASCAL_VOC
        # COCO is a dataset-level format: one json for many images instead of a
        # per-image sidecar. None means "use the default target next to the
        # annotations" (see coco_dataset_target); Import/Export COCO... override it.
        self.coco_dataset_path = None
        self._clear_annotation_state()
        self._coco_inspection = None
        self._coco_reload_required = {}
        self._coco_save_notice = ''

        # For loading all image under a directory
        self.m_img_list = []
        self.dir_name = None
        self._annotation_scan_cache = None
        self.label_hist = []
        self._new_labels_since_clean = set()
        self.last_open_dir = None
        self.cur_img_idx = 0
        self.img_count = len(self.m_img_list)
        # Stack of classify (good/bad) moves so they can be undone with Ctrl+Z.
        # Backed by a WAL in SETTING_CLASSIFY_HISTORY for crash/restart recovery.
        self._committed_settings_data = settings.data.copy()
        self._triage_counts = {}
        self._triage_epoch = 0
        self.classify_history = []
        self._classify_refused_image = None
        self._classify_startup_notices = []
        # User-configurable classify categories: (shortcut, folder-suffix)
        # pairs, editable via File > Edit Classify Categories. Sanitize the
        # loaded value — a corrupted/hand-edited pickle must not be able to
        # crash __init__ (fall back to the defaults instead).
        default_targets = [('g', 'good'), ('b', 'bad')]
        try:
            raw_targets = settings.get(SETTING_CLASSIFY_TARGETS, default_targets)
            self.classify_targets = [(str(k), str(n)) for k, n in
                                     (t for t in raw_targets
                                      if isinstance(t, (list, tuple)) and len(t) == 2)] or default_targets
        except (TypeError, ValueError):
            self.classify_targets = default_targets

        # Whether we need to save or not.
        self.dirty = False
        self._settings_reset_in_progress = False
        self._close_accepted = False
        self._no_selection_slot = False
        self._beginner = True
        self.screencast = "https://github.com/youngunghan/labelImg#usage"

        self._class_file_explicit = (default_prefdef_class_file is not None
                                     if class_file_explicit is None else class_file_explicit)
        if default_prefdef_class_file is None:
            default_prefdef_class_file = bundled_class_file_path()
        self.predefined_classes_file = self.get_persistent_classes_file(default_prefdef_class_file)
        self.load_predefined_classes(self.predefined_classes_file)
        self.default_label = self.label_hist[0] if self.label_hist else None

        # Main widgets and related state.
        self.label_dialog = LabelDialog(parent=self, list_item=self.label_hist)

        self.items_to_shapes = {}
        self.shapes_to_items = {}
        self.prev_label_text = ''

        list_layout = QVBoxLayout()
        list_layout.setContentsMargins(0, 0, 0, 0)

        # Create a widget for using default label
        self.use_default_label_checkbox = QCheckBox(get_str('useDefaultLabel'))
        self.use_default_label_checkbox.setChecked(False)
        self.default_label_combo_box = DefaultLabelComboBox(self,items=self.label_hist)

        use_default_label_qhbox_layout = QHBoxLayout()
        use_default_label_qhbox_layout.addWidget(self.use_default_label_checkbox)
        use_default_label_qhbox_layout.addWidget(self.default_label_combo_box)
        use_default_label_container = QWidget()
        use_default_label_container.setLayout(use_default_label_qhbox_layout)

        # Create a widget for edit and diffc button
        self.diffc_button = QCheckBox(get_str('useDifficult'))
        self.diffc_button.setChecked(False)
        self.diffc_button.stateChanged.connect(self.button_state)
        self.edit_button = QToolButton()
        self.edit_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)

        # Add some of widgets to list_layout
        list_layout.addWidget(self.edit_button)
        list_layout.addWidget(self.diffc_button)
        list_layout.addWidget(use_default_label_container)

        # Create and add combobox for showing unique labels in group
        self.combo_box = ComboBox(self)
        list_layout.addWidget(self.combo_box)

        # Create and add a widget for showing current label items
        self.label_list = QListWidget()
        label_list_container = QWidget()
        label_list_container.setLayout(list_layout)
        self.label_list.itemActivated.connect(self.label_selection_changed)
        self.label_list.itemSelectionChanged.connect(self.label_selection_changed)
        self.label_list.itemDoubleClicked.connect(self.edit_label)
        # Connect to itemChanged to detect checkbox changes.
        self.label_list.itemChanged.connect(self.label_item_changed)
        list_layout.addWidget(self.label_list)



        self.dock = QDockWidget(get_str('boxLabelText'), self)
        self.dock.setObjectName(get_str('labels'))
        self.dock.setWidget(label_list_container)

        self.file_list_widget = QListWidget()
        self.file_list_widget.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.file_list_widget.itemDoubleClicked.connect(self.file_item_double_clicked)
        file_list_layout = QVBoxLayout()
        file_list_layout.setContentsMargins(0, 0, 0, 0)
        file_list_layout.addWidget(self.file_list_widget)
        file_list_container = QWidget()
        file_list_container.setLayout(file_list_layout)
        self.file_dock = QDockWidget(get_str('fileList'), self)
        self.file_dock.setObjectName(get_str('files'))
        self.file_dock.setWidget(file_list_container)

        self.zoom_widget = ZoomWidget()
        self.light_widget = LightWidget(get_str('lightWidgetTitle'))
        self.color_dialog = ColorDialog(parent=self)

        self.canvas = Canvas(parent=self)
        self.canvas.zoomRequest.connect(self.zoom_request)
        self.canvas.lightRequest.connect(self.light_request)

        scroll = QScrollArea()
        scroll.setWidget(self.canvas)
        scroll.setWidgetResizable(True)
        self.scroll_bars = {
            Qt.Vertical: scroll.verticalScrollBar(),
            Qt.Horizontal: scroll.horizontalScrollBar()
        }
        self.scroll_area = scroll
        self.canvas.scrollRequest.connect(self.scroll_request)

        self.canvas.newShape.connect(self.new_shape)
        self.canvas.shapeMoved.connect(self.on_shape_moved)
        self.canvas.selectionChanged.connect(self.shape_selection_changed)
        self.canvas.drawingPolygon.connect(self.toggle_drawing_sensitive)

        self.setCentralWidget(scroll)
        self.addDockWidget(Qt.RightDockWidgetArea, self.dock)
        self.addDockWidget(Qt.RightDockWidgetArea, self.file_dock)
        self.file_dock.setFeatures(QDockWidget.DockWidgetFloatable)

        self.dock_features = QDockWidget.DockWidgetClosable | QDockWidget.DockWidgetFloatable
        self.dock.setFeatures(self.dock.features() ^ self.dock_features)

        # Actions
        action = partial(new_action, self)
        quit = action(get_str('quit'), self.close,
                      'Ctrl+Q', 'quit', get_str('quitApp'))

        edit_classes = action(get_str('editDefaultClasses'), self.edit_default_classes,
                              'Ctrl+Shift+E', 'edit', get_str('editDefaultClassesDetail'))

        # (fork) COCO is dataset-level, so it needs its own entry points: the
        # per-image Open/Save actions cannot address a dataset json.
        import_coco = action(get_str('importCoco'), self.import_coco_dialog,
                             None, 'open', get_str('importCocoDetail'))
        export_coco = action(get_str('exportCoco'), self.export_coco_dialog,
                             None, 'save', get_str('exportCocoDetail'))

        open = action(get_str('openFile'), self.open_file,
                      'Ctrl+O', 'open', get_str('openFileDetail'))

        open_dir = action(get_str('openDir'), self.open_dir_dialog,
                          'Ctrl+u', 'open', get_str('openDir'))

        change_save_dir = action(get_str('changeSaveDir'), self.change_save_dir_dialog,
                                 'Ctrl+r', 'open', get_str('changeSavedAnnotationDir'))

        open_annotation = action(get_str('openAnnotation'), self.open_annotation_dialog,
                                 'Ctrl+Shift+O', 'open', get_str('openAnnotationDetail'))
        copy_prev_bounding = action(get_str('copyPrevBounding'), self.copy_previous_bounding_boxes, 'Ctrl+v', 'copy', get_str('copyPrevBounding'))

        open_next_image = action(get_str('nextImg'), self.open_next_image,
                                 'd', 'next', get_str('nextImgDetail'))

        open_prev_image = action(get_str('prevImg'), self.open_prev_image,
                                 'a', 'prev', get_str('prevImgDetail'))

        verify = action(get_str('verifyImg'), self.verify_image,
                        'space', 'verify', get_str('verifyImgDetail'))

        save = action(get_str('save'), self.save_file,
                      'Ctrl+S', 'save', get_str('saveDetail'), enabled=False)

        def get_format_meta(format):
            """
            returns a tuple containing (title, icon_name) of the selected format
            """
            if format == LabelFileFormat.PASCAL_VOC:
                return '&PascalVOC', 'format_voc'
            elif format == LabelFileFormat.YOLO:
                return '&YOLO', 'format_yolo'
            elif format == LabelFileFormat.CREATE_ML:
                return '&CreateML', 'format_createml'
            elif format == LabelFileFormat.COCO:
                return '&COCO', 'format_coco'
            # The caller indexes [0] while building the action, so returning None
            # for an unknown/missing format (it is unpickled from settings) would
            # crash the app on the next launch instead of just picking a default.
            return '&PascalVOC', 'format_voc'

        save_format = action(get_format_meta(self.label_file_format)[0],
                             self.change_format, 'Ctrl+Y',
                             get_format_meta(self.label_file_format)[1],
                             get_str('changeSaveFormat'), enabled=True)

        save_as = action(get_str('saveAs'), self.save_file_as,
                         'Ctrl+Shift+S', 'save-as', get_str('saveAsDetail'), enabled=False)

        close = action(get_str('closeCur'), self.close_file, 'Ctrl+W', 'close', get_str('closeCurDetail'))

        delete_image = action(get_str('deleteImg'), self.delete_image, 'Ctrl+Shift+D', 'close', get_str('deleteImgDetail'))

        # (fork) One classify action per user-configured (shortcut, name)
        # category — default g/good + b/bad, editable at runtime via
        # File > Edit Classify Categories.
        self.classify_actions = self.create_classify_actions()
        undo_sort = action(get_str('undoClassify'), self.undo_classify, 'Ctrl+Z', 'undo',
                           get_str('undoClassifyDetail'))
        edit_categories = action(get_str('editClassifyCategories'), self.edit_classify_categories,
                                 None, 'edit', get_str('editClassifyCategoriesDetail'))

        reset_all = action(get_str('resetAll'), self.reset_all, None, 'resetall', get_str('resetAllDetail'))

        color1 = action(get_str('boxLineColor'), self.choose_color1,
                        'Ctrl+L', 'color_line', get_str('boxLineColorDetail'))

        create_mode = action(get_str('crtBox'), self.set_create_mode,
                             'w', 'new', get_str('crtBoxDetail'), enabled=False)
        edit_mode = action(get_str('editBox'), self.set_edit_mode,
                           'Ctrl+J', 'edit', get_str('editBoxDetail'), enabled=False)

        create = action(get_str('crtBox'), partial(self.create_shape, Shape.RECT),
                        'w', 'new', get_str('crtBoxDetail'), enabled=False)
        create_polygon = action(get_str('crtPolygon'), partial(self.create_shape, Shape.POLYGON),
                                'Ctrl+P', 'new', get_str('crtPolygonDetail'), enabled=False)
        create_point = action(get_str('crtPoint'), partial(self.create_shape, Shape.POINT),
                              'Ctrl+K', 'new', get_str('crtPointDetail'), enabled=False)
        delete = action(get_str('delBox'), self.delete_selected_shape,
                        'Delete', 'delete', get_str('delBoxDetail'), enabled=False)
        copy = action(get_str('dupBox'), self.copy_selected_shape,
                      'Ctrl+D', 'copy', get_str('dupBoxDetail'),
                      enabled=False)

        advanced_mode = action(get_str('advancedMode'), self.toggle_advanced_mode,
                               'Ctrl+Shift+A', 'expert', get_str('advancedModeDetail'),
                               checkable=True)

        hide_all = action(get_str('hideAllBox'), partial(self.toggle_polygons, False),
                          'Ctrl+H', 'hide', get_str('hideAllBoxDetail'),
                          enabled=False)
        show_all = action(get_str('showAllBox'), partial(self.toggle_polygons, True),
                          'Ctrl+A', 'hide', get_str('showAllBoxDetail'),
                          enabled=False)

        help_default = action(get_str('tutorialDefault'), self.show_default_tutorial_dialog, None, 'help', get_str('tutorialDetail'))
        show_info = action(get_str('info'), self.show_info_dialog, None, 'help', get_str('info'))
        show_shortcut = action(get_str('shortcut'), self.show_shortcuts_dialog, None, 'help', get_str('shortcut'))

        zoom = QWidgetAction(self)
        zoom.setDefaultWidget(self.zoom_widget)
        self.zoom_widget.setWhatsThis(
            u"Zoom in or out of the image. Also accessible with"
            " %s and %s from the canvas." % (format_shortcut("Ctrl+[-+]"),
                                             format_shortcut("Ctrl+Wheel")))
        self.zoom_widget.setEnabled(False)

        zoom_in = action(get_str('zoomin'), partial(self.add_zoom, 10),
                         'Ctrl++', 'zoom-in', get_str('zoominDetail'), enabled=False)
        zoom_out = action(get_str('zoomout'), partial(self.add_zoom, -10),
                          'Ctrl+-', 'zoom-out', get_str('zoomoutDetail'), enabled=False)
        zoom_org = action(get_str('originalsize'), partial(self.set_zoom, 100),
                          'Ctrl+=', 'zoom', get_str('originalsizeDetail'), enabled=False)
        fit_window = action(get_str('fitWin'), self.set_fit_window,
                            'Ctrl+F', 'fit-window', get_str('fitWinDetail'),
                            checkable=True, enabled=False)
        fit_width = action(get_str('fitWidth'), self.set_fit_width,
                           'Ctrl+Shift+F', 'fit-width', get_str('fitWidthDetail'),
                           checkable=True, enabled=False)
        # Group zoom controls into a list for easier toggling.
        zoom_actions = (self.zoom_widget, zoom_in, zoom_out,
                        zoom_org, fit_window, fit_width)
        self.zoom_mode = self.MANUAL_ZOOM
        self.scalers = {
            self.FIT_WINDOW: self.scale_fit_window,
            self.FIT_WIDTH: self.scale_fit_width,
            # Set to one to scale to 100% when loading files.
            self.MANUAL_ZOOM: lambda: 1,
        }

        light = QWidgetAction(self)
        light.setDefaultWidget(self.light_widget)
        self.light_widget.setWhatsThis(
            u"Brighten or darken current image. Also accessible with"
            " %s and %s from the canvas." % (format_shortcut("Ctrl+Shift+[-+]"),
                                             format_shortcut("Ctrl+Shift+Wheel")))
        self.light_widget.setEnabled(False)

        light_brighten = action(get_str('lightbrighten'), partial(self.add_light, 10),
                                'Ctrl+Shift++', 'light_lighten', get_str('lightbrightenDetail'), enabled=False)
        light_darken = action(get_str('lightdarken'), partial(self.add_light, -10),
                              'Ctrl+Shift+-', 'light_darken', get_str('lightdarkenDetail'), enabled=False)
        light_org = action(get_str('lightreset'), partial(self.set_light, 50),
                           'Ctrl+Shift+=', 'light_reset', get_str('lightresetDetail'), checkable=True, enabled=False)
        light_org.setChecked(True)

        # Group light controls into a list for easier toggling.
        light_actions = (self.light_widget, light_brighten,
                         light_darken, light_org)

        edit = action(get_str('editLabel'), self.edit_label,
                      'Ctrl+E', 'edit', get_str('editLabelDetail'),
                      enabled=False)
        self.edit_button.setDefaultAction(edit)

        shape_line_color = action(get_str('shapeLineColor'), self.choose_shape_line_color,
                                  icon='color_line', tip=get_str('shapeLineColorDetail'),
                                  enabled=False)
        shape_fill_color = action(get_str('shapeFillColor'), self.choose_shape_fill_color,
                                  icon='color', tip=get_str('shapeFillColorDetail'),
                                  enabled=False)

        labels = self.dock.toggleViewAction()
        labels.setText(get_str('showHide'))
        labels.setShortcut('Ctrl+Shift+L')

        # Label list context menu.
        label_menu = QMenu()
        add_actions(label_menu, (edit, delete))
        self.label_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.label_list.customContextMenuRequested.connect(
            self.pop_label_list_menu)

        # Draw squares/rectangles
        self.draw_squares_option = QAction(get_str('drawSquares'), self)
        self.draw_squares_option.setShortcut('Ctrl+Shift+R')
        self.draw_squares_option.setCheckable(True)
        self.draw_squares_option.setChecked(settings.get(SETTING_DRAW_SQUARE, False))
        self.draw_squares_option.triggered.connect(self.toggle_draw_square)
        self.toggle_draw_square()
        self.canvas.focusLost.connect(self.toggle_draw_square)

        # (fork) ML assist. Wiring only: the service runs the model off the UI
        # thread, the controller owns every AI behaviour (actions, threshold,
        # accept/reject). Both are built before the action Struct below because
        # the controller's actions have to go into onLoadActive with the rest.
        self.inference_service = InferenceService(self)
        self.assist = AssistController(self, self.inference_service)
        self.canvas.drawingFinished.connect(self.assist.drain_suggestions)
        self.assist_actions = self.assist.create_actions()
        add_actions(label_menu, (None,) + self.assist.context_menu_actions())

        # Store actions for further handling.
        self.actions = Struct(save=save, save_format=save_format, saveAs=save_as, open=open, close=close, resetAll=reset_all, deleteImg=delete_image,
                              classifyActions=self.classify_actions, undoSort=undo_sort, editCategories=edit_categories,
                              lineColor=color1, create=create, createPolygon=create_polygon, createPoint=create_point,
                              delete=delete, edit=edit, copy=copy,
                              createMode=create_mode, editMode=edit_mode, advancedMode=advanced_mode,
                              shapeLineColor=shape_line_color, shapeFillColor=shape_fill_color,
                              zoom=zoom, zoomIn=zoom_in, zoomOut=zoom_out, zoomOrg=zoom_org,
                              fitWindow=fit_window, fitWidth=fit_width,
                              zoomActions=zoom_actions,
                              lightBrighten=light_brighten, lightDarken=light_darken, lightOrg=light_org,
                              lightActions=light_actions,
                              fileMenuActions=(
                                  open, open_dir, save, save_as, close, reset_all, quit),
                              beginner=(), advanced=(),
                              editMenu=(edit, copy, delete, verify,
                                        None, color1, self.draw_squares_option),
                              beginnerContext=(create, create_polygon, create_point, edit, copy, delete, None)
                              + self.assist.context_menu_actions(),
                              advancedContext=(create_mode, create_polygon, create_point, edit_mode, edit, copy,
                                               delete, shape_line_color, shape_fill_color, None)
                              + self.assist.context_menu_actions(),
                              assistActions=self.assist_actions,
                              onLoadActive=(
                                  close, create, create_polygon, create_point, create_mode, edit_mode)
                              + tuple(self.classify_actions)
                              + tuple(self.assist.load_active_actions()),
                              onShapesPresent=(save_as, hide_all, show_all))

        self.menus = Struct(
            file=self.menu(get_str('menu_file')),
            edit=self.menu(get_str('menu_edit')),
            view=self.menu(get_str('menu_view')),
            ai=self.menu(get_str('menu_ai')),
            help=self.menu(get_str('menu_help')),
            recentFiles=QMenu(get_str('menu_openRecent')),
            labelList=label_menu)

        # Auto saving : Enable auto saving if pressing next
        self.auto_saving = QAction(get_str('autoSaveMode'), self)
        self.auto_saving.setCheckable(True)
        self.auto_saving.setChecked(settings.get(SETTING_AUTO_SAVE, False))
        # Sync single class mode from PR#106
        self.single_class_mode = QAction(get_str('singleClsMode'), self)
        self.single_class_mode.setShortcut("Ctrl+Shift+C")
        self.single_class_mode.setCheckable(True)
        self.single_class_mode.setChecked(settings.get(SETTING_SINGLE_CLASS, False))
        self.lastLabel = None
        # Add option to enable/disable labels being displayed at the top of bounding boxes
        self.display_label_option = QAction(get_str('displayLabel'), self)
        self.display_label_option.setShortcut("Ctrl+Shift+P")
        self.display_label_option.setCheckable(True)
        self.display_label_option.setChecked(settings.get(SETTING_PAINT_LABEL, False))
        self.display_label_option.triggered.connect(self.toggle_paint_labels_option)

        add_actions(self.menus.file,
                    (open, open_dir, change_save_dir, open_annotation, import_coco, export_coco, copy_prev_bounding, self.menus.recentFiles, save, save_format, save_as, close, reset_all, delete_image)
                    + tuple(self.classify_actions)
                    + (undo_sort, edit_categories, edit_classes, quit))
        add_actions(self.menus.ai, tuple(self.assist_actions))
        add_actions(self.menus.help, (help_default, show_info, action(get_str('aboutQt'), self.show_about_qt_dialog, None, 'help', get_str('aboutQtDetail')), show_shortcut))
        add_actions(self.menus.view, (
            self.auto_saving,
            self.single_class_mode,
            self.display_label_option,
            labels, advanced_mode, None,
            hide_all, show_all, None,
            zoom_in, zoom_out, zoom_org, None,
            fit_window, fit_width, None,
            light_brighten, light_darken, light_org))

        self.menus.file.aboutToShow.connect(self.update_file_menu)

        # Custom context menu for the canvas widget:
        add_actions(self.canvas.menus[0], self.actions.beginnerContext)
        add_actions(self.canvas.menus[1], (
            action(self.string_bundle.get_string('str5CopyHere'), self.copy_shape),
            action(self.string_bundle.get_string('str5MoveHere'), self.move_shape)))

        self.tools = self.toolbar('Tools')
        self.actions.beginner = (
            open, open_dir, change_save_dir, open_next_image, open_prev_image, verify, save, save_format, None, create, copy, delete, None,
            zoom_in, zoom, zoom_out, fit_window, fit_width, None,
            light_brighten, light, light_darken, light_org)

        self.actions.advanced = (
            open, open_dir, change_save_dir, open_next_image, open_prev_image, verify, save, save_format, None,
            create_mode, edit_mode, None,
            hide_all, show_all)

        self.statusBar().showMessage('%s started.' % __appname__)
        self.statusBar().show()

        # Application state.
        self.image = QImage()
        self.file_path = None
        self.last_open_dir = None
        self.recent_files = []
        self.max_recent = 7
        self.line_color = None
        self.fill_color = None
        self.zoom_level = 100
        self.fit_window = False
        # Add Chris
        self.difficult = False

        if settings.get(SETTING_RECENT_FILES):
            self.recent_files = settings.get(SETTING_RECENT_FILES)

        size = settings.get(SETTING_WIN_SIZE, QSize(600, 500))
        position = QPoint(0, 0)
        saved_position = settings.get(SETTING_WIN_POSE, position)
        # Fix the multiple monitors issue
        for screen in QGuiApplication.screens():
            if screen.availableGeometry().contains(saved_position):
                position = saved_position
                break
        self.resize(size)
        self.move(position)
        save_dir = settings.get(SETTING_SAVE_DIR, None)
        self.last_open_dir = settings.get(SETTING_LAST_OPEN_DIR, None)
        if self.default_save_dir is None and save_dir is not None and os.path.exists(save_dir):
            self.default_save_dir = save_dir
            self.statusBar().showMessage('%s started. Annotation will be saved to %s' %
                                         (__appname__, self.default_save_dir))
            self.statusBar().show()

        self.restoreState(settings.get(SETTING_WIN_STATE, QByteArray()))
        Shape.line_color = self.line_color = QColor(settings.get(SETTING_LINE_COLOR, DEFAULT_LINE_COLOR))
        Shape.fill_color = self.fill_color = QColor(settings.get(SETTING_FILL_COLOR, DEFAULT_FILL_COLOR))
        self.canvas.set_drawing_color(self.line_color)
        # Add chris
        Shape.difficult = self.difficult

        def xbool(x):
            return bool(x)

        if xbool(settings.get(SETTING_ADVANCE_MODE, False)):
            self.actions.advancedMode.setChecked(True)
            self.toggle_advanced_mode()

        # Populate the File menu dynamically.
        self.update_file_menu()

        # Since loading the file may take some time, make sure it runs in the background.
        # 디렉터리 인자는 아래 open_dir_dialog(silent=True)가 임포트하므로 여기서는
        # 단일 파일 경로만 큐에 올린다(같은 폴더 중복 임포트 방지).
        if default_filename and not os.path.isdir(default_filename):
            self.queue_event(partial(self.load_file, default_filename))

        # Callbacks:
        self.zoom_widget.valueChanged.connect(self.paint_canvas)
        self.light_widget.valueChanged.connect(self.paint_canvas)

        self.populate_mode_actions()

        # Display cursor coordinates at the right of status bar
        self.label_coordinates = QLabel('')
        self.statusBar().addPermanentWidget(self.label_coordinates)

        # (fork) Active-learning triage: the current image's uncertainty
        # rank/score, kept in sync by AssistController.refresh_actions on
        # every navigation. Wiring only -- see AssistController.
        # create_status_widget / _update_score_label for the behaviour.
        self.statusBar().addPermanentWidget(self.assist.create_status_widget())

        # (fork) Triage UX #11: remaining / per-category / undo depth readout.
        self.triage_stats_label = QLabel('')
        self.statusBar().addPermanentWidget(self.triage_stats_label)

        # (fork) Triage UX #12: load & non-destructively reconcile persisted WAL.
        self._load_and_reconcile_classify_history()
        if self.classify_history and hasattr(self.actions, 'undoSort'):
            self.actions.undoSort.setEnabled(True)
        self._update_triage_stats()
        if self._classify_startup_notices:
            self.status(' '.join(self._classify_startup_notices), delay=12000)

        # Open Dir if default file
        if default_filename and os.path.isdir(default_filename):
            self.open_dir_dialog(dir_path=default_filename, silent=True)

    def changeEvent(self, event):
        # A dialog or another window can receive the Ctrl release.
        if event.type() == QEvent.ActivationChange and not self.isActiveWindow():
            self.toggle_draw_square()
        super().changeEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key_Control:
            self.toggle_draw_square()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Control:
            # Draw squares while Ctrl is held.
            self.canvas.set_drawing_shape_to_square(True)

    # Support Functions #
    def set_format(self, save_format):
        if save_format == FORMAT_PASCALVOC:
            self.actions.save_format.setText(FORMAT_PASCALVOC)
            self.actions.save_format.setIcon(new_icon("format_voc"))
            self.label_file_format = LabelFileFormat.PASCAL_VOC
            LabelFile.suffix = XML_EXT

        elif save_format == FORMAT_YOLO:
            self.actions.save_format.setText(FORMAT_YOLO)
            self.actions.save_format.setIcon(new_icon("format_yolo"))
            self.label_file_format = LabelFileFormat.YOLO
            LabelFile.suffix = TXT_EXT

        elif save_format == FORMAT_CREATEML:
            self.actions.save_format.setText(FORMAT_CREATEML)
            self.actions.save_format.setIcon(new_icon("format_createml"))
            self.label_file_format = LabelFileFormat.CREATE_ML
            LabelFile.suffix = JSON_EXT

        elif save_format == FORMAT_COCO:
            self.actions.save_format.setText(FORMAT_COCO)
            self.actions.save_format.setIcon(new_icon("format_coco"))
            self.label_file_format = LabelFileFormat.COCO
            LabelFile.suffix = JSON_EXT

    def change_format(self):
        if self.label_file_format == LabelFileFormat.PASCAL_VOC:
            self.set_format(FORMAT_YOLO)
        elif self.label_file_format == LabelFileFormat.YOLO:
            self.set_format(FORMAT_CREATEML)
        elif self.label_file_format == LabelFileFormat.CREATE_ML:
            self.set_format(FORMAT_COCO)
        elif self.label_file_format == LabelFileFormat.COCO:
            self.set_format(FORMAT_PASCALVOC)
        else:
            raise ValueError('Unknown label file format.')
        self.set_dirty()

    @staticmethod
    def is_same_path(left, right):
        # Windows paths are case-insensitive, so a plain != would treat
        # C:\dir\annotations.json and c:\dir\Annotations.json as two datasets.
        return _path_key(left) == _path_key(right)

    def _annotation_scan(self):
        """Index image ownership and YOLO output candidates for this scan."""
        save_root = self.default_save_dir or self.dir_name
        if save_root:
            save_root = os.path.abspath(save_root)
        roots = (self.dir_name, self.default_save_dir)
        cached = self._annotation_scan_cache
        if cached is not None and cached[0] is self.m_img_list and cached[1] == roots:
            return cached[2]

        image_keys = set()
        stem_index = {}
        shared_stem_index = {}
        dictionaries = {}
        orphans = {}
        flat_paths = []
        sidecar_stems = {}
        for path in self.m_img_list or ():
            image_key = _path_key(path)
            image_keys.add(image_key)
            name = os.path.splitext(os.path.basename(path))[0]
            stem_index.setdefault(os.path.normcase(name), set()).add(image_key)
            shared_stem_index.setdefault(name.casefold(), {}).setdefault(image_key, path)
            sidecar_stems[image_key] = annotation_stems(path, *roots)
            stem, _ = sidecar_stems[image_key]
            dictionary = os.path.join(os.path.dirname(stem), 'classes.txt')
            key = _path_key(dictionary)
            dictionaries[key] = dictionary
            orphans.setdefault(key, {})[stem + TXT_EXT] = None
            if save_root:
                flat_paths.append(os.path.join(save_root, name + TXT_EXT))
        governed_orphans = orphans.copy()
        if flat_paths:
            root_key = _path_key(os.path.join(save_root, 'classes.txt'))
            governed_orphans[root_key] = dict.fromkeys((*orphans.get(root_key, ()), *flat_paths))

        scan = _AnnotationScan(image_keys, stem_index, shared_stem_index, tuple(dictionaries.values()), orphans,
                               governed_orphans, sidecar_stems)
        self._annotation_scan_cache = self.m_img_list, roots, scan
        return scan

    def yolo_dataset_classes_context(self, image_path, annotation_path):
        """Supply dictionary locations and potential orphans for a YOLO save."""
        annotation_dir = os.path.dirname(os.path.abspath(annotation_path))
        save_root = self.default_save_dir or self.dir_name
        scan = self._annotation_scan()
        governed = (self.dir_name and _path_key(image_path) in scan.image_keys
                    and _path_is_within(image_path, self.dir_name)
                    and _path_is_within(annotation_path, save_root))
        if governed:
            root = os.path.abspath(save_root)
            return dict(dataset_classes_paths=scan.dictionaries,
                        root_classes_path=os.path.join(root, 'classes.txt'),
                        orphan_annotation_paths=scan.governed_orphans)

        # A local save only checks mapped and adjacent images in its own folder.
        # Defer the directory read until the writer needs to seed its dictionary.
        key = _path_key(os.path.join(annotation_dir, 'classes.txt'))

        def local_orphans():
            yield from scan.orphans.get(key, ())
            try:
                names = os.listdir(annotation_dir)
            except FileNotFoundError:
                names = ()
            extensions = _image_extensions()
            for name in sorted(names):
                if name.lower().endswith(extensions) and os.path.isfile(os.path.join(annotation_dir, name)):
                    yield os.path.join(annotation_dir, os.path.splitext(name)[0] + TXT_EXT)

        return dict(orphan_annotation_paths={key: local_orphans()})

    def coco_dataset_target(self, file_path=None):
        """Path of the single COCO dataset json this session writes into.

        Unlike the other formats there is no per-image sidecar to derive from
        the image stem, so the target is a fixed dataset file: whatever the user
        picked via Import/Export COCO..., else annotations.json in the save dir
        (falling back to the image's own directory when no save dir is set).
        """
        if self.coco_dataset_path:
            return self.coco_dataset_path

        base_dir = self.default_save_dir
        if not base_dir:
            reference_path = file_path or self.file_path
            base_dir = os.path.dirname(reference_path) if reference_path else None
        if not base_dir:
            return None
        return os.path.join(base_dir, COCO_DEFAULT_DATASET_NAME)

    def batch_annotation_target(self, image_path):
        """Resolve ``(target_path, existing_reason)`` for safe batch auto-labeling.

        Checks existing annotations across ALL formats (sidecars and COCO) so an
        image labeled in another format is skipped rather than double-labeled.
        """
        for group in self._sidecar_groups(image_path):
            sidecars, dataset = self._split_coco_candidates(group)
            if sidecars:
                return sidecars[0].path, 'existing sidecar'
            if dataset is not None:
                return dataset.path, 'existing COCO dataset'

        coco_target = self.coco_dataset_target(image_path)
        if self.label_file_format == LabelFileFormat.COCO and coco_target is None:
            raise ValueError('No COCO dataset target available.')

        coco_candidates = []
        seen_coco_keys = set()
        raw_coco_paths = [coco_target]
        if self.default_save_dir:
            raw_coco_paths.append(os.path.join(self.default_save_dir, COCO_DEFAULT_DATASET_NAME))
        image_dir = os.path.dirname(image_path)
        if image_dir:
            raw_coco_paths.append(os.path.join(image_dir, COCO_DEFAULT_DATASET_NAME))
        for candidate_coco in raw_coco_paths:
            if not candidate_coco:
                continue
            key = _annotation_key(candidate_coco)
            if key in seen_coco_keys:
                continue
            seen_coco_keys.add(key)
            coco_candidates.append(candidate_coco)

        for candidate_coco in coco_candidates:
            if not os.path.lexists(candidate_coco):
                continue
            is_active_target = (
                coco_target is not None
                and _annotation_key(candidate_coco) == _annotation_key(coco_target)
                and (self.label_file_format == LabelFileFormat.COCO or self.coco_dataset_path)
            )
            if not (is_active_target or is_coco_json(candidate_coco)):
                continue
            data = load_coco_dataset(candidate_coco)
            writer = COCOWriter('', os.path.basename(image_path), (1, 1),
                                local_img_path=image_path, scan_images=self.m_img_list)
            entry = writer.prepare_image(data, candidate_coco)[2]
            if entry is not None:
                return candidate_coco, 'existing COCO entry'

        if self.label_file_format == LabelFileFormat.COCO:
            return coco_target, ''

        stem, _ = annotation_stems(image_path, self.dir_name, self.default_save_dir)
        suffix = SIDECAR_EXTENSIONS.get(self.label_file_format)
        if suffix is None:
            raise ValueError('Unsupported label file format: %s' % self.label_file_format)
        target = stem + suffix
        if self.label_file_format == LabelFileFormat.YOLO and os.path.normcase(os.path.basename(target)) == 'classes.txt':
            raise ValueError('Refusing to overwrite YOLO dictionary classes.txt.')

        if self.label_file_format in (
            LabelFileFormat.PASCAL_VOC,
            LabelFileFormat.YOLO,
            LabelFileFormat.CREATE_ML,
        ):
            scanned = self._annotation_scan().shared_stem_index.get(
                os.path.splitext(os.path.basename(image_path))[0].casefold(), {})
            owners = _sharing_images(image_path, target, scanned, self.dir_name, self.default_save_dir)
            if len(owners) > 1:
                raise ValueError('Shared annotation filename conflict for "%s".' % image_path)

        if os.path.lexists(target):
            return target, 'existing target sidecar'
        return target, ''

    @staticmethod
    def batch_observe_annotation_target(path):
        return _observe_annotation_target(path)

    @staticmethod
    def batch_require_annotation_current(path, observed):
        MainWindow._require_annotation_target_current(path, observed)

    def no_shapes(self):
        return not self.items_to_shapes

    def toggle_advanced_mode(self, value=True):
        self._beginner = not value
        self.canvas.cancel_drawing()
        self.canvas.set_editing(True)
        self.populate_mode_actions()
        self.edit_button.setVisible(not value)
        if value:
            self.actions.createMode.setEnabled(True)
            self.actions.editMode.setEnabled(False)
            self.dock.setFeatures(self.dock.features() | self.dock_features)
        else:
            self.dock.setFeatures(self.dock.features() ^ self.dock_features)

    def populate_mode_actions(self):
        if self.beginner():
            tool, menu = self.actions.beginner, self.actions.beginnerContext
        else:
            tool, menu = self.actions.advanced, self.actions.advancedContext
        self.tools.clear()
        add_actions(self.tools, tool)
        self.canvas.menus[0].clear()
        add_actions(self.canvas.menus[0], menu)
        self.menus.edit.clear()
        actions = (self.actions.create, self.actions.createPolygon, self.actions.createPoint) if self.beginner()\
            else (self.actions.createMode, self.actions.createPolygon, self.actions.createPoint, self.actions.editMode)
        add_actions(self.menus.edit, actions + self.actions.editMenu)

    def set_beginner(self):
        self.tools.clear()
        add_actions(self.tools, self.actions.beginner)

    def set_advanced(self):
        self.tools.clear()
        add_actions(self.tools, self.actions.advanced)

    def set_dirty(self):
        self.dirty = True
        self.actions.save.setEnabled(True)

    def set_clean(self):
        self.dirty = False
        self._new_labels_since_clean.clear()
        self.actions.save.setEnabled(False)
        if self.canvas.current is None and not self.canvas.drawing():
            self.actions.create.setEnabled(True)
            self.actions.createMode.setEnabled(True)
            self.actions.createPolygon.setEnabled(True)
            self.actions.createPoint.setEnabled(True)

    def toggle_actions(self, value=True):
        """Enable/Disable widgets which depend on an opened image."""
        for z in self.actions.zoomActions:
            z.setEnabled(value)
        for z in self.actions.lightActions:
            z.setEnabled(value)
        for action in self.actions.onLoadActive:
            action.setEnabled(value)
        # Must come AFTER the loop above: an image being open is necessary but
        # not sufficient for the AI actions (no model backend => they stay off),
        # and the loop would have just re-enabled them.
        self.assist.refresh_actions()

    def queue_event(self, function):
        QTimer.singleShot(0, function)

    def status(self, message, delay=5000):
        self.statusBar().showMessage(message, delay)

    def reset_state(self):
        if getattr(self, 'assist', None) is not None:
            self.assist.reset_document()
        self._clear_annotation_state()
        self.items_to_shapes.clear()
        self.shapes_to_items.clear()
        was_blocked = self.label_list.blockSignals(True)
        try:
            self.label_list.clear()
        finally:
            self.label_list.blockSignals(was_blocked)
        self.file_path = None
        self.image = QImage()
        self.image_data = None
        self.label_file = None
        self.canvas.reset_state()
        self.label_coordinates.clear()
        self.combo_box.cb.clear()

    def current_item(self):
        items = self.label_list.selectedItems()
        if items:
            return items[0]
        return None

    def add_recent_file(self, file_path):
        if file_path in self.recent_files:
            self.recent_files.remove(file_path)
        elif len(self.recent_files) >= self.max_recent:
            self.recent_files.pop()
        self.recent_files.insert(0, file_path)

    def beginner(self):
        return self._beginner

    def advanced(self):
        return not self.beginner()

    def show_tutorial_dialog(self, browser='default', link=None):
        if link is None:
            link = self.screencast

        if browser.lower() == 'default':
            wb.open(link, new=2)
        elif browser.lower() == 'chrome' and self.os_name == 'Windows':
            if shutil.which(browser.lower()):  # 'chrome' not in wb._browsers in windows
                wb.register('chrome', None, wb.BackgroundBrowser('chrome'))
            else:
                chrome_path="D:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe"
                if os.path.isfile(chrome_path):
                    wb.register('chrome', None, wb.BackgroundBrowser(chrome_path))
            try:
                wb.get('chrome').open(link, new=2)
            except Exception:
                wb.open(link, new=2)
        elif browser.lower() in wb._browsers:
            wb.get(browser.lower()).open(link, new=2)

    def show_default_tutorial_dialog(self):
        self.show_tutorial_dialog(browser='default')

    def show_info_dialog(self):
        import PySide6
        from PySide6.QtCore import qVersion
        from libs.app_info import build_info_dialog_text
        QMessageBox.information(self, self.string_bundle.get_string('info'), build_info_dialog_text(__appname__, qt_version=qVersion(), pyside_version=PySide6.__version__))

    def show_shortcuts_dialog(self):
        self.show_tutorial_dialog(browser='default', link='https://github.com/youngunghan/labelImg#hotkeys')

    def create_shape(self, shape_type=Shape.RECT):
        self.canvas.set_create_shape_type(shape_type)
        self.canvas.set_editing(False)
        self.actions.create.setEnabled(False)
        self.actions.createMode.setEnabled(False)
        self.actions.createPolygon.setEnabled(False)
        self.actions.createPoint.setEnabled(False)
        if not self.beginner():
            self.actions.editMode.setEnabled(True)

    def toggle_drawing_sensitive(self, drawing=True):
        """In the middle of drawing, toggling between modes should be disabled."""
        self.actions.editMode.setEnabled(not drawing)
        if drawing:
            self.actions.create.setEnabled(False)
            self.actions.createMode.setEnabled(False)
            self.actions.createPolygon.setEnabled(False)
            self.actions.createPoint.setEnabled(False)
        else:
            if self.beginner():
                # Cancel creation.
                print('Cancel creation.')
                self.canvas.set_editing(True)
                self.canvas.restore_cursor()
            self.actions.create.setEnabled(True)
            self.actions.createMode.setEnabled(True)
            self.actions.createPolygon.setEnabled(True)
            self.actions.createPoint.setEnabled(True)

    def toggle_draw_mode(self, edit=True):
        self.canvas.set_editing(edit)
        self.actions.createMode.setEnabled(edit)
        self.actions.editMode.setEnabled(not edit)
        if edit:
            self.actions.create.setEnabled(True)
            self.actions.createPolygon.setEnabled(True)
            self.actions.createPoint.setEnabled(True)

    def set_create_mode(self):
        assert self.advanced()
        self.canvas.set_create_shape_type(Shape.RECT)
        self.toggle_draw_mode(False)

    def set_edit_mode(self):
        assert self.advanced()
        self.toggle_draw_mode(True)
        self.label_selection_changed()

    def update_file_menu(self):
        curr_file_path = self.file_path

        def exists(filename):
            return os.path.exists(filename)
        menu = self.menus.recentFiles
        menu.clear()
        files = [f for f in self.recent_files if f !=
                 curr_file_path and exists(f)]
        for i, f in enumerate(files):
            icon = new_icon('labels')
            action = QAction(
                icon, '&%d %s' % (i + 1, QFileInfo(f).fileName()), self)
            action.triggered.connect(partial(self.load_recent, f))
            menu.addAction(action)

    def pop_label_list_menu(self, point):
        self.menus.labelList.exec(self.label_list.mapToGlobal(point))

    def edit_label(self):
        if self.canvas.prompt_mode or not self.canvas.editing():
            return
        item = self.current_item()
        if not item or self.items_to_shapes[item].coco_crowd:
            return
        shape = self.items_to_shapes[item]
        original = item.text()
        with self.assist.hold_suggestions():
            text = self.label_dialog.pop_up(original)
            if text is None or text == original or self.shapes_to_items.get(shape) is not item:
                return
            item.setText(text)
            item.setBackground(generate_color_by_text(text))
            self.assist.promote_shape(shape)
            self.update_combo_box()

    def on_shape_moved(self, shape, before):
        if shape.points != before and not self.assist.promote_shape(shape):
            self.set_dirty()

    # Tzutalin 20160906 : Add file list and dock to move faster
    def file_item_double_clicked(self, item=None):
        widget = self.file_list_widget

        def restore_selection():
            widget.clearSelection()
            index = self.m_img_list.index(self.file_path) if self.file_path in self.m_img_list else -1
            widget.setCurrentRow(index)

        # Scored rows can display a rank and score beside the path.
        row = widget.row(item) if item is not None else -1
        if not 0 <= row < len(self.m_img_list) or not self.m_img_list[row]:
            restore_selection()
            return
        filename = self.m_img_list[row]

        notice = ''
        if self.auto_saving.isChecked():
            if self.default_save_dir is None:
                self.change_save_dir_dialog(reload_annotations=False)
                restore_selection()
                return
            if self.dirty:
                if not self.save_file(autosave=True):
                    restore_selection()
                    return
                notice = self._coco_save_notice
        elif not self.may_continue():
            restore_selection()
            return

        self.load_file(filename)
        if notice:
            self.status('%s %s' % (self.statusBar().currentMessage(), notice))

    def button_state(self):
        """Apply the difficult checkbox to the selected label."""
        if self.canvas.prompt_mode or not self.canvas.editing():
            return

        shape = self.items_to_shapes.get(self.current_item())
        difficult = self.diffc_button.isChecked()
        if shape is not None and difficult != shape.difficult:
            shape.difficult = difficult
            self.set_dirty()

    # React to canvas signals.
    def shape_selection_changed(self, selected=False):
        if self._no_selection_slot:
            self._no_selection_slot = False
        else:
            shape = self.canvas.selected_shape
            if shape:
                self.shapes_to_items[shape].setSelected(True)
            else:
                self.label_list.clearSelection()
        editable = selected and self.canvas.editable_selection()
        self.actions.delete.setEnabled(editable)
        self.actions.copy.setEnabled(editable)
        self.actions.edit.setEnabled(editable)
        self.actions.shapeLineColor.setEnabled(selected)
        self.actions.shapeFillColor.setEnabled(selected)
        if getattr(self, 'assist', None) is not None:
            self.assist.refresh_actions()

    def add_label(self, shape):
        shape.paint_label = self.display_label_option.isChecked()
        item = HashableQListWidgetItem(shape.label)
        item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
        item.setCheckState(Qt.Checked)
        if shape.coco_crowd:
            item.setToolTip(self.string_bundle.get_string('str5CocoCrowdTooltip'))
        item.setBackground(generate_color_by_text(shape.label))
        self.items_to_shapes[item] = shape
        self.shapes_to_items[shape] = item
        self.label_list.addItem(item)
        for action in self.actions.onShapesPresent:
            action.setEnabled(True)
        self.update_combo_box()

    def remove_label(self, shape):
        if shape is None:
            # print('rm empty label')
            return
        item = self.shapes_to_items[shape]
        self.label_list.takeItem(self.label_list.row(item))
        del self.shapes_to_items[shape]
        del self.items_to_shapes[item]
        self.update_combo_box()
        # EVERY removal is reported to the controller — including the ones it did
        # not ask for (the ordinary "Delete RectBox" on a suggestion). Otherwise
        # it keeps a reference to a shape that has left the canvas, and the next
        # threshold change deletes it a second time (canvas.delete_selected ->
        # list.remove -> ValueError). Guarded: this can run before __init__ has
        # built the controller.
        if getattr(self, 'assist', None) is not None:
            self.assist.discard_shape(shape)

    def load_labels(self, shapes, *, coco=None, previous=False):
        # REPLACE, never append: canvas.load_shapes() at the end of this method
        # swaps canvas.shapes out wholesale, so the label list has to be swapped
        # too. Appending onto whatever was already there leaves items whose shapes
        # are no longer on the canvas — selecting or deleting one of those reaches
        # canvas.delete_selected() -> list.remove(x) with x not in the list
        # (ValueError), and a save silently omits them. load_file() resets first,
        # but File > Import COCO... and copy_previous_bounding_boxes do not, which
        # is what made this reachable.
        if getattr(self, 'assist', None) is not None:
            self.assist.reset_document()
        self._coco_context = None
        self._coco_display_path = coco.source if coco is not None else None
        self.canvas.de_select_shape()
        self.canvas.un_highlight()
        self.canvas.selected_shape_copy = None
        self.canvas.visible.clear()
        self.items_to_shapes.clear()
        self.shapes_to_items.clear()
        was_blocked = self.label_list.blockSignals(True)
        try:
            self.label_list.clear()
        finally:
            self.label_list.blockSignals(was_blocked)
        s = []
        records = {}
        for index, (label, points, line_color, fill_color, difficult) in enumerate(shapes):
            shape_type = (coco.shape_types[index]
                          if coco is not None and index < len(coco.shape_types) else Shape.RECT)
            point_visibility = (coco.point_visibilities[index]
                                if coco is not None and index < len(coco.point_visibilities) else None)
            shape = Shape(label=label, shape_type=shape_type, point_visibility=point_visibility)
            if coco is not None:
                ordinal, shape.coco_crowd = coco.shape_metadata[index]
            for x, y in points:

                # Ensure the labels are within the bounds of the image. If not, fix them.
                x, y, snapped = self.canvas.snap_point_to_canvas(x, y)
                if snapped:
                    self.set_dirty()

                shape.add_point(QPointF(x, y))
            shape.difficult = difficult
            shape.close()
            s.append(shape)
            if coco is not None and coco.entry is not None:
                records[shape] = _COCOShapeRecord(ordinal, label, self._shape_geometry_key(shape))

            if line_color:
                shape.line_color = QColor(*line_color)
            else:
                shape.line_color = generate_color_by_text(label)

            if fill_color:
                shape.fill_color = QColor(*fill_color)
            else:
                shape.fill_color = generate_color_by_text(label)

            self.add_label(shape)
        self.update_combo_box()
        self.canvas.load_shapes(s)
        self._loaded_box_bounds = {} if previous else {shape: self._shape_geometry_key(shape) for shape in s}
        if coco is not None and coco.entry is not None:
            self._coco_context = _COCOContext(coco.observed, _annotation_key(self.file_path), coco.entry, records)

    @staticmethod
    def _shape_bounds(shape):
        xs = [point.x() for point in shape.points]
        ys = [point.y() for point in shape.points]
        return min(xs), min(ys), max(xs), max(ys)

    @staticmethod
    def _shape_geometry_key(shape):
        if shape.shape_type == Shape.RECT:
            if (not shape.points or any(
                    _safe_finite_float(p.x()) is None or _safe_finite_float(p.y()) is None
                    for p in shape.points)):
                return (Shape.RECT, tuple((p.x(), p.y()) for p in shape.points))
            return MainWindow._shape_bounds(shape)
        return (shape.shape_type, tuple((p.x(), p.y()) for p in shape.points))

    @staticmethod
    def _geometry_changed(current_key, baseline_key):
        if current_key == baseline_key:
            return False
        if (isinstance(current_key, tuple) and len(current_key) == 4
                and isinstance(baseline_key, tuple) and len(baseline_key) == 4
                and not isinstance(current_key[0], str) and not isinstance(baseline_key[0], str)):
            return any(not math.isclose(current, baseline, rel_tol=0, abs_tol=1e-9)
                       for current, baseline in zip(current_key, baseline_key))
        # Non-RECT (POLYGON/POINT) keys use exact coordinate equality so even sub-1e-9
        # vertex edits trigger validation and update the saved geometry.
        return True

    def update_combo_box(self):
        # Get the unique labels and add them to the Combobox.
        items_text_list = [str(self.label_list.item(i).text()) for i in range(self.label_list.count())]

        unique_text_list = list(set(items_text_list))
        # Add a null row for showing all the labels
        unique_text_list.append("")
        unique_text_list.sort()

        self.combo_box.update_items(unique_text_list)

    def annotation_save_target(self, path):
        if self.label_file_format == LabelFileFormat.COCO:
            return self.coco_dataset_target()
        path = path
        suffix = SIDECAR_EXTENSIONS.get(self.label_file_format)
        return path + suffix if suffix and not path.lower().endswith(suffix) else path

    def _annotation_save_error(self, message, autosave, *, bold=True):
        self.status(message)
        if not autosave:
            message = escape(message, quote=False)
            self.error_message('Error saving label data', '<b>%s</b>' % message if bold else message)
        return False

    def _confirm_overwrite(self, path, reason):
        if self.label_file_format == LabelFileFormat.COCO:
            message = 'Replace the entry for "%s" in "%s"?' % (self.file_path, path)
            message += '\nThis replaces the image entry’s editable rows and retains its protected rows.'
        else:
            message = 'Replace the existing annotation at "%s" with the current canvas?' % path
        dialog = QMessageBox(QMessageBox.Warning, 'Overwrite annotation?',
                             message + ('\n' + reason if reason else ''), parent=self)
        dialog.setTextFormat(Qt.PlainText)
        overwrite = dialog.addButton('Overwrite', QMessageBox.AcceptRole)
        cancel = dialog.addButton(QMessageBox.Cancel)
        dialog.setDefaultButton(cancel)
        dialog.exec()
        return dialog.clickedButton() is overwrite

    def _coco_data_for_observation(self, path, observed, *, action='saving'):
        if self._coco_inspection is not None and self._coco_inspection[0] == observed:
            return self._coco_inspection[1]
        data = load_coco_dataset(path)
        if _observe_annotation_target(path) != observed:
            raise _UninspectableAnnotation('"%s" changed while %s. Review it and try again.' % (path, action))
        self._coco_inspection = observed, data
        return data

    def _coco_writer_entry(self, path, data):
        writer = self._coco_writer(self.file_path)
        return writer.prepare_image(data, path)[2]

    def _coco_writer(self, file_path):
        return COCOWriter('', os.path.basename(file_path), (self.image.height(), self.image.width()),
                          local_img_path=file_path, scan_images=self.m_img_list)

    @staticmethod
    def _require_annotation_target_current(path, observed):
        try:
            if _observe_annotation_target(path) == observed:
                return
        except OSError:
            pass
        raise _UninspectableAnnotation('"%s" changed while saving. Review it and try again.' % path)

    def _annotation_target_current(self, path, observed, autosave):
        try:
            self._require_annotation_target_current(path, observed)
        except _UninspectableAnnotation as error:
            return self._annotation_save_error(str(error), autosave, bold=False)
        return True

    def _current_sidecar_sharers(self, path):
        stem = os.path.splitext(os.path.basename(self.file_path))[0].casefold()
        scanned = self._annotation_scan().shared_stem_index.get(stem, {})
        return _sharing_images(self.file_path, path, scanned, self.dir_name, self.default_save_dir)

    def _guard_annotation_save(self, path, autosave, *, save_as=False):
        key = _annotation_key(path)
        if key in self._unreadable_annotations:
            paths = self._annotation_refusals.get(key)
            if paths:
                message = ('Cannot overwrite "%s": another annotation file for this image could not be read (%s). '
                           'Choose the file to edit with File → Open Annotation, fix or move the unreadable file '
                           'aside and reload, or discard your edits.' % (path, ', '.join(paths)))
            else:
                message = ('Cannot overwrite "%s" because it failed to load. '
                           'Fix the file or move it aside and reload the image, or discard your edits.' % path)
            self._annotation_save_error(message, autosave, bold=False)
            return None

        coco = self.label_file_format == LabelFileFormat.COCO
        context = self._coco_context if coco else None
        compatible = (context is not None and context.observed.key == key
                      and context.image_key == _annotation_key(self.file_path))
        try:
            observed = _observe_annotation_target(path)
            if observed.key != key:
                self._annotation_save_error('"%s" changed while saving. Review it and try again.' % path,
                                            autosave, bold=False)
                return None
            if coco:
                if key in self._coco_reload_required:
                    self._annotation_save_error('Reload the image before saving again to "%s".' % path,
                                                autosave, bold=False)
                    return None
                entry = None
                if observed.version is not None:
                    data = self._coco_data_for_observation(path, observed)
                    entry = self._coco_writer_entry(path, data)
                if compatible and context.entry != entry:
                    self._annotation_save_error(_COCO_STALE, autosave, bold=False)
                    return None
                approval = _COCOApproval(observed, entry)
                if entry is None:
                    return approval
            elif observed.version is None or self._is_yolo_dictionary(path):
                return observed
            else:
                approval = observed
        except COCOBindingError as error:
            message = str(error)
            if compatible and context.observed != observed:
                message = _COCO_STALE + ' ' + message
            self._annotation_save_error(message, autosave, bold=False)
            return None
        except _COCO_ERRORS as error:
            self._annotation_save_error(_COCO_STALE if compatible else str(error), autosave, bold=not compatible)
            return None

        source = self._annotation_provenance
        same_source = (source is not None and source.image_key == _annotation_key(self.file_path)
                       and source.key == key and source.format == self.label_file_format
                       and source.kind in ('owned read', 'successful write'))
        reasons = []
        if not coco:
            authorized = same_source and source.version == observed.version and observed.version[3] is not None
            changed = (source is not None and source.key == key and source.version is not None
                       and source.version != observed.version)
        else:
            authorized = compatible and same_source and source.entry == entry
            changed = False
        if self.label_file_format in (LabelFileFormat.PASCAL_VOC, LabelFileFormat.YOLO):
            stems = self._annotation_scan().sidecar_stems.get(_path_key(self.file_path))
            primary, legacy = stems or annotation_stems(self.file_path, self.dir_name, self.default_save_dir)
            suffix = SIDECAR_EXTENSIONS[self.label_file_format]
            is_primary = _annotation_key(primary + suffix) == key
            if is_primary or (legacy is not None and _annotation_key(legacy + suffix) == key):
                owners = self._current_sidecar_sharers(path)
                owner = None
                if len(owners) > 1 and self.label_file_format == LabelFileFormat.YOLO:
                    reasons.append('Multiple images share this annotation filename.')
                elif len(owners) > 1 and is_primary:
                    owner, _ = _shared_voc_owner(path, self.file_path, owners)
                    if owner and not self.is_same_path(owner, self.file_path):
                        reason = 'The shared annotation belongs to "%s".' % owner
                        if not save_as:
                            self._annotation_save_error('Cannot overwrite "%s". %s' % (path, reason), autosave)
                            return None
                        reasons.append(reason)
                    elif owner is None:
                        reasons.append('The shared annotation has an unknown image owner.')
                if reasons and owner is None:
                    reasons[-1] += _sharing_image_notice(_other_sharing_images(owners, self.file_path))
        if changed:
            reasons.append('This file changed after it was loaded.')
        skipped = self._competing_yolo_skips.get(key) if self.label_file_format == LabelFileFormat.YOLO else None
        if skipped:
            reasons.append('Saving will discard %d malformed YOLO rows.' % skipped)
        if authorized and not reasons:
            return approval
        if autosave:
            self.status('Auto Save paused: rewriting "%s" requires confirmation. Use Save to review.' % path)
            return None
        if self._confirm_overwrite(path, ' '.join(reasons)) and self._annotation_target_current(path, observed, autosave):
            return approval
        return None

    def _is_yolo_dictionary(self, path):
        return (self.label_file_format == LabelFileFormat.YOLO
                and os.path.normcase(os.path.basename(path)) == 'classes.txt')

    def _record_annotation_write(self, path, first_save, *, coco_result=None, autosave=False):
        key = _annotation_key(path)
        version, entry = None, None
        authority = False
        try:
            observed = _observe_annotation_target(path)
            key = observed.key
            if observed.version is not None and observed.version[3] is not None:
                if coco_result is not None:
                    data = self._coco_data_for_observation(path, observed)
                    entry = resolve_coco_output(data, coco_result.entry.id)
                    authority = entry == coco_result.entry and _observe_annotation_target(path) == observed
                else:
                    stem, _ = annotation_stems(self.file_path, self.dir_name, self.default_save_dir)
                    default = stem + SIDECAR_EXTENSIONS[self.label_file_format]
                    authority = (first_save or _annotation_key(default) == key)
                    authority = authority and _observe_annotation_target(path) == observed
                if authority:
                    version = observed.version
        except _COCO_ERRORS:
            authority = False
        if coco_result is not None and not authority:
            self._coco_inspection = None
            self._coco_reload_required[key] = _annotation_key(self.file_path)
            return self._annotation_save_error('"%s" was written but could not be verified. Reload the image '
                                               'before saving to this dataset again.' % path, autosave, bold=False)
        self._competing_yolo_skips.pop(key, None)
        kind = 'successful write' if authority else 'FOREIGN'
        self._annotation_provenance = _AnnotationProvenance(
            _annotation_key(self.file_path), key, self.label_file_format, kind, version, entry if authority else None)
        return observed if authority else None

    def _coco_save_request(self, path, approval, shapes, crowd):
        context = self._coco_context
        entry = approval.entry
        bound = (context is not None and context.observed.key == approval.observed.key
                 and entry is not None and entry.id == context.entry.id and entry == context.entry)
        records = context.records if bound else {}
        edits = []
        for shape in shapes:
            record = records.get(shape)
            if record is None:
                edits.append(None)
                continue
            moved = self._geometry_changed(self._shape_geometry_key(shape), record.geometry_key)
            edits.append(COCOBoxEdit(entry.id, record.ordinal, moved, shape.label != record.label))
        crowd_ordinals = tuple(records[shape].ordinal for shape in crowd if shape in records)
        check = partial(self._require_annotation_target_current, path, approval.observed)
        request = COCOSaveRequest(entry, bound, crowd_ordinals, check, approval.observed.version is not None,
                                  tuple(self.m_img_list))
        return request, edits

    def _install_coco_write(self, path, observed, result, shapes, edits, crowd, bound):
        old_records = self._coco_context.records if bound else {}
        records = {}
        for shape, edit, ordinal in zip(shapes, edits, result.box_ordinals):
            key = (self._shape_geometry_key(shape) if edit is None or edit.geometry_changed
                   else old_records[shape].geometry_key)
            records[shape] = _COCOShapeRecord(ordinal, shape.label, key)
        notices = []
        if bound:
            for shape in crowd:
                record = old_records.get(shape)
                if record is not None and record.ordinal in result.crowd_ordinals:
                    records[shape] = record._replace(ordinal=result.crowd_ordinals[record.ordinal])
        elif crowd:
            notices.append('%d crowd annotations from %s were not written to %s'
                           % (len(crowd), self._coco_display_path, path))
            for shape in crowd:
                if self.canvas.selected_shape is shape:
                    self.canvas.de_select_shape()
                    self.canvas.selected_shape_copy = None
                self.canvas.un_highlight(shape)
                self.canvas.visible.pop(shape, None)
                self.canvas.shapes.remove(shape)
                self.remove_label(shape)
            if self.no_shapes():
                for action in self.actions.onShapesPresent:
                    action.setEnabled(False)
            self.canvas.update()
        if result.lost_spatial_data:
            notices.append('%d edited boxes lost their segmentation/keypoint data' % result.lost_spatial_data)
        self._coco_context = _COCOContext(observed, _annotation_key(self.file_path), result.entry, records)
        self._coco_display_path = path
        self._coco_save_notice = ' '.join(notices)

    def _validate_coco_shape(self, shape, data, autosave):
        if shape.shape_type == Shape.POINT:
            if len(data['points']) != 1:
                self.shapes_to_items[shape].setCheckState(Qt.Checked)
                self.canvas.select_shape(shape)
                return self._annotation_save_error(
                    'Point "%s" must have exactly one finite coordinate.' % shape.label, autosave)
            raw_x, raw_y = data['points'][0]
            fx, fy = _safe_finite_float(raw_x), _safe_finite_float(raw_y)
            if fx is None or fy is None or fx != raw_x or fy != raw_y:
                self.shapes_to_items[shape].setCheckState(Qt.Checked)
                self.canvas.select_shape(shape)
                return self._annotation_save_error(
                    'Point "%s" must have exactly one finite coordinate.' % shape.label, autosave)
            return True
        if shape.shape_type == Shape.POLYGON:
            if not is_simple_polygon(data['points'], min_area=0.5):
                self.shapes_to_items[shape].setCheckState(Qt.Checked)
                self.canvas.select_shape(shape)
                return self._annotation_save_error(
                    'Polygon "%s" must be a simple ring with finite positive bounding box '
                    'and area >= 0.5.' % shape.label, autosave)
            return True
        if shape.shape_type != Shape.RECT:
            self.shapes_to_items[shape].setCheckState(Qt.Checked)
            self.canvas.select_shape(shape)
            return self._annotation_save_error(
                'Unsupported shape type "%s" for COCO format.' % shape.shape_type, autosave)
        pts = data['points']
        if not pts or any(_safe_finite_float(x) is None or _safe_finite_float(y) is None for x, y in pts):
            self.shapes_to_items[shape].setCheckState(Qt.Checked)
            self.canvas.select_shape(shape)
            return self._annotation_save_error(
                'Box "%s" must have finite coordinates.' % shape.label, autosave)
        bounds = self._shape_bounds(shape)
        if not (math.isfinite(bounds[2] - bounds[0]) and math.isfinite(bounds[3] - bounds[1])):
            self.shapes_to_items[shape].setCheckState(Qt.Checked)
            self.canvas.select_shape(shape)
            return self._annotation_save_error(
                'Box "%s" must have finite coordinates.' % shape.label, autosave)
        x_min, y_min, x_max, y_max = LabelFile.convert_points_to_bnd_box(pts)
        width, height = x_max - x_min, y_max - y_min
        raw_w, raw_h = bounds[2] - bounds[0], bounds[3] - bounds[1]
        if width < 1 or height < 1 or raw_w < 1 or raw_h < 1:
            reason = 'in this format'
            if width < 1 <= x_max - int(bounds[0]) or height < 1 <= y_max - int(bounds[1]):
                reason = 'after this format clamps it at the image edge'
            self.shapes_to_items[shape].setCheckState(Qt.Checked)
            self.canvas.select_shape(shape)
            return self._annotation_save_error(
                'Box "%s" at (%g, %g)–(%g, %g) would be smaller than one pixel %s. '
                'Resize it before saving.' % (shape.label, *bounds, reason), autosave)
        return True

    def save_labels(self, annotation_file_path, *, autosave=False, first_save=False, save_as=False):
        self._coco_save_notice = ''
        annotation_file_path = self.annotation_save_target(annotation_file_path)
        if annotation_file_path is None:
            return self._annotation_save_error('No COCO dataset target — set a save directory '
                                               'or pick one with File > Export COCO...', autosave)
        coco = self.label_file_format == LabelFileFormat.COCO

        def format_shape(s):
            return dict(label=s.label,
                        line_color=s.line_color.getRgb(),
                        fill_color=s.fill_color.getRgb(),
                        points=[(p.x(), p.y()) for p in s.points],
                        # add chris
                        difficult=s.difficult,
                        shape_type=s.shape_type,
                        point_visibility=s.point_visibility)

        # THE provisional filter. save_labels is the single choke point every
        # writer goes through — Ctrl+S, Save As, Export COCO..., verify_image,
        # and autosave on BOTH open_next_image and open_prev_image all reach the
        # formats via _save_file -> save_labels — so this one line is what keeps
        # a model's un-accepted guess out of every annotation file, in every
        # format. A suggestion becomes saveable only when the user accepts it
        # (AssistController.accept_all clears `provisional`).
        canvas_shapes = [shape for shape in self.canvas.shapes if not shape.provisional]
        if coco:
            crowd = [shape for shape in canvas_shapes if shape.coco_crowd]
            canvas_shapes = [shape for shape in canvas_shapes if not shape.coco_crowd]
        else:
            for shape in canvas_shapes:
                if shape.shape_type != Shape.RECT:
                    format_name = _FORMAT_NAMES.get(self.label_file_format, str(self.label_file_format))
                    return self._annotation_save_error(
                        'Cannot save %s annotations in %s format; switch to COCO to preserve polygons and points.'
                        % (shape.shape_type, format_name), autosave)
        shapes = [format_shape(shape) for shape in canvas_shapes]
        if coco:
            records = self._coco_context.records if self._coco_context is not None else {}
            for shape, data in zip(canvas_shapes, shapes):
                if shape.shape_type not in (Shape.RECT, Shape.POLYGON, Shape.POINT):
                    return self._validate_coco_shape(shape, data, autosave)
                record = records.get(shape)
                if record is not None and not self._geometry_changed(
                        self._shape_geometry_key(shape), record.geometry_key):
                    continue
                if not self._validate_coco_shape(shape, data, autosave):
                    return False
        else:
            for shape, data in zip(canvas_shapes, shapes):
                bounds = self._shape_bounds(shape)
                if self._loaded_box_bounds.get(shape) == bounds:
                    continue
                if self.label_file_format == LabelFileFormat.CREATE_ML:
                    x_min, y_min, x_max, y_max = bounds
                else:
                    x_min, y_min, x_max, y_max = LabelFile.convert_points_to_bnd_box(
                        data['points'], preserve_positive_edge=self.label_file_format == LabelFileFormat.YOLO)
                width, height = x_max - x_min, y_max - y_min
                raw_w, raw_h = bounds[2] - bounds[0], bounds[3] - bounds[1]
                if width < 1 or height < 1 or raw_w < 1 or raw_h < 1:
                    self.shapes_to_items[shape].setCheckState(Qt.Checked)
                    self.canvas.select_shape(shape)
                    return self._annotation_save_error(
                        'Box "%s" at (%g, %g)–(%g, %g) would be smaller than one pixel in this format. '
                        'Resize it before saving.' % (shape.label, *bounds), autosave)

        if save_as:
            approval = self._guard_annotation_save(annotation_file_path, autosave, save_as=True)
        else:
            approval = self._guard_annotation_save(annotation_file_path, autosave)
        if approval is None:
            return False
        observed = approval.observed if coco else approval

        label_file = self.label_file
        if label_file is None:
            label_file = LabelFile()
            label_file.verified = self.canvas.verified
        if coco:
            request, edits = self._coco_save_request(annotation_file_path, approval, canvas_shapes, crowd)
            for shape, data, edit in zip(canvas_shapes, shapes, edits):
                if shape.shape_type not in (Shape.RECT, Shape.POLYGON, Shape.POINT):
                    return self._validate_coco_shape(shape, data, autosave)
                # Unchanged bound COCO rows preserve external geometry verbatim
                # (parsed JSON semantic equality), including degenerate/self-intersecting rings.
                if request.bound and edit is not None and not edit.geometry_changed:
                    continue
                if not self._validate_coco_shape(shape, data, autosave):
                    return False
        try:
            colors = self.line_color.getRgb(), self.fill_color.getRgb()
            if self.label_file_format == LabelFileFormat.YOLO:
                context = self.yolo_dataset_classes_context(self.file_path, annotation_file_path)
            if not self._annotation_target_current(annotation_file_path, observed, autosave):
                return False
            if self.label_file_format == LabelFileFormat.PASCAL_VOC:
                label_file.save_pascal_voc_format(annotation_file_path, shapes, self.file_path, self.image_data,
                                                  *colors)
            elif self.label_file_format == LabelFileFormat.YOLO:
                label_file.save_yolo_format(annotation_file_path, shapes, self.file_path, self.image_data,
                                            self.label_hist, *colors, **context)
            elif self.label_file_format == LabelFileFormat.CREATE_ML:
                label_file.save_create_ml_format(annotation_file_path, shapes, self.file_path, self.image_data,
                                                 self.label_hist, *colors)
            elif self.label_file_format == LabelFileFormat.COCO:
                for shape, edit in zip(shapes, edits):
                    shape['coco_edit'] = edit
                result = label_file.save_coco_format(annotation_file_path, shapes, self.file_path, self.image_data,
                                                     self.label_hist, *colors, request=request)
            else:
                raise LabelFileError('Unsupported label file format: %s' % self.label_file_format)
        except (LabelFileError, EnvironmentError, ValueError) as e:
            if coco:
                return self._annotation_save_error(str(e), autosave)
            self.error_message(u'Error saving label data', u'<b>%s</b>' % e)
            return False

        if coco:
            observed = self._record_annotation_write(annotation_file_path, first_save, coco_result=result,
                                                     autosave=autosave)
            if not observed:
                return False
            self._install_coco_write(annotation_file_path, observed, result, canvas_shapes, edits, crowd, request.bound)
        else:
            self._record_annotation_write(annotation_file_path, first_save)
        self.label_file = label_file
        message = 'Saved to  %s' % annotation_file_path
        self.statusBar().showMessage(' '.join(filter(None, (message, self._coco_save_notice))))
        self.statusBar().show()
        try:
            print('Image:{0} -> Annotation:{1}'.format(self.file_path, annotation_file_path))
        except Exception:
            # Console output is best effort once the annotation has been written.
            pass
        return True

    def copy_selected_shape(self):
        if self.canvas.prompt_mode:
            return
        shape = self.canvas.copy_selected_shape()
        if shape is None:
            return
        self.add_label(shape)
        # fix copy and delete
        self.shape_selection_changed(True)

    def combo_selection_changed(self, index):
        text = self.combo_box.cb.itemText(index)
        for i in range(self.label_list.count()):
            if text == "":
                self.label_list.item(i).setCheckState(Qt.Checked)
            elif text != self.label_list.item(i).text():
                self.label_list.item(i).setCheckState(Qt.Unchecked)
            else:
                self.label_list.item(i).setCheckState(Qt.Checked)

    def default_label_combo_selection_changed(self, index):
        self.default_label=self.label_hist[index]

    def label_selection_changed(self):
        if self.canvas.prompt_mode:
            return
        item = self.current_item()
        if item and self.canvas.editing():
            shape = self.items_to_shapes.get(item)
            if shape is None:
                return
            self._no_selection_slot = True
            self.canvas.select_shape(shape)
            # Add Chris
            self.diffc_button.setChecked(shape.difficult)

    def label_item_changed(self, item):
        shape = self.items_to_shapes.get(item)
        if shape is None:
            return
        label = item.text()
        if label != shape.label:
            if shape.coco_crowd:
                item.setText(shape.label)
                return
            shape.label = item.text()
            shape.line_color = generate_color_by_text(shape.label)
            self.set_dirty()
        else:  # User probably changed item visibility
            self.canvas.set_shape_visible(shape, item.checkState() == Qt.Checked)

    # Callback functions:
    def new_shape(self, shape=None):
        """Label the shape passed by Canvas.finalise."""
        if shape is None:
            # Direct callers may have appended a box without registering it.
            shape = next((box for box in reversed(self.canvas.shapes)
                          if box not in self.shapes_to_items and not box.label), None)
        if shape is None:
            return
        with self.assist.hold_suggestions():
            use_default = self.use_default_label_checkbox.isChecked()
            text = getattr(self, 'default_label', None) if use_default else None
            if not text:
                if self.label_hist:
                    self.label_dialog = LabelDialog(parent=self, list_item=self.label_hist)
                if not use_default and self.single_class_mode.isChecked() and self.lastLabel:
                    text = self.lastLabel
                else:
                    text = self.label_dialog.pop_up(text=self.prev_label_text)
                    self.lastLabel = text

            if shape not in self.canvas.shapes:
                return
            self.diffc_button.setChecked(False)
            if not text:
                self.canvas.cancel_new_shape(shape)
                return
            self.prev_label_text = text
            color = generate_color_by_text(text)
            self.canvas.set_shape_label(shape, text, color, color)
            self.add_label(shape)
            if self.beginner():  # Switch to edit mode.
                self.canvas.set_editing(True)
                self.actions.create.setEnabled(True)
                self.actions.createPolygon.setEnabled(True)
                self.actions.createPoint.setEnabled(True)
            else:
                self.actions.editMode.setEnabled(True)
            self.set_dirty()
            self.register_new_label(text)

    def register_new_label(self, text):
        if text and text not in self.label_hist:
            self.label_hist.append(text)
            self._new_labels_since_clean.add(text)

    def scroll_request(self, delta, orientation):
        units = - delta / (8 * 15)
        bar = self.scroll_bars[orientation]
        bar.setValue(int(bar.value() + bar.singleStep() * units))

    def set_zoom(self, value):
        self.actions.fitWidth.setChecked(False)
        self.actions.fitWindow.setChecked(False)
        self.zoom_mode = self.MANUAL_ZOOM
        # Arithmetic on scaling factor often results in float
        # Convert to int to avoid type errors
        self.zoom_widget.setValue(int(value))

    def add_zoom(self, increment=10):
        self.set_zoom(self.zoom_widget.value() + increment)

    def zoom_request(self, delta):
        # get the current scrollbar positions
        # calculate the percentages ~ coordinates
        h_bar = self.scroll_bars[Qt.Horizontal]
        v_bar = self.scroll_bars[Qt.Vertical]

        # get the current maximum, to know the difference after zooming
        h_bar_max = h_bar.maximum()
        v_bar_max = v_bar.maximum()

        # get the cursor position and canvas size
        # calculate the desired movement from 0 to 1
        # where 0 = move left
        #       1 = move right
        # up and down analogous
        cursor = QCursor()
        pos = cursor.pos()
        relative_pos = QWidget.mapFromGlobal(self, pos)

        cursor_x = relative_pos.x()
        cursor_y = relative_pos.y()

        w = self.scroll_area.width()
        h = self.scroll_area.height()

        # the scaling from 0 to 1 has some padding
        # you don't have to hit the very leftmost pixel for a maximum-left movement
        margin = 0.1
        move_x = (cursor_x - margin * w) / (w - 2 * margin * w)
        move_y = (cursor_y - margin * h) / (h - 2 * margin * h)

        # clamp the values from 0 to 1
        move_x = min(max(move_x, 0), 1)
        move_y = min(max(move_y, 0), 1)

        # zoom in
        units = delta // (8 * 15)
        scale = 10
        self.add_zoom(scale * units)

        # get the difference in scrollbar values
        # this is how far we can move
        d_h_bar_max = h_bar.maximum() - h_bar_max
        d_v_bar_max = v_bar.maximum() - v_bar_max

        # get the new scrollbar values
        new_h_bar_value = int(h_bar.value() + move_x * d_h_bar_max)
        new_v_bar_value = int(v_bar.value() + move_y * d_v_bar_max)

        h_bar.setValue(new_h_bar_value)
        v_bar.setValue(new_v_bar_value)

    def light_request(self, delta):
        self.add_light(5*delta // (8 * 15))

    def set_fit_window(self, value=True):
        if value:
            self.actions.fitWidth.setChecked(False)
        self.zoom_mode = self.FIT_WINDOW if value else self.MANUAL_ZOOM
        self.adjust_scale()

    def set_fit_width(self, value=True):
        if value:
            self.actions.fitWindow.setChecked(False)
        self.zoom_mode = self.FIT_WIDTH if value else self.MANUAL_ZOOM
        self.adjust_scale()

    def set_light(self, value):
        self.actions.lightOrg.setChecked(int(value) == 50)
        # Arithmetic on scaling factor often results in float
        # Convert to int to avoid type errors
        self.light_widget.setValue(int(value))

    def add_light(self, increment=10):
        self.set_light(self.light_widget.value() + increment)

    def toggle_polygons(self, value):
        for item, shape in self.items_to_shapes.items():
            item.setCheckState(Qt.Checked if value else Qt.Unchecked)

    def load_file(self, file_path=None):
        """Load the specified file, or the last opened file if None."""
        if file_path is None:
            file_path = self.settings.get(SETTING_FILENAME)
        file_path = os.path.abspath(file_path) if file_path else None
        if file_path and os.path.splitext(file_path)[1].lower() in SIDECAR_EXTENSIONS.values():
            self.error_message('Error opening file',
                               'Choose an image file. Use Open Annotation or Import COCO for labels.')
            return False

        self.reset_state()
        self.canvas.setEnabled(False)
        if file_path and self.m_img_list:
            try:
                index = self.m_img_list.index(file_path)
            except ValueError:
                self.file_list_widget.clear()
                self.set_image_list_position(0, images=[])
            else:
                # Remember the attempted row even when decoding fails.
                self.set_image_list_position(index)
                if self.file_list_widget.count():
                    self.file_list_widget.clearSelection()
                    self.file_list_widget.setCurrentRow(index)

        image = read(file_path) if file_path and os.path.exists(file_path) else None
        if image is None or image.isNull():
            self.actions.save.setEnabled(False)
            for action in self.actions.onShapesPresent:
                action.setEnabled(False)
            self.toggle_actions(False)
            if file_path:
                self.error_message(u'Error opening file',
                                   u"<p>Make sure <i>%s</i> is a valid image file." % escape(file_path))
                self.status("Error reading %s" % file_path)
            return False

        self.status("Loaded %s" % os.path.basename(file_path))
        self.image = self.image_data = image
        if file_path != self._classify_refused_image:
            self._classify_refused_image = None
        self.file_path = file_path
        self.canvas.verified = False
        self.canvas.load_pixmap(QPixmap.fromImage(image))
        self.set_clean()
        self.canvas.setEnabled(True)
        self.adjust_scale(initial=True)
        self.paint_canvas()
        self.add_recent_file(self.file_path)
        self.toggle_actions(True)
        self.show_bounding_box_from_annotation_file(self.file_path)
        image_key = _annotation_key(self.file_path)
        self._coco_reload_required = {key: failed_image for key, failed_image in self._coco_reload_required.items()
                                      if failed_image != image_key}

        counter = self.counter_str()
        self.setWindowTitle(__appname__ + ' ' + file_path + ' ' + counter)

        # Default: select the last item if there is at least one item.
        if self.label_list.count():
            self.label_list.setCurrentItem(self.label_list.item(self.label_list.count() - 1))
            self.label_list.item(self.label_list.count() - 1).setSelected(True)

        self.canvas.setFocus()
        return True

    def counter_str(self):
        """
        Converts image counter to string representation.
        """
        return '[{} / {}]'.format(self.cur_img_idx + 1, self.img_count or 1)

    def _sidecar_groups(self, file_path, report_skip=None):
        scan = self._annotation_scan()
        return resolve_annotation_sidecar(file_path, self.m_img_list, self.dir_name, self.default_save_dir,
                                          stem_index=scan.stem_index, shared_stem_index=scan.shared_stem_index,
                                          report_skip=report_skip)

    @staticmethod
    def _split_coco_candidates(group):
        sidecars = []
        dataset = None
        for candidate in group:
            if (candidate.format == LabelFileFormat.CREATE_ML and candidate.error is None
                    and is_coco_json(candidate.path)):
                candidate.format = LabelFileFormat.COCO
                dataset = candidate
            else:
                sidecars.append(candidate)
        return sidecars, dataset

    def _annotation_source(self, file_path, *, image=None):
        notices = []
        groups = self._sidecar_groups(file_path, notices.append)
        for group in groups:
            sidecars, dataset = self._split_coco_candidates(group)
            if sidecars:
                for candidate in sidecars:
                    self._read_candidate(candidate, file_path, image=image)
                readable = [candidate for candidate in sidecars if candidate.read is not None]
                if readable and all(self._candidate_mtime(candidate) is not None for candidate in readable):
                    selected = max(readable, key=self._candidate_mtime)
                else:
                    selected = (readable or sidecars)[0]
                masked = []
                if len(readable) != len(sidecars):
                    masked, _ = self._split_coco_candidates(next(groups, ()))
                return _AnnotationLookup(selected, sidecars, masked, notices)
            if dataset is not None:
                self._read_candidate(dataset, file_path)
                return _AnnotationLookup(dataset, [], [], notices)
        coco_path = self.coco_dataset_target(file_path)
        if coco_path is not None:
            present, version, error = _probe_annotation(coco_path)
            if present and (self.coco_dataset_path or (error is None and is_coco_json(coco_path))):
                location = 'pinned COCO' if self.coco_dataset_path else 'default COCO'
                dataset = _AnnotationCandidate(coco_path, LabelFileFormat.COCO, location, version, error)
                self._read_candidate(dataset, file_path)
                return _AnnotationLookup(dataset, [], [], notices)
        return _AnnotationLookup(None, [], [], notices)

    @staticmethod
    def _candidate_mtime(candidate):
        return candidate.version[3] if candidate.version is not None else None

    @staticmethod
    def _candidate_name(candidate, group):
        name = os.path.basename(candidate.path)
        if sum(os.path.normcase(os.path.basename(item.path)) == os.path.normcase(name)
               for item in group) > 1:
            return candidate.path
        return name

    def _lookup_notices(self, lookup):
        selected, sidecars, masked, rejected = lookup
        notices = []
        if selected is not None and selected.read is not None and selected.read.coco is not None:
            if selected.read.coco.binding_error:
                notices.append(selected.read.coco.binding_error)
        if selected is not None and selected.read is not None and (len(sidecars) > 1 or selected.read.skipped_lines):
            name = self._candidate_name(selected, sidecars + masked)
            readable = [candidate for candidate in sidecars if candidate.read is not None]
            mtime = self._candidate_mtime(selected)
            timing_unknown = len(readable) > 1 and any(self._candidate_mtime(item) is None for item in readable)
            tie = any(item is not selected and self._candidate_mtime(item) == mtime for item in readable)
            reason = ''
            if timing_unknown:
                reason = ' by format order because a modification time is unavailable'
            elif tie:
                reason = ' by format order'
            notices.append('Loaded %s%s.' % (name, reason))
            if selected.read.skipped_lines:
                notices.append('Skipped %d malformed rows and recovered %d boxes.'
                               % (selected.read.skipped_lines, len(selected.read.shapes)))
            also = []
            for item in readable:
                if item is selected:
                    continue
                item_time = self._candidate_mtime(item)
                if mtime is None or item_time is None:
                    timing = 'time unavailable'
                elif item_time == mtime:
                    timing = 'same modification time'
                elif item_time < mtime:
                    timing = 'older'
                else:
                    timing = 'newer'
                also.append('%s (%s)' % (self._candidate_name(item, sidecars + masked), timing))
            if also:
                notices.append('Also present: %s.' % ', '.join(also))

        if self._lookup_conflict(lookup):
            states = []
            for item in sidecars + masked:
                name = self._candidate_name(item, sidecars + masked)
                if item in masked:
                    state = 'legacy, masked by primary'
                else:
                    state = ('loaded, ' if item is selected and item.read is not None else '') + item.state
                states.append('%s (%s)' % (name, state))
            if selected.read is not None:
                notices.append('Annotation conflict: %s. Use File → Open Annotation to choose which file to edit.'
                               % ', '.join(states))
            else:
                notices.append('No annotation loaded: %s. Fix a file and reload, or choose a repaired file '
                               'in File → Open Annotation.' % ', '.join(states))
        return notices + rejected

    @staticmethod
    def _lookup_conflict(lookup):
        return len(lookup.candidates + lookup.masked) > 1 and any(
            item.read is None for item in lookup.candidates)

    def show_bounding_box_from_annotation_file(self, file_path, *, reload=False):
        lookup = self._annotation_source(file_path)
        selected, candidates, masked, _ = lookup
        self._annotation_choices = []
        for item in candidates:
            if item.format == LabelFileFormat.YOLO and item.read is not None:
                key = _annotation_key(item.path)
                self._competing_yolo_skips.pop(key, None)
                if len(candidates) > 1 and item.read.skipped_lines:
                    self._competing_yolo_skips[key] = item.read.skipped_lines

        notices = self._lookup_notices(lookup)
        if selected is not None and selected.read is not None:
            hidden_notice = self._coco_hidden_notice(selected.read.coco)
            if hidden_notice:
                notices.append(hidden_notice)
        reported_error = False
        conflict = self._lookup_conflict(lookup)
        if conflict:
            bad_paths = tuple(item.path for item in candidates if item.read is None)
            self._annotation_choices = candidates + masked
            for item in self._annotation_choices:
                self._refuse_annotation(item.path, bad_paths)
        if selected is not None:
            if selected.read is None:
                if not conflict:
                    self._refuse_annotation(selected.path)
                if not (reload and selected.location == 'default COCO'):
                    self._clear_annotation_canvas(selected)
                # Only candidates in the active tier count toward dialog suppression.
                if len(candidates) <= 1:
                    self._report_annotation_error(selected.path, selected.error)
                    reported_error = True
            else:
                self._load_annotation(selected.path, selected.format, file_path, candidate=selected, owned=True)
        if notices:
            if reported_error:
                notices.insert(0, 'Error reading %s' % selected.path)
            self.status(' '.join(notices))
        return reported_error or bool(notices)

    def resizeEvent(self, event):
        if self.canvas and not self.image.isNull()\
           and self.zoom_mode != self.MANUAL_ZOOM:
            self.adjust_scale()
        super(MainWindow, self).resizeEvent(event)

    def paint_canvas(self):
        if self.image.isNull():
            return
        self.canvas.scale = 0.01 * self.zoom_widget.value()
        self.canvas.overlay_color = self.light_widget.color()
        self.canvas.label_font_size = int(0.02 * max(self.image.width(), self.image.height()))
        self.canvas.adjustSize()
        self.canvas.update()

    def adjust_scale(self, initial=False):
        value = self.scalers[self.FIT_WINDOW if initial else self.zoom_mode]()
        self.zoom_widget.setValue(int(100 * value))

    def scale_fit_window(self):
        """Figure out the size of the pixmap in order to fit the main widget."""
        if self.canvas.pixmap is None:
            return 1.0
        e = 2.0  # So that no scrollbars are generated.
        w1 = self.centralWidget().width() - e
        h1 = self.centralWidget().height() - e
        a1 = w1 / h1
        # Calculate a new scale value based on the pixmap's aspect ratio.
        w2 = self.canvas.pixmap.width() - 0.0
        h2 = self.canvas.pixmap.height() - 0.0
        a2 = w2 / h2
        return w1 / w2 if a2 >= a1 else h1 / h2

    def scale_fit_width(self):
        if self.canvas.pixmap is None:
            return 1.0
        # The epsilon does not seem to work too well here.
        w = self.centralWidget().width() - 2.0
        return w / self.canvas.pixmap.width()

    def closeEvent(self, event):
        if self._settings_reset_in_progress or self._close_accepted:
            self._close_accepted = True
            self.assist.shutdown()
            event.accept()
            return
        if not self.may_continue():
            event.ignore()
            return
        self.assist.shutdown()
        settings = self.settings
        previous_settings = settings.data
        settings.data = previous_settings.copy()
        # If it loads images from dir, don't load it at the beginning
        if self.dir_name is None:
            settings[SETTING_FILENAME] = self.file_path if self.file_path else ''
        else:
            settings[SETTING_FILENAME] = ''

        settings[SETTING_WIN_SIZE] = self.size()
        settings[SETTING_WIN_POSE] = self.pos()
        settings[SETTING_WIN_STATE] = self.saveState()
        settings[SETTING_LINE_COLOR] = self.line_color
        settings[SETTING_FILL_COLOR] = self.fill_color
        settings[SETTING_RECENT_FILES] = self.recent_files
        settings[SETTING_ADVANCE_MODE] = not self._beginner
        if self.default_save_dir and os.path.exists(self.default_save_dir):
            settings[SETTING_SAVE_DIR] = self.default_save_dir
        else:
            settings[SETTING_SAVE_DIR] = ''

        if self.last_open_dir and os.path.exists(self.last_open_dir):
            settings[SETTING_LAST_OPEN_DIR] = self.last_open_dir
        else:
            settings[SETTING_LAST_OPEN_DIR] = ''

        settings[SETTING_AUTO_SAVE] = self.auto_saving.isChecked()
        settings[SETTING_SINGLE_CLASS] = self.single_class_mode.isChecked()
        settings[SETTING_PAINT_LABEL] = self.display_label_option.isChecked()
        settings[SETTING_DRAW_SQUARE] = self.draw_squares_option.isChecked()
        settings[SETTING_LABEL_FILE_FORMAT] = self.label_file_format
        # Persist ML assist settings only after the close has been accepted.
        # The model and threshold are also configurable from the AI menu.
        # Persist SETTING_MODEL_BACKEND only when a backend was actually
        # configured. self.assist.backend_name reflects the user's own
        # choice (it stays e.g. 'yolo_onnx' even when that backend is
        # currently unavailable -- see AssistController.__init__), so a
        # falsy backend_name here means nothing was ever configured. Writing
        # it unconditionally regardless is exactly what turned an implicit
        # DEFAULT_BACKEND into a sticky, explicit setting in the first place
        # (DEFAULT_BACKEND used to be 'stub'): every save/close would stamp
        # whatever the constructor happened to fall back to straight into
        # the pickle, so the very next launch read that stamped value back
        # as if the user had chosen it. Any stale legacy key is dropped
        # (not merely left unwritten) so the on-disk settings self-clean on
        # the next save rather than carrying a misleading value forever --
        # this cannot resurrect the bug because AssistController.__init__
        # (libs/assist/controller.py) treats a persisted 'stub' as unset
        # independently of what closeEvent does here.
        if self.assist.backend_name:
            settings[SETTING_MODEL_BACKEND] = self.assist.backend_name
        else:
            settings.data.pop(SETTING_MODEL_BACKEND, None)
        settings[SETTING_MODEL_PATH] = self.assist.model_path
        settings[SETTING_CONF_THRESHOLD] = self.assist.threshold
        settings[SETTING_CLASSIFY_HISTORY] = self._serialize_classify_history()
        try:
            settings.save()
            self._committed_settings_data = settings.data.copy()
        except Exception as error:
            settings.data = previous_settings
            self.error_message('Error saving settings', escape(str(error)))
        self._close_accepted = True
        event.accept()

    def load_recent(self, filename):
        if self.may_continue():
            self.load_file(filename)

    def scan_all_images(self, folder_path):
        extensions = _image_extensions()
        images = []

        for root, dirs, files in os.walk(folder_path):
            for file in files:
                if file.lower().endswith(extensions):
                    relative_path = os.path.join(root, file)
                    path = os.path.abspath(relative_path)
                    images.append(path)
        natural_sort(images, key=lambda x: x.lower())
        return images

    def change_save_dir_dialog(self, _value=False, *, reload_annotations=True):
        if self.default_save_dir is not None:
            path = self.default_save_dir
        else:
            path = '.'

        dir_path = QFileDialog.getExistingDirectory(self,
                                                         '%s - Save annotations to the directory' % __appname__, path,  QFileDialog.ShowDirsOnly
                                                         | QFileDialog.DontResolveSymlinks)

        if not dir_path:
            return False
        if reload_annotations and not self.may_continue():
            return False
        self.default_save_dir = dir_path
        self._annotation_scan_cache = None
        skipped = False
        if reload_annotations and self.file_path is not None:
            if self.dirty:
                # With an image open, may_continue leaves edits pending only after No.
                self.label_hist = [label for label in self.label_hist
                                   if label not in self._new_labels_since_clean]
                self.load_file(self.file_path)
                self.set_clean()
                skipped = True
            else:
                self.assist.invalidate_document()
                skipped = self.show_bounding_box_from_annotation_file(self.file_path, reload=True)
        if not skipped:
            self.statusBar().showMessage('%s . Annotation will be saved to %s' %
                                         ('Change saved folder', self.default_save_dir))
        self.statusBar().show()
        return True


    def open_annotation_dialog(self, _value=False):
        if self.file_path is None:
            self.statusBar().showMessage('Please select image first')
            self.statusBar().show()
            return

        if self._annotation_choices:
            candidate = self._choose_annotation()
            if candidate is None:
                return False
            if not self._load_annotation(candidate.path, candidate.format, self.file_path, choosing=True):
                return False
            key = _annotation_key(candidate.path)
            self._unreadable_annotations.discard(key)
            self._annotation_refusals.pop(key, None)
            if not any(_annotation_key(item.path) in self._unreadable_annotations
                       for item in self._annotation_choices):
                self._annotation_choices = []
            return True

        path = os.path.dirname(self.file_path)
        if self.label_file_format == LabelFileFormat.PASCAL_VOC:
            format_ = LabelFileFormat.PASCAL_VOC
            caption = '%s - Choose a xml file' % __appname__
            filters = 'Open Annotation XML file (*.xml)'
        elif self.label_file_format in (LabelFileFormat.CREATE_ML, LabelFileFormat.COCO):
            format_ = LabelFileFormat.CREATE_ML  # _load_annotation sniffs JSON content.
            caption = '%s - Choose a json file' % __appname__
            filters = 'Open Annotation JSON file (*.json)'
        else:
            return

        filename, _ = QFileDialog.getOpenFileName(self, caption, path, filters)
        if filename:
            return self._load_annotation(filename, format_, self.file_path, from_dialog=True)


    def open_dir_dialog(self, _value=False, dir_path=None, silent=False):
        # 명시적으로 dir_path가 주어지면(시작 시 명령줄 인자 등) 그 폴더를 그대로 쓴다.
        # last_open_dir가 우선하면 이전 세션 폴더가 명령줄로 연 폴더를 가려
        # 라벨(xml)을 못 찾게 된다.
        if dir_path:
            default_open_dir_path = dir_path
        elif self.last_open_dir and os.path.exists(self.last_open_dir):
            default_open_dir_path = self.last_open_dir
        else:
            default_open_dir_path = os.path.dirname(self.file_path) if self.file_path else '.'
        if silent != True:
            target_dir_path = QFileDialog.getExistingDirectory(self,
                                                                    '%s - Open Directory' % __appname__, default_open_dir_path,
                                                                    QFileDialog.ShowDirsOnly | QFileDialog.DontResolveSymlinks)
        else:
            target_dir_path = default_open_dir_path
        if not target_dir_path or not self.may_continue():
            return
        # 임포트 전에 라벨 저장/조회 폴더부터 확정해야 첫 이미지의 XML을 올바른
        # 폴더에서 읽는다(load_file이 show_bounding_box_from_annotation_file을 호출
        # 하므로 여기서 또 호출하면 박스가 이중으로 로드된다).
        # 시작 시 명령줄 save_dir가 명시된 경우에는 그것을 유지한다.
        if silent and self._cli_save_dir:
            self.default_save_dir = self._cli_save_dir
        else:
            self.default_save_dir = target_dir_path
        self._annotation_scan_cache = None
        self.import_dir_images(target_dir_path, already_confirmed=True)

    def set_image_list_position(self, index, *, images=None):
        """Update the navigation index and, when supplied, replace the image list."""
        if images is not None:
            self.m_img_list = images
            self.img_count = len(images)
            self._annotation_scan_cache = None
            self.assist._invalidate_ranks()
        self.cur_img_idx = index

    def import_dir_images(self, dir_path, reset_active_learning=True, *, already_confirmed=False,
                          index=0, preferred_path=None):
        """Rescan `dir_path` into m_img_list and rebuild the file list.

        `reset_active_learning=False` is for the callers that reuse this
        method to refresh the SAME directory after a filesystem change they
        just made themselves (classify_current_image's g/b move, delete_image,
        undo_classify) rather than a user genuinely opening a (possibly
        different) folder. Those refreshes must not wipe an uncertainty
        sort-in-progress -- g/b IS the normal way a user works through a
        sorted triage queue, so resetting on every move would defeat Sort by
        Uncertainty the instant it was used. See AssistController.
        on_directory_scanned for what the reset actually does.

        Choose the path or clamped index in the final, possibly sorted list
        before loading the refreshed document.
        """
        if not dir_path or (not already_confirmed and not self.may_continue()):
            return

        self.last_open_dir = dir_path
        self.dir_name = dir_path
        self.file_path = None
        self.file_list_widget.clear()
        self.set_clean()
        self.set_image_list_position(0, images=self.scan_all_images(dir_path))
        if reset_active_learning:
            self._triage_counts = {}
            self._triage_epoch += 1
            for _entry in self.classify_history:
                _entry._triage_counted = 0
                _entry._triage_epoch = None
            self.assist.on_directory_scanned()
        else:
            # Same-directory refresh: scan_all_images just replaced m_img_list
            # with plain filesystem order regardless of reset_active_learning
            # -- re-apply an active uncertainty sort now, or it would silently
            # revert to filesystem order on every single classify move.
            self.assist.reapply_sort_if_active()
        if preferred_path is not None and preferred_path in self.m_img_list:
            index = self.m_img_list.index(preferred_path)
        else:
            index = min(index, max(0, self.img_count - 1))
        self.set_image_list_position(index)
        loaded = bool(self.m_img_list) and self.load_file(self.m_img_list[index])
        if not loaded:
            self.close_file()
        self.assist.refresh_file_list()
        if loaded:
            self.file_list_widget.setCurrentRow(index)
        self._update_triage_stats()

    def verify_image(self, _value=False):
        if self.file_path is not None:
            if self.label_file_format == LabelFileFormat.COCO:
                return self._verify_coco_image()
            if self.label_file is None and not self.save_file():
                return False

            label_verified = self.label_file.verified
            canvas_verified = self.canvas.verified
            dirty = self.dirty
            self.label_file.toggle_verify()
            self.canvas.verified = self.label_file.verified
            self.paint_canvas()
            self.set_dirty()
            if not self.save_file():
                self.label_file.verified = label_verified
                self.canvas.verified = canvas_verified
                if dirty:
                    self.set_dirty()
                else:
                    self.set_clean()
                self.paint_canvas()
                return False
            return True

    def _verify_coco_image(self):
        label_file = self.label_file
        canvas_verified, dirty = self.canvas.verified, self.dirty
        label_verified = label_file.verified if label_file is not None else canvas_verified
        self.canvas.verified = not label_verified
        if label_file is not None:
            label_file.verified = self.canvas.verified
        self.paint_canvas()
        self.set_dirty()
        if not self.save_file():
            self.canvas.verified = canvas_verified
            if label_file is not None:
                label_file.verified = label_verified
            if dirty:
                self.set_dirty()
            else:
                self.set_clean()
            self.paint_canvas()
            return False
        message = 'Verified — note: COCO stores no verified/difficult flag, so it is not written to the dataset json.'
        self.status(' '.join(filter(None, (message, self._coco_save_notice))))
        return True

    def open_prev_image(self, _value=False):
        if not self.m_img_list:
            return
        # Proceeding prev image without dialog if having any label
        notice = ''
        if self.auto_saving.isChecked():
            if self.default_save_dir is not None:
                if self.dirty:
                    if not self.save_file(autosave=True):
                        return False
                    notice = self._coco_save_notice
            else:
                self.change_save_dir_dialog(reload_annotations=False)
                return

        if not self.may_continue():
            return

        if self.cur_img_idx - 1 >= 0:
            filename = self.m_img_list[self.cur_img_idx - 1]
            if filename:
                self.load_file(filename)
                if notice:
                    self.status('%s %s' % (self.statusBar().currentMessage(), notice))

    def open_next_image(self, _value=False):
        if not self.m_img_list:
            return
        # Proceeding next image without dialog if having any label
        notice = ''
        if self.auto_saving.isChecked():
            if self.default_save_dir is not None:
                if self.dirty:
                    if not self.save_file(autosave=True):
                        return False
                    notice = self._coco_save_notice
            else:
                self.change_save_dir_dialog(reload_annotations=False)
                return

        if not self.may_continue():
            return

        if self.cur_img_idx + 1 < self.img_count:
            filename = self.m_img_list[self.cur_img_idx + 1]
            if filename:
                self.load_file(filename)
                if notice:
                    self.status('%s %s' % (self.statusBar().currentMessage(), notice))

    def open_file(self, _value=False):
        if not self.may_continue():
            return
        path = os.path.dirname(self.file_path) if self.file_path else '.'
        filters = 'Image files (%s)' % ' '.join('*' + ext for ext in _image_extensions())
        filename, _ = QFileDialog.getOpenFileName(self, '%s - Choose Image file' % __appname__, path, filters)
        if filename:
            self.load_file(filename)

    def save_file(self, _value=False, *, autosave=False):
        if not self.file_path:
            return True
        if self.label_file_format == LabelFileFormat.COCO:
            return self._save_file(self.coco_dataset_target(), autosave=autosave)

        if not self.default_save_dir and self.label_file is None:
            return self._save_file(self.save_file_dialog(remove_ext=False), autosave=autosave, first_save=True)

        target = self.file_path
        try:
            stem, _ = annotation_stems(self.file_path, self.dir_name, self.default_save_dir)
            target = stem + SIDECAR_EXTENSIONS.get(self.label_file_format, '')
            os.makedirs(os.path.dirname(target), exist_ok=True)
        except (OSError, ValueError) as error:
            return self._annotation_save_error('%s: %s' % (target, error), autosave)
        return self._save_file(target, autosave=autosave)

    def save_file_as(self, _value=False):
        assert not self.image.isNull(), "cannot save empty image"
        # "Save As" in the COCO lane means "pick another dataset json", which is
        # exactly Export COCO... — the generic dialog would hand back a per-image
        # path that save_labels has to ignore.
        if self.label_file_format == LabelFileFormat.COCO:
            return self.export_coco_dialog()
        return self._save_file(self.save_file_dialog(), save_as=True)

    def save_file_dialog(self, remove_ext=True):
        caption = '%s - Choose File' % __appname__
        filters = 'File (*%s)' % LabelFile.suffix
        open_dialog_path = self.current_path()
        dlg = QFileDialog(self, caption, open_dialog_path, filters)
        dlg.setDefaultSuffix(LabelFile.suffix[1:])
        dlg.setAcceptMode(QFileDialog.AcceptSave)
        filename_without_extension = os.path.splitext(self.file_path)[0]
        dlg.selectFile(filename_without_extension)
        dlg.setOption(QFileDialog.DontUseNativeDialog, False)
        dlg.setOption(QFileDialog.DontConfirmOverwrite)
        if dlg.exec():
            full_file_path = dlg.selectedFiles()[0]
            if remove_ext:
                return os.path.splitext(full_file_path)[0]  # Return file path without the extension.
            else:
                return full_file_path
        return ''

    def _save_file(self, annotation_file_path, *, autosave=False, first_save=False, save_as=False):
        if not annotation_file_path or not self.save_labels(annotation_file_path, autosave=autosave,
                                                           first_save=first_save, save_as=save_as):
            return False
        self.set_clean()
        return True

    def close_file(self, _value=False):
        if not self.may_continue():
            return
        self.reset_state()
        self.set_clean()
        self.toggle_actions(False)
        self.canvas.setEnabled(False)
        self.actions.saveAs.setEnabled(False)
        self._update_triage_stats()

    def delete_image(self):
        delete_path = self.file_path
        if delete_path is None or os.path.splitext(delete_path)[1].lower() in SIDECAR_EXTENSIONS.values():
            return
        name = os.path.basename(delete_path)
        answer = QMessageBox.question(self, 'Delete Image',
                                      'Delete %s? The image file is removed permanently; its label files are kept.'
                                      % name, QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes or not self.may_continue():
            return
        try:
            os.remove(delete_path)
        except OSError as error:
            self.error_message('Delete Image failed', 'Could not delete "%s": %s' % (name, error))
            return

        if self.dir_name and delete_path in self.m_img_list:
            idx = self.m_img_list.index(delete_path)
            self._remove_images_from_list({delete_path}, next_index=idx)
        else:
            self.set_clean()
            self.close_file()

    def _classify_sidecars(self, image):
        primary, legacy = annotation_stems(image, self.dir_name, self.default_save_dir)
        coco_target = (self.coco_dataset_target()
                       if self.label_file_format == LabelFileFormat.COCO else None)
        labels = [(primary + ext, ext) for ext in SIDECAR_EXTENSIONS.values()
                  if _is_annotation_sidecar(primary + ext)]
        retained = []
        if legacy is not None:
            retained = [legacy + ext for ext in SIDECAR_EXTENSIONS.values()
                        if _is_annotation_sidecar(legacy + ext)]
            xml_path = legacy + XML_EXT
            if not labels and xml_path in retained:
                valid, path = read_legacy_voc_path(xml_path)
                if valid and path is not None and self.is_same_path(path, image):
                    labels.append((xml_path, XML_EXT))
                    retained.remove(xml_path)
        labels = [(path, ext) for path, ext in labels
                  if not (coco_target and self.is_same_path(path, coco_target))]

        # Legacy JSON remains in place, but it can still contain annotations
        # for this image and for other images that will stay in the source.
        unreadable_json = set()
        for path in [path for path, _ in labels] + retained:
            if path.endswith(JSON_EXT) and not (coco_target and self.is_same_path(path, coco_target)):
                refusal, readable = self._classify_createml_refusal(path, image)
                if refusal:
                    return _ClassifySidecars(labels, retained, {}, coco_target, refusal)
                if not readable:
                    unreadable_json.add(path)

        confirmations = {}
        for path, ext in labels[:]:
            if (ext == JSON_EXT and path not in unreadable_json
                    or ext == XML_EXT and path != primary + XML_EXT):
                continue
            owners = self._current_sidecar_sharers(path)
            others = _other_sharing_images(owners, image)
            if not others:
                continue
            if ext == TXT_EXT:
                reason = 'Multiple images share this annotation filename.'
            else:
                owner = _shared_voc_owner(path, image, owners)[0] if ext == XML_EXT else None
                if owner is not None:
                    if not self.is_same_path(owner, image):
                        labels.remove((path, ext))
                        retained.append(path)
                    continue
                reason = 'The shared annotation has an unknown image owner.'
            confirmations[path] = _SharedSidecarConfirmation(reason, frozenset(others), others)
        return _ClassifySidecars(labels, retained, confirmations, coco_target, None)

    @staticmethod
    def _classify_createml_refusal(path, image):
        try:
            entries = load_create_ml_annotations(path)
            readable = True
        except OSError:
            return None, False
        except (ValueError, RecursionError):
            # Even a malformed annotation can contain another image's entry.
            try:
                with open(path, encoding=DEFAULT_ENCODING) as file:
                    entries = json.load(file)
            except (OSError, ValueError, RecursionError):
                return None, False
            readable = False
        if not isinstance(entries, list):
            return None, False
        name = os.path.basename(image)
        others = sorted({entry['image'] for entry in entries if isinstance(entry, dict)
                         and entry.get('image')
                         and isinstance(entry.get('image'), str) and entry['image'] != name})
        if others:
            return ('Cannot classify with CreateML annotation "%s". It also contains entries for %s.' % (
                path, ', '.join('"%s"' % other for other in others)), True)
        return None, readable and bool(entries) and all(entry['image'] for entry in entries)

    def _confirm_shared_sidecar_move(self, path, reason):
        dialog = QMessageBox(QMessageBox.Warning, 'Move shared annotation?',
                             'Move "%s" with this image?\n%s' % (path, reason),
                             QMessageBox.Yes | QMessageBox.No, self)
        dialog.setTextFormat(Qt.PlainText)
        dialog.setDefaultButton(QMessageBox.No)
        return dialog.exec() == QMessageBox.Yes

    def _update_triage_stats(self):
        label = getattr(self, 'triage_stats_label', None)
        if label is None:
            return
        if not self.last_open_dir and not self.classify_history:
            label.setText('')
            return
        get_str = self.string_bundle.get_string
        parts = []
        if self.last_open_dir:
            parts.append(get_str('triageStatsRemaining') % len(self.m_img_list))
            seen = set()
            for _key, name in self.classify_targets:
                count = self._triage_counts.get(name, 0)
                parts.append('%s: %d' % (name, count))
                seen.add(name)
            for name, count in sorted(self._triage_counts.items()):
                if name not in seen and count > 0:
                    parts.append('%s: %d' % (name, count))
        parts.append(get_str('triageStatsUndo') % len(self.classify_history))
        label.setText(' | '.join(parts))

    def _serialize_classify_history(self):
        return [m.to_record() for m in self.classify_history]

    def _find_eviction_blocker(self, entry):
        """Return the actual failing (dst, src) pair blocking eviction, or None if evictable."""
        if not entry:
            dict_info = entry.copied_dictionary or {}
            dict_path = dict_info.get('path', '')
            if (dict_path
                    and (dict_info.get('dict_owned', False) or dict_info.get('dict_pending', False))
                    and _path_maybe_exists(dict_path)):
                return (entry.dest_dir, entry.source_dir)
            return None
        src_dir_state, _ = _lstat_state(entry.source_dir)
        dst_dir_state, dst_dir_st = _lstat_state(entry.dest_dir)
        if (src_dir_state == 'error' or dst_dir_state == 'error'
                or (dst_dir_state == 'ok' and _is_symlink_or_reparse_stat(dst_dir_st))):
            return entry[0]
        for dst, src in entry:
            if _pair_eviction_blocker(entry, dst, src):
                return (dst, src)
        return None

    def _is_entry_live_evictable(self, entry):
        """Return True iff entry is committed, has no unresolved pairs, and live FS checks pass."""
        return not entry.is_protected and self._find_eviction_blocker(entry) is None

    def _enforce_classify_history_limit(self, history, *, incoming_protected=False):
        """Evict only oldest non-protected, live-verified committed entries up to cap.

        Returns (trimmed_history, blocked_reason). Never drops protected entries.
        """
        cap = MAX_PERSISTED_CLASSIFY_HISTORY
        items = list(history)
        while len(items) > cap:
            evict_idx = None
            for i, entry in enumerate(items):
                if entry.state == 'committed' and entry.unresolved:
                    _recheck_occupied_unresolved(entry)
                if not entry and not entry.unresolved:
                    dict_info = entry.copied_dictionary or {}
                    dict_path = dict_info.get('path', '')
                    if (dict_path
                            and (dict_info.get('dict_owned', False) or dict_info.get('dict_pending', False))
                            and _path_maybe_exists(dict_path)):
                        entry.state = 'in_progress'
                        continue
                if entry.is_protected:
                    continue
                blocker = self._find_eviction_blocker(entry)
                if blocker is None:
                    evict_idx = i
                    break
                b_dst, b_src = blocker
                b_reason = 'live validation failed before eviction'
                b_key = (
                    os.path.normcase(os.path.abspath(b_dst)),
                    os.path.normcase(os.path.abspath(b_src)),
                    b_reason,
                )
                existing_keys = {
                    (
                        os.path.normcase(os.path.abspath(u['dest'])),
                        os.path.normcase(os.path.abspath(u['src'])),
                        u.get('reason', ''),
                    )
                    for u in entry.unresolved
                }
                if b_key not in existing_keys:
                    entry.unresolved.append({
                        'dest': b_dst,
                        'src': b_src,
                        'reason': b_reason,
                    })
            if evict_idx is None:
                if incoming_protected:
                    return items, (
                        'Classify history has %d protected/unresolved entries (limit %d). '
                        'Resolve pending undo/recovery entries before classifying more images.'
                        % (len(items) - 1, cap)
                    )
                return items, None
            items.pop(evict_idx)
        return items, None

    def _persist_classify_history(self, history=None):
        """Persist ONLY SETTING_CLASSIFY_HISTORY staged on last committed settings."""
        items = self.classify_history if history is None else history
        staged = dict(self._committed_settings_data)
        staged[SETTING_CLASSIFY_HISTORY] = [m.to_record() for m in items]
        if not self.settings.save(data=staged):
            raise OSError('Settings path is unavailable.')
        self._committed_settings_data[SETTING_CLASSIFY_HISTORY] = staged[SETTING_CLASSIFY_HISTORY]
        self.settings.data[SETTING_CLASSIFY_HISTORY] = staged[SETTING_CLASSIFY_HISTORY]

    def _load_and_reconcile_classify_history(self):
        raw_history = self.settings.get(SETTING_CLASSIFY_HISTORY, [])
        if not isinstance(raw_history, list):
            return
        loaded = []
        changed = False
        notices = []
        for raw in raw_history:
            entry = _ClassifyMoves.from_record(raw)
            if entry is None:
                changed = True
                continue
            if entry.state in ('in_progress', 'undoing'):
                changed = True
                keep, entry_notices = _reconcile_classify_entry(entry)
                notices.extend(entry_notices)
                if keep:
                    loaded.append(entry)
            else:
                if entry.unresolved and _recheck_occupied_unresolved(entry):
                    changed = True
                if not entry and not entry.unresolved:
                    dict_path = entry.copied_dictionary.get('path', '') if entry.copied_dictionary else ''
                    if not (dict_path and entry.copied_dictionary.get('dict_owned', False)
                            and _path_maybe_exists(dict_path)):
                        continue
                    entry.state = 'in_progress'
                if entry.unresolved:
                    for u in entry.unresolved:
                        notices.append('Unresolved classify item: "%s" / "%s" (%s).'
                                       % (u['dest'], u['src'], u['reason']))
                loaded.append(entry)

        self.classify_history = loaded
        self._classify_startup_notices = notices
        if changed:
            try:
                self._persist_classify_history(loaded)
            except Exception as error:
                notices.append('Could not persist reconciled classify history: %s' % error)

    def _prepare_classify_save(self, involves_current_image):
        if not involves_current_image:
            return True
        if self.auto_saving.isChecked() and self.dirty:
            if self.label_file_format == LabelFileFormat.COCO or self.default_save_dir is not None:
                if not self.save_file(autosave=True):
                    return False
            else:
                self.change_save_dir_dialog(reload_annotations=False)
                return False
        return self.may_continue()

    def _update_window_title_counter(self):
        if self.file_path:
            counter = self.counter_str()
            self.setWindowTitle(__appname__ + ' ' + self.file_path + ' ' + counter)

    def _select_file_list_path(self, path):
        widget = self.file_list_widget
        if path and path in self.m_img_list:
            row = self.m_img_list.index(path)
            widget.clearSelection()
            widget.setCurrentRow(row)
            item = widget.item(row)
            if item is not None:
                item.setSelected(True)

    def _remove_images_from_list(self, removed_paths, next_index=None):
        removed_keys = {k for p in removed_paths for k in _path_match_keys(p)}
        if not removed_keys:
            return
        rows_to_remove = [
            i for i, p in enumerate(self.m_img_list)
            if any(k in removed_keys for k in _path_match_keys(p))
        ]
        if not rows_to_remove:
            self._update_triage_stats()
            return
        removed_listed = [self.m_img_list[i] for i in rows_to_remove]
        active_keys = set(_path_match_keys(self.file_path)) if self.file_path is not None else set()
        removed_active = bool(active_keys & removed_keys) if self.file_path is not None else True
        remaining = [p for i, p in enumerate(self.m_img_list) if i not in set(rows_to_remove)]
        self.m_img_list = remaining
        self.img_count = len(remaining)
        self._annotation_scan_cache = None
        self.assist.on_images_removed(set(removed_listed))

        if self.assist._uncertainty:
            self.assist.refresh_file_list()
        else:
            for row in reversed(rows_to_remove):
                self.file_list_widget.takeItem(row)

        if not removed_active and self.file_path is not None:
            listed_keys = {k: p for p in self.m_img_list for k in _path_match_keys(p)}
            listed_active = next((listed_keys[k] for k in active_keys if k in listed_keys), None)
            if listed_active is not None:
                self.cur_img_idx = self.m_img_list.index(listed_active)
                self._update_window_title_counter()
                self._select_file_list_path(listed_active)
            self._update_triage_stats()
            return

        if not self.m_img_list:
            self.cur_img_idx = 0
            self.set_clean()
            self.close_file()
            self._update_triage_stats()
            return

        if next_index is None:
            next_index = rows_to_remove[0]
        next_index = max(0, min(next_index, self.img_count - 1))
        self.cur_img_idx = next_index
        target_path = self.m_img_list[next_index]
        loaded = self.load_file(target_path)
        if not loaded:
            self.close_file()
        self._select_file_list_path(target_path)
        self._update_triage_stats()

    def _insert_images_into_list(self, restored_paths, preferred_path=None, *,
                                 preserve_current=False, force_reload=False):
        if not self.last_open_dir or not restored_paths:
            self._update_triage_stats()
            return
        existing_keys = {k: p for p in self.m_img_list for k in _path_match_keys(p)}
        def _lookup(mapping, target):
            return next((mapping[k] for k in _path_match_keys(target) if k in mapping), None) if target else None
        real_root = os.path.realpath(self.last_open_dir)
        inserted = []
        for raw in restored_paths:
            path = os.path.abspath(raw)
            if not _is_regular_non_symlink(path):
                continue
            real_path = os.path.realpath(path)
            if not _path_is_within(real_path, real_root):
                continue
            rebased = os.path.normpath(os.path.join(
                os.path.abspath(self.last_open_dir), os.path.relpath(real_path, real_root)))
            keys = set(_path_match_keys(path)) | set(_path_match_keys(rebased))
            if any(k in existing_keys for k in keys):
                continue
            inserted.append(rebased)
            for k in keys:
                existing_keys[k] = rebased
        if not inserted:
            if force_reload and not preserve_current and self.file_path is not None:
                listed_active = _lookup(existing_keys, self.file_path)
                if listed_active is not None:
                    self.cur_img_idx = self.m_img_list.index(listed_active)
                    self.load_file(listed_active)
                    self._select_file_list_path(listed_active)
                elif os.path.isfile(self.file_path):
                    self.load_file(self.file_path)
            self._update_triage_stats()
            return

        all_paths = list(self.m_img_list) + inserted
        natural_sort(all_paths, key=lambda x: x.lower())
        self.m_img_list = all_paths
        self.img_count = len(all_paths)
        self._annotation_scan_cache = None
        self.assist.on_images_restored(inserted)

        if self.assist._uncertainty or self.assist._sort_active:
            self.assist.refresh_file_list()
        else:
            inserted_set = set(inserted)
            for row, p in enumerate(self.m_img_list):
                if p in inserted_set:
                    self.file_list_widget.insertItem(row, p)

        listed_keys = {k: p for p in self.m_img_list for k in _path_match_keys(p)}
        if preserve_current and self.file_path is not None:
            listed_active = _lookup(listed_keys, self.file_path)
            if listed_active is not None:
                self.cur_img_idx = self.m_img_list.index(listed_active)
                self._update_window_title_counter()
                self._select_file_list_path(listed_active)
            self._update_triage_stats()
            return

        if force_reload and self.file_path is not None:
            listed_active = _lookup(listed_keys, self.file_path)
            if listed_active is not None:
                self.cur_img_idx = self.m_img_list.index(listed_active)
                self.load_file(listed_active)
                self._select_file_list_path(listed_active)
                self._update_triage_stats()
                return
            if os.path.isfile(self.file_path):
                self.load_file(self.file_path)
                self._update_triage_stats()
                return

        chosen = _lookup(listed_keys, preferred_path) or inserted[0]
        self.cur_img_idx = self.m_img_list.index(chosen)
        self.load_file(chosen)
        self._select_file_list_path(chosen)
        self._update_triage_stats()

    def _selected_classify_images(self):
        rows = sorted({item.row() for item in self.file_list_widget.selectedIndexes()})
        return [self.m_img_list[r] for r in rows if 0 <= r < len(self.m_img_list)]

    def _image_size_for_classify(self, path):
        if (self.file_path is not None and not self.image.isNull()
                and (set(_path_match_keys(path)) & set(_path_match_keys(self.file_path)))):
            return self.image
        sz = QImageReader(path).size()
        if not sz.isValid():
            img = read(path)
            if img is None or img.isNull():
                raise ValueError('Cannot determine image dimensions for "%s".' % path)
            return img
        class _SizeOnly:
            def __init__(self, w, h):
                self._w, self._h = w, h
            def width(self):
                return self._w
            def height(self):
                return self._h
        return _SizeOnly(sz.width(), sz.height())

    def _validate_batch_yolo_dictionaries(self, image_plans, dest_dir):
        """Validate all YOLO dictionaries in a batch before moving any files.

        Returns (dictionary_copy, warnings) or raises ValueError / OSError.
        """
        warnings = []
        chosen_dict = None
        chosen_classes = None
        unverified_yolo_labels = []
        dest_dict_path = os.path.join(dest_dir, 'classes.txt')
        dest_exists = _path_maybe_exists(dest_dict_path)

        for plan in image_plans:
            yolo_path = next((p for p, ext in plan['labels'] if ext == TXT_EXT), None)
            if not yolo_path:
                continue
            img_obj = self._image_size_for_classify(plan['src'])
            dict_copy, dict_warn = _classify_yolo_dictionary(yolo_path, dest_dir, img_obj)
            if dict_warn:
                warnings.append(dict_warn)
            if dict_copy is None:
                if not dest_exists and dict_warn:
                    unverified_yolo_labels.append(yolo_path)
                continue
            src_dict_path = os.path.join(os.path.dirname(os.path.realpath(yolo_path)), 'classes.txt')
            src_classes = _parse_classify_dictionary_bytes(dict_copy[1])
            if not dest_exists:
                if chosen_dict is None:
                    chosen_dict = dict_copy
                    chosen_classes = src_classes
                elif dict_copy[1] != chosen_dict[1]:
                    # Verify every used class index maps identically across differing subdirectory dicts.
                    with open(yolo_path, encoding=ANNOTATION_READ_ENCODING) as fh:
                        for line in fh:
                            parts = line.split()
                            if not parts:
                                continue
                            try:
                                idx, _ = parse_yolo_row(parts, len(src_classes), img_obj.width(), img_obj.height())
                            except (ValueError, OverflowError):
                                continue
                            if idx >= len(chosen_classes) or src_classes[idx] != chosen_classes[idx]:
                                raise ValueError(
                                    'Incompatible YOLO class dictionaries in batch for "%s" '
                                    '(differs from "%s"). Classify subdirectories separately.'
                                    % (yolo_path, src_dict_path)
                                )
        if chosen_dict is not None and unverified_yolo_labels:
            raise ValueError(
                'Cannot mix unverified YOLO label(s) (%s) with copied classes.txt in the same batch. '
                'Repair or classify those images separately.'
                % ', '.join(os.path.basename(p) for p in unverified_yolo_labels)
            )
        if chosen_dict is not None and not dest_exists and os.path.isdir(dest_dir):
            orphan = _possible_yolo_orphan(dest_dir)
            if orphan:
                raise ValueError(
                    'Cannot install "%s": destination label "%s" may already use class indices. '
                    'Add a matching "%s" after verifying the existing labels.'
                    % (dest_dict_path, orphan, dest_dict_path)
                )
        return chosen_dict, warnings

    def _reconcile_after_halted_or_partial_classify(self, src_images, first_idx, active_discarded):
        removed = [p for p in src_images if not _path_maybe_exists(p)]
        if removed:
            # Remove absent paths from list without silently advancing into the next image on failure.
            removed_keys = {k for p in removed for k in _path_match_keys(p)}
            active_keys = set(_path_match_keys(self.file_path)) if self.file_path is not None else set()
            if active_keys & removed_keys:
                rows_to_remove = [
                    i for i, p in enumerate(self.m_img_list)
                    if any(k in removed_keys for k in _path_match_keys(p))
                ]
                removed_listed = {self.m_img_list[i] for i in rows_to_remove}
                row_set = set(rows_to_remove)
                self.m_img_list = [p for i, p in enumerate(self.m_img_list) if i not in row_set]
                self.img_count = len(self.m_img_list)
                self._annotation_scan_cache = None
                self.assist.on_images_removed(removed_listed)
                if self.assist._uncertainty:
                    self.assist.refresh_file_list()
                else:
                    for row in reversed(rows_to_remove):
                        self.file_list_widget.takeItem(row)
                self.set_clean()
                self.close_file()
            else:
                self._remove_images_from_list(removed, next_index=first_idx)
                if active_discarded and self.file_path and os.path.isfile(self.file_path):
                    self.load_file(self.file_path)
        elif active_discarded and self.file_path and os.path.isfile(self.file_path):
            self.load_file(self.file_path)
        self._update_triage_stats()

    def _execute_classify_plan(self, target, image_paths, *, is_batch=False):
        if not self.last_open_dir:
            self.status('Open a directory first (Open Dir).')
            return
        listed_by_abs = {os.path.normcase(os.path.abspath(p)): p for p in self.m_img_list}
        listed_by_real = {os.path.normcase(os.path.realpath(p)): p for p in self.m_img_list}
        resolved_paths = []
        for p in image_paths:
            hit = (listed_by_abs.get(os.path.normcase(os.path.abspath(p)))
                   or listed_by_real.get(os.path.normcase(os.path.realpath(p))))
            if hit is None:
                self.status('Classify needs the current image to belong to the opened directory (use Open Dir).')
                return
            resolved_paths.append(hit)
        image_paths = resolved_paths

        selected_set = set(image_paths)
        selected_keys = {k for p in image_paths for k in _path_match_keys(p)}
        active_keys = set(_path_match_keys(self.file_path)) if self.file_path is not None else set()
        involves_active = bool(active_keys & selected_keys)
        first_idx = min(self.m_img_list.index(p) for p in image_paths)
        ref_image = self.file_path if involves_active else image_paths[0]

        def report_refusal(message):
            self._classify_refused_image = ref_image
            if involves_active and self.dirty:
                self.load_file(self.file_path)
                message += ' Unsaved edits were discarded as requested.'
            self.error_message('Classify failed', message)

        # 1. Pre-check sidecar refusals for every selected image before any prompt/save.
        for p in image_paths:
            refusal = self._classify_sidecars(p).refusal
            if refusal:
                self._classify_refused_image = p
                self.error_message('Classify failed', escape(refusal, quote=False))
                return

        # 2. Honor auto-save / may_continue ONLY when active image is in the classified set.
        if not self._prepare_classify_save(involves_active):
            return

        # 3. Validate source_dir and dest_dir outside source_dir and free of symlinks/reparse points.
        base = os.path.normpath(self.last_open_dir)
        dest_dir = os.path.join(os.path.dirname(base), os.path.basename(base) + '_' + target)
        if _path_is_within(os.path.realpath(dest_dir), os.path.realpath(base)):
            report_refusal(escape('Destination "%s" is inside the opened image directory.' % dest_dir, quote=False))
            return
        if os.path.lexists(dest_dir) and _is_symlink_or_reparse(dest_dir):
            report_refusal(escape('Destination "%s" is a symlink or reparse point.' % dest_dir, quote=False))
            return

        # 4. Re-collect sidecars after potential autosave and process confirmations.
        image_plans = []
        any_confirm = False
        for p in image_paths:
            sidecars = self._classify_sidecars(p)
            if sidecars.refusal:
                report_refusal(escape(sidecars.refusal, quote=False))
                return
            for spath, confirmation in sidecars.confirmations.items():
                any_confirm = True
                reason, others = confirmation.reason, confirmation.image_paths
                if not self._confirm_shared_sidecar_move(spath, reason + _sharing_image_notice(others)):
                    self._classify_refused_image = ref_image
                    if involves_active and self.dirty:
                        self.load_file(self.file_path)
                    self.status('Classify canceled. Shared annotation left at %s.' % spath)
                    return
            image_plans.append({
                'src': p,
                'sidecars': sidecars,
                'labels': sidecars.labels,
                'retained': sidecars.retained,
                'coco_target': sidecars.coco_target,
            })

        if any_confirm:
            for plan in image_plans:
                checked = self._classify_sidecars(plan['src'])
                if checked.refusal:
                    report_refusal(escape(checked.refusal, quote=False))
                    return
                if checked != plan['sidecars']:
                    others = {
                        key: path
                        for conf in chain(plan['sidecars'].confirmations.values(), checked.confirmations.values())
                        for key, path in conf.image_paths.items()
                    }
                    message = 'The image’s sidecars changed during confirmation. Review them and try again.'
                    report_refusal(escape(message + _sharing_image_notice(others), quote=False))
                    return

        # 5. Reject overlapping source/sidecar claims across selected images before any move.
        claimed_sources = {}
        for plan in image_plans:
            for src_path in [plan['src'], *(lp for lp, _ext in plan['labels'])]:
                real_key = os.path.normcase(os.path.realpath(src_path))
                abs_key = os.path.normcase(os.path.abspath(src_path))
                owner = claimed_sources.get(real_key) or claimed_sources.get(abs_key)
                if owner is not None and owner != plan['src']:
                    report_refusal(escape(
                        'Shared annotation/file conflict in batch: "%s" is claimed by both "%s" and "%s".'
                        % (src_path, owner, plan['src']),
                        quote=False,
                    ))
                    return
                claimed_sources[real_key] = plan['src']
                claimed_sources[abs_key] = plan['src']

        # 6. Validate YOLO dictionaries across all selected images before any move.
        try:
            dictionary_copy, dict_warnings = self._validate_batch_yolo_dictionaries(image_plans, dest_dir)
        except ValueError as error:
            report_refusal(escape(str(error), quote=False))
            return
        except OSError as error:
            report_refusal(escape('Cannot inspect "%s": %s. Check destination folder permissions.'
                                  % (dest_dir, error), quote=False))
            return

        # 7. Prepare destination directory and allocate collision-free stems.
        dest_pre_existed = os.path.isdir(dest_dir)

        def _cleanup_dest_dir():
            if not dest_pre_existed:
                try:
                    os.rmdir(dest_dir)
                except OSError:
                    pass

        try:
            os.makedirs(dest_dir, exist_ok=True)
            entries = os.listdir(dest_dir)
        except OSError as error:
            _cleanup_dest_dir()
            report_refusal('Cannot prepare folder %s: %s' % (dest_dir, error))
            return

        extensions = _image_extensions() + tuple(SIDECAR_EXTENSIONS.values())
        taken_stems = set()
        for name in entries:
            name_stem, ext = os.path.splitext(name)
            if ext.lower() in extensions and os.path.normcase(name) != 'classes.txt':
                taken_stems.add(os.path.normcase(name_stem))

        def _taken(s, img_ext):
            if os.path.normcase(s) in taken_stems:
                return True
            names = (s + ext for ext in (img_ext, *SIDECAR_EXTENSIONS.values()))
            for name in names:
                if os.path.normcase(name) == 'classes.txt':
                    continue
                path = os.path.join(dest_dir, name)
                try:
                    os.lstat(path)
                except FileNotFoundError:
                    continue
                return True
            return False

        planned_pairs = []
        image_destinations = []
        fingerprints = {}
        src_roots = {}
        try:
            for plan in image_plans:
                stem, img_ext = os.path.splitext(os.path.basename(plan['src']))
                new_stem, i = stem, 1
                while _taken(new_stem, img_ext):
                    new_stem = '%s_%d' % (stem, i)
                    i += 1
                taken_stems.add(os.path.normcase(new_stem))
                img_dst = os.path.join(dest_dir, new_stem + img_ext)
                image_destinations.append(img_dst)
                for src_path, ext in [(plan['src'], img_ext), *plan['labels']]:
                    if _lexically_within(src_path, base):
                        bound_root = os.path.abspath(base)
                    elif self.default_save_dir and _lexically_within(src_path, self.default_save_dir):
                        bound_root = os.path.abspath(self.default_save_dir)
                    else:
                        bound_root = os.path.dirname(os.path.abspath(src_path))
                    bind_err = _validate_dir_binding(src_path, bound_root)
                    if bind_err is not None:
                        raise ValueError('Refusing to move symlink/reparse path: "%s" (%s).' % (src_path, bind_err))
                    dst_path = os.path.join(dest_dir, new_stem + ext)
                    planned_pairs.append((dst_path, src_path))
                    fingerprints[dst_path] = _file_fingerprint(src_path)
                    src_roots[src_path] = bound_root
        except (OSError, ValueError) as error:
            _cleanup_dest_dir()
            report_refusal(escape(str(error), quote=False))
            return

        planned_dict_meta = None
        if dictionary_copy is not None:
            dict_path, dict_data = dictionary_copy
            planned_dict_meta = {
                'path': dict_path,
                'sha256': hashlib.sha256(dict_data).hexdigest(),
                'size': len(dict_data),
                'dict_owned': False,
                'dict_pending': True,
            }

        # 8. Unconditional initial in_progress WAL checkpoint BEFORE any dict create or move.
        moves = _ClassifyMoves(
            planned_pairs,
            state='in_progress',
            target=target,
            source_dir=os.path.abspath(base),
            dest_dir=os.path.abspath(dest_dir),
            src_roots=src_roots,
            image_count=len(image_paths),
            image_destinations=image_destinations,
            fingerprints=fingerprints,
            copied_dictionary=planned_dict_meta,
            is_batch=is_batch,
        )
        prior_history = list(self.classify_history)
        staged_prior = [m.clone() for m in prior_history]
        candidate_history, limit_err = self._enforce_classify_history_limit(
            [*staged_prior, moves], incoming_protected=True)
        if limit_err is not None:
            _cleanup_dest_dir()
            report_refusal(escape(limit_err, quote=False))
            return
        try:
            self._persist_classify_history(candidate_history)
        except Exception as error:
            _cleanup_dest_dir()
            report_refusal(escape('Could not persist classify journal before move: %s' % error, quote=False))
            return
        self.classify_history = candidate_history

        # 9. WAL-first dictionary creation (exclusive create, then flip dict_owned=True & persist).
        if dictionary_copy is not None:
            dict_path, dict_data = dictionary_copy
            created_dict = False
            dict_identity = None
            try:
                try:
                    dictionary = open(dict_path, 'xb')
                except FileExistsError:
                    moves.copied_dictionary = None
                    self.classify_history = list(prior_history)
                    try:
                        self._persist_classify_history(self.classify_history)
                    except Exception as wal_err:
                        self.status('Could not clear unmoved classify journal: %s' % wal_err)
                    report_refusal(escape('Destination dictionary "%s" already exists. Aborted with no moves.'
                                          % dict_path, quote=False))
                    return
                created_dict = True
                dict_flushed = False
                dict_ownership_persisted = False
                dict_persist_err = None
                with dictionary:
                    st = os.fstat(dictionary.fileno())
                    cand_id = (st.st_dev, st.st_ino)
                    if not cand_id[1] or (os.name == 'nt' and not cand_id[0]):
                        raise OSError('Could not obtain valid file identity for "%s"' % dict_path)
                    dict_identity = cand_id
                    moves.copied_dictionary['dict_owned'] = True
                    moves.copied_dictionary.pop('dict_pending', None)
                    moves.copied_dictionary['_identity'] = dict_identity
                    try:
                        self._persist_classify_history(self.classify_history)
                    except Exception as wal_err:
                        dict_persist_err = wal_err
                    else:
                        dict_ownership_persisted = True
                        dictionary.write(dict_data)
                        dictionary.flush()
                        dict_flushed = True
                        os.fsync(dictionary.fileno())
                if dict_persist_err is not None:
                    raise OSError('Could not persist dictionary ownership before writing: %s' % dict_persist_err)
            except OSError as error:
                if created_dict:
                    rm_err = None
                    try:
                        cur_st = os.lstat(dict_path)
                    except FileNotFoundError:
                        cur_st = None
                    except OSError as stat_err:
                        cur_st = None
                        rm_err = stat_err
                    if cur_st is not None:
                        if (not stat.S_ISREG(cur_st.st_mode)
                                or dict_identity is None or not dict_identity[1]
                                or (os.name == 'nt' and not dict_identity[0])
                                or (cur_st.st_dev, cur_st.st_ino) != dict_identity):
                            rm_err = OSError('dictionary file identity changed or unverified; refusing to delete')
                        else:
                            try:
                                read_flags = (
                                    os.O_RDONLY
                                    | getattr(os, 'O_BINARY', 0)
                                    | getattr(os, 'O_NOFOLLOW', 0)
                                )
                                rfd = os.open(dict_path, read_flags)
                                try:
                                    r_st = os.fstat(rfd)
                                    if (not stat.S_ISREG(r_st.st_mode)
                                            or (r_st.st_dev, r_st.st_ino) != dict_identity):
                                        rm_err = OSError(
                                            'dictionary file identity changed during inspection; refusing to delete'
                                        )
                                    else:
                                        chunks = []
                                        remaining = len(dict_data) + 1
                                        while remaining > 0:
                                            chunk = os.read(rfd, min(65536, remaining))
                                            if not chunk:
                                                break
                                            chunks.append(chunk)
                                            remaining -= len(chunk)
                                        live_bytes = b''.join(chunks)
                                        if not dict_ownership_persisted:
                                            expected_ok = (live_bytes == b'')
                                        elif dict_flushed:
                                            expected_ok = (live_bytes == dict_data)
                                        else:
                                            expected_ok = (
                                                len(live_bytes) <= len(dict_data)
                                                and dict_data.startswith(live_bytes)
                                            )
                                        if not expected_ok:
                                            rm_err = OSError(
                                                'dictionary file content changed; refusing to delete'
                                            )
                                finally:
                                    os.close(rfd)
                            except OSError as read_err:
                                rm_err = read_err
                            if rm_err is None:
                                try:
                                    cur_st2 = os.lstat(dict_path)
                                except FileNotFoundError:
                                    cur_st2 = None
                                except OSError as stat_err:
                                    cur_st2 = None
                                    rm_err = stat_err
                                if rm_err is None and cur_st2 is not None:
                                    if (not stat.S_ISREG(cur_st2.st_mode)
                                            or (cur_st2.st_dev, cur_st2.st_ino) != dict_identity
                                            or cur_st2.st_size != r_st.st_size
                                            or cur_st2.st_mtime_ns != r_st.st_mtime_ns):
                                        rm_err = OSError(
                                            'dictionary file identity or content changed before deletion; refusing to delete'
                                        )
                                    else:
                                        try:
                                            os.remove(dict_path)
                                        except OSError as del_err:
                                            rm_err = del_err
                    if rm_err is not None:
                        moves[:] = []
                        moves.image_destinations = []
                        moves.image_count = 0
                        if (dict_identity is not None and dict_identity[1]
                                and (os.name != 'nt' or dict_identity[0])):
                            moves.copied_dictionary['dict_owned'] = True
                            moves.copied_dictionary.pop('dict_pending', None)
                            moves.copied_dictionary['_identity'] = dict_identity
                        else:
                            moves.copied_dictionary['dict_owned'] = False
                            moves.copied_dictionary['dict_pending'] = True
                            moves.copied_dictionary.pop('_identity', None)
                        moves.state = 'in_progress'
                        wal_note = ''
                        try:
                            self._persist_classify_history(self.classify_history)
                        except Exception as wal_err:
                            wal_note = ' Journal update failed: %s.' % wal_err
                        self.error_message('Classify halted', escape(
                            'Failed to write "%s": %s\n'
                            'Could not remove partial dictionary (%s). '
                            'Journal entry retained in_progress with ownership of "%s".%s'
                            % (dict_path, error, rm_err, dict_path, wal_note),
                            quote=False,
                        ))
                        self._update_triage_stats()
                        return
                moves.copied_dictionary['dict_owned'] = False
                moves.copied_dictionary.pop('dict_pending', None)
                self.classify_history = list(prior_history)
                try:
                    self._persist_classify_history(self.classify_history)
                except Exception:
                    pass
                else:
                    _cleanup_dest_dir()
                report_refusal(escape('Could not create "%s": %s' % (dict_path, error), quote=False))
                return
            dict_verify_err = None
            dict_inconclusive = False
            try:
                cur_dict_st = os.lstat(dict_path)
            except FileNotFoundError as verify_err:
                cur_dict_st = None
                dict_verify_err = (
                    'Destination dictionary "%s" could not be verified after writing: %s'
                    % (dict_path, verify_err)
                )
            except OSError as verify_err:
                cur_dict_st = None
                dict_inconclusive = True
                dict_verify_err = (
                    'Destination dictionary "%s" could not be verified after writing: %s'
                    % (dict_path, verify_err)
                )
            else:
                if (not stat.S_ISREG(cur_dict_st.st_mode)
                        or dict_identity is None or not dict_identity[1]
                        or (os.name == 'nt' and not dict_identity[0])
                        or (cur_dict_st.st_dev, cur_dict_st.st_ino) != dict_identity):
                    dict_verify_err = (
                        'Destination dictionary "%s" was replaced during creation.' % dict_path
                    )
                else:
                    try:
                        live_fp = _file_fingerprint(dict_path)
                    except FileNotFoundError as verify_err:
                        cur_dict_st = None
                        dict_verify_err = (
                            'Destination dictionary "%s" could not be verified after writing: %s'
                            % (dict_path, verify_err)
                        )
                    except OSError as verify_err:
                        dict_inconclusive = True
                        dict_verify_err = (
                            'Destination dictionary "%s" could not be verified after writing: %s'
                            % (dict_path, verify_err)
                        )
                    else:
                        if (live_fp['size'] != moves.copied_dictionary['size']
                                or live_fp['sha256'] != moves.copied_dictionary['sha256']):
                            dict_verify_err = (
                                'Destination dictionary "%s" content changed during creation.' % dict_path
                            )
            if dict_verify_err is not None:
                if dict_inconclusive:
                    moves[:] = []
                    moves.image_destinations = []
                    moves.image_count = 0
                    moves.copied_dictionary['dict_owned'] = True
                    if dict_identity is not None:
                        moves.copied_dictionary['_identity'] = dict_identity
                    moves.state = 'in_progress'
                    wal_note = ''
                    try:
                        self._persist_classify_history(self.classify_history)
                    except Exception as wal_err:
                        wal_note = ' Journal update failed: %s.' % wal_err
                    self.error_message('Classify halted', escape(
                        dict_verify_err
                        + ' No files were moved; journal entry retained in_progress with ownership of "%s".%s'
                        % (dict_path, wal_note),
                        quote=False,
                    ))
                    self._update_triage_stats()
                    return
                moves.copied_dictionary['dict_owned'] = False
                self.classify_history = list(prior_history)
                wal_note = ''
                wal_persisted = False
                try:
                    self._persist_classify_history(self.classify_history)
                except Exception as wal_err:
                    wal_note = ' Journal cleanup failed: %s.' % wal_err
                else:
                    wal_persisted = True
                if cur_dict_st is None and not _path_maybe_exists(dict_path):
                    if wal_persisted:
                        _cleanup_dest_dir()
                    report_refusal(escape(dict_verify_err + ' No files were moved.' + wal_note, quote=False))
                    return
                self.error_message('Classify halted', escape(
                    dict_verify_err + ' No files were moved; inspect "%s".%s' % (dict_path, wal_note),
                    quote=False,
                ))
                self._update_triage_stats()
                return
            moves.copied_dictionary['mtime_ns'] = int(cur_dict_st.st_mtime_ns)
            try:
                self._persist_classify_history(self.classify_history)
            except Exception:
                pass

        # 10. Execute moves with collision-safe helper and halt-precedence rollback.
        discarded = involves_active and self.dirty
        active_sidecars = {
            lp for plan in image_plans
            if (set(_path_match_keys(plan['src'])) & active_keys)
            for lp, _e in plan['labels']
        }
        def _reconcile_partial():
            reload_active = discarded or any(
                lp in active_sidecars and not _matches_fingerprint(lp, fingerprints[d])
                for d, lp in attempted
            )
            self._reconcile_after_halted_or_partial_classify(image_paths, first_idx, reload_active)
        if involves_active:
            self.set_clean()
        attempted = []
        for dst_path, src_path in planned_pairs:
            attempted.append((dst_path, src_path))
            try:
                _move_file_exclusive(src_path, dst_path, expected_fp=fingerprints[dst_path])
            except _MoveHaltError as halt_err:
                self._classify_refused_image = None
                self.error_message('Classify halted', escape(
                    'Halted with no further moves or rollback: %s\n'
                    'Journal entry retained in_progress for manual inspection.' % halt_err,
                    quote=False,
                ))
                _reconcile_partial()
                return
            except Exception as error:
                self._classify_refused_image = None
                # Clean move failure: reverse prior attempted pairs via _move_file_exclusive.
                halted_during_rollback = None
                for rev_dst, rev_src in reversed(attempted[:-1]):
                    if not _path_maybe_exists(rev_dst) or _path_maybe_exists(rev_src):
                        continue
                    try:
                        os.makedirs(os.path.dirname(rev_src), exist_ok=True)
                        _move_file_exclusive(rev_dst, rev_src, expected_fp=fingerprints[rev_dst])
                    except _MoveHaltError as rb_halt:
                        halted_during_rollback = rb_halt
                        break
                    except Exception:
                        pass

                if halted_during_rollback is not None:
                    # Halt precedence: do NOT transition state to committed or delete dictionary.
                    self.error_message('Classify halted during rollback', escape(
                        'Original error: %s\nRollback halted: %s\n'
                        'Journal entry retained in_progress; no dictionary deleted.'
                        % (error, halted_during_rollback),
                        quote=False,
                    ))
                    _reconcile_partial()
                    return

                # 3-bucket classification: reverted / recoverable / missing_or_partial (unresolved).
                unwritten_collision = (
                    isinstance(error, FileExistsError)
                    and _validate_dir_binding(src_path, moves.source_root_for(src_path)) is None
                    and _matches_fingerprint(src_path, fingerprints[dst_path])
                )
                pairs_to_classify = attempted[:-1] if unwritten_collision else attempted
                recoverable = []
                unresolved = []
                for p_dst, p_src in pairs_to_classify:
                    fp = fingerprints[p_dst]
                    dst_exists = _path_maybe_exists(p_dst)
                    src_exists = _path_maybe_exists(p_src)
                    if not dst_exists and src_exists and _matches_fingerprint(p_src, fp):
                        continue
                    if (dst_exists
                            and _validate_dir_binding(p_dst, dest_dir) is None
                            and _matches_fingerprint(p_dst, fp)):
                        recoverable.append((p_dst, p_src))
                        if src_exists:
                            unresolved.append({
                                'dest': p_dst,
                                'src': p_src,
                                'reason': 'original path occupied while verified destination survives',
                            })
                    else:
                        recoverable.append((p_dst, p_src))
                        reason = 'destination missing/unverified or partial file remains'
                        if dst_exists and src_exists:
                            reason = 'source present while destination remains unverified/partial'
                        unresolved.append({'dest': p_dst, 'src': p_src, 'reason': reason})

                if not recoverable and not unresolved:
                    dictionary_note, dict_rm_failed = _cleanup_classify_dictionary_detailed(moves, restored=True)
                    dict_survives = dict_rm_failed or bool(
                        moves.copied_dictionary
                        and moves.copied_dictionary.get('dict_owned', False)
                        and _path_maybe_exists(moves.copied_dictionary.get('path', ''))
                    )
                    if dict_survives:
                        moves[:] = []
                        moves.image_destinations = []
                        moves.image_count = 0
                        moves.state = 'in_progress'
                        try:
                            self._persist_classify_history(self.classify_history)
                        except Exception:
                            pass
                    else:
                        self._classify_refused_image = ref_image
                        self.classify_history = list(prior_history)
                        try:
                            self._persist_classify_history(self.classify_history)
                        except Exception:
                            pass
                        else:
                            _cleanup_dest_dir()
                    discarded_note = ''
                    if discarded:
                        if self.file_path and os.path.isfile(self.file_path):
                            self.load_file(self.file_path)
                        else:
                            self.close_file()
                        discarded_note = 'Unsaved edits were discarded as requested.'
                    if len(attempted) == 1 and src_path == image_paths[0]:
                        self.status(' '.join(filter(None, (
                            'Move failed: %s' % error, dictionary_note, discarded_note))))
                        self._update_triage_stats()
                        return
                    message = 'Reverted — image and labels were left in place.'
                    if discarded_note:
                        message += ' ' + discarded_note
                    self.error_message('Classify failed', 'Could not move "%s": %s\n%s'
                                       % (os.path.basename(src_path), error, message))
                    if dictionary_note:
                        self.status(dictionary_note)
                    self._update_triage_stats()
                    return

                moves[:] = recoverable
                moves.unresolved = unresolved
                moves.partial_recovery = True
                moves.state = 'in_progress'
                moves.image_destinations = [d for d in image_destinations if any(r[0] == d for r in recoverable)]
                moves.image_count = len(moves.image_destinations)
                try:
                    self._persist_classify_history(self.classify_history)
                except Exception as wal_err:
                    self.status('Warning: could not persist rollback recovery state: %s' % wal_err)
                details = '\n'.join('- %s / %s (%s)' % (u['dest'], u['src'], u['reason']) for u in unresolved)
                msg = 'Could not move "%s": %s\nRollback incomplete; recovery record preserved.' % (
                    os.path.basename(src_path), error)
                if details:
                    msg += '\nUnresolved paths:\n' + details
                self.error_message('Classify failed', escape(msg, quote=False))
                _reconcile_partial()
                return

        # 11. Commit WAL entry and update UI incrementally.
        moves.state = 'committed'
        self._classify_refused_image = None
        wal_warning = ''
        try:
            self._persist_classify_history(self.classify_history)
        except Exception as error:
            wal_warning = ' — Warning: could not commit classify journal: %s' % error

        self._triage_counts[target] = self._triage_counts.get(target, 0) + len(image_paths)
        moves._triage_counted = len(image_paths)
        moves._triage_epoch = self._triage_epoch

        any_coco = any(plan['coco_target'] for plan in image_plans)
        all_retained = [rp for plan in image_plans for rp in plan['retained']]
        if is_batch:
            note = 'Moved %d images to %s (Ctrl+Z to undo)' % (len(image_paths), dest_dir)
            if any_coco:
                note += ' — COCO dataset entry left in place; boxes were not moved'
        elif any_coco:
            note = ('Moved to %s — COCO dataset entry left in place; '
                    'boxes were not moved (Ctrl+Z to undo)' % dest_dir)
        elif len(moves) > 1 or all_retained:
            note = 'Moved to %s  (Ctrl+Z to undo)' % dest_dir
        else:
            note = 'Moved to %s — no label file found to move (Ctrl+Z to undo)' % dest_dir
        for path in all_retained:
            note += ' — label left at %s' % path
        for dw in dict_warnings:
            note += ' — ' + dw
        if wal_warning:
            note += wal_warning

        self._remove_images_from_list(selected_set, next_index=first_idx)
        self.status(note)

    def _classify_batch_images(self, target, image_paths):
        self._execute_classify_plan(target, image_paths, is_batch=True)

    def classify_current_image(self, target, _value=False):
        """현재 이미지(또는 다중 선택된 이미지들)와 라벨 파일을 '<현재폴더>_<target>' 형제 폴더로 옮긴다."""
        selected = self._selected_classify_images()
        if len(selected) > 1 and self.last_open_dir:
            self._classify_batch_images(target, selected)
            return
        if self.file_path is None:
            return
        self._execute_classify_plan(target, [self.file_path], is_batch=False)

    def undo_classify(self, _value=False):
        """가장 최근 good/bad 분류 이동을 취소하고 파일들을 원위치로 되돌린다."""
        if (self.file_path and self._classify_refused_image
                and os.path.normcase(os.path.abspath(self.file_path))
                == os.path.normcase(os.path.abspath(self._classify_refused_image))):
            self.status('No classification to undo for this image.')
            return
        if not self.classify_history:
            self.status('Nothing to undo.')
            return

        moves = self.classify_history[-1]
        active_norm = os.path.normcase(os.path.abspath(self.file_path)) if self.file_path else None
        active_real = os.path.normcase(os.path.realpath(self.file_path)) if self.file_path else None
        active_keys = set(_path_match_keys(self.file_path)) if self.file_path else set()
        active_dir = os.path.normcase(os.path.dirname(os.path.abspath(self.file_path))) if self.file_path else None
        active_real_dir = os.path.normcase(os.path.dirname(os.path.realpath(self.file_path))) if self.file_path else None
        active_stem = (
            os.path.normcase(os.path.splitext(os.path.basename(self.file_path))[0])
            if self.file_path else None
        )
        save_dir_norm = (
            os.path.normcase(os.path.abspath(self.default_save_dir))
            if self.default_save_dir else None
        )
        save_real_dir = (
            os.path.normcase(os.path.realpath(self.default_save_dir))
            if self.default_save_dir else None
        )
        sidecar_exts = set(SIDECAR_EXTENSIONS.values())

        def _path_touches_active(p):
            if not self.file_path:
                return False
            p_abs = os.path.abspath(p)
            if os.path.normcase(p_abs) == active_norm or os.path.normcase(os.path.realpath(p_abs)) == active_real:
                return True
            p_stem, p_ext = os.path.splitext(os.path.basename(p_abs))
            p_dir = os.path.normcase(os.path.dirname(p_abs))
            p_real_dir = os.path.normcase(os.path.dirname(os.path.realpath(p_abs)))
            dirs = (active_dir, active_real_dir, save_dir_norm, save_real_dir)
            return (
                p_ext.lower() in sidecar_exts
                and os.path.normcase(p_stem) == active_stem
                and (p_dir in dirs or p_real_dir in dirs)
            )

        img_dest_keys = {os.path.normcase(os.path.abspath(p)) for p in moves.image_destinations}
        prev_img_pairs = [
            (d, s) for d, s in moves
            if os.path.normcase(os.path.abspath(d)) in img_dest_keys
        ]
        prev_sidecar_pairs = [
            (d, s) for d, s in moves
            if os.path.normcase(os.path.abspath(d)) not in img_dest_keys
        ]
        reconciled_active_confirmed = False
        if self.dirty and self.file_path and (moves.state == 'in_progress' or moves.unresolved):
            reconciled_dest_keys = {
                k for d, s in prev_img_pairs
                if _classify_move_restored(d, s, moves.fingerprints.get(d))
                for k in _path_match_keys(d)
            }
            reconciled_sidecar_touches_active = any(
                (_path_touches_active(d) or _path_touches_active(s))
                and _classify_move_restored(d, s, moves.fingerprints.get(d))
                for d, s in prev_sidecar_pairs
            )
            if (active_keys & reconciled_dest_keys) or reconciled_sidecar_touches_active:
                if not self.may_continue():
                    return
                reconciled_active_confirmed = True

        def _sync_reconciled_images():
            reconciled_pairs = [
                (d, s) for d, s in prev_img_pairs
                if _classify_move_restored(d, s, moves.fingerprints.get(d))
            ]
            reconciled_sidecars = [
                (d, s) for d, s in prev_sidecar_pairs
                if _classify_move_restored(d, s, moves.fingerprints.get(d))
            ]
            sidecar_touches_active = any(
                _path_touches_active(d) or _path_touches_active(s)
                for d, s in reconciled_sidecars
            )
            if not reconciled_pairs and not sidecar_touches_active:
                return
            removed_norm = {k for d, _s in reconciled_pairs for k in _path_match_keys(d)}
            reload_active = sidecar_touches_active
            if ((bool(active_keys & removed_norm) or reload_active)
                    and self.dirty and not reconciled_active_confirmed):
                if not self.may_continue():
                    removed_norm = removed_norm - active_keys
                    reload_active = False
            listed_removed = [
                p for p in self.m_img_list
                if any(k in removed_norm for k in _path_match_keys(p))
            ]
            if self.last_open_dir and listed_removed:
                self._remove_images_from_list(listed_removed)
            if self.file_path and (set(_path_match_keys(self.file_path)) & removed_norm):
                self.set_clean()
                self.close_file()
            restored_srcs = [s for _d, s in reconciled_pairs]
            if self.last_open_dir and restored_srcs:
                self._insert_images_into_list(
                    restored_srcs,
                    preferred_path=restored_srcs[0],
                    preserve_current=bool(self.file_path is not None and not reload_active),
                    force_reload=reload_active,
                )
            elif reload_active and self.file_path and os.path.isfile(self.file_path):
                self.load_file(self.file_path)
            for _d, s in reconciled_sidecars:
                moves._undo_synced_originals.add(os.path.normcase(os.path.abspath(s)))

        pre_snapshot = moves.clone()

        def _restore_moves():
            moves[:] = list(pre_snapshot)
            moves.__dict__.update({k: v for k, v in pre_snapshot.__dict__.items()})
            self.classify_history[-1] = moves

        def _pop_and_persist_resolved(message):
            candidate = self.classify_history[:-1]
            try:
                self._persist_classify_history(candidate)
            except Exception as err:
                _restore_moves()
                self.error_message('Undo failed', escape(
                    'Could not update classify journal: %s' % err, quote=False))
                return
            self.classify_history = candidate
            _sync_reconciled_images()
            self._update_triage_stats()
            self.status(message)

        if moves.state == 'in_progress':
            keep, _notices = _reconcile_classify_entry(moves)
            if not keep:
                _pop_and_persist_resolved('Cleared resolved recovery entry.')
                return
            try:
                self._persist_classify_history(self.classify_history)
            except Exception as error:
                _restore_moves()
                self.error_message('Undo failed', escape(
                    'Could not persist undo journal before moving files: %s' % error, quote=False))
                return
            _sync_reconciled_images()
        if moves.unresolved:
            cleared = _recheck_occupied_unresolved(moves)
            if moves.unresolved:
                if cleared:
                    try:
                        self._persist_classify_history(self.classify_history)
                    except Exception:
                        pass
                    _sync_reconciled_images()
                details = '\n'.join('- %s / %s (%s)' % (u['dest'], u['src'], u['reason']) for u in moves.unresolved)
                self.error_message('Undo blocked', escape(
                    'Resolve the following items manually before undoing:\n' + details, quote=False))
                return
            if (cleared and not moves
                    and not (moves.copied_dictionary
                             and moves.copied_dictionary.get('dict_owned', False)
                             and _path_maybe_exists(moves.copied_dictionary.get('path', '')))):
                _pop_and_persist_resolved('Cleared resolved recovery entry.')
                return
            if cleared:
                _sync_reconciled_images()
        if not moves:
            if moves.copied_dictionary and moves.copied_dictionary.get('dict_owned', False):
                dpath = moves.copied_dictionary.get('path', '')
                if not dpath or not _path_maybe_exists(dpath):
                    _pop_and_persist_resolved('Cleared resolved dictionary recovery entry.')
                    return
                moves.state = 'in_progress'
                try:
                    self._persist_classify_history(self.classify_history)
                except Exception:
                    pass
                _sync_reconciled_images()
                self._update_triage_stats()
                self.error_message('Undo blocked', escape(
                    'Owned dictionary "%s" remains on disk from an interrupted classification. '
                    'Remove or inspect it manually, then press Ctrl+Z to clear this entry.' % dpath,
                    quote=False,
                ))
                return
            if (moves.copied_dictionary
                    and moves.copied_dictionary.get('dict_pending', False)
                    and not moves.copied_dictionary.get('dict_owned', False)):
                _pop_and_persist_resolved('Cleared unconfirmed dictionary creation entry (classes.txt left untouched).')
                return
            self.error_message('Undo failed', 'No recoverable files recorded in classify history.')
            return

        def preflight():
            if os.path.lexists(moves.dest_dir) and _is_symlink_or_reparse(moves.dest_dir):
                raise OSError('Destination directory is a symlink or reparse point: %s' % moves.dest_dir)
            if not os.path.isdir(moves.source_dir) or not os.path.isdir(moves.dest_dir):
                raise OSError('Recorded source or destination directory is missing.')
            pending = []
            for dest_path, original_path in moves:
                dst_err = _validate_dir_binding(dest_path, moves.dest_dir, forbid_root_link=True)
                if dst_err is not None:
                    raise OSError(dst_err)
                bound_src_root = moves.source_root_for(original_path)
                src_err = _validate_dir_binding(original_path, bound_src_root)
                if src_err is not None:
                    raise OSError(src_err)
                fp = moves.fingerprints.get(dest_path)
                if not _is_valid_fp(fp):
                    raise OSError('Missing or invalid recorded fingerprint for: %s' % dest_path)
                if dest_path in moves.undo_attempted and _classify_move_restored(dest_path, original_path, fp):
                    continue
                if _path_maybe_exists(original_path):
                    raise FileExistsError('Original path already exists: %s' % original_path)
                if not _is_regular_non_symlink(dest_path):
                    raise OSError('Moved file missing or not a regular file: %s' % dest_path)
                if not _matches_fingerprint(dest_path, fp):
                    raise OSError('Moved file content no longer matches recorded fingerprint: %s' % dest_path)
                pending.append((dest_path, original_path))
            return pending

        try:
            pending = preflight()
            current_img_dest_keys = {
                os.path.normcase(os.path.abspath(p)) for p in moves.image_destinations
            }
            already_restored = [
                (dst, orig)
                for dst, orig in moves
                if dst in moves.undo_attempted
                and _classify_move_restored(dst, orig, moves.fingerprints.get(dst))
            ]
            newly_observed_sidecars = [
                (dst, orig)
                for dst, orig in already_restored
                if os.path.normcase(os.path.abspath(dst)) not in current_img_dest_keys
                and os.path.normcase(os.path.abspath(orig)) not in moves._undo_synced_originals
            ]
            already_removed_dests = {
                k for dst, _orig in already_restored
                if os.path.normcase(os.path.abspath(dst)) in current_img_dest_keys
                for k in _path_match_keys(dst)
            }
            already_restored_sidecar_touches_active = any(
                _path_touches_active(dst) or _path_touches_active(orig)
                for dst, orig in newly_observed_sidecars
            )
            undo_touches_active = (
                bool(active_keys & already_removed_dests)
                or already_restored_sidecar_touches_active
                or any(
                    _path_touches_active(dst) or _path_touches_active(orig)
                    for dst, orig in pending
                )
            )
            open_real_root = os.path.realpath(self.last_open_dir) if self.last_open_dir else None
            pending_img_restore = bool(open_real_root) and any(
                os.path.normcase(os.path.abspath(dst)) in current_img_dest_keys
                and _path_is_within(os.path.realpath(orig), open_real_root)
                for dst, orig in pending
            )
            preserve_active = bool(
                self.file_path is not None
                and not undo_touches_active
                and (
                    not pending_img_restore
                    or moves.is_batch
                    or len(moves.image_destinations) > 1
                    or moves.image_count > 1
                )
            )
            if self.dirty and not preserve_active:
                if not self.may_continue():
                    return
                pending = preflight()
                already_restored = [
                    (dst, orig)
                    for dst, orig in moves
                    if dst in moves.undo_attempted
                    and _classify_move_restored(dst, orig, moves.fingerprints.get(dst))
                ]
                newly_observed_sidecars = [
                    (dst, orig)
                    for dst, orig in already_restored
                    if os.path.normcase(os.path.abspath(dst)) not in current_img_dest_keys
                    and os.path.normcase(os.path.abspath(orig)) not in moves._undo_synced_originals
                ]
        except OSError as error:
            self.error_message('Undo failed', escape('Could not restore files: %s' % error, quote=False))
            return

        # Persist undoing WAL checkpoint BEFORE moving any file.
        prev_state = moves.state
        moves.state = 'undoing'
        try:
            self._persist_classify_history(self.classify_history)
        except Exception as error:
            moves.state = prev_state
            self.error_message('Undo failed', escape(
                'Could not persist undo journal before moving files: %s' % error, quote=False))
            return

        failure = None
        restored_originals = []
        restored_moved = []
        for dest_path, original_path in pending:
            was_attempted = dest_path in moves.undo_attempted
            moves.undo_attempted.add(dest_path)
            try:
                self._persist_classify_history(self.classify_history)
            except Exception as error:
                if not was_attempted:
                    moves.undo_attempted.discard(dest_path)
                failure = 'Could not persist undo checkpoint for "%s": %s' % (dest_path, error)
                break
            try:
                os.makedirs(os.path.dirname(original_path), exist_ok=True)
                _move_file_exclusive(dest_path, original_path, expected_fp=moves.fingerprints[dest_path])
                if not _classify_move_restored(dest_path, original_path, moves.fingerprints[dest_path]):
                    raise OSError('File was not fully restored: %s' % original_path)
                restored_originals.append(original_path)
                restored_moved.append((dest_path, original_path))
            except Exception as error:
                failure = str(error)
                break

        # Collect image originals and moved-out destinations for incremental list updates.
        img_dest_keys = {os.path.normcase(os.path.abspath(p)) for p in moves.image_destinations}
        restored_pairs = [
            (dst, src) for dst, src in moves
            if os.path.normcase(os.path.abspath(dst)) in img_dest_keys
            and _classify_move_restored(dst, src, moves.fingerprints.get(dst))
        ]
        removed_dests = [dst for dst, _src in restored_pairs]
        restored_images = [src for _dst, src in restored_pairs]

        restored_for_active_pairs = list(restored_moved) + list(newly_observed_sidecars)
        active_affected = any(
            _path_touches_active(d) or _path_touches_active(o)
            for d, o in restored_for_active_pairs
        )

        def _maybe_reload_active_for_restored():
            if not preserve_active and active_affected and self.file_path and os.path.isfile(self.file_path):
                self.load_file(self.file_path)

        def _sync_undo_list_views():
            removed_set_norm = {k for d in removed_dests for k in _path_match_keys(d)}
            listed_removed = [
                p for p in self.m_img_list
                if any(k in removed_set_norm for k in _path_match_keys(p))
            ]
            if self.last_open_dir and listed_removed:
                self._remove_images_from_list(listed_removed)
            if self.file_path and (set(_path_match_keys(self.file_path)) & removed_set_norm):
                self.set_clean()
                self.close_file()
            if self.last_open_dir and restored_images:
                self._insert_images_into_list(
                    restored_images,
                    preferred_path=restored_images[0],
                    preserve_current=preserve_active,
                    force_reload=active_affected,
                )
            elif restored_for_active_pairs:
                _maybe_reload_active_for_restored()
            for _d, orig in restored_for_active_pairs:
                moves._undo_synced_originals.add(os.path.normcase(os.path.abspath(orig)))

        if moves._triage_counted > 0 and moves._triage_epoch == self._triage_epoch and moves.target:
            remaining_imgs = max(0, len(img_dest_keys) - len(restored_pairs))
            decrement = max(0, moves._triage_counted - remaining_imgs)
            if decrement > 0:
                self._triage_counts[moves.target] = max(0, self._triage_counts.get(moves.target, 0) - decrement)
                moves._triage_counted -= decrement

        if failure is not None:
            _sync_undo_list_views()
            self.error_message('Undo failed', escape(
                'Could not fully restore: %s\n'
                'Some files may be partially restored — retry undo (Ctrl+Z) '
                'or check the destination folder.' % failure,
                quote=False,
            ))
            dictionary_note = _cleanup_classify_dictionary(moves, restored=False)
            if dictionary_note:
                self.status(dictionary_note)
            self._update_triage_stats()
            return

        dictionary_note, dict_rm_failed = _cleanup_classify_dictionary_detailed(moves, restored=True)
        if dict_rm_failed:
            moves[:] = []
            moves.image_destinations = []
            moves.image_count = 0
            moves.undo_attempted.clear()
            moves.state = 'in_progress'
            moves._triage_counted = 0
            moves._triage_epoch = None
        else:
            self.classify_history.pop()

        wal_warning = ''
        try:
            self._persist_classify_history(self.classify_history)
        except Exception as error:
            wal_warning = 'Warning: could not update classify journal after undo: %s' % error

        _sync_undo_list_views()
        self._update_triage_stats()
        if len(restored_images) > 1:
            msg = 'Undo: restored %d images' % len(restored_images)
        elif restored_images:
            msg = 'Undo: restored %s' % os.path.basename(restored_images[0])
        else:
            msg = 'Undo: restored %d label file(s)' % len(restored_originals)
        self.status(' '.join(filter(None, (msg, dictionary_note, wal_warning))))

    def create_classify_actions(self):
        """self.classify_targets의 (단축키, 폴더이름) 쌍마다 QAction을 만든다.
        classify_current_image(name)가 '<현재폴더>_<name>'으로 이동을 수행한다."""
        actions = []
        get_str = self.string_bundle.get_string
        for key, name in self.classify_targets:
            icon = {'good': 'next', 'bad': 'close'}.get(name, 'next')
            actions.append(new_action(
                self, get_str('classifyAction') % (name.capitalize(), key, name),
                partial(self.classify_current_image, name), key, icon,
                get_str('classifyActionDetail') % name,
                enabled=False))
        return actions

    def edit_classify_categories(self):
        current = "\n".join('%s %s' % (key, name) for key, name in self.classify_targets)
        text, ok = QInputDialog.getMultiLineText(
            self, 'Edit Classify Categories',
            'One category per line: <shortcut> <folder-name>  (e.g. "g good").\n'
            'The shortcut moves the image + its label to "<folder>_<name>".\n'
            'Saved permanently.',
            current)
        if not ok:
            return
        # Shortcuts already bound elsewhere in the app must be rejected:
        # Qt treats a duplicate as ambiguous and silently disables BOTH keys.
        taken = {}
        for act in self.findChildren(QAction):
            if act in self.classify_actions:
                continue
            seq = act.shortcut().toString()
            if seq:
                taken[seq.lower()] = act.text().replace('&', '') or 'an app action'
        bad_name_chars = set('\\/:*?"<>|')
        targets, seen = [], set()
        for line in text.splitlines():
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 2:
                self.error_message('Edit Classify Categories',
                                   'Each line needs exactly "<shortcut> <folder-name>": %s' % line)
                return
            key, name = parts
            # QKeySequence('gb') parses to an unmatchable Key_unknown whose
            # toString() is '' — that would be a silently dead hotkey.
            key_str = QKeySequence(key).toString()
            if not key_str:
                self.error_message('Edit Classify Categories',
                                   '"%s" is not a usable shortcut key.' % key)
                return
            if key_str.lower() in taken:
                self.error_message('Edit Classify Categories',
                                   'Shortcut "%s" is already used by "%s".'
                                   % (key_str, taken[key_str.lower()]))
                return
            if any(c in bad_name_chars for c in name):
                self.error_message('Edit Classify Categories',
                                   'Folder name "%s" contains characters not allowed in folder names.' % name)
                return
            if key_str.lower() in seen:
                self.error_message('Edit Classify Categories',
                                   'Duplicate shortcut: %s' % key)
                return
            seen.add(key_str.lower())
            targets.append((key, name))
        if not targets:
            return
        data = self.settings.data.copy()
        data[SETTING_CLASSIFY_TARGETS] = targets
        try:
            if not self.settings.save(data=data):
                return
        except Exception as error:
            self.error_message('Error saving settings', escape(str(error)))
            return
        self.settings.data = data
        self._committed_settings_data = data.copy()
        self.classify_targets = targets
        self.rebuild_classify_actions()
        self._update_triage_stats()

    def rebuild_classify_actions(self):
        """카테고리 편집 후 메뉴/단축키/onLoadActive를 재구성한다(재시작 불필요)."""
        old_actions = list(self.classify_actions)
        # 새 액션의 활성 상태는 기존 이미지-의존 액션(close)의 상태를 따른다.
        loaded = self.actions.close.isEnabled()
        for act in old_actions:
            self.menus.file.removeAction(act)
            act.setParent(None)
        self.classify_actions = self.create_classify_actions()
        for act in self.classify_actions:
            act.setEnabled(loaded)
            self.menus.file.insertAction(self.actions.undoSort, act)
        self.actions.classifyActions = self.classify_actions
        base = tuple(a for a in self.actions.onLoadActive if a not in old_actions)
        self.actions.onLoadActive = base + tuple(self.classify_actions)

    def reset_all(self):
        if not self.may_continue():
            return
        self._settings_reset_in_progress = True
        if not self.close():
            self._settings_reset_in_progress = False
            return
        try:
            self.settings.reset()
        except OSError as error:
            self._settings_reset_in_progress = False
            self.error_message(
                'Reset All',
                'Could not delete settings file: %s. Please restart labelImg manually.'
                % escape(str(error)))
            return
        args = [] if getattr(sys, 'frozen', False) else [os.path.abspath(__file__)]
        result = QProcess.startDetached(sys.executable, args)
        started = bool(result[0]) if isinstance(result, tuple) else bool(result)
        if not started:
            self.error_message(
                'Reset All',
                'Settings were reset, but labelImg could not restart automatically. '
                'Please relaunch labelImg manually.')

    def may_continue(self):
        if not self.dirty or self.file_path is None:
            return True
        discard_changes = self.discard_changes_dialog()
        if discard_changes == QMessageBox.Yes:
            return self.save_file()
        return discard_changes == QMessageBox.No

    def discard_changes_dialog(self):
        yes, no, cancel = QMessageBox.Yes, QMessageBox.No, QMessageBox.Cancel
        msg = u'You have unsaved changes, would you like to save them and proceed?\nClick "No" to undo all changes.'
        return QMessageBox.warning(self, u'Attention', msg, yes | no | cancel)

    def error_message(self, title, message):
        return QMessageBox.critical(self, title,
                                    '<p><b>%s</b></p>%s' % (title, message))

    def current_path(self):
        return os.path.dirname(self.file_path) if self.file_path else '.'

    def choose_color1(self):
        color = self.color_dialog.getColor(self.line_color, u'Choose line color',
                                           default=DEFAULT_LINE_COLOR)
        if color:
            self.line_color = color
            Shape.line_color = color
            self.canvas.set_drawing_color(color)
            self.canvas.update()
            self.set_dirty()

    def delete_selected_shape(self):
        if self.canvas.prompt_mode:
            return
        shape = self.canvas.delete_selected()
        if shape is None:
            return
        self.remove_label(shape)
        self.set_dirty()
        if self.no_shapes():
            for action in self.actions.onShapesPresent:
                action.setEnabled(False)

    def choose_shape_line_color(self):
        shape = self.canvas.selected_shape
        if shape is None:
            return
        color = self.color_dialog.getColor(self.line_color, u'Choose Line Color',
                                           default=DEFAULT_LINE_COLOR)
        if color and self.canvas.selected_shape is shape:
            shape.line_color = color
            self.canvas.update()
            self.set_dirty()

    def choose_shape_fill_color(self):
        shape = self.canvas.selected_shape
        if shape is None:
            return
        color = self.color_dialog.getColor(self.fill_color, u'Choose Fill Color',
                                           default=DEFAULT_FILL_COLOR)
        if color and self.canvas.selected_shape is shape:
            shape.fill_color = color
            self.canvas.update()
            self.set_dirty()

    def copy_shape(self):
        if self.canvas.end_move(copy=True):
            shape = self.canvas.selected_shape
            self.add_label(shape)
            self.label_list.setCurrentItem(self.shapes_to_items[shape])
            if self.m_img_list:
                self.file_list_widget.setCurrentRow(self.cur_img_idx)
            self.set_dirty()

    def move_shape(self):
        shape = self.canvas.selected_shape
        before = list(shape.points) if shape is not None else []
        if self.canvas.end_move(copy=False):
            self.on_shape_moved(shape, before)

    def load_predefined_classes(self, predef_classes_file):
        try:
            with open(predef_classes_file, encoding='utf-8-sig') as classes_file:
                classes = [label for label in map(str.strip, classes_file) if label]
        except FileNotFoundError:
            if self._class_file_explicit and not getattr(sys, 'frozen', False):
                self.error_message('Class file missing', escape(os.fspath(predef_classes_file)))
        except (OSError, UnicodeError) as error:
            self.error_message('Failed to read classes', escape(str(error)))
        else:
            self.label_hist.extend(classes)

    def _profile_classes_file(self):
        if self.os_name == 'Windows':
            directory, subdirs = os.environ.get('APPDATA', ''), ('AppData', 'Roaming')
        else:
            directory, subdirs = os.environ.get('XDG_CONFIG_HOME', ''), ('.config',)
        if not os.path.isabs(directory):
            directory = os.path.join(os.path.expanduser('~'), *subdirs)
        return os.path.join(directory, __appname__, 'predefined_classes.txt')

    def get_persistent_classes_file(self, bundled_default):
        frozen = getattr(sys, 'frozen', False)
        package_parts = os.path.normcase(os.path.abspath(__file__)).split(os.sep)
        installed = 'site-packages' in package_parts or 'dist-packages' in package_parts
        self._edit_classes_in_profile = installed and not frozen and not self._class_file_explicit
        self._user_classes_file = None
        if not self._class_file_explicit and (frozen or installed):
            self._user_classes_file = self._profile_classes_file()
            if os.path.exists(self._user_classes_file):
                return self._user_classes_file

        if frozen:
            target = os.path.join(os.path.dirname(sys.executable), 'predefined_classes.txt')
        else:
            target = bundled_default
            if self._class_file_explicit or installed:
                return target

        if os.path.exists(target):
            return target

        data = b'person\n'
        try:
            if frozen and os.path.exists(bundled_default):
                with open(bundled_default, 'rb') as seed:
                    data = seed.read()
            atomic_write_bytes(target, data)
        except OSError as error:
            if frozen and self._class_file_explicit:
                print('predefined classes bootstrap failed:', error)
                return bundled_default
            if self._user_classes_file is None:
                self.error_message('Failed to create classes', escape(str(error)))
                return target
            try:
                self._publish_classes(self._user_classes_file, data)
            except OSError as fallback_error:
                self.error_message('Failed to create classes',
                                   escape('%s\n%s' % (error, fallback_error)))
            else:
                self.error_message('Using per-user classes',
                                   escape('Could not create classes next to the executable. '
                                          'Saved classes to "%s".' % self._user_classes_file))
                return self._user_classes_file
        return target

    def _publish_classes(self, target, data):
        try:
            mode = os.stat(target).st_mode
        except FileNotFoundError:
            pass
        else:
            write_bits = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
            if not mode & write_bits or not os.access(target, os.W_OK):
                raise PermissionError('Class file is read-only: "%s"' % target)
        if self._user_classes_file is not None and _path_key(target) == _path_key(self._user_classes_file):
            os.makedirs(os.path.dirname(target), exist_ok=True)
        atomic_write_bytes(target, data)

    def edit_default_classes(self):
        current = "\n".join(self.label_hist)
        text, ok = QInputDialog.getMultiLineText(
            self, 'Edit Default Classes',
            'One class per line. Saved permanently; used when drawing new boxes (W).',
            current)
        if not ok:
            return
        classes = [c.strip() for c in text.splitlines() if c.strip()]
        if not classes:
            return
        data = ("\n".join(classes) + "\n").encode('utf-8')
        user_file = self._user_classes_file
        target = original_target = user_file if self._edit_classes_in_profile else self.predefined_classes_file
        try:
            try:
                self._publish_classes(target, data)
            except OSError as error:
                if (user_file is None or _path_key(target) == _path_key(user_file)
                        or not (isinstance(error, PermissionError) or error.errno == errno.EROFS)):
                    raise
                self._publish_classes(user_file, data)
                target = user_file
        except OSError as error:
            self.error_message('Error', 'Failed to save classes: %s' % escape(str(error)))
            return
        self.predefined_classes_file = target
        self.reload_predefined_classes(classes)
        if _path_key(target) != _path_key(original_target):
            QMessageBox.warning(self, 'Using per-user classes',
                                'Could not edit the original file. Saved classes to "%s".' % target)

    def reload_predefined_classes(self, classes):
        self.label_hist = list(classes)
        self._new_labels_since_clean.clear()
        self.default_label = self.label_hist[0] if self.label_hist else None
        # refresh the new-box label dialog (W key)
        self.label_dialog = LabelDialog(parent=self, list_item=self.label_hist)
        # refresh the "use default label" combo box
        try:
            self.default_label_combo_box.cb.blockSignals(True)
            self.default_label_combo_box.cb.clear()
            self.default_label_combo_box.cb.addItems(self.label_hist)
            self.default_label_combo_box.cb.blockSignals(False)
        except Exception:
            pass

    def _clear_annotation_state(self):
        self._annotation_provenance = None
        self._loaded_box_bounds = {}
        self._coco_context = None
        self._coco_display_path = None
        self._unreadable_annotations = set()
        self._annotation_refusals = {}
        self._annotation_choices = []
        self._competing_yolo_skips = {}

    def _refuse_annotation(self, path, conflict_paths=()):
        key = _annotation_key(path)
        self._unreadable_annotations.add(key)
        self._annotation_refusals[key] = conflict_paths

    def _read_annotation(self, path, format_, file_path, *, image=None):
        if format_ == LabelFileFormat.PASCAL_VOC:
            reader = PascalVocReader(path)
        elif format_ == LabelFileFormat.YOLO:
            if image is None:
                image = self.image if file_path == self.file_path else read(file_path)
            if image is None or image.isNull():
                raise ValueError('Could not read the dimensions of "%s".' % file_path)
            try:
                reader = YoloReader(path, image)
            except (YoloParseError, UnicodeError, OSError):
                # Empty annotations can be read without a dictionary. The
                # writer still validates the dictionary when publishing.
                try:
                    with open(path, 'r', encoding=ANNOTATION_READ_ENCODING) as file:
                        blank = not any(line.strip() for line in file)
                except (UnicodeError, OSError):
                    blank = False
                if blank:
                    return _AnnotationRead([], False, 0, True)
                raise
        elif format_ == LabelFileFormat.COCO:
            observed = _observe_annotation_target(path)
            data = self._coco_data_for_observation(path, observed, action='reading')
            reader = COCOReader(path, file_path, dataset=data, scan_images=self.m_img_list)
            if _observe_annotation_target(path) != observed:
                raise _UninspectableAnnotation('"%s" changed while reading.' % path)
            coco = _COCORead(path, observed, reader.owned_entry, reader.shape_metadata,
                             reader.hidden_rows, reader.crowd_rows, reader.binding_error,
                             tuple(reader.shape_types), tuple(reader.point_visibilities))
            return _AnnotationRead(reader.get_shapes(), reader.verified, 0, reader.found_image, coco)
        else:
            reader = CreateMLReader(path, file_path)
        return _AnnotationRead(reader.get_shapes(), reader.verified,
                               getattr(reader, 'skipped_lines', 0), getattr(reader, 'found_image', True))

    def _read_candidate(self, candidate, file_path, *, image=None):
        candidate.key = _annotation_key(candidate.path)
        if candidate.error is None:
            try:
                candidate.read = self._read_annotation(candidate.path, candidate.format, file_path, image=image)
                if candidate.read.coco is not None:
                    observed = candidate.read.coco.observed
                    if observed != _AnnotationObservation(candidate.key, candidate.version):
                        raise _UninspectableAnnotation('"%s" changed while reading.' % candidate.path)
            except _READ_ERRORS as error:
                candidate.read = None
                candidate.error = error

    def _read_explicit_annotation(self, path, format_, file_path, *, sniff=False):
        present, version, error = _probe_annotation(path)
        if not present:
            error = _UninspectableAnnotation('"%s" is missing or is not a regular file.' % path)
        if sniff and error is None and format_ == LabelFileFormat.CREATE_ML and is_coco_json(path):
            format_ = LabelFileFormat.COCO
        candidate = _AnnotationCandidate(path, format_, 'explicit', version, error)
        self._read_candidate(candidate, file_path)
        return candidate

    def _select_annotation_format(self, candidate, file_path, *, pin=True):
        self.set_format(_FORMAT_NAMES[candidate.format])
        if pin and candidate.format == LabelFileFormat.COCO:
            target = self.coco_dataset_target(file_path)
            if target is None or not self.is_same_path(candidate.path, target):
                self.coco_dataset_path = candidate.path

    def _clear_annotation_canvas(self, candidate):
        if candidate.location != 'default COCO':
            self._select_annotation_format(candidate, self.file_path)
        self.load_labels([])
        self.canvas.verified = False
        if self.label_file is not None:
            self.label_file.verified = False
        self._annotation_provenance = None

    def _report_annotation_error(self, path, error):
        self.status('Error reading %s' % path)
        self.error_message('Error opening annotation',
                           '<b>Could not load "%s"</b>.<br/>%s'
                           % (escape(path, quote=False), escape(str(error), quote=False)))

    @staticmethod
    def _coco_hidden_notice(coco):
        if coco is not None and coco.hidden_rows:
            return '%d COCO annotations in %s are hidden and preserved.' % (coco.hidden_rows, coco.source)
        return ''

    def _record_annotation_read(self, candidate, file_path, owned):
        key = candidate.key
        version, entry = None, None
        if candidate.read.coco is not None:
            version, entry = candidate.read.coco.observed.version, candidate.read.coco.entry
        else:
            try:
                observed = _observe_annotation_target(candidate.path)
                if (candidate.version is not None and candidate.version[3] is not None
                        and observed == _AnnotationObservation(key, candidate.version)):
                    version = candidate.version
            except _COCO_ERRORS:
                pass
        kind = 'owned read' if owned else 'FOREIGN'
        self._annotation_provenance = _AnnotationProvenance(
            _annotation_key(file_path), key, candidate.format, kind, version, entry)

    def _choose_annotation(self):
        dialog = QDialog(self)
        dialog.setWindowTitle(self.string_bundle.get_string('str5ChooseAnnotationTitle'))
        layout = QVBoxLayout(dialog)
        if self.dirty:
            layout.addWidget(QLabel(self.string_bundle.get_string('str5ChooseAnnotationUnsaved'), dialog))
        choices = QListWidget(dialog)
        primary = any(choice.location == 'primary' for choice in self._annotation_choices)
        state_keys = {
            'readable': 'str5AnnotationReadable',
            'readable with skips': 'str5AnnotationReadableWithSkips',
            'not read': 'str5AnnotationNotRead',
            'uninspectable': 'str5AnnotationUninspectable',
            'unreadable': 'str5AnnotationUnreadable',
        }
        for item in self._annotation_choices:
            state = self.string_bundle.get_string(state_keys[item.state]) if item.state in state_keys else item.state
            if item.location == 'legacy' and primary:
                state = self.string_bundle.get_string('str5LegacyMaskedByPrimary') + (', ' + state if item.state != 'not read' else '')
            choices.addItem('%s (%s, %s)' % (item.path, _FORMAT_NAMES[item.format], state))
        choices.setCurrentRow(0)
        layout.addWidget(choices)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel, parent=dialog)
        load = buttons.addButton(self.string_bundle.get_string('str5LoadSelected'), QDialogButtonBox.AcceptRole)
        load.clicked.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.resize(720, 300)
        if dialog.exec() == QDialog.Accepted and choices.currentRow() >= 0:
            return self._annotation_choices[choices.currentRow()]
        return None

    def _load_annotation(self, path, format_, file_path, *, candidate=None, owned=False,
                         from_dialog=False, choosing=False, previous=False):
        if candidate is None:
            candidate = self._read_explicit_annotation(path, format_, file_path, sniff=from_dialog)
        if candidate.read is None:
            if from_dialog:
                lookup = self._annotation_source(file_path)
                if (lookup.selected is not None and _annotation_key(lookup.selected.path) == candidate.key
                        and len(lookup.candidates) <= 1 and not lookup.masked):
                    self._refuse_annotation(path)
                    self._clear_annotation_canvas(lookup.selected)
            self._report_annotation_error(path, candidate.error)
            return False

        coco = candidate.read.coco
        if coco is not None and coco.binding_error:
            self.status(coco.binding_error)
            return False
        if not candidate.read.found_image:
            return True

        if (from_dialog or choosing) and candidate.format != LabelFileFormat.COCO:
            owned = any(item.format == candidate.format and item.error is None
                        and _annotation_key(item.path) == candidate.key
                        for group in self._sidecar_groups(file_path) for item in group)

        self._select_annotation_format(candidate, file_path, pin=not previous)
        if choosing:
            self.set_clean()
        shapes = candidate.read.shapes
        if previous and coco is not None:
            shapes = [shape for shape, (_, crowd) in zip(shapes, coco.shape_metadata) if not crowd]
            coco = None
        self.load_labels(shapes, coco=coco, previous=previous)
        self.canvas.verified = candidate.read.verified
        if self.label_file is not None:
            self.label_file.verified = candidate.read.verified
        if previous:
            self._annotation_provenance = None
            self.set_dirty()
        else:
            self._record_annotation_read(candidate, file_path, owned)
            if coco is not None:
                self._coco_reload_required.pop(coco.observed.key, None)
                notice = self._coco_hidden_notice(coco)
                if notice:
                    self.status(notice)

        if choosing:
            for index, item in enumerate(self._annotation_choices):
                if item.path == candidate.path:
                    candidate.location = item.location
                    self._annotation_choices[index] = candidate
                    break
            if (candidate.format == LabelFileFormat.YOLO
                    and candidate.location == self._annotation_choices[0].location):
                competing = sum(item.location == candidate.location for item in self._annotation_choices) > 1
                self._competing_yolo_skips.pop(candidate.key, None)
                if competing and candidate.read.skipped_lines:
                    self._competing_yolo_skips[candidate.key] = candidate.read.skipped_lines
        if (from_dialog or choosing) and candidate.read.skipped_lines:
            self.status('Loaded %s. Skipped %d malformed rows and recovered %d boxes.'
                        % (path, candidate.read.skipped_lines, len(candidate.read.shapes)))
        return True

    def import_coco_dialog(self, _value=False):
        if self.file_path is None:
            self.statusBar().showMessage('Please select image first')
            self.statusBar().show()
            return

        target = self.coco_dataset_target()
        path = os.path.dirname(target) if target else self.current_path()
        filters = "COCO dataset JSON (%s)" % ' '.join(['*.json'])
        filename, _ = QFileDialog.getOpenFileName(
            self, '%s - Choose a COCO dataset json' % __appname__, path, filters)
        if not filename:
            return
        filename = filename

        candidate = self._read_explicit_annotation(filename, LabelFileFormat.COCO, self.file_path)
        if candidate.read is None:
            self._report_annotation_error(filename, candidate.error)
            return False

        # Adopt a validated dataset even if this image is not in it yet.
        self.assist.invalidate_document()
        self.coco_dataset_path = filename
        self.set_format(FORMAT_COCO)
        if candidate.read.found_image:
            self._load_annotation(filename, candidate.format, self.file_path, candidate=candidate, owned=True)
        else:
            self.status(candidate.read.coco.binding_error or 'No annotations for %s in %s'
                        % (os.path.basename(self.file_path), os.path.basename(filename)))
        return True

    def export_coco_dialog(self, _value=False):
        if self.file_path is None:
            self.statusBar().showMessage('Please select image first')
            self.statusBar().show()
            return

        target = self.coco_dataset_target() or os.path.join(self.current_path(),
                                                            COCO_DEFAULT_DATASET_NAME)
        filters = "COCO dataset JSON (%s)" % ' '.join(['*.json'])
        filename, _ = QFileDialog.getSaveFileName(
            self, '%s - Choose a COCO dataset json' % __appname__, target, filters, '',
            QFileDialog.DontConfirmOverwrite)
        if not filename:
            return
        filename = filename
        if filename[-5:].lower() != JSON_EXT:
            filename += JSON_EXT

        # Merges the current image into the chosen dataset (creating it if
        # needed) and keeps it as the target for subsequent saves.
        previous_pin, previous_format = self.coco_dataset_path, self.label_file_format
        self.coco_dataset_path = filename
        self.set_format(FORMAT_COCO)
        if self._save_file(filename):
            return True
        self.coco_dataset_path = previous_pin
        self.set_format(_FORMAT_NAMES[previous_format])
        return False

    def copy_previous_bounding_boxes(self):
        # Guard: a standalone image (Open File) isn't in m_img_list; list.index would ValueError.
        if not self.m_img_list or self.file_path not in self.m_img_list:
            return
        current_index = self.m_img_list.index(self.file_path)
        if current_index - 1 >= 0:
            prev_file_path = self.m_img_list[current_index - 1]
            lookup = self._annotation_source(prev_file_path, image=self.image)
            candidate = lookup.selected
            notices = self._lookup_notices(lookup)
            if candidate is not None:
                if candidate.read is None:
                    if len(lookup.candidates) <= 1:
                        self._report_annotation_error(candidate.path, candidate.error)
                    if notices:
                        self.status(' '.join(notices))
                    return False
                coco = candidate.read.coco
                if coco is not None and coco.binding_error:
                    self.status(coco.binding_error)
                    return False
                if coco is not None and candidate.read.found_image:
                    if not any(not crowd for _, crowd in coco.shape_metadata):
                        self.status('There are no editable COCO boxes to copy from %s.' % coco.source)
                        return False
                    if coco.crowd_rows:
                        notices.append('%d crowd annotations from %s were omitted when copying boxes.'
                                       % (coco.crowd_rows, coco.source))
                self._load_annotation(candidate.path, candidate.format, prev_file_path,
                                      candidate=candidate, previous=True)
            if notices:
                self.status(' '.join(notices))
            saved = self.save_file()
            if notices:
                status = self.statusBar().currentMessage()
                if status != ' '.join(notices):
                    self.status(' '.join(notices + [status]))
            return saved

    def toggle_paint_labels_option(self):
        for shape in self.canvas.shapes:
            shape.paint_label = self.display_label_option.isChecked()

    def toggle_draw_square(self):
        # Activation and canvas focus can change during construction or teardown.
        canvas = getattr(self, 'canvas', None)
        option = getattr(self, 'draw_squares_option', None)
        if canvas is None or option is None or not shiboken6.isValid(canvas) or not shiboken6.isValid(option):
            return
        canvas.set_drawing_shape_to_square(option.isChecked())

    def show_about_qt_dialog(self):
        QMessageBox.aboutQt(self, self.string_bundle.get_string('aboutQt'))

def inverted(color):
    return QColor(*[255 - v for v in color.getRgb()])


def read(filename, default=None):
    try:
        reader = QImageReader(filename)
        reader.setAutoTransform(True)
        return reader.read()
    except Exception:
        return default


def bundled_class_file_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "data", "predefined_classes.txt")


def get_main_app(argv=None):
    """
    Standard boilerplate Qt application code.
    Do everything but app.exec() -- so that we can test the application in one thread
    """
    if not argv:
        argv = []
    # QApplication is a process-wide singleton — reuse an existing instance
    # (e.g. when several tests construct the app) instead of crashing.
    app = QApplication.instance()
    if app is None:
        app = QApplication(argv)
    app.setApplicationName(__appname__)
    app.setWindowIcon(new_icon("app"))
    # Tzutalin 201705+: Accept extra agruments to change predefined class file
    argparser = argparse.ArgumentParser()
    argparser.add_argument("image_dir", nargs="?")
    argparser.add_argument("class_file", nargs="?")
    argparser.add_argument("save_dir", nargs="?")
    args = argparser.parse_args(argv[1:])

    args.image_dir = args.image_dir and os.path.normpath(args.image_dir)
    args.class_file = os.path.normpath(args.class_file) if args.class_file else None
    args.save_dir = args.save_dir and os.path.normpath(args.save_dir)

    # Usage : labelImg.py image classFile saveDir
    win = MainWindow(args.image_dir,
                     args.class_file,
                     args.save_dir,
                     class_file_explicit=bool(args.class_file))
    win.show()
    return app, win


def _safe_write_stderr(message):
    stream = sys.stderr
    if stream is None:
        return
    try:
        stream.write(message)
    except Exception:
        pass


def _safe_flush_stdio():
    for stream in (sys.stdout, sys.stderr):
        if stream is None:
            continue
        try:
            stream.flush()
        except Exception:
            pass


def _hard_exit(exit_code):
    """Terminate immediately without running Python or DLL teardown.

    On Windows, os._exit() invokes ExitProcess/DLL_PROCESS_DETACH, which can
    stall and crash with 0xC0000005 under Qt6 when a worker thread is still
    blocked. TerminateProcess avoids DLL teardown and returns exit_code directly.
    """
    code = int(exit_code)
    if sys.platform == 'win32':
        try:
            import ctypes
            k32 = ctypes.WinDLL('kernel32', use_last_error=True)
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
            k32.TerminateProcess(k32.GetCurrentProcess(), code & 0xFFFFFFFF)
        except Exception:
            pass
    os._exit(code)


def main():
    """construct main app and run it"""
    self_test_report = os.environ.get('LABELIMG_SELF_TEST')
    if self_test_report:
        from libs.self_test import run_self_test
        return run_self_test(self_test_report, get_main_app, bundled_class_file_path())
    app, win = get_main_app(sys.argv)
    service = getattr(win, 'inference_service', None)
    exit_code = app.exec()
    if getattr(win, 'dirty', False) and not getattr(win, '_close_accepted', False):
        _safe_write_stderr(
            'Warning: labelImg exited with unsaved changes without an accepted close.\n')
        _safe_flush_stdio()
        exit_code = exit_code if exit_code != 0 else 1
    if service is None:
        return exit_code
    service.shutdown()
    if not service.wait_for_done(5000):
        # Workers may still hold model or logging locks. Skip Python teardown
        # and Qt's unbounded QThreadPool destructor on this path.
        _hard_exit(exit_code)
    return exit_code

if __name__ == '__main__':
    sys.exit(main())
