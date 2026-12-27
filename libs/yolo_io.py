#!/usr/bin/env python
# -*- coding: utf8 -*-
import contextlib
import hashlib
import io
import math
import os
import stat
import tempfile
import threading
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from itertools import chain
from uuid import uuid4

if os.name == 'nt':
    import msvcrt
else:
    import fcntl

from libs.atomic_io import replace_with_retry
from libs.constants import DEFAULT_ENCODING

TXT_EXT = '.txt'
ENCODE_METHOD = DEFAULT_ENCODING
ANNOTATION_READ_ENCODING = 'utf-8-sig'
SAVE_REFUSAL_HINT = (' To keep working, choose No to discard changes at the save prompt, '
                     'turn off Auto Save, or switch annotation format.')


class YoloParseError(Exception):
    """Raised when a YOLO annotation cannot be loaded (e.g. classes.txt missing)."""


class YoloSaveError(Exception):
    """Raised when a YOLO save cannot safely publish its output."""


def parse_yolo_classes(text):
    return text.strip('\n').split('\n')


def _path_key(path):
    return os.path.normcase(os.path.abspath(path))


def _classes_path(annotation_path):
    return os.path.join(os.path.dirname(os.path.abspath(annotation_path)), 'classes.txt')


def _read_classes_with_bytes(path):
    try:
        with open(path, 'rb') as classes_file:
            raw = classes_file.read()
        with io.TextIOWrapper(io.BytesIO(raw), encoding='utf-8-sig', newline=None) as wrapper:
            entries = parse_yolo_classes(wrapper.read())
    except FileNotFoundError:
        return None, None
    except (UnicodeDecodeError, OSError) as error:
        raise YoloSaveError(
            ('Cannot save YOLO: cannot read class dictionary "%s": %s. '
             'Save it as UTF-8 (labelImg reads class lists as UTF-8).') % (path, error)
            + SAVE_REFUSAL_HINT) from error
    if not any(entry.strip() for entry in entries):
        raise YoloSaveError(
            'Cannot save YOLO: "%s" has no non-whitespace class names. '
            'Existing class indices may be in use.' % path + SAVE_REFUSAL_HINT)
    return entries, raw


def _read_classes(path):
    entries, _raw = _read_classes_with_bytes(path)
    return entries


def _class_seed(dictionaries, existing):
    if not existing:
        return []

    # existing is in normalized path order, so the first longest sequence wins.
    seed_key = max(existing, key=lambda key: len(existing[key]))
    seed = existing[seed_key]
    for key, entries in existing.items():
        if entries != seed[:len(entries)]:
            index = next(i for i, (left, right) in enumerate(zip(entries, seed)) if left != right)
            raise YoloSaveError(
                'Cannot save YOLO: incompatible class order in "%s" and "%s" at ID %d. '
                'Existing annotations were left in place. A session opened on a sub-folder '
                'still works with its local dictionary and does not check the parent mapping. '
                'Reconcile the dictionaries manually before saving from the dataset root.'
                % (dictionaries[key], dictionaries[seed_key], index) + SAVE_REFUSAL_HINT)
    return seed.copy()


def _check_orphan_annotations(target_file, annotation_paths, missing_dictionaries):
    if not missing_dictionaries:
        return
    if isinstance(annotation_paths, Mapping):
        by_dictionary = annotation_paths
        annotation_paths = chain.from_iterable(by_dictionary.get(key, ())
                                               for key in missing_dictionaries)
    seen = set()
    for path in chain((target_file,), annotation_paths):
        if path in seen:
            continue
        seen.add(path)
        key = _path_key(_classes_path(path))
        if key not in missing_dictionaries or _path_key(path) == key:
            continue
        try:
            mode = os.stat(path).st_mode
        except FileNotFoundError:
            continue
        except OSError:
            pass
        else:
            if not stat.S_ISREG(mode):
                continue
            try:
                with open(path, 'r', encoding=ANNOTATION_READ_ENCODING) as annotation:
                    if not any(line.strip() for line in annotation):
                        continue
            except (OSError, UnicodeDecodeError):
                pass
        raise YoloSaveError(
            'Cannot seed "%s": existing YOLO annotation "%s" has no class dictionary.'
            % (missing_dictionaries[key], path) + SAVE_REFUSAL_HINT)


def _open_stage_file(directory, mode):
    temp_path = os.path.join(directory, '.labelimg-yolo-%s.tmp' % uuid4().hex)
    # Let the kernel apply umask for new files without mutating process-global
    # umask; keep replacements of existing files private until chmod.
    fd = os.open(
        temp_path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_BINARY', 0),
        0o600 if mode is not None else 0o666)
    try:
        return os.fdopen(fd, 'wb'), temp_path
    except BaseException:
        os.close(fd)
        try:
            os.unlink(temp_path)
        except OSError:
            pass
        raise


_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS = {}


def _private_lock_dir():
    if hasattr(os, 'getuid'):
        lock_dir = os.path.join(tempfile.gettempdir(), 'labelimg-yolo-locks-%d' % os.getuid())
        os.makedirs(lock_dir, mode=0o700, exist_ok=True)
        try:
            st = os.lstat(lock_dir)
        except OSError as error:
            raise YoloSaveError('Cannot inspect YOLO lock directory "%s": %s' % (lock_dir, error)) from error
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or (st.st_mode & 0o022) != 0:
            raise YoloSaveError('Unsafe YOLO lock directory "%s".' % lock_dir)
        return lock_dir
    lock_dir = os.path.join(tempfile.gettempdir(), 'labelimg-yolo-locks')
    os.makedirs(lock_dir, exist_ok=True)
    return lock_dir


def _get_thread_lock(key):
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _THREAD_LOCKS[key] = lock
        return lock


@contextlib.contextmanager
def _dictionary_locks(paths):
    keys = sorted({
        hashlib.sha256(os.path.normcase(os.path.realpath(path)).encode('utf-8')).hexdigest()
        for path in paths
    })
    if not keys:
        yield
        return
    lock_dir = _private_lock_dir()
    acquired_thread_locks = []
    acquired_fds = []
    try:
        for key in keys:
            tlock = _get_thread_lock(key)
            tlock.acquire()
            acquired_thread_locks.append(tlock)
            lock_path = os.path.join(lock_dir, key + '.lock')
            flags = os.O_CREAT | os.O_RDWR | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_BINARY', 0)
            fd = os.open(lock_path, flags, 0o600)
            try:
                if os.name == 'nt':
                    if os.fstat(fd).st_size == 0:
                        os.write(fd, b'\x00')
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
                else:
                    fcntl.flock(fd, fcntl.LOCK_EX)
            except BaseException:
                os.close(fd)
                raise
            acquired_fds.append(fd)
        yield
    finally:
        for fd in reversed(acquired_fds):
            try:
                if os.name == 'nt':
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(fd)
            except OSError:
                pass
        for tlock in reversed(acquired_thread_locks):
            tlock.release()


def _rollback_dictionaries(published_dicts):
    """Best-effort rollback of dictionary updates when Pass 3 fails under lock.

    Only touches a dictionary if its on-disk inode (when available) AND exact
    bytes still match the file we placed in Pass 2.
    """
    for dict_path, old_bytes, placed_id, mode, written_bytes in reversed(published_dicts):
        try:
            cur_st = os.lstat(dict_path)
            if placed_id[1] != 0 and (cur_st.st_dev, cur_st.st_ino) != placed_id:
                continue
            with open(dict_path, 'rb') as current_file:
                if current_file.read() != written_bytes:
                    continue
            if old_bytes is None:
                os.unlink(dict_path)
            else:
                abs_dest = os.path.abspath(dict_path)
                directory = os.path.dirname(abs_dest) or '.'
                tmp_file, tmp_path = _open_stage_file(directory, mode)
                try:
                    with tmp_file:
                        tmp_file.write(old_bytes)
                        tmp_file.flush()
                        if mode is not None:
                            try:
                                os.chmod(tmp_path, mode)
                            except OSError:
                                pass
                        os.fsync(tmp_file.fileno())
                    replace_with_retry(tmp_path, dict_path)
                except BaseException:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
                    raise
        except OSError:
            pass


def _publish_outputs(outputs, *, before_publish=None, no_overwrite_destinations=(), expected_bytes=None):
    staged = {}
    modes = {}
    data_by_dest = dict(outputs)
    published_dicts = []
    failure = None
    no_overwrite = set(no_overwrite_destinations)
    try:
        for destination, data in outputs:
            abs_dest = os.path.abspath(destination)
            directory = os.path.dirname(abs_dest) or '.'
            mode = None
            if os.name == 'posix':
                try:
                    mode = stat.S_IMODE(os.stat(abs_dest).st_mode)
                except FileNotFoundError:
                    pass
            modes[destination] = mode
            temporary, temp_path = _open_stage_file(directory, mode)
            staged[destination] = temp_path
            with temporary:
                temporary.write(data)
                temporary.flush()
                if mode is not None:
                    try:
                        os.chmod(temp_path, mode)
                    except OSError:
                        pass
                os.fsync(temporary.fileno())
        lock_ctx = _dictionary_locks(expected_bytes.keys()) if expected_bytes is not None else contextlib.nullcontext()
        with lock_ctx:
            # Pass 1: validate every destination before publishing any dictionary
            # (also keeps dictionary creation FAT32/exFAT-compatible via replace_with_retry).
            if before_publish is not None:
                before_publish()
            if no_overwrite:
                for target_dest in no_overwrite:
                    if os.path.lexists(target_dest):
                        raise FileExistsError(target_dest)
                if any(destination not in no_overwrite for destination, _ in outputs):
                    for target_dest in no_overwrite:
                        target_dir = os.path.dirname(os.path.abspath(target_dest)) or '.'
                        probe_path = os.path.join(target_dir, '.labelimg-yolo-linkprobe-%s.tmp' % uuid4().hex)
                        try:
                            os.link(staged[target_dest], probe_path)
                        except OSError as error:
                            raise YoloSaveError(
                                'Cannot save YOLO without overwrite: filesystem does not support '
                                'hard links in "%s": %s' % (target_dir, error)
                            ) from error
                        finally:
                            try:
                                os.unlink(probe_path)
                            except FileNotFoundError:
                                pass
            if expected_bytes is not None:
                for dict_path, expected in expected_bytes.items():
                    if expected is None:
                        if os.path.lexists(dict_path):
                            raise YoloSaveError(
                                'Cannot save YOLO: dictionary "%s" was created concurrently.' % dict_path
                            )
                    else:
                        try:
                            with open(dict_path, 'rb') as current_file:
                                current = current_file.read()
                        except FileNotFoundError as error:
                            raise YoloSaveError(
                                'Cannot save YOLO: dictionary "%s" changed concurrently.' % dict_path
                            ) from error
                        if current != expected:
                            raise YoloSaveError(
                                'Cannot save YOLO: dictionary "%s" changed concurrently.' % dict_path
                            )
            # Pass 2: publish all dictionaries first so readers can always resolve
            # class IDs the instant the annotation file becomes visible.
            try:
                for destination, _ in outputs:
                    if destination in no_overwrite:
                        continue
                    st = os.lstat(staged[destination])
                    placed_id = (st.st_dev, st.st_ino)
                    replace_with_retry(staged[destination], destination)
                    del staged[destination]
                    old_bytes = expected_bytes.get(destination) if expected_bytes is not None else None
                    published_dicts.append((
                        destination,
                        old_bytes,
                        placed_id,
                        modes.get(destination),
                        data_by_dest[destination],
                    ))
            except BaseException:
                if no_overwrite and published_dicts:
                    _rollback_dictionaries(published_dicts)
                raise
            # Pass 3: publish no-overwrite annotation targets last via atomic os.link;
            # on failure, roll back only dictionaries whose inode still matches ours.
            for destination, _ in outputs:
                if destination in no_overwrite:
                    try:
                        os.link(staged[destination], destination)
                    except OSError as error:
                        if published_dicts:
                            _rollback_dictionaries(published_dicts)
                            if isinstance(error, FileExistsError):
                                raise YoloSaveError(
                                    'YOLO annotation "%s" appeared concurrently after updating class dictionary.'
                                    % destination
                                ) from error
                            raise YoloSaveError(
                                'Cannot publish YOLO annotation "%s": %s' % (destination, error)
                            ) from error
                        raise
    except BaseException as error:
        failure = error
        raise
    finally:
        cleanup_errors = []
        for path in staged.values():
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
            except OSError as error:
                cleanup_errors.append('Cannot remove YOLO temporary file "%s": %s' % (path, error))
        if cleanup_errors:
            raise YoloSaveError('\n'.join([str(failure), *cleanup_errors])) from failure


class YOLOWriter:

    def __init__(self, folder_name, filename, img_size, database_src='Unknown', local_img_path=None):
        self.folder_name = folder_name
        self.filename = filename
        self.database_src = database_src
        self.img_size = img_size
        self.box_list = []
        self.local_img_path = local_img_path
        self.verified = False

    def add_bnd_box(self, x_min, y_min, x_max, y_max, name, difficult):
        bnd_box = {'xmin': x_min, 'ymin': y_min, 'xmax': x_max, 'ymax': y_max}
        bnd_box['name'] = name
        bnd_box['difficult'] = difficult
        self.box_list.append(bnd_box)

    def bnd_box_to_yolo_line(self, box, class_list):
        x_min = box['xmin']
        x_max = box['xmax']
        y_min = box['ymin']
        y_max = box['ymax']

        x_center = float((x_min + x_max)) / 2 / self.img_size[1]
        y_center = float((y_min + y_max)) / 2 / self.img_size[0]

        w = float((x_max - x_min)) / self.img_size[1]
        h = float((y_max - y_min)) / self.img_size[0]

        class_index = class_list.index(box['name'])

        return class_index, x_center, y_center, w, h

    def save(self, class_list=None, target_file=None, *, dataset_classes_paths=(),
             root_classes_path=None, orphan_annotation_paths=(),
             before_publish=None, no_overwrite_target=False):
        """Publish an annotation with its adjacent dictionary and optional root allocator.

        Orphan candidates can be a flat iterable or grouped by normalized dictionary path.
        """
        if target_file is None:
            target_file = self.filename + TXT_EXT
        local_classes_path = _classes_path(target_file)
        publish_paths = {}
        if root_classes_path is not None:
            publish_paths[_path_key(root_classes_path)] = root_classes_path
        publish_paths[_path_key(local_classes_path)] = local_classes_path
        target_key = _path_key(target_file)
        if target_key in publish_paths:
            raise YoloSaveError(
                'Cannot save YOLO annotation "%s": that path is reserved for classes.txt.'
                % target_file + SAVE_REFUSAL_HINT)

        dictionaries = publish_paths.copy()
        for path in dataset_classes_paths:
            dictionaries.setdefault(_path_key(path), path)
        existing = {}
        existing_raw_bytes = {}
        for key in sorted(dictionaries):
            entries, raw_bytes = _read_classes_with_bytes(dictionaries[key])
            existing_raw_bytes[key] = raw_bytes
            if entries is not None:
                existing[key] = entries

        classes = _class_seed(dictionaries, existing)
        seen = set(classes)
        history = () if class_list is None else class_list
        for name in chain(history, (box['name'] for box in self.box_list)):
            if name not in seen:
                classes.append(name)
                seen.add(name)

        no_overwrite = (target_file,) if no_overwrite_target else ()
        if not classes and not self.box_list:
            _publish_outputs([(target_file, b'')], before_publish=before_publish,
                             no_overwrite_destinations=no_overwrite)
            return

        missing = {key: path for key, path in publish_paths.items() if key not in existing}
        _check_orphan_annotations(target_file, orphan_annotation_paths, missing)

        invalid_classes = ('Cannot save YOLO: the proposed class list for "%s" does not '
                           'round-trip through the YOLO reader.' % local_classes_path
                           + SAVE_REFUSAL_HINT)
        try:
            class_bytes = ''.join(name + '\n' for name in classes).encode(ENCODE_METHOD)
        except UnicodeEncodeError as error:
            raise YoloSaveError(invalid_classes) from error
        with io.TextIOWrapper(io.BytesIO(class_bytes), encoding='utf-8-sig', newline=None) as reader:
            proposed = parse_yolo_classes(reader.read())
        if proposed != classes or not any(entry.strip() for entry in proposed):
            raise YoloSaveError(invalid_classes)

        outputs = []
        for key, path in publish_paths.items():
            old = existing.get(key)
            if old is not None and old != proposed[:len(old)]:
                raise YoloSaveError('Cannot save YOLO: the proposed class list would change '
                                    'existing class indices in "%s".' % path)
            if old != proposed:
                outputs.append((path, class_bytes))

        rows = []
        for box in self.box_list:
            row, original_bounds = _normalize_yolo_box(self, box, classes)
            rows.append(_format_yolo_row(*row, self.img_size[1], self.img_size[0], original_bounds))
        outputs.append((target_file, ''.join(rows).encode(ENCODE_METHOD)))
        expected = {path: existing_raw_bytes[key] for key, path in dictionaries.items()}
        _publish_outputs(outputs, before_publish=before_publish,
                         no_overwrite_destinations=no_overwrite,
                         expected_bytes=expected)


class YoloReader:

    def __init__(self, file_path, image, class_list_path=None):
        # shapes type:
        # [labbel, [(x1,y1), (x2,y2), (x3,y3), (x4,y4)], color, color, difficult]
        self.shapes = []
        self.file_path = file_path

        if class_list_path is None:
            self.class_list_path = _classes_path(self.file_path)
        else:
            self.class_list_path = class_list_path

        self.img_size = [image.height(), image.width(), 1 if image.isGrayscale() else 3]
        self.verified = False
        # Count malformed lines so the caller can report a partial read.
        self.skipped_lines = 0

        if not os.path.isfile(self.class_list_path):
            try:
                with open(self.file_path, 'r', encoding=ANNOTATION_READ_ENCODING) as bnd_box_file:
                    if not any(line.strip() for line in bnd_box_file):
                        self.classes = []
                        return
            except (OSError, UnicodeDecodeError):
                pass
            # Numeric class indices still need a dictionary.
            raise YoloParseError(
                'classes.txt not found at "%s" — required to map YOLO class '
                'indices to label names.' % self.class_list_path)
        # utf-8-sig: a BOM (e.g. from Windows Notepad) must not become part
        # of the first class name.
        with open(self.class_list_path, 'r', encoding='utf-8-sig') as classes_file:
            self.classes = parse_yolo_classes(classes_file.read())

        self.parse_yolo_format()

    def get_shapes(self):
        return self.shapes

    def add_shape(self, label, x_min, y_min, x_max, y_max, difficult):

        points = [(x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max)]
        self.shapes.append((label, points, None, None, difficult))

    def yolo_line_to_shape(self, class_index, x_center, y_center, w, h):
        label = self.classes[int(class_index)]
        bounds = _yolo_pixel_bounds(
            _parse_yolo_float(x_center), _parse_yolo_float(y_center),
            _parse_yolo_float(w), _parse_yolo_float(h),
            self.img_size[1], self.img_size[0])
        return label, *bounds

    def parse_yolo_format(self):
        with open(self.file_path, 'r', encoding=ANNOTATION_READ_ENCODING) as bnd_box_file:
            for line in bnd_box_file:
                parts = line.split()
                if not parts:
                    continue  # blank line
                # A malformed line (wrong field count, non-numeric or
                # unusable bounds, class index outside classes.txt) must not
                # abort the whole load — skip it and keep the valid shapes.
                try:
                    index, bounds = parse_yolo_row(parts, len(self.classes), self.img_size[1], self.img_size[0])
                except (ValueError, OverflowError):
                    self.skipped_lines += 1
                    continue

                # Caveat: difficult flag is discarded when saved as yolo format.
                self.add_shape(self.classes[index], *bounds, False)


def _parse_yolo_float(token):
    value = float(token)
    if isinstance(token, str) and value in (0.0, 1.0):
        try:
            exact = Decimal(token)
        except InvalidOperation as error:
            raise ValueError('invalid YOLO coordinate') from error
        if (value == 0.0 and exact != 0) or (value == 1.0 and exact > 1): raise ValueError('YOLO coordinate rounded across boundary')
    return value


def parse_yolo_row(parts, class_count, width, height):
    """Return the class index and pixel bounds for a nonblank YOLO row."""
    if len(parts) != 5:
        raise ValueError('expected 5 fields, got %d' % len(parts))
    class_index = int(parts[0])
    if not 0 <= class_index < class_count:
        raise ValueError('class index %d outside classes.txt (%d entries)' % (class_index, class_count))
    x_center, y_center, w, h = (_parse_yolo_float(v) for v in parts[1:])
    return class_index, _yolo_pixel_bounds(x_center, y_center, w, h, width, height)


def _yolo_pixel_bounds(x_center, y_center, w, h, width, height):
    if not all(math.isfinite(v) for v in (x_center, y_center, w, h)):
        raise ValueError('YOLO coordinates must be finite')
    if not (0.0 <= x_center <= 1.0 and 0.0 <= y_center <= 1.0):
        raise ValueError('YOLO box center must be within [0, 1]')
    if not (0.0 <= w <= 1.0 and 0.0 <= h <= 1.0):
        raise ValueError('YOLO box size must be within [0, 1]')
    if w == 0.0 and h == 0.0:
        raise ValueError('YOLO box has zero width and height')
    if not (width > 0 and height > 0):
        raise ValueError('image dimensions must be positive')
    x_min = max(x_center - w / 2.0, 0.0)
    x_max = min(x_center + w / 2.0, 1.0)
    y_min = max(y_center - h / 2.0, 0.0)
    y_max = min(y_center + h / 2.0, 1.0)
    if not all(math.isfinite(v) for v in (x_min, x_max, y_min, y_max)):
        raise ValueError('YOLO derived bounds must be finite')
    try:
        px_min = round(width * x_min)
        py_min = round(height * y_min)
        px_max = round(width * x_max)
        py_max = round(height * y_max)
    except (ValueError, OverflowError) as error:
        raise ValueError('YOLO pixel conversion overflowed') from error
    if px_max < px_min or py_max < py_min:
        raise ValueError('YOLO box has inverted pixel bounds')
    if (w > 0.0 and px_max == px_min) or (h > 0.0 and py_max == py_min):
        raise ValueError('YOLO box collapses to empty pixel extent')
    return (px_min, py_min, px_max, py_max)


def _normalize_yolo_box(writer, box, classes):
    try:
        img_h, img_w = writer.img_size[0], writer.img_size[1]
        if img_w <= 0 or img_h <= 0:
            raise ValueError('image dimensions must be positive')
        coords = tuple(box[k] for k in ('xmin', 'ymin', 'xmax', 'ymax'))
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in coords):
            raise ValueError('non-finite or non-numeric box coordinate')
        x_min, y_min, x_max, y_max = coords
        if not (0 <= x_min <= x_max <= img_w and 0 <= y_min <= y_max <= img_h):
            raise ValueError('YOLO bounding box outside image bounds')
        row = writer.bnd_box_to_yolo_line(box, classes)
        if ((x_max != x_min and row[3] == 0.0) or (y_max != y_min and row[4] == 0.0)):
            raise ValueError('YOLO box dimension underflowed to zero')
    except (OverflowError, ZeroDivisionError, ValueError, TypeError) as error:
        raise YoloSaveError(
            'Cannot save YOLO: invalid box geometry (%s).' % error
            + SAVE_REFUSAL_HINT) from error
    return row, coords


def _format_yolo_row(class_index, x_center, y_center, w, h, img_width, img_height, original_bounds):
    try:
        expected_bounds = _yolo_pixel_bounds(x_center, y_center, w, h, img_width, img_height)
        if expected_bounds != original_bounds:
            raise ValueError('normalization altered original pixel bounds')
    except (ValueError, OverflowError, TypeError) as error:
        raise YoloSaveError(
            'Cannot save YOLO: box coordinates cannot be represented as a readable '
            'YOLO row (%s).' % error + SAVE_REFUSAL_HINT) from error
    candidates = (
        '%d %.6f %.6f %.6f %.6f\n' % (class_index, x_center, y_center, w, h),
        '%d %.17g %.17g %.17g %.17g\n' % (class_index, x_center, y_center, w, h),
    )
    last_error = None
    for index, line in enumerate(candidates):
        parts = line.split()
        if index == 0 and ((w > 0.0 and float(parts[3]) == 0.0)
                           or (h > 0.0 and float(parts[4]) == 0.0)):
            continue
        try:
            _, parsed_bounds = parse_yolo_row(parts, class_index + 1, img_width, img_height)
            if parsed_bounds == original_bounds:
                return line
            last_error = ValueError('serialized YOLO coordinates shifted pixel bounds')
        except (ValueError, OverflowError) as error:
            last_error = error
    raise YoloSaveError(
        'Cannot save YOLO: box coordinates cannot be represented as a readable '
        'YOLO row (%s).' % last_error + SAVE_REFUSAL_HINT) from last_error
