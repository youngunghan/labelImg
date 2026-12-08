#!/usr/bin/env python
# -*- coding: utf8 -*-
import io
import os
import stat
import tempfile
from collections.abc import Mapping
from itertools import chain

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


def _read_classes(path):
    try:
        with open(path, 'r', encoding='utf-8-sig', newline=None) as classes_file:
            entries = parse_yolo_classes(classes_file.read())
    except FileNotFoundError:
        return None
    except (UnicodeDecodeError, OSError) as error:
        raise YoloSaveError(
            ('Cannot save YOLO: cannot read class dictionary "%s": %s. '
             'Save it as UTF-8 (labelImg reads class lists as UTF-8).') % (path, error)
            + SAVE_REFUSAL_HINT) from error
    if not any(entry.strip() for entry in entries):
        raise YoloSaveError(
            'Cannot save YOLO: "%s" has no non-whitespace class names. '
            'Existing class indices may be in use.' % path + SAVE_REFUSAL_HINT)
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


def _publish_outputs(outputs):
    staged = {}
    failure = None
    try:
        for destination, data in outputs:
            directory = os.path.dirname(os.path.abspath(destination))
            with tempfile.NamedTemporaryFile(mode='wb', dir=directory, suffix='.tmp',
                                             delete=False) as temporary:
                staged[destination] = temporary.name
                temporary.write(data)
                temporary.flush()
                os.fsync(temporary.fileno())
        if os.name != 'nt':
            umask = os.umask(0)
            os.umask(umask)
        for destination, _ in outputs:
            if os.name != 'nt':
                try:
                    mode = stat.S_IMODE(os.stat(destination).st_mode)
                except FileNotFoundError:
                    mode = 0o666 & ~umask
                try:
                    os.chmod(staged[destination], mode)
                except OSError:
                    pass
            replace_with_retry(staged[destination], destination)
            del staged[destination]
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
             root_classes_path=None, orphan_annotation_paths=()):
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
        for key in sorted(dictionaries):
            entries = _read_classes(dictionaries[key])
            if entries is not None:
                existing[key] = entries

        classes = _class_seed(dictionaries, existing)
        seen = set(classes)
        history = () if class_list is None else class_list
        for name in chain(history, (box['name'] for box in self.box_list)):
            if name not in seen:
                classes.append(name)
                seen.add(name)

        if not classes and not self.box_list:
            _publish_outputs([(target_file, b'')])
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
            row = self.bnd_box_to_yolo_line(box, classes)
            rows.append("%d %.6f %.6f %.6f %.6f\n" % row)
        outputs.append((target_file, ''.join(rows).encode(ENCODE_METHOD)))
        _publish_outputs(outputs)


class YoloReader:

    def __init__(self, file_path, image, class_list_path=None):
        # shapes type:
        # [labbel, [(x1,y1), (x2,y2), (x3,y3), (x4,y4)], color, color, difficult]
        self.shapes = []
        self.file_path = file_path

        if class_list_path is None:
            dir_path = os.path.dirname(os.path.realpath(self.file_path))
            self.class_list_path = os.path.join(dir_path, "classes.txt")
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
        bounds = _yolo_pixel_bounds(float(x_center), float(y_center), float(w), float(h),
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


def parse_yolo_row(parts, class_count, width, height):
    """Return the class index and pixel bounds for a nonblank YOLO row."""
    if len(parts) != 5:
        raise ValueError('expected 5 fields, got %d' % len(parts))
    class_index = int(parts[0])
    if not 0 <= class_index < class_count:
        raise ValueError('class index %d outside classes.txt (%d entries)' % (class_index, class_count))
    x_center, y_center, w, h = (float(v) for v in parts[1:])
    return class_index, _yolo_pixel_bounds(x_center, y_center, w, h, width, height)


def _yolo_pixel_bounds(x_center, y_center, w, h, width, height):
    x_min = max(x_center - w / 2, 0)
    x_max = min(x_center + w / 2, 1)
    y_min = max(y_center - h / 2, 0)
    y_max = min(y_center + h / 2, 1)
    return (round(width * x_min), round(height * y_min),
            round(width * x_max), round(height * y_max))
