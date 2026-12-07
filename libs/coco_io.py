#!/usr/bin/env python
# -*- coding: utf8 -*-
import json
import math
import os
from collections import defaultdict
from copy import copy
from dataclasses import dataclass
from typing import Callable, Optional

from libs.atomic_io import atomic_write_bytes
from libs.constants import DEFAULT_ENCODING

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
    image_path = str(image_path or '')
    dataset_path = str(dataset_path or '')
    if not image_path or not dataset_path:
        return os.path.basename(image_path)
    if not (os.path.isabs(image_path) and os.path.isabs(dataset_path)):
        return os.path.basename(image_path)
    try:
        relative = os.path.relpath(image_path, os.path.dirname(dataset_path))
    except ValueError:
        # Windows: no relative path exists across drives (C: -> D:).
        return os.path.basename(image_path)
    return _to_posix(relative)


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
        try:
            valid = isinstance(bbox, list) and len(bbox) == 4 and all(
                type(value) in (int, float) and math.isfinite(value) for value in bbox)
        except OverflowError:
            valid = False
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
    return os.path.abspath(os.path.normpath(path))


def _row_names(rows):
    return ', '.join('%r (id %r)' % (row.get('file_name'), row.get('id')) for row in rows)


def _row_owner(directory, name, paths_by_key):
    """Return the first owner path and its tier, including owners outside the scan."""
    names = tuple(dict.fromkeys((name, name.replace('\\', '/'))))
    for tier, base in ((1, directory), (3, os.path.dirname(directory))):
        if tier == 3 and _is_bare_name(name):
            break
        for spelling in names:
            path = os.path.join(base, spelling)
            key = _match_key(_absolute_path(path))
            if (tier == 1 and key in paths_by_key) or os.path.isfile(path):
                return tier, key
    return None, None


def _image_for_name(dataset, dataset_path, image_path, scan_images=(), *, reader=False):
    """Resolve ownership for the scan and optionally return an unowned row for display."""
    directory = os.path.dirname(_absolute_path(dataset_path))
    current = os.fspath(image_path)
    candidates = {os.fspath(path): ([], [], []) for path in (*scan_images, current)}
    paths_by_key, paths_by_basename = defaultdict(list), defaultdict(list)
    for path in candidates:
        absolute = _absolute_path(path)
        paths_by_key[_match_key(absolute)].append(path)
        paths_by_basename[_match_key(os.path.basename(absolute))].append(path)

    rows_by_basename = defaultdict(list)
    images = [row for row in dataset['images'] if _usable_id(row.get('id'))]
    for index, row in enumerate(images):
        name = str(row.get('file_name', ''))
        for spelling in dict.fromkeys((name, name.replace('\\', '/'))):
            basename = _match_key(os.path.basename(os.path.normpath(spelling)))
            rows_by_basename[basename].append(index)

    fallback = []
    current_basename = _match_key(os.path.basename(_absolute_path(current)))
    fallback_indices = set(rows_by_basename.get(current_basename, ())) if reader else set()
    relevant = {index for basename in paths_by_basename for index in rows_by_basename.get(basename, ())}
    for index in sorted(relevant):
        row = images[index]
        name = str(row.get('file_name', ''))
        tier, owner = _row_owner(directory, name, paths_by_key)
        if owner is not None:
            for path in paths_by_key.get(owner, ()):
                candidates[path][tier - 1].append(row)
        elif _is_bare_name(name):
            for path in paths_by_basename[_match_key(name)]:
                candidates[path][1].append(row)
        if owner is None and not _is_bare_name(name) and index in fallback_indices:
            fallback.append(row)

    best = {path: next(((tier, rows) for tier, rows in enumerate(tiers, 1) if rows), (0, []))
            for path, tiers in candidates.items()}
    tier, rows = best[current]
    rows = rows or fallback
    if not rows:
        return None, None
    row = rows[0]
    if len(rows) != 1:
        conflicts = rows
    elif tier == 3 and any(path != current and other == (3, rows) for path, other in best.items()):
        conflicts = rows
    else:
        conflicts = [other for other in images if _same_id(other['id'], row['id'])]
        if len(conflicts) == 1:
            return row, tier
    if reader:
        return None, None
    raise COCOBindingError('Ambiguous COCO image entry in "%s": %s.' % (dataset_path, _row_names(conflicts)))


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
        return crowd, None, None
    x_min, y_min, width, height = row['bbox']
    x_max, y_max = x_min + width, y_min + height
    try:
        if math.isfinite(x_max) and math.isfinite(y_max):
            return crowd, label, [(x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max)]
    except OverflowError:
        pass
    return crowd, None, None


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
        bnd_box = {'xmin': x_min, 'ymin': y_min, 'xmax': x_max, 'ymax': y_max}
        bnd_box['name'] = name
        # Caveat: COCO has no per-annotation difficult flag, so this is
        # discarded when saved as coco format (same as yolo format) and reads
        # back as False.
        bnd_box['difficult'] = difficult
        self.box_list.append(bnd_box)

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
        if self.local_img_path:
            return dataset_relative_name(self.local_img_path, target_file)
        return self.filename

    def entry_for(self, dataset, target_file):
        image, _ = self._resolve_image(dataset, target_file)
        return None if image is None else _entry(dataset, image)

    def _resolve_image(self, dataset, target_file):
        dataset_path = target_file or COCO_DEFAULT_DATASET_NAME
        image_path = self.local_img_path or os.path.join(os.path.dirname(dataset_path), self.filename)
        return _image_for_name(dataset, dataset_path, image_path, self.scan_images)

    def sync_image(self, dataset, target_file=None):
        """Reuse an owned image row, or append a new one."""
        height, width = self.img_size[:2]
        file_name = self.file_name_for(target_file)
        image, tier = self._resolve_image(dataset, target_file)
        if image is None:
            collisions = [row for row in dataset['images']
                          if _match_key(row.get('file_name', '')) == _match_key(file_name)]
            if collisions:
                raise COCOBindingError('Cannot append COCO image %r to "%s": existing %s.'
                                       % (file_name, target_file, _row_names(collisions)))
            if any('id' in row and row['id'] is None for row in dataset['images']):
                raise COCOParseError('Cannot allocate a COCO image ID with an existing NoneType image ID.')
            image_id = _next_id((dataset['images'], 'id'), (dataset['annotations'], 'image_id'))
            image = {'id': image_id, 'file_name': file_name}
            dataset['images'].append(image)
        elif tier == 2 and _match_key(image.get('file_name', '')) != _match_key(file_name):
            image['file_name'] = file_name
        image.update(width=width, height=height)
        return image['id']

    def prepare_image(self, dataset, target_file):
        scratch = {'images': [row.copy() for row in dataset['images']], 'annotations': dataset['annotations']}
        image_id = self.sync_image(scratch, target_file)
        return scratch['images'], image_id, resolve_coco_output(dataset, image_id)

    @staticmethod
    def _set_geometry(row, box):
        x_min, y_min = box['xmin'], box['ymin']
        width, height = box['xmax'] - x_min, box['ymax'] - y_min
        row.update(bbox=[x_min, y_min, width, height], area=width * height, iscrowd=0)

    def _merge(self, dataset, entry, image_id, class_list, bound, crowd_ordinals):
        target_rows = entry.snapshot[1] if entry is not None else []
        names = _category_names(dataset)
        classified = [_classify(row, names) for row in target_rows]
        editable = {i for i, (crowd, label, _) in enumerate(classified) if not crowd and label is not None}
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
        self.parse_json(dataset)

    def parse_json(self, dataset=None):
        if dataset is None:
            dataset = load_coco_dataset(self.json_path)
        image, tier = _image_for_name(dataset, self.json_path, self.file_path, self.scan_images, reader=True)
        if image is None:
            return
        self.found_image = True
        self.entry = _entry(dataset, image)
        if tier:
            self.owned_entry = self.entry
        names = _category_names(dataset)
        for ordinal, row in enumerate(self.entry.snapshot[1]):
            crowd, label, points = _classify(row, names)
            self.crowd_rows += crowd
            if points is None:
                self.hidden_rows += 1
            else:
                # Preserve the five-tuple API. COCO has no difficult flag.
                self.shapes.append((label, points, None, None, False))
                self.shape_metadata.append((ordinal, crowd))

    def get_shapes(self):
        return self.shapes
