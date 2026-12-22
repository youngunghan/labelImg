#!/usr/bin/env python
# -*- coding: utf8 -*-
import json
import math
import os
from decimal import Decimal, InvalidOperation

from libs.atomic_io import atomic_write_bytes
from libs.constants import DEFAULT_ENCODING

JSON_EXT = '.json'
ENCODE_METHOD = DEFAULT_ENCODING


def _validate_finite_number(value, field):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError('expected finite numeric %s' % field)
    try:
        finite = math.isfinite(value)
        number = float(value)
    except OverflowError as error:
        raise ValueError('numeric overflow in %s' % field) from error
    if not finite:
        raise ValueError('expected finite numeric %s' % field)
    return number


def _validate_create_ml_box(x, y, width, height):
    cx = _validate_finite_number(x, 'x')
    cy = _validate_finite_number(y, 'y')
    w = _validate_finite_number(width, 'width')
    h = _validate_finite_number(height, 'height')
    if w < 0 or h < 0:
        raise ValueError('expected non-negative width and height')
    if w == 0 and h == 0:
        raise ValueError('expected non-zero width or height')
    try:
        half_w = w / 2.0
        half_h = h / 2.0
        x_min = cx - half_w
        x_max = cx + half_w
        y_min = cy - half_h
        y_max = cy + half_h
    except OverflowError as error:
        raise ValueError('CreateML bounding box overflow') from error
    x_min = _validate_finite_number(x_min, 'x_min')
    x_max = _validate_finite_number(x_max, 'x_max')
    y_min = _validate_finite_number(y_min, 'y_min')
    y_max = _validate_finite_number(y_max, 'y_max')
    if (w > 0 and not (x_max > x_min)) or (h > 0 and not (y_max > y_min)):
        raise ValueError('CreateML bounding box collapses due to floating-point precision')
    return x_min, y_min, x_max, y_max


def _parse_json_float(token):
    value = float(token)
    if value == 0.0:
        try:
            if Decimal(token) != 0:
                raise ValueError('numeric underflow in float %r' % token)
        except InvalidOperation as error:
            raise ValueError('invalid float %r' % token) from error
    return value


def load_create_ml_annotations(path):
    with open(path, encoding=ENCODE_METHOD) as file:
        try:
            entries = json.load(file, parse_float=_parse_json_float)
        except (ValueError, RecursionError) as error:
            raise ValueError('Invalid CreateML annotation "%s": %s' % (path, error)) from error

    if not isinstance(entries, list):
        raise ValueError('Invalid CreateML annotation "%s": expected a list of images' % path)
    for entry in entries:
        if (not isinstance(entry, dict) or not isinstance(entry.get('image'), str)
                or not isinstance(entry.get('annotations'), list)):
            raise ValueError('Invalid CreateML annotation "%s": expected an image name and annotations list' % path)
        for shape in entry['annotations']:
            if not isinstance(shape, dict) or not isinstance(shape.get('label'), str):
                raise ValueError('Invalid CreateML annotation "%s": expected an annotation label' % path)
            coordinates = shape.get('coordinates')
            try:
                shape['label'].encode(ENCODE_METHOD)
                if not isinstance(coordinates, dict):
                    raise ValueError('expected numeric x, y, width and height')
                _validate_create_ml_box(
                    coordinates.get('x'),
                    coordinates.get('y'),
                    coordinates.get('width'),
                    coordinates.get('height'))
            except (UnicodeError, OverflowError, ValueError) as error:
                raise ValueError('Invalid CreateML annotation "%s": %s' % (path, error)) from error
    return entries


class CreateMLWriter:
    def __init__(self, folder_name, filename, img_size, shapes, output_file, database_src='Unknown', local_img_path=None):
        self.folder_name = folder_name
        self.filename = filename
        self.database_src = database_src
        self.img_size = img_size
        self.box_list = []
        self.local_img_path = local_img_path
        self.verified = False
        self.shapes = shapes
        self.output_file = output_file

    def write(self):
        if os.path.isfile(self.output_file):
            output_dict = load_create_ml_annotations(self.output_file)
        else:
            output_dict = []

        output_image_dict = {
            "image": self.filename,
            "verified": self.verified,
            "annotations": []
        }

        for shape in self.shapes:
            points = shape["points"]
            if len(points) < 3:
                raise ValueError('Invalid CreateML shape: expected at least 3 points')
            for point_index, point in enumerate(points):
                _validate_finite_number(point[0], 'points[%d][0]' % point_index)
                _validate_finite_number(point[1], 'points[%d][1]' % point_index)

            raw_x1, raw_y1 = points[0][0], points[0][1]
            raw_x2 = points[1][0]
            raw_y2 = points[2][1]
            x1 = _validate_finite_number(raw_x1, 'x1')
            y1 = _validate_finite_number(raw_y1, 'y1')
            x2 = _validate_finite_number(raw_x2, 'x2')
            y2 = _validate_finite_number(raw_y2, 'y2')
            if (raw_x1 != raw_x2 and x1 == x2) or (raw_y1 != raw_y2 and y1 == y2):
                raise ValueError('CreateML bounding box loses precision during float conversion')

            try:
                height, width, x, y = self.calculate_coordinates(x1, x2, y1, y2)
            except OverflowError as error:
                raise ValueError('CreateML coordinate calculation overflow') from error
            if (raw_x1 != raw_x2 and width == 0) or (raw_y1 != raw_y2 and height == 0):
                raise ValueError('CreateML bounding box collapses due to floating-point precision')
            _validate_create_ml_box(x, y, width, height)

            shape_dict = {
                "label": shape["label"],
                "coordinates": {
                    "x": x,
                    "y": y,
                    "width": width,
                    "height": height
                }
            }
            output_image_dict["annotations"].append(shape_dict)

        # Replace every matching basename entry with a single updated entry at
        # the first match so reader aggregation and writer output stay aligned.
        updated = []
        replaced = False
        for entry in output_dict:
            if entry["image"] == output_image_dict["image"]:
                if not replaced:
                    updated.append(output_image_dict)
                    replaced = True
            else:
                updated.append(entry)
        if not replaced:
            updated.append(output_image_dict)
        output_dict = updated

        try:
            data = json.dumps(output_dict, allow_nan=False).encode(ENCODE_METHOD)
        except (TypeError, ValueError) as error:
            raise ValueError('Could not serialize "%s": %s' % (self.output_file, error)) from error
        atomic_write_bytes(self.output_file, data)

    def calculate_coordinates(self, x1, x2, y1, y2):
        if x1 < x2:
            x_min = x1
            x_max = x2
        else:
            x_min = x2
            x_max = x1
        if y1 < y2:
            y_min = y1
            y_max = y2
        else:
            y_min = y2
            y_max = y1
        width = x_max - x_min
        if width < 0:
            width = width * -1
        height = y_max - y_min
        # x and y from center of rect
        x = x_min + width / 2
        y = y_min + height / 2
        return height, width, x, y


class CreateMLReader:
    def __init__(self, json_path, file_path):
        self.json_path = json_path
        self.shapes = []
        self.verified = False
        self.filename = os.path.basename(file_path)
        self.parse_json()

    def parse_json(self):
        output_list = load_create_ml_annotations(self.json_path)

        # verified is stored per image entry — read it from the entry that
        # matches this image, not from output_list[0] (a multi-image file
        # would otherwise show another image's verified state).
        self.shapes = []
        for image in output_list:
            if image["image"] == self.filename:
                self.verified = image.get("verified", False)
                for shape in image["annotations"]:
                    self.add_shape(shape["label"], shape["coordinates"])

    def add_shape(self, label, bnd_box):
        x_min, y_min, x_max, y_max = _validate_create_ml_box(
            bnd_box["x"], bnd_box["y"], bnd_box["width"], bnd_box["height"])
        points = [(x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max)]
        self.shapes.append((label, points, None, None, False))

    def get_shapes(self):
        return self.shapes
