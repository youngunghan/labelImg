#!/usr/bin/env python
# -*- coding: utf8 -*-
import json
import math
import os

from libs.atomic_io import atomic_write_bytes
from libs.constants import DEFAULT_ENCODING

JSON_EXT = '.json'
ENCODE_METHOD = DEFAULT_ENCODING


def load_create_ml_annotations(path):
    with open(path, encoding=ENCODE_METHOD) as file:
        try:
            entries = json.load(file)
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
                valid = isinstance(coordinates, dict) and all(
                    type(coordinates.get(field)) in (int, float) and math.isfinite(coordinates[field])
                    for field in ('x', 'y', 'width', 'height'))
            except (UnicodeError, OverflowError) as error:
                raise ValueError('Invalid CreateML annotation "%s": %s' % (path, error)) from error
            if not valid:
                raise ValueError('Invalid CreateML annotation "%s": expected numeric x, y, width and height' % path)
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

            x1 = points[0][0]
            y1 = points[0][1]
            x2 = points[1][0]
            y2 = points[2][1]

            height, width, x, y = self.calculate_coordinates(x1, x2, y1, y2)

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

        # check if image already in output
        exists = False
        for i in range(0, len(output_dict)):
            if output_dict[i]["image"] == output_image_dict["image"]:
                exists = True
                output_dict[i] = output_image_dict
                break

        if not exists:
            output_dict.append(output_image_dict)

        try:
            data = json.dumps(output_dict).encode(ENCODE_METHOD)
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
        x_min = bnd_box["x"] - (bnd_box["width"] / 2)
        y_min = bnd_box["y"] - (bnd_box["height"] / 2)

        x_max = bnd_box["x"] + (bnd_box["width"] / 2)
        y_max = bnd_box["y"] + (bnd_box["height"] / 2)

        points = [(x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max)]
        self.shapes.append((label, points, None, None, False))

    def get_shapes(self):
        return self.shapes
