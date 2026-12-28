# Copyright (c) 2016 Tzutalin
# Create by TzuTaLin <tzu.ta.lin@gmail.com>

try:
    from PyQt5.QtGui import QImage
except ImportError:
    from PyQt4.QtGui import QImage

import os.path
from enum import Enum

from libs.coco_io import COCOWriter
from libs.create_ml_io import CreateMLWriter
from libs.pascal_voc_io import PascalVocWriter
from libs.pascal_voc_io import XML_EXT
from libs.yolo_io import YOLOWriter, YoloSaveError


class LabelFileFormat(Enum):
    PASCAL_VOC = 1
    YOLO = 2
    CREATE_ML = 3
    COCO = 4


class LabelFileError(Exception):
    pass


class LabelFile(object):
    # It might be changed as window creates. By default, using XML ext
    # suffix = '.lif'
    suffix = XML_EXT

    def __init__(self, filename=None):
        self.shapes = ()
        self.image_path = None
        self.image_data = None
        self.verified = False

    def save_create_ml_format(self, filename, shapes, image_path, image_data, class_list, line_color=None, fill_color=None, database_src=None):
        shapes = LabelFile._require_rectangles(shapes, 'CreateML')
        img_folder_name = os.path.basename(os.path.dirname(image_path))
        img_file_name = os.path.basename(image_path)

        if isinstance(image_data, QImage):
            image = image_data
        else:
            image = QImage()
            image.load(image_path)
        image_shape = [image.height(), image.width(),
                       1 if image.isGrayscale() else 3]
        writer = CreateMLWriter(img_folder_name, img_file_name,
                                image_shape, shapes, filename, local_img_path=image_path)
        writer.verified = self.verified
        try:
            writer.write()
        except (OSError, TypeError, ValueError, OverflowError) as error:
            raise LabelFileError(str(error)) from error


    def save_coco_format(self, filename, shapes, image_path, image_data, class_list,
                         line_color=None, fill_color=None, database_src=None, *, request=None):
        # filename is the dataset json (one file for many images), not a
        # per-image sidecar — the writer merges this image into it.
        img_folder_path = os.path.dirname(image_path)
        img_folder_name = os.path.split(img_folder_path)[-1]
        img_file_name = os.path.basename(image_path)

        if isinstance(image_data, QImage):
            image = image_data
        else:
            image = QImage()
            image.load(image_path)
        image_shape = [image.height(), image.width(),
                       1 if image.isGrayscale() else 3]
        writer = COCOWriter(img_folder_name, img_file_name,
                            image_shape, local_img_path=image_path)
        writer.verified = self.verified

        try:
            for shape in shapes:
                shape_type = shape.get('shape_type', 'rectangle')
                if shape_type not in ('rectangle', 'polygon', 'point'):
                    raise LabelFileError('Unsupported shape type %r for COCO format.' % (shape_type,))
                edit = shape.get('coco_edit')
                if edit is not None and not edit.geometry_changed:
                    writer.box_list.append({'name': shape['label'], 'edit': edit})
                    continue
                difficult = int(shape['difficult'])
                if shape_type == 'polygon':
                    writer.add_polygon(shape['points'], shape['label'], difficult)
                elif shape_type == 'point':
                    pts = shape['points']
                    if len(pts) != 1:
                        raise LabelFileError('Point annotation must have exactly one vertex.')
                    writer.add_point(pts[0][0], pts[0][1], shape['label'], difficult,
                                     existing_visibility=shape.get('point_visibility'))
                else:
                    box = self.convert_points_to_bnd_box(shape['points'])
                    writer.add_bnd_box(*box, shape['label'], difficult)
                if edit is not None:
                    writer.box_list[-1]['edit'] = edit
            return writer.save(target_file=filename, class_list=class_list, request=request)
        except (OSError, TypeError, ValueError, OverflowError) as error:
            raise LabelFileError(str(error)) from error

    def save_pascal_voc_format(self, filename, shapes, image_path, image_data,
                               line_color=None, fill_color=None, database_src=None):
        shapes = LabelFile._require_rectangles(shapes, 'PascalVOC')
        img_folder_path = os.path.dirname(image_path)
        img_folder_name = os.path.split(img_folder_path)[-1]
        img_file_name = os.path.basename(image_path)
        # imgFileNameWithoutExt = os.path.splitext(img_file_name)[0]
        # Read from file path because self.imageData might be empty if saving to
        # Pascal format
        if isinstance(image_data, QImage):
            image = image_data
        else:
            image = QImage()
            image.load(image_path)
        image_shape = [image.height(), image.width(),
                       1 if image.isGrayscale() else 3]
        writer = PascalVocWriter(img_folder_name, img_file_name,
                                 image_shape, local_img_path=image_path)
        writer.verified = self.verified

        for shape in shapes:
            points = shape['points']
            label = shape['label']
            # Add Chris
            difficult = int(shape['difficult'])
            bnd_box = LabelFile.convert_points_to_bnd_box(points)
            writer.add_bnd_box(bnd_box[0], bnd_box[1], bnd_box[2], bnd_box[3], label, difficult)

        try:
            writer.save(target_file=filename)
        except (OSError, ValueError) as error:
            raise LabelFileError(str(error)) from error

    def save_yolo_format(self, filename, shapes, image_path, image_data, class_list,
                         line_color=None, fill_color=None, database_src=None, *,
                         dataset_classes_paths=(), root_classes_path=None, orphan_annotation_paths=(),
                         before_publish=None, no_overwrite_target=False):
        shapes = LabelFile._require_rectangles(shapes, 'YOLO')
        img_folder_path = os.path.dirname(image_path)
        img_folder_name = os.path.split(img_folder_path)[-1]
        img_file_name = os.path.basename(image_path)
        # imgFileNameWithoutExt = os.path.splitext(img_file_name)[0]
        # Read from file path because self.imageData might be empty if saving to
        # Pascal format
        if isinstance(image_data, QImage):
            image = image_data
        else:
            image = QImage()
            image.load(image_path)
        image_shape = [image.height(), image.width(),
                       1 if image.isGrayscale() else 3]
        writer = YOLOWriter(img_folder_name, img_file_name,
                            image_shape, local_img_path=image_path)
        writer.verified = self.verified

        for shape in shapes:
            points = shape['points']
            label = shape['label']
            LabelFile._validate_yolo_points(points, image_shape[1], image_shape[0])
            difficult = int(shape['difficult'])
            bnd_box = LabelFile.convert_points_to_bnd_box(points, preserve_positive_edge=True)
            LabelFile._add_yolo_bnd_box(writer, points, bnd_box, label, difficult)

        try:
            writer.save(target_file=filename, class_list=class_list, dataset_classes_paths=dataset_classes_paths,
                        root_classes_path=root_classes_path, orphan_annotation_paths=orphan_annotation_paths,
                        before_publish=before_publish, no_overwrite_target=no_overwrite_target)
        except YoloSaveError as error:
            raise LabelFileError(str(error)) from error
        return

    def toggle_verify(self):
        self.verified = not self.verified

    ''' ttf is disable
    def load(self, filename):
        import json
        with open(filename, 'rb') as f:
                data = json.load(f)
                imagePath = data['imagePath']
                imageData = b64decode(data['imageData'])
                lineColor = data['lineColor']
                fillColor = data['fillColor']
                shapes = ((s['label'], s['points'], s['line_color'], s['fill_color'])\
                        for s in data['shapes'])
                # Only replace data after everything is loaded.
                self.shapes = shapes
                self.imagePath = imagePath
                self.imageData = imageData
                self.lineColor = lineColor
                self.fillColor = fillColor

    def save(self, filename, shapes, imagePath, imageData, lineColor=None, fillColor=None):
        import json
        with open(filename, 'wb') as f:
                json.dump(dict(
                    shapes=shapes,
                    lineColor=lineColor, fillColor=fillColor,
                    imagePath=imagePath,
                    imageData=b64encode(imageData)),
                    f, ensure_ascii=True, indent=2)
    '''

    @staticmethod
    def _require_rectangles(shapes, format_name):
        shapes = list(shapes)
        for shape in shapes:
            shape_type = shape.get('shape_type', 'rectangle')
            if shape_type != 'rectangle':
                raise LabelFileError(
                    'Cannot save %s annotations in %s format; switch to COCO to preserve polygons and points.'
                    % (shape_type, format_name))
        return shapes

    @staticmethod
    def is_label_file(filename):
        file_suffix = os.path.splitext(filename)[1].lower()
        return file_suffix == LabelFile.suffix

    @staticmethod
    def convert_points_to_bnd_box(points, *, preserve_positive_edge=False):
        x_min = float('inf')
        y_min = float('inf')
        x_max = float('-inf')
        y_max = float('-inf')
        for p in points:
            x = p[0]
            y = p[1]
            x_min = min(x, x_min)
            y_min = min(y, y_min)
            x_max = max(x, x_max)
            y_max = max(y, y_max)

        x_collapsed = int(x_max) <= int(x_min)
        y_collapsed = int(y_max) <= int(y_min)
        both_would_collapse = (x_min < 1 and int(x_max) <= 1 and y_min < 1 and int(y_max) <= 1)

        # Martin Kersner, 2015/11/12
        # 0-valued coordinates of BB caused an error while
        # training faster-rcnn object detector.
        if x_min < 1:
            keep_x = (preserve_positive_edge and not x_collapsed and int(x_max) <= 1) or y_collapsed or both_would_collapse
            x_min = max(0, x_min) if (keep_x and x_max >= 1) else 1
        if x_max < x_min:
            x_max = x_min

        if y_min < 1:
            keep_y = (preserve_positive_edge and not y_collapsed and int(y_max) <= 1) or x_collapsed or both_would_collapse
            y_min = max(0, y_min) if (keep_y and y_max >= 1) else 1
        if y_max < y_min:
            y_max = y_min

        return int(x_min), int(y_min), int(x_max), int(y_max)

    @staticmethod
    def _add_yolo_bnd_box(writer, points, bnd_box, label, difficult):
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        if (max(xs) > min(xs) and bnd_box[2] == bnd_box[0]) or (
                max(ys) > min(ys) and bnd_box[3] == bnd_box[1]):
            raise LabelFileError(
                'Cannot save YOLO: box collapses from positive extent to zero '
                'width or height during integer conversion.')
        writer.add_bnd_box(bnd_box[0], bnd_box[1], bnd_box[2], bnd_box[3], label, difficult)

    @staticmethod
    def _validate_yolo_points(points, width, height):
        if not points or width <= 0 or height <= 0:
            raise LabelFileError('Cannot save YOLO: invalid bounding box or image dimensions.')
        for point in points:
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                raise LabelFileError('Cannot save YOLO: malformed bounding box point.')
            for coord, limit in ((point[0], width), (point[1], height)):
                if isinstance(coord, bool) or not isinstance(coord, (int, float)):
                    raise LabelFileError('Cannot save YOLO: non-numeric bounding box point.')
                try:
                    value = float(coord)
                except OverflowError as error:
                    raise LabelFileError('Cannot save YOLO: bounding box coordinate overflow.') from error
                if not (0 <= value <= limit):
                    raise LabelFileError('Cannot save YOLO: bounding box point outside image bounds.')
