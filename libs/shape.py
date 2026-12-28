#!/usr/bin/python
# -*- coding: utf-8 -*-


try:
    from PyQt5.QtGui import *
    from PyQt5.QtCore import *
except ImportError:
    from PyQt4.QtGui import *
    from PyQt4.QtCore import *

from libs.utils import distance
import sys

DEFAULT_LINE_COLOR = QColor(0, 255, 0, 128)
DEFAULT_FILL_COLOR = QColor(255, 0, 0, 128)
DEFAULT_SELECT_LINE_COLOR = QColor(255, 255, 255)
DEFAULT_SELECT_FILL_COLOR = QColor(0, 128, 255, 155)
DEFAULT_VERTEX_FILL_COLOR = QColor(0, 255, 0, 255)
DEFAULT_HVERTEX_FILL_COLOR = QColor(255, 0, 0)


class Shape(object):
    P_SQUARE, P_ROUND = range(2)

    MOVE_VERTEX, NEAR_VERTEX = range(2)

    # Geometry kinds. Phase 1 draws rectangles only; POLYGON/POINT/LINE exist so
    # that the segmentation phase can add a kind without re-typing every shape
    # already on a canvas (and so nothing else has to guess from len(points)).
    RECT = 'rectangle'
    POLYGON = 'polygon'
    POINT = 'point'
    LINE = 'line'

    # The following class variables influence the drawing
    # of _all_ shape objects.
    line_color = DEFAULT_LINE_COLOR
    fill_color = DEFAULT_FILL_COLOR
    select_line_color = DEFAULT_SELECT_LINE_COLOR
    select_fill_color = DEFAULT_SELECT_FILL_COLOR
    vertex_fill_color = DEFAULT_VERTEX_FILL_COLOR
    h_vertex_fill_color = DEFAULT_HVERTEX_FILL_COLOR
    point_type = P_ROUND
    point_size = 16
    scale = 1.0
    label_font_size = 8

    def __init__(self, label=None, line_color=None, difficult=False, paint_label=False,
                 shape_type=None, point_visibility=None):
        self.label = label
        self.points = []
        self.fill = False
        self.selected = False
        self.difficult = difficult
        self.paint_label = paint_label
        # A model's guess, not the user's data: provisional shapes are drawn
        # differently (see paint) and are filtered out at the single save choke
        # point (MainWindow.save_labels), so they can never reach an annotation
        # file until the user accepts them. Confidence is kept alongside so the
        # AI layer can re-filter what is on screen without re-running the model.
        self.provisional = False
        self.coco_crowd = False
        self.confidence = None
        self.shape_type = shape_type or Shape.RECT
        self.point_visibility = point_visibility

        self._highlight_index = None
        self._highlight_mode = self.NEAR_VERTEX
        self._highlight_settings = {
            self.NEAR_VERTEX: (4, self.P_ROUND),
            self.MOVE_VERTEX: (1.5, self.P_SQUARE),
        }

        self._closed = False

        if line_color is not None:
            # Override the class line_color attribute
            # with an object attribute. Currently this
            # is used for drawing the pending line a different color.
            self.line_color = line_color

    def close(self):
        self._closed = True

    def reach_max_points(self):
        if self.shape_type == Shape.POLYGON:
            return False
        if self.shape_type == Shape.POINT:
            return len(self.points) >= 1
        if self.shape_type == Shape.LINE:
            return len(self.points) >= 2
        if len(self.points) >= 4:
            return True
        return False

    def add_point(self, point):
        if not self.reach_max_points():
            self.points.append(point)

    def pop_point(self):
        if self.points:
            return self.points.pop()
        return None

    def is_closed(self):
        return self._closed

    def set_open(self):
        self._closed = False

    def paint(self, painter):
        if self.points:
            color = self.select_line_color if self.selected else self.line_color
            pen = QPen(color)
            # Try using integer sizes for smoother drawing(?)
            pen.setWidth(max(1, int(round(2.0 / self.scale))))
            if self.provisional or self.coco_crowd:
                pen.setStyle(Qt.DashLine)
            painter.setPen(pen)

            line_path = QPainterPath()
            vertex_path = QPainterPath()

            line_path.moveTo(self.points[0])
            # Uncommenting the following line will draw 2 paths
            # for the 1st vertex, and make it non-filled, which
            # may be desirable.
            # self.drawVertex(vertex_path, 0)

            if self.shape_type == Shape.POINT:
                if not self.coco_crowd:
                    self.draw_vertex(vertex_path, 0)
            elif self.shape_type == Shape.LINE:
                for i, p in enumerate(self.points):
                    line_path.lineTo(p)
                    if not self.coco_crowd:
                        self.draw_vertex(vertex_path, i)
                painter.drawPath(line_path)
            else:
                for i, p in enumerate(self.points):
                    line_path.lineTo(p)
                    if not self.coco_crowd:
                        self.draw_vertex(vertex_path, i)
                if self.is_closed():
                    line_path.lineTo(self.points[0])
                painter.drawPath(line_path)
            if self.provisional:
                # Vertices stay solid — only the outline carries the dash.
                solid_pen = QPen(color)
                solid_pen.setWidth(max(1, int(round(2.0 / self.scale))))
                painter.setPen(solid_pen)
            painter.drawPath(vertex_path)
            painter.fillPath(vertex_path, self.vertex_fill_color)

            # Draw text at the top-left
            if self.paint_label:
                min_x = sys.maxsize
                min_y = sys.maxsize
                min_y_label = int(1.25 * self.label_font_size)
                for point in self.points:
                    min_x = min(min_x, point.x())
                    min_y = min(min_y, point.y())
                if min_x != sys.maxsize and min_y != sys.maxsize:
                    font = QFont()
                    font.setPointSize(self.label_font_size)
                    font.setBold(True)
                    painter.setFont(font)
                    if self.label is None:
                        self.label = ""
                    if min_y < min_y_label:
                        min_y += min_y_label
                    painter.drawText(int(min_x), int(min_y), self.label)

            # A provisional shape is always filled (translucently, see
            # libs/assist/suggestion.py), not only while hovered/selected: the
            # dashed outline alone is easy to miss on a busy image.
            can_fill = (self.shape_type == Shape.RECT
                        or (self.shape_type == Shape.POLYGON and self.is_closed()))
            if can_fill and (self.fill or self.provisional):
                color = self.select_fill_color if self.selected else self.fill_color
                painter.fillPath(line_path, color)

    def draw_vertex(self, path, i):
        d = self.point_size / self.scale
        shape = self.point_type
        point = self.points[i]
        if i == self._highlight_index:
            size, shape = self._highlight_settings[self._highlight_mode]
            d *= size
        if self._highlight_index is not None:
            self.vertex_fill_color = self.h_vertex_fill_color
        else:
            self.vertex_fill_color = Shape.vertex_fill_color
        if shape == self.P_SQUARE:
            path.addRect(point.x() - d / 2, point.y() - d / 2, d, d)
        elif shape == self.P_ROUND:
            path.addEllipse(point, d / 2.0, d / 2.0)
        else:
            assert False, "unsupported vertex shape"

    def nearest_vertex(self, point, epsilon):
        index = None
        for i, p in enumerate(self.points):
            dist = distance(p - point)
            if dist <= epsilon:
                index = i
                epsilon = dist
        return index

    @staticmethod
    def _point_to_segment_distance(point, a, b):
        dx = b.x() - a.x()
        dy = b.y() - a.y()
        length_sq = dx * dx + dy * dy
        if length_sq == 0.0:
            return distance(point - a)
        t = ((point.x() - a.x()) * dx + (point.y() - a.y()) * dy) / length_sq
        t = max(0.0, min(1.0, t))
        proj = QPointF(a.x() + t * dx, a.y() + t * dy)
        return distance(point - proj)

    def contains_point(self, point):
        if not self.points:
            return False
        hit_radius = max(self.point_size / max(self.scale, 1e-6), 8.0)
        if self.shape_type == Shape.POINT:
            return distance(self.points[0] - point) <= hit_radius
        if self.shape_type == Shape.LINE:
            if len(self.points) < 2:
                return False
            return any(
                self._point_to_segment_distance(point, self.points[i], self.points[i + 1]) <= hit_radius
                for i in range(len(self.points) - 1)
            )
        return self.make_path().contains(point)

    def make_path(self):
        if not self.points:
            return QPainterPath()
        path = QPainterPath(self.points[0])
        for p in self.points[1:]:
            path.lineTo(p)
        if (self.is_closed() and self.shape_type in (Shape.RECT, Shape.POLYGON)
                and len(self.points) >= 3):
            path.closeSubpath()
        return path

    def bounding_rect(self):
        return self.make_path().boundingRect()

    def move_by(self, offset):
        self.points = [p + offset for p in self.points]

    def move_vertex_by(self, i, offset):
        self.points[i] = self.points[i] + offset

    def highlight_vertex(self, i, action):
        self._highlight_index = i
        self._highlight_mode = action

    def highlight_clear(self):
        self._highlight_index = None

    def copy(self):
        # HAND-ROLLED FIELD WHITELIST: every attribute must be listed here or it
        # is silently dropped by Ctrl+D / copy-here. Dropping `provisional` would
        # be worse than cosmetic — the duplicate would come back as a *committed*
        # box and get written to the annotation file, i.e. a copied suggestion
        # would become ground truth behind the user's back.
        shape = Shape("%s" % self.label)
        shape.points = [p for p in self.points]
        shape.fill = self.fill
        shape.selected = self.selected
        shape._closed = self._closed
        if self.line_color != Shape.line_color:
            shape.line_color = self.line_color
        if self.fill_color != Shape.fill_color:
            shape.fill_color = self.fill_color
        shape.difficult = self.difficult
        shape.provisional = self.provisional
        shape.coco_crowd = self.coco_crowd
        shape.confidence = self.confidence
        shape.shape_type = self.shape_type
        shape.point_visibility = self.point_visibility
        return shape

    def __len__(self):
        return len(self.points)

    def __getitem__(self, key):
        return self.points[key]

    def __setitem__(self, key, value):
        self.points[key] = value
