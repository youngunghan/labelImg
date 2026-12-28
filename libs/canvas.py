
try:
    from PyQt5.QtGui import *
    from PyQt5.QtCore import *
    from PyQt5.QtWidgets import *
except ImportError:
    from PyQt4.QtGui import *
    from PyQt4.QtCore import *

# from PyQt4.QtOpenGL import *

import math

from libs.coco_io import is_simple_polygon
from libs.shape import Shape
from libs.utils import distance

CURSOR_DEFAULT = Qt.ArrowCursor
CURSOR_POINT = Qt.PointingHandCursor
CURSOR_DRAW = Qt.CrossCursor
CURSOR_MOVE = Qt.ClosedHandCursor
CURSOR_GRAB = Qt.OpenHandCursor

# class Canvas(QGLWidget):


class Canvas(QWidget):
    zoomRequest = pyqtSignal(int)
    lightRequest = pyqtSignal(int)
    scrollRequest = pyqtSignal(int, int)
    newShape = pyqtSignal(object)
    selectionChanged = pyqtSignal(bool)
    shapeMoved = pyqtSignal(object, object)
    drawingPolygon = pyqtSignal(bool)
    drawingFinished = pyqtSignal()
    focusLost = pyqtSignal()
    samPromptClicked = pyqtSignal(float, float, int)
    samPromptUndo = pyqtSignal()
    samPromptCancelled = pyqtSignal()
    samPromptAccepted = pyqtSignal()

    CREATE, EDIT = list(range(2))

    epsilon = 24.0

    def __init__(self, *args, **kwargs):
        super(Canvas, self).__init__(*args, **kwargs)
        # Initialise local state.
        self.mode = self.EDIT
        self.shapes = []
        self.current = None
        self.selected_shape = None  # save the selected shape here
        self.selected_shape_copy = None
        self.drawing_line_color = QColor(0, 0, 255)
        self.drawing_rect_color = QColor(0, 0, 255)
        self.line = Shape(line_color=self.drawing_line_color)
        self.prev_point = QPointF()
        self.offsets = QPointF(), QPointF()
        self.scale = 1.0
        self.overlay_color = None
        self.label_font_size = 8
        self.pixmap = QPixmap()
        self.visible = {}
        self._hide_background = False
        self.hide_background = False
        self.h_shape = None
        self.h_vertex = None
        self._painter = QPainter()
        self._cursor = CURSOR_DEFAULT
        # Menus:
        self.menus = (QMenu(), QMenu())
        # Set widget options.
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.WheelFocus)
        self.verified = False
        self.draw_square = False
        self._wheel_remainders = {}

        # initialisation for panning
        self.pan_initial_pos = QPoint()

        # Shape creation mode (Phase 5) and reserved SAM prompt overlay seam (Phase 6).
        self.create_shape_type = Shape.RECT
        self.prompt_mode = False
        self.prompt_points = []
        self.prompt_preview_shape = None

    def set_drawing_color(self, qcolor):
        self.drawing_line_color = qcolor
        self.drawing_rect_color = qcolor

    def enterEvent(self, ev):
        self.override_cursor(self._cursor)

    def leaveEvent(self, ev):
        self.restore_cursor()

    def focusOutEvent(self, ev):
        self.restore_cursor()
        self.focusLost.emit()

    def isVisible(self, shape):
        return self.visible.get(shape, True)

    def drawing(self):
        return self.mode == self.CREATE

    def editing(self):
        return self.mode == self.EDIT

    def set_create_shape_type(self, shape_type):
        if shape_type not in (Shape.RECT, Shape.POLYGON, Shape.POINT):
            raise ValueError('Unsupported shape type for creation: %r' % (shape_type,))
        if self.current is not None and self.current.shape_type != shape_type:
            self.cancel_drawing()
        self.create_shape_type = shape_type

    def set_prompt_mode(self, enabled):
        enabled = bool(enabled)
        if enabled:
            self.cancel_drawing()
            self.de_select_shape()
            self.un_highlight()
            self.selected_shape_copy = None
            self.prompt_mode = True
            self.prompt_points = []
            self.prompt_preview_shape = None
            self.override_cursor(CURSOR_DRAW)
        else:
            self.prompt_mode = False
            self.prompt_points = []
            self.prompt_preview_shape = None
            self.restore_cursor()
        self.update()

    def set_prompt_points(self, points):
        self.prompt_points = list(points) if points else []
        self.update()

    def set_prompt_preview(self, shape):
        self.prompt_preview_shape = shape
        self.update()

    def cancel_drawing(self):
        if self.current is not None or self.drawing():
            self.current = None
            self.line.points = []
            self.set_hiding(False)
            self.set_editing(True)
            self.drawingPolygon.emit(False)
            self.drawingFinished.emit()
            self.update()

    def _update_status_dimensions(self, shape, pos):
        if not (math.isfinite(pos.x()) and math.isfinite(pos.y())):
            return
        window = self.parent().window()
        if shape.shape_type == Shape.POINT:
            window.label_coordinates.setText('Point / X: %d; Y: %d' % (pos.x(), pos.y()))
            return
        rect = shape.bounding_rect()
        if not (math.isfinite(rect.width()) and math.isfinite(rect.height())):
            return
        window.label_coordinates.setText(
            'Width: %d, Height: %d / X: %d; Y: %d' % (rect.width(), rect.height(), pos.x(), pos.y()))

    def set_editing(self, value=True):
        if not value and self.prompt_mode:
            self.prompt_mode = False
            self.prompt_points = []
            self.prompt_preview_shape = None
            self.samPromptCancelled.emit()
        self.mode = self.EDIT if value else self.CREATE
        if not value:  # Create
            self.un_highlight()
            self.de_select_shape()
        self.prev_point = QPointF()
        self.repaint()

    def un_highlight(self, shape=None):
        if shape == None or shape == self.h_shape:
            if self.h_shape:
                self.h_shape.highlight_clear()
            self.h_vertex = self.h_shape = None

    def selected_vertex(self):
        return self.h_vertex is not None and self.h_shape is not None and not self.h_shape.coco_crowd

    def editable_selection(self):
        return self.selected_shape is not None and not self.selected_shape.coco_crowd

    def mouseMoveEvent(self, ev):
        """Update line with last point and current coordinates."""
        pos = self.transform_pos(ev.pos())

        # Update coordinates in status bar if image is opened
        window = self.parent().window()
        if window.file_path is not None:
            self.parent().window().label_coordinates.setText(
                'X: %d; Y: %d' % (pos.x(), pos.y()))

        if self.prompt_mode:
            self.override_cursor(CURSOR_DRAW)
            return

        # Polygon/Rectangle/Point drawing.
        if self.drawing():
            self.override_cursor(CURSOR_DRAW)
            if self.current:
                # Display annotation width and height while drawing
                current_width = abs(self.current[0].x() - pos.x())
                current_height = abs(self.current[0].y() - pos.y())
                self.parent().window().label_coordinates.setText(
                        'Width: %d, Height: %d / X: %d; Y: %d' % (current_width, current_height, pos.x(), pos.y()))

                color = self.drawing_line_color
                snapped = False
                if self.out_of_pixmap(pos):
                    # Don't allow the user to draw outside the pixmap.
                    # Clip the coordinates to 0 or max,
                    # if they are outside the range [0, max]
                    size = self.pixmap.size()
                    clipped_x = min(max(0, pos.x()), size.width())
                    clipped_y = min(max(0, pos.y()), size.height())
                    pos = QPointF(clipped_x, clipped_y)
                elif self.current.shape_type == Shape.POLYGON:
                    if len(self.current) >= 3 and self.close_enough(pos, self.current[0]):
                        pos = self.current[0]
                        color = self.current.line_color
                        self.override_cursor(CURSOR_POINT)
                        self.current.highlight_vertex(0, Shape.NEAR_VERTEX)
                        snapped = True
                elif len(self.current) > 1 and self.close_enough(pos, self.current[0]):
                    # Attract line to starting point and colorise to alert the
                    # user:
                    pos = self.current[0]
                    color = self.current.line_color
                    self.override_cursor(CURSOR_POINT)
                    self.current.highlight_vertex(0, Shape.NEAR_VERTEX)
                    snapped = True

                if self.current.shape_type == Shape.POLYGON:
                    self.line.points = [self.current[-1], pos]
                elif self.draw_square:
                    init_pos = self.current[0]
                    min_x = init_pos.x()
                    min_y = init_pos.y()
                    min_size = min(abs(pos.x() - min_x), abs(pos.y() - min_y))
                    direction_x = -1 if pos.x() - min_x < 0 else 1
                    direction_y = -1 if pos.y() - min_y < 0 else 1
                    self.line[1] = QPointF(min_x + direction_x * min_size, min_y + direction_y * min_size)
                else:
                    self.line[1] = pos

                self.line.line_color = color
                self.prev_point = QPointF()
                if not snapped:
                    self.current.highlight_clear()
            else:
                self.prev_point = pos
            self.repaint()
            return

        # Polygon copy moving.
        if Qt.RightButton & ev.buttons():
            if not self.editable_selection():
                return
            if self.selected_shape_copy and self.prev_point:
                self.override_cursor(CURSOR_MOVE)
                self.bounded_move_shape(self.selected_shape_copy, pos)
                self.repaint()
            else:
                self.selected_shape_copy = self.selected_shape.copy()
                self.repaint()
            return

        # Polygon/Vertex moving.
        if Qt.LeftButton & ev.buttons():
            if self.selected_shape is not None and self.selected_shape.coco_crowd:
                return
            if self.selected_vertex():
                shape = self.h_shape
                before = list(shape.points)
                self.bounded_move_vertex(pos)
                self.shapeMoved.emit(shape, before)
                self.repaint()

                # Display annotation width and height while moving vertex
                self._update_status_dimensions(self.h_shape, pos)
            elif self.editable_selection() and self.prev_point:
                self.override_cursor(CURSOR_MOVE)
                shape = self.selected_shape
                before = list(shape.points)
                self.bounded_move_shape(shape, pos)
                self.shapeMoved.emit(shape, before)
                self.repaint()

                # Display annotation width and height while moving shape
                self._update_status_dimensions(self.selected_shape, pos)
            else:
                # pan
                delta = ev.pos() - self.pan_initial_pos
                self.scrollRequest.emit(delta.x(), Qt.Horizontal)
                self.scrollRequest.emit(delta.y(), Qt.Vertical)
                self.update()
            return

        # Just hovering over the canvas, 2 possibilities:
        # - Highlight shapes
        # - Highlight vertex
        # Update shape/vertex fill and tooltip value accordingly.
        self.setToolTip("Image")
        priority_list = self.shapes + ([self.selected_shape] if self.selected_shape else [])
        for shape in reversed([s for s in priority_list if self.isVisible(s) and not s.coco_crowd]):
            # Look for a nearby vertex to highlight. If that fails,
            # check if we happen to be inside a shape.
            index = shape.nearest_vertex(pos, self.epsilon)
            if index is not None:
                if self.selected_vertex():
                    self.h_shape.highlight_clear()
                self.h_vertex, self.h_shape = index, shape
                shape.highlight_vertex(index, shape.MOVE_VERTEX)
                self.override_cursor(CURSOR_POINT)
                self.setToolTip("Click & drag to move point")
                self.setStatusTip(self.toolTip())
                self.update()
                break
            elif shape.contains_point(pos):
                if self.selected_vertex():
                    self.h_shape.highlight_clear()
                self.h_vertex, self.h_shape = None, shape
                self.setToolTip(
                    "Click & drag to move shape '%s'" % shape.label)
                self.setStatusTip(self.toolTip())
                self.override_cursor(CURSOR_GRAB)
                self.update()

                # Display annotation width and height while hovering inside
                self._update_status_dimensions(self.h_shape, pos)
                break
        else:  # Nothing found, clear highlights, reset state.
            if self.h_shape:
                self.h_shape.highlight_clear()
                self.update()
            self.h_vertex, self.h_shape = None, None
            self.override_cursor(CURSOR_DEFAULT)

    def contextMenuEvent(self, ev):
        if self.prompt_mode:
            ev.accept()
            return
        super(Canvas, self).contextMenuEvent(ev)

    def mousePressEvent(self, ev):
        pos = self.transform_pos(ev.pos())

        if self.prompt_mode:
            if not self.out_of_pixmap(pos):
                if ev.button() == Qt.LeftButton:
                    label = 0 if (ev.modifiers() & Qt.ShiftModifier) else 1
                    self.samPromptClicked.emit(float(pos.x()), float(pos.y()), label)
                elif ev.button() == Qt.RightButton:
                    self.samPromptClicked.emit(float(pos.x()), float(pos.y()), 0)
            return

        if ev.button() == Qt.LeftButton:
            if self.drawing():
                self.handle_drawing(pos)
            else:
                selection = self.select_shape_point(pos)
                self.prev_point = pos

                if selection is None:
                    # pan
                    QApplication.setOverrideCursor(QCursor(Qt.OpenHandCursor))
                    self.pan_initial_pos = ev.pos()

        elif ev.button() == Qt.RightButton and self.editing():
            self.select_shape_point(pos)
            self.prev_point = pos
        self.update()

    def mouseReleaseEvent(self, ev):
        if self.prompt_mode:
            return
        if ev.button() == Qt.RightButton:
            menu = self.menus[bool(self.selected_shape_copy)]
            self.restore_cursor()
            if not menu.exec_(self.mapToGlobal(ev.pos()))\
               and self.selected_shape_copy:
                # Cancel the move by deleting the shadow copy.
                self.selected_shape_copy = None
                self.repaint()
        elif ev.button() == Qt.LeftButton and self.selected_shape:
            if self.selected_vertex():
                self.override_cursor(CURSOR_POINT)
            else:
                self.override_cursor(CURSOR_GRAB)
        elif ev.button() == Qt.LeftButton:
            pos = self.transform_pos(ev.pos())
            if self.drawing():
                if self.create_shape_type == Shape.RECT:
                    self.handle_drawing(pos)
            else:
                # pan
                QApplication.restoreOverrideCursor()

    def end_move(self, copy=False):
        if not self.editable_selection() or self.selected_shape_copy is None or self.selected_shape_copy.coco_crowd:
            return False
        shape = self.selected_shape_copy
        # del shape.fill_color
        # del shape.line_color
        if copy:
            self.shapes.append(shape)
            self.selected_shape.selected = False
            self.selected_shape = shape
            self.repaint()
        else:
            self.selected_shape.points = [p for p in shape.points]
        self.selected_shape_copy = None
        return True

    def hide_background_shapes(self, value):
        self.hide_background = value
        if self.selected_shape:
            # Only hide other shapes if there is a current selection.
            # Otherwise the user will not be able to select a shape.
            self.set_hiding(True)
            self.repaint()

    def handle_drawing(self, pos):
        if self.create_shape_type == Shape.POINT:
            if not self.out_of_pixmap(pos):
                self.current = Shape(shape_type=Shape.POINT)
                self.current.add_point(pos)
                self.finalise()
            return
        if self.create_shape_type == Shape.POLYGON:
            if self.out_of_pixmap(pos):
                return
            if self.current is not None and self.current.shape_type == Shape.POLYGON:
                if len(self.current) >= 3 and self.close_enough(pos, self.current[0]):
                    self.finalise()
                elif distance(pos - self.current[-1]) <= 1e-6:
                    return
                else:
                    self.current.add_point(pos)
                    self.line.points = [pos, pos]
                    self.update()
            else:
                self.current = Shape(shape_type=Shape.POLYGON)
                self.current.add_point(pos)
                self.line.points = [pos, pos]
                self.set_hiding()
                self.drawingPolygon.emit(True)
                self.update()
            return
        if self.current and self.current.shape_type == Shape.RECT and self.current.reach_max_points() is False:
            init_pos = self.current[0]
            min_x = init_pos.x()
            min_y = init_pos.y()
            target_pos = self.line[1]
            max_x = target_pos.x()
            max_y = target_pos.y()
            self.current.add_point(QPointF(max_x, min_y))
            self.current.add_point(target_pos)
            self.current.add_point(QPointF(min_x, max_y))
            self.finalise()
        elif not self.out_of_pixmap(pos):
            self.current = Shape()
            self.current.add_point(pos)
            self.line.points = [pos, pos]
            self.set_hiding()
            self.drawingPolygon.emit(True)
            self.update()

    def set_hiding(self, enable=True):
        self._hide_background = self.hide_background if enable else False

    def can_close_shape(self):
        return self.drawing() and self.current and len(self.current) > 2

    def mouseDoubleClickEvent(self, ev):
        if self.prompt_mode:
            return
        if self.create_shape_type == Shape.POLYGON:
            if (ev.button() == Qt.LeftButton
                    and self.drawing()
                    and self.current is not None
                    and self.current.shape_type == Shape.POLYGON
                    and len(self.current) >= 3
                    and not self.out_of_pixmap(self.transform_pos(ev.pos()))):
                self.finalise()
            return
        if self.create_shape_type == Shape.POINT:
            return
        # We need at least 4 points here, since the mousePress handler
        # adds an extra one before this handler is called.
        if self.can_close_shape() and len(self.current) > 3:
            self.current.pop_point()
            self.finalise()

    def select_shape(self, shape):
        self.de_select_shape()
        if shape.coco_crowd:
            self.un_highlight()
            self.selected_shape_copy = None
        shape.selected = True
        self.selected_shape = shape
        self.set_hiding()
        self.selectionChanged.emit(True)
        self.update()

    def select_shape_point(self, point):
        """Select the first shape created which contains this point."""
        self.de_select_shape()
        if self.selected_vertex():  # A vertex is marked for selection.
            index, shape = self.h_vertex, self.h_shape
            shape.highlight_vertex(index, shape.MOVE_VERTEX)
            self.select_shape(shape)
            return self.h_vertex
        for shape in reversed(self.shapes):
            if not shape.coco_crowd and self.isVisible(shape) and shape.contains_point(point):
                self.select_shape(shape)
                self.calculate_offsets(shape, point)
                return self.selected_shape
        return None

    def calculate_offsets(self, shape, point):
        rect = shape.bounding_rect()
        x1 = rect.x() - point.x()
        y1 = rect.y() - point.y()
        x2 = (rect.x() + rect.width()) - point.x()
        y2 = (rect.y() + rect.height()) - point.y()
        self.offsets = QPointF(x1, y1), QPointF(x2, y2)

    def snap_point_to_canvas(self, x, y):
        """
        Moves a point x,y to within the boundaries of the canvas.
        :return: (x,y,snapped) where snapped is True if x or y were changed, False if not.
        """
        if x < 0 or x > self.pixmap.width() or y < 0 or y > self.pixmap.height():
            x = max(x, 0)
            y = max(y, 0)
            x = min(x, self.pixmap.width())
            y = min(y, self.pixmap.height())
            return x, y, True

        return x, y, False

    def bounded_move_vertex(self, pos):
        if not self.selected_vertex():
            return
        index, shape = self.h_vertex, self.h_shape
        point = shape[index]
        if self.out_of_pixmap(pos):
            size = self.pixmap.size()
            clipped_x = min(max(0, pos.x()), size.width())
            clipped_y = min(max(0, pos.y()), size.height())
            pos = QPointF(clipped_x, clipped_y)

        if shape.shape_type != Shape.RECT or len(shape) != 4:
            shape.move_vertex_by(index, pos - point)
            return

        opposite_point = shape[(index + 2) % 4]
        if self.draw_square:
            min_size = min(abs(pos.x() - opposite_point.x()), abs(pos.y() - opposite_point.y()))
            direction_x = -1 if pos.x() - opposite_point.x() < 0 else 1
            direction_y = -1 if pos.y() - opposite_point.y() < 0 else 1
            shift_pos = QPointF(opposite_point.x() + direction_x * min_size - point.x(),
                                opposite_point.y() + direction_y * min_size - point.y())
        else:
            shift_pos = pos - point

        diagonal = point + shift_pos - opposite_point
        if abs(diagonal.x()) < 1 or abs(diagonal.y()) < 1:
            return

        shape.move_vertex_by(index, shift_pos)

        left_index = (index + 1) % 4
        right_index = (index + 3) % 4
        left_shift = None
        right_shift = None
        if index % 2 == 0:
            right_shift = QPointF(shift_pos.x(), 0)
            left_shift = QPointF(0, shift_pos.y())
        else:
            left_shift = QPointF(shift_pos.x(), 0)
            right_shift = QPointF(0, shift_pos.y())
        shape.move_vertex_by(right_index, right_shift)
        shape.move_vertex_by(left_index, left_shift)

    def bounded_move_shape(self, shape, pos):
        if shape.coco_crowd or self.out_of_pixmap(pos):
            return False  # No need to move
        o1 = pos + self.offsets[0]
        if self.out_of_pixmap(o1):
            pos -= QPointF(min(0, o1.x()), min(0, o1.y()))
        o2 = pos + self.offsets[1]
        if self.out_of_pixmap(o2):
            pos += QPointF(min(0, self.pixmap.width() - o2.x()),
                           min(0, self.pixmap.height() - o2.y()))
        # The next line tracks the new position of the cursor
        # relative to the shape, but also results in making it
        # a bit "shaky" when nearing the border and allows it to
        # go outside of the shape's area for some reason. XXX
        # self.calculateOffsets(self.selectedShape, pos)
        dp = pos - self.prev_point
        if dp:
            shape.move_by(dp)
            self.prev_point = pos
            return True
        return False

    def de_select_shape(self):
        if self.selected_shape:
            self.selected_shape.selected = False
            self.selected_shape = None
            self.set_hiding(False)
            self.selectionChanged.emit(False)
            self.update()

    def delete_selected(self):
        if self.editable_selection():
            shape = self.selected_shape
            self.un_highlight(shape)
            self.shapes.remove(shape)
            self.de_select_shape()
            return shape

    def copy_selected_shape(self):
        if self.editable_selection():
            shape = self.selected_shape.copy()
            self.de_select_shape()
            self.shapes.append(shape)
            shape.selected = True
            self.selected_shape = shape
            self.bounded_shift_shape(shape)
            return shape

    def bounded_shift_shape(self, shape):
        # Try to move in one direction, and if it fails in another.
        # Give up if both fail.
        point = shape[0]
        offset = QPointF(2.0, 2.0)
        self.calculate_offsets(shape, point)
        self.prev_point = point
        if not self.bounded_move_shape(shape, point - offset):
            self.bounded_move_shape(shape, point + offset)

    def paintEvent(self, event):
        if not self.pixmap:
            return super(Canvas, self).paintEvent(event)

        p = self._painter
        p.begin(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.HighQualityAntialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)

        p.scale(self.scale, self.scale)
        p.translate(self.offset_to_center())

        temp = self.pixmap
        if self.overlay_color:
            temp = QPixmap(self.pixmap)
            painter = QPainter(temp)
            painter.setCompositionMode(painter.CompositionMode_Overlay)
            painter.fillRect(temp.rect(), self.overlay_color)
            painter.end()

        p.drawPixmap(0, 0, temp)
        Shape.scale = self.scale
        Shape.label_font_size = self.label_font_size
        for shape in self.shapes:
            if (shape.selected or not self._hide_background) and self.isVisible(shape):
                shape.fill = shape.selected or shape == self.h_shape
                shape.paint(p)
        if self.current:
            self.current.paint(p)
            self.line.paint(p)
        if self.selected_shape_copy:
            self.selected_shape_copy.paint(p)

        # Paint rect preview only for rectangle drawing.
        if self.current is not None and self.current.shape_type == Shape.RECT and len(self.line) == 2:
            left_top = self.line[0]
            right_bottom = self.line[1]
            rect_width = right_bottom.x() - left_top.x()
            rect_height = right_bottom.y() - left_top.y()
            p.setPen(self.drawing_rect_color)
            brush = QBrush(Qt.BDiagPattern)
            p.setBrush(brush)
            p.drawRect(int(left_top.x()), int(left_top.y()), int(rect_width), int(rect_height))

        # SAM overlay preview and prompt markers (never stored in self.shapes).
        if self.prompt_preview_shape is not None:
            self.prompt_preview_shape.paint(p)
        if self.prompt_points:
            r = max(4.0, 6.0 / max(self.scale, 1e-6))
            pen_w = max(1.0, 1.8 / max(self.scale, 1e-6))
            for px, py, plabel in self.prompt_points:
                is_fg = int(plabel) == 1
                p.setBrush(QBrush(QColor(0, 200, 0, 220) if is_fg else QColor(220, 40, 40, 220)))
                p.setPen(QPen(QColor(255, 255, 255), pen_w))
                p.drawEllipse(QPointF(px, py), r, r)
                arm = r * 0.55
                p.drawLine(QPointF(px - arm, py), QPointF(px + arm, py))
                if is_fg:
                    p.drawLine(QPointF(px, py - arm), QPointF(px, py + arm))

        if self.drawing() and not self.prev_point.isNull() and not self.out_of_pixmap(self.prev_point):
            p.setPen(QColor(0, 0, 0))
            p.drawLine(int(self.prev_point.x()), 0, int(self.prev_point.x()), int(self.pixmap.height()))
            p.drawLine(0, int(self.prev_point.y()), int(self.pixmap.width()), int(self.prev_point.y()))

        self.setAutoFillBackground(True)
        if self.verified:
            pal = self.palette()
            pal.setColor(self.backgroundRole(), QColor(184, 239, 38, 128))
            self.setPalette(pal)
        else:
            pal = self.palette()
            pal.setColor(self.backgroundRole(), QColor(232, 232, 232, 255))
            self.setPalette(pal)

        p.end()

    def transform_pos(self, point):
        """Convert from widget-logical coordinates to painter-logical coordinates."""
        return point / self.scale - self.offset_to_center()

    def offset_to_center(self):
        s = self.scale
        area = super(Canvas, self).size()
        w, h = self.pixmap.width() * s, self.pixmap.height() * s
        aw, ah = area.width(), area.height()
        x = (aw - w) / (2 * s) if aw > w else 0
        y = (ah - h) / (2 * s) if ah > h else 0
        return QPointF(x, y)

    def out_of_pixmap(self, p):
        w, h = self.pixmap.width(), self.pixmap.height()
        return not (0 <= p.x() <= w and 0 <= p.y() <= h)

    def finalise(self):
        assert self.current
        shape = self.current
        if shape.shape_type == Shape.POINT:
            valid = len(shape) == 1 and not self.out_of_pixmap(shape[0])
        elif shape.shape_type == Shape.POLYGON:
            bounds = shape.bounding_rect()
            pts = [(p.x(), p.y()) for p in shape.points]
            valid = (len(shape) >= 3
                     and (bounds.width() >= 1 or bounds.height() >= 1)
                     and is_simple_polygon(pts, min_area=0.5))
        else:
            bounds = shape.bounding_rect()
            valid = bounds.width() >= 1 and bounds.height() >= 1
        if not valid:
            self.current = None
            self.line.points = []
            self.set_hiding(False)
            self.drawingPolygon.emit(False)
            self.drawingFinished.emit()
            self.update()
            return

        shape.close()
        self.shapes.append(shape)
        self.current = None
        self.line.points = []
        self.set_hiding(False)
        self.newShape.emit(shape)
        self.update()

    def close_enough(self, p1, p2):
        # d = distance(p1 - p2)
        # m = (p1-p2).manhattanLength()
        # print "d %.2f, m %d, %.2f" % (d, m, d - m)
        return distance(p1 - p2) < self.epsilon

    # These two, along with a call to adjustSize are required for the
    # scroll area.
    def sizeHint(self):
        return self.minimumSizeHint()

    def minimumSizeHint(self):
        if self.pixmap:
            return self.scale * self.pixmap.size()
        return super(Canvas, self).minimumSizeHint()

    def wheelEvent(self, ev):
        if hasattr(ev, 'angleDelta'):
            delta = ev.angleDelta()
            h_delta = delta.x()
            v_delta = delta.y()
        else:
            if ev.orientation() == Qt.Vertical:
                v_delta = ev.delta()
                h_delta = 0
            else:
                h_delta = ev.delta()
                v_delta = 0
        mods = ev.modifiers()
        if int(Qt.ControlModifier) | int(Qt.ShiftModifier) == int(mods) and v_delta:
            self.lightRequest.emit(v_delta)
        elif Qt.ControlModifier == int(mods) and v_delta:
            delta = self._wheel_step('zoom', v_delta)
            if delta:
                self.zoomRequest.emit(delta)
        else:
            for angle, orientation in ((v_delta, Qt.Vertical), (h_delta, Qt.Horizontal)):
                delta = self._wheel_step(orientation, angle)
                if delta:
                    self.scrollRequest.emit(delta, orientation)
        ev.accept()

    def _wheel_step(self, channel, delta):
        remainder = self._wheel_remainders.get(channel, 0)
        if remainder * delta < 0:
            remainder = 0
        total = remainder + delta
        stepped = int(total / 120) * 120
        self._wheel_remainders[channel] = total - stepped
        return stepped

    def keyPressEvent(self, ev):
        key = ev.key()
        if self.prompt_mode:
            if key == Qt.Key_Backspace:
                self.samPromptUndo.emit()
            elif key == Qt.Key_Escape:
                self.samPromptCancelled.emit()
            elif key == Qt.Key_Return:
                self.samPromptAccepted.emit()
            else:
                ev.ignore()
            return
        if key == Qt.Key_Backspace and self.current is not None and self.current.shape_type == Shape.POLYGON:
            if len(self.current) <= 1:
                self.cancel_drawing()
            else:
                self.current.pop_point()
                self.line.points = [self.current[-1], self.current[-1]]
                self.update()
        elif key == Qt.Key_Escape and self.current:
            print('ESC press')
            self.cancel_drawing()
        elif key == Qt.Key_Return and self.can_close_shape():
            self.finalise()
        elif key == Qt.Key_Left and self.selected_shape:
            self.move_one_pixel('Left')
        elif key == Qt.Key_Right and self.selected_shape:
            self.move_one_pixel('Right')
        elif key == Qt.Key_Up and self.selected_shape:
            self.move_one_pixel('Up')
        elif key == Qt.Key_Down and self.selected_shape:
            self.move_one_pixel('Down')
        else:
            ev.ignore()

    def move_one_pixel(self, direction):
        if not self.editable_selection():
            return
        offset = {'Left': (-1, 0), 'Right': (1, 0), 'Up': (0, -1), 'Down': (0, 1)}.get(direction)
        if offset is None:
            return
        step = QPointF(*offset)
        if self.move_out_of_bound(step):
            return
        shape = self.selected_shape
        before = list(shape.points)
        shape.move_by(step)
        self.shapeMoved.emit(shape, before)
        self.repaint()

    def move_out_of_bound(self, step):
        return any(self.out_of_pixmap(p + step) for p in self.selected_shape.points)

    def set_last_label(self, text, line_color=None, fill_color=None):
        if not self.shapes:
            return None
        return self.set_shape_label(self.shapes[-1], text, line_color, fill_color)

    @staticmethod
    def set_shape_label(shape, text, line_color=None, fill_color=None):
        if not text or shape.coco_crowd:
            return None
        shape.label = text
        if line_color:
            shape.line_color = line_color

        if fill_color:
            shape.fill_color = fill_color

        return shape

    def undo_last_line(self):
        assert self.shapes
        if self.shapes[-1].coco_crowd:
            return
        self.current = self.shapes.pop()
        self.current.set_open()
        self.line.points = [self.current[-1], self.current[0]]
        self.drawingPolygon.emit(True)

    def cancel_new_shape(self, shape):
        self.shapes.remove(shape)
        self.drawingPolygon.emit(False)
        self.update()

    def load_pixmap(self, pixmap):
        self.pixmap = pixmap
        self.shapes = []
        self.repaint()

    def load_shapes(self, shapes):
        self.shapes = list(shapes)
        self.current = None
        self.repaint()

    def set_shape_visible(self, shape, value):
        self.visible[shape] = value
        self.repaint()

    def current_cursor(self):
        cursor = QApplication.overrideCursor()
        if cursor is not None:
            cursor = cursor.shape()
        return cursor

    def override_cursor(self, cursor):
        self._cursor = cursor
        if self.current_cursor() is None:
            QApplication.setOverrideCursor(cursor)
        else:
            QApplication.changeOverrideCursor(cursor)

    def restore_cursor(self):
        QApplication.restoreOverrideCursor()

    def reset_state(self):
        self.current = None
        self.prompt_mode = False
        self.prompt_points = []
        self.prompt_preview_shape = None
        self.de_select_shape()
        self.un_highlight()
        self.selected_shape_copy = None
        self.shapes = []

        self.restore_cursor()
        self.pixmap = None
        self.update()

    def set_drawing_shape_to_square(self, status):
        self.draw_square = status
