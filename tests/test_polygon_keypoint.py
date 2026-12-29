import json
from copy import deepcopy

import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QImage, QKeyEvent, QMouseEvent, QPainter
from PySide6.QtWidgets import QFileDialog

from libs.canvas import Canvas
from libs.coco_io import (COCOParseError, COCOReader, COCOWriter,
                          _classify, _orient, _validate_dataset, dataset_relative_name,
                          is_simple_polygon, polygon_area)
from libs.constants import FORMAT_COCO, FORMAT_CREATEML, FORMAT_PASCALVOC, FORMAT_YOLO
from libs.labelFile import LabelFile, LabelFileError, LabelFileFormat
from libs.shape import Shape
from test_save_integrity import _select, dataset, open_session, qt_app  # noqa: F401
from test_sidecar_priority import _no_prompt, _open_picker


def _make_images_100(root, *names, size=100):
    root.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in names:
        path = root / name
        image = QImage(size, size, QImage.Format_RGB32)
        image.fill(0xffffffff)
        assert image.save(str(path))
        paths.append(path)
    return tuple(paths)


def _read_json(path):
    return json.loads(path.read_bytes())


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')


def _widget_pos(canvas, x, y):
    return (QPointF(x, y) + canvas.offset_to_center()) * canvas.scale


def _mouse_event(event_type, canvas, x, y, button=Qt.LeftButton, buttons=None, modifiers=Qt.NoModifier):
    if buttons is None:
        buttons = button if event_type != QEvent.MouseButtonRelease else Qt.NoButton
    pos = _widget_pos(canvas, x, y)
    return QMouseEvent(event_type, pos, button, buttons, modifiers)


def _key_event(key):
    return QKeyEvent(QEvent.KeyPress, key, Qt.NoModifier)


def _make_canvas(qt_app, width=200, height=200):  # noqa: F811
    from PySide6.QtGui import QPixmap
    from PySide6.QtWidgets import QLabel, QMainWindow

    win = QMainWindow()
    win.file_path = None
    win.label_coordinates = QLabel(win)
    canvas = Canvas(parent=win)
    img = QImage(width, height, QImage.Format_RGB32)
    img.fill(Qt.white)
    canvas.load_pixmap(QPixmap.fromImage(img))
    canvas.resize(width + 40, height + 40)
    win.setCentralWidget(canvas)
    canvas.scale = 1.0
    return win, canvas


def _save_picker(monkeypatch, target):
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *args: (str(target), ''))


def _polygon_shape(label, pts):
    shape = Shape(label=label, shape_type=Shape.POLYGON)
    for x, y in pts:
        shape.add_point(QPointF(x, y))
    shape.close()
    return shape


def _point_shape(label, x, y, visibility=None):
    shape = Shape(label=label, shape_type=Shape.POINT, point_visibility=visibility)
    shape.add_point(QPointF(x, y))
    shape.close()
    return shape


def _write_coco_dataset(target, image_path, annotations, categories=None, width=100, height=100):
    if categories is None:
        categories = [
            {'id': 1, 'name': 'person', 'supercategory': ''},
            {'id': 2, 'name': 'car', 'supercategory': ''},
        ]
    data = {
        'images': [
            {
                'id': 1,
                'file_name': dataset_relative_name(image_path, target),
                'width': width,
                'height': height,
            }
        ],
        'annotations': annotations,
        'categories': categories,
    }
    _write_json(target, data)
    return data


# ---------------------------------------------------------------------------
# Shape tests (RECT / POLYGON / POINT / LINE)
# ---------------------------------------------------------------------------

def test_shape_reach_max_points_and_copy(qt_app):  # noqa: F811
    rect = Shape(label='r', shape_type=Shape.RECT)
    for x, y in [(0, 0), (10, 0), (10, 10), (0, 10)]:
        assert not rect.reach_max_points()
        rect.add_point(QPointF(x, y))
    assert rect.reach_max_points()

    poly = Shape(label='p', shape_type=Shape.POLYGON)
    for i in range(6):
        assert not poly.reach_max_points()
        poly.add_point(QPointF(i * 10, (i % 2) * 10))
    assert not poly.reach_max_points()

    pt = _point_shape('k', 12.5, 34.5, visibility=1)
    assert pt.reach_max_points()
    pt_copy = pt.copy()
    assert pt_copy.shape_type == Shape.POINT
    assert pt_copy.point_visibility == 1
    assert pt_copy.points[0] == pt.points[0]
    assert pt_copy.points is not pt.points

    line = Shape(label='l', shape_type=Shape.LINE)
    assert not line.reach_max_points()
    line.add_point(QPointF(0, 0))
    assert not line.reach_max_points()
    line.add_point(QPointF(10, 10))
    assert line.reach_max_points()


def test_shape_make_path_contains_point_and_offscreen_paint(qt_app):  # noqa: F811
    empty = Shape(label='e', shape_type=Shape.POLYGON)
    assert empty.make_path().isEmpty()
    assert not empty.contains_point(QPointF(0, 0))

    # Closed triangle polygon
    tri = _polygon_shape('tri', [(10, 10), (50, 10), (30, 50)])
    assert tri.contains_point(QPointF(30, 25))
    assert not tri.contains_point(QPointF(5, 5))
    assert not tri.make_path().isEmpty()

    # Point hit radius
    pt = _point_shape('kp', 40, 40, visibility=2)
    pt.scale = 1.0
    assert pt.contains_point(QPointF(40, 40))
    assert pt.contains_point(QPointF(44, 43))
    assert not pt.contains_point(QPointF(80, 80))

    # Line hit radius
    line = Shape(label='ln', shape_type=Shape.LINE)
    line.scale = 1.0
    assert not line.contains_point(QPointF(0, 0))
    line.add_point(QPointF(10, 10))
    assert not line.contains_point(QPointF(10, 10))
    line.add_point(QPointF(50, 10))
    assert line.contains_point(QPointF(30, 12))
    assert not line.contains_point(QPointF(30, 30))

    # Offscreen QPainter renders all four types cleanly
    img = QImage(100, 100, QImage.Format_ARGB32)
    img.fill(Qt.transparent)
    painter = QPainter(img)
    rect = _polygon_shape('rc', [(2, 2), (20, 2), (20, 20), (2, 20)])
    rect.shape_type = Shape.RECT
    for s in (rect, tri, pt, line):
        s.fill = True
        s.paint_label = True
        s.paint(painter)
    painter.end()


# ---------------------------------------------------------------------------
# Pure-Python polygon validation helpers
# ---------------------------------------------------------------------------

def test_is_simple_polygon_invariants():
    assert is_simple_polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
    assert not is_simple_polygon([(0, 0), (10, 0)])
    # Duplicate vertex
    assert not is_simple_polygon([(0, 0), (10, 0), (10, 0), (0, 10)])
    # Overflowing bbox extent with finite shoelace area (~2.0)
    assert not is_simple_polygon([(-1e308, 0.0), (1e308, 0.0), (1e308, 1e-308)])
    # Asymmetric self-intersecting polygon with nonzero shoelace area (> 10)
    crossing = [(0, 0), (20, 0), (20, 20), (5, -5), (0, 20)]
    assert polygon_area(crossing) > 10.0
    assert not is_simple_polygon(crossing)
    # Extreme-aspect self-intersecting polygons where scaled float _orient underflows to 0
    extreme_crossing = [(2e199, -1e-200), (1e200, 0.0), (0.0, 4e-200), (8e199, 5e-200)]
    assert not is_simple_polygon(extreme_crossing, min_area=0.0)
    extreme_crossing_large = [(2e199, -1e-200), (1e200, 0.0), (0.0, 2e-199), (8e199, 5e-200)]
    assert polygon_area(extreme_crossing_large) >= 0.5
    assert not is_simple_polygon(extreme_crossing_large)
    # Numerically stable shifted shoelace area at large coordinates (1e9)
    unit_far = [(1e9, 1e9), (1e9 + 1.0, 1e9), (1e9 + 1.0, 1e9 + 1.0), (1e9, 1e9 + 1.0)]
    assert polygon_area(unit_far) == 1.0
    assert is_simple_polygon(unit_far)
    ten_far = [(1e9, 1e9), (1e9 + 10.0, 1e9), (1e9 + 10.0, 1e9 + 10.0), (1e9, 1e9 + 10.0)]
    assert polygon_area(ten_far) == 100.0
    assert is_simple_polygon(ten_far)
    # Collinear degenerate ring must be rejected even with min_area=0.0
    assert not is_simple_polygon([(0, 0), (1, 1), (2, 2)], min_area=0.0)
    # Positive-area adjacent collinear retracing spike rejected
    spike = [(0, 0), (10, 0), (6, 0), (10, 10), (0, 10)]
    assert polygon_area(spike) > 0.5
    assert not is_simple_polygon(spike)
    # Positive-area non-adjacent edge contact at a vertex (T-junction) rejected
    t_junction = [(0, 0), (10, 0), (10, 10), (5, 0), (0, 10)]
    assert polygon_area(t_junction) > 0.5
    assert not is_simple_polygon(t_junction)
    # Mixed int/float orientation must remain exact (no float subtraction rounding)
    assert _orient((9007199254740992.0, 0), (9007199254740993, 1), (9007199254740994, 3)) == 1
    # Exact Fraction area just below 0.5 (rounds up to 0.5 in float) must be rejected
    assert not is_simple_polygon([(0, 0), (1, 2**-55), (1, 1)], min_area=0.5)
    # Oversized int
    assert not is_simple_polygon([(0, 0), (10**400, 0), (0, 10)])


# ---------------------------------------------------------------------------
# Canvas polygon/point drawing, double-click, undo/cancel, drag, status bar
# ---------------------------------------------------------------------------

def test_canvas_polygon_draw_snap_undo_cancel_return(qt_app):  # noqa: F811
    win, canvas = _make_canvas(qt_app)
    canvas.set_create_shape_type(Shape.POLYGON)
    canvas.set_editing(False)

    # Press 1 & release 1 (release must NOT duplicate vertex)
    canvas.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, canvas, 20, 20))
    canvas.mouseReleaseEvent(_mouse_event(QEvent.MouseButtonRelease, canvas, 20, 20))
    assert canvas.current is not None and len(canvas.current) == 1

    # Press 2, 3, 4
    for x, y in [(80, 20), (80, 80), (20, 80)]:
        canvas.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, canvas, x, y))
        canvas.mouseReleaseEvent(_mouse_event(QEvent.MouseButtonRelease, canvas, x, y))
    assert len(canvas.current) == 4

    # Backspace pops last vertex
    canvas.keyPressEvent(_key_event(Qt.Key_Backspace))
    assert len(canvas.current) == 3

    # Moving near vertex 0 snaps and keeps highlight visible (not cleared!)
    canvas.mouseMoveEvent(_mouse_event(QEvent.MouseMove, canvas, 21, 21, buttons=Qt.NoButton))
    assert canvas.current._highlight_index == 0

    # Backspace from 3 -> 2 vertices clears snap highlight immediately
    canvas.keyPressEvent(_key_event(Qt.Key_Backspace))
    assert len(canvas.current) == 2
    assert canvas.current._highlight_index is None
    canvas.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, canvas, 80, 80))
    canvas.mouseReleaseEvent(_mouse_event(QEvent.MouseButtonRelease, canvas, 80, 80))
    assert len(canvas.current) == 3

    # Clicking near vertex 0 snap-closes triangle
    canvas.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, canvas, 21, 21))
    assert canvas.current is None
    assert len(canvas.shapes) == 1
    assert canvas.shapes[0].shape_type == Shape.POLYGON
    assert len(canvas.shapes[0].points) == 3

    # Return closes polygon
    canvas.set_editing(False)
    for x, y in [(10, 10), (40, 10), (40, 40)]:
        canvas.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, canvas, x, y))
    canvas.keyPressEvent(_key_event(Qt.Key_Return))
    assert len(canvas.shapes) == 2

    # Backspace on 1-vertex draft cancels drawing
    canvas.set_editing(False)
    canvas.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, canvas, 15, 15))
    assert canvas.current is not None
    canvas.keyPressEvent(_key_event(Qt.Key_Backspace))
    assert canvas.current is None

    # Escape cancels drawing
    canvas.set_editing(False)
    canvas.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, canvas, 15, 15))
    canvas.keyPressEvent(_key_event(Qt.Key_Escape))
    assert canvas.current is None

    # Sub-1px-extent polygon with area >= 0.5 (0.75 x 0.75 = 0.5625) finalises cleanly via Return
    canvas.set_editing(False)
    sub_draft = Shape(shape_type=Shape.POLYGON)
    for x, y in [(10.0, 10.0), (10.75, 10.0), (10.75, 10.75), (10.0, 10.75)]:
        sub_draft.add_point(QPointF(x, y))
    canvas.current = sub_draft
    canvas.keyPressEvent(_key_event(Qt.Key_Return))
    assert len(canvas.shapes) == 3
    sub_pts = [(p.x(), p.y()) for p in canvas.shapes[-1].points]
    assert len(sub_pts) == 4
    assert polygon_area(sub_pts) == pytest.approx(0.5625)


def test_canvas_polygon_double_click_sequences(qt_app):  # noqa: F811
    _win, canvas = _make_canvas(qt_app)
    canvas.set_create_shape_type(Shape.POLYGON)
    canvas.set_editing(False)

    # Sequence A: press1 -> release1 -> press2 -> release2 -> press3 -> release3 -> doubleClick3 -> release3
    # where vertex 3 is close to vertex 2 (must finalise all 3 vertices cleanly).
    pts_a = [(20, 20), (60, 20), (63, 25)]
    for x, y in pts_a:
        canvas.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, canvas, x, y))
        canvas.mouseReleaseEvent(_mouse_event(QEvent.MouseButtonRelease, canvas, x, y))
    canvas.mouseDoubleClickEvent(_mouse_event(QEvent.MouseButtonDblClick, canvas, 63, 25))
    canvas.mouseReleaseEvent(_mouse_event(QEvent.MouseButtonRelease, canvas, 63, 25))
    assert len(canvas.shapes) == 1
    assert len(canvas.shapes[0].points) == 3

    # Sequence B: 3 vertices clicked, then double-clicking vertex 3 again (duplicate press3_dup ignored)
    canvas.set_editing(False)
    pts_b = [(10, 100), (60, 100), (35, 150)]
    for x, y in pts_b:
        canvas.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, canvas, x, y))
        canvas.mouseReleaseEvent(_mouse_event(QEvent.MouseButtonRelease, canvas, x, y))
    # Right-button double-click and out-of-pixmap left double-click must NOT finalise or pop vertices
    canvas.mouseDoubleClickEvent(_mouse_event(QEvent.MouseButtonDblClick, canvas, 35, 150, button=Qt.RightButton))
    assert canvas.current is not None and len(canvas.current) == 3 and len(canvas.shapes) == 1
    canvas.mouseDoubleClickEvent(_mouse_event(QEvent.MouseButtonDblClick, canvas, 250, 250, button=Qt.LeftButton))
    assert canvas.current is not None and len(canvas.current) == 3 and len(canvas.shapes) == 1
    # Same guard on a 4-vertex draft (must not fall through to legacy can_close_shape branch)
    canvas.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, canvas, 10, 150))
    canvas.mouseDoubleClickEvent(_mouse_event(QEvent.MouseButtonDblClick, canvas, 10, 150, button=Qt.RightButton))
    assert canvas.current is not None and len(canvas.current) == 4 and len(canvas.shapes) == 1
    canvas.mouseDoubleClickEvent(_mouse_event(QEvent.MouseButtonDblClick, canvas, 250, 250, button=Qt.LeftButton))
    assert canvas.current is not None and len(canvas.current) == 4 and len(canvas.shapes) == 1
    canvas.keyPressEvent(_key_event(Qt.Key_Backspace))
    assert len(canvas.current) == 3
    canvas.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, canvas, 35, 150))
    canvas.mouseDoubleClickEvent(_mouse_event(QEvent.MouseButtonDblClick, canvas, 35, 150))
    canvas.mouseReleaseEvent(_mouse_event(QEvent.MouseButtonRelease, canvas, 35, 150))
    assert len(canvas.shapes) == 2
    assert len(canvas.shapes[1].points) == 3


def test_canvas_point_draw_and_status_dimensions(qt_app):  # noqa: F811
    win, canvas = _make_canvas(qt_app)
    canvas.set_create_shape_type(Shape.POINT)
    canvas.set_editing(False)
    canvas.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, canvas, 45, 55))
    canvas.mouseReleaseEvent(_mouse_event(QEvent.MouseButtonRelease, canvas, 45, 55))
    # Double-click in point mode must not crash, fall through, or create an extra shape
    canvas.mouseDoubleClickEvent(_mouse_event(QEvent.MouseButtonDblClick, canvas, 45, 55))
    assert len(canvas.shapes) == 1
    pt = canvas.shapes[0]
    assert pt.shape_type == Shape.POINT
    assert len(pt.points) == 1

    # Status dimensions for POINT, POLYGON, RECT (no IndexError on 1-point or 5-point shapes)
    canvas._update_status_dimensions(pt, QPointF(45, 55))
    assert 'Point / X: 45; Y: 55' in win.label_coordinates.text()

    poly = _polygon_shape('p', [(10, 10), (50, 10), (60, 30), (30, 60), (5, 30)])
    canvas._update_status_dimensions(poly, QPointF(30, 30))
    assert 'Width: 55, Height: 50' in win.label_coordinates.text()

    rect = _polygon_shape('r', [(10, 20), (40, 20), (40, 70), (10, 70)])
    rect.shape_type = Shape.RECT
    canvas._update_status_dimensions(rect, QPointF(20, 30))
    assert 'Width: 30, Height: 50' in win.label_coordinates.text()


def test_canvas_free_vertex_drag_vs_rect_and_n_point_bounds(qt_app):  # noqa: F811
    _win, canvas = _make_canvas(qt_app, width=100, height=100)
    poly = _polygon_shape('p', [(10, 10), (50, 10), (60, 40), (30, 80), (5, 40)])
    rect = _polygon_shape('r', [(10, 10), (40, 10), (40, 40), (10, 40)])
    rect.shape_type = Shape.RECT
    canvas.load_shapes([poly, rect])

    # Free vertex move on polygon only moves vertex 0
    canvas.h_shape = poly
    canvas.h_vertex = 0
    before = [(p.x(), p.y()) for p in poly.points]
    canvas.bounded_move_vertex(QPointF(18, 22))
    assert (poly[0].x(), poly[0].y()) == (18, 22)
    assert [(p.x(), p.y()) for p in poly.points[1:]] == before[1:]

    # 4-corner orthogonal move on RECT moves adjacent corners too
    canvas.h_shape = rect
    canvas.h_vertex = 0
    canvas.bounded_move_vertex(QPointF(15, 16))
    assert (rect[0].x(), rect[0].y()) == (15, 16)
    assert rect[1].y() == 16
    assert rect[3].x() == 15

    # N-point move_out_of_bound checks vertex index 4 (past old 4-point limit)
    canvas.selected_shape = poly
    assert canvas.move_out_of_bound(QPointF(-6, 0))
    assert not canvas.move_out_of_bound(QPointF(-2, 0))
    assert canvas.move_out_of_bound(QPointF(41, 0))


def test_canvas_finalise_rejects_self_intersecting_polygon(qt_app):  # noqa: F811
    _win, canvas = _make_canvas(qt_app, width=200, height=200)
    canvas.set_create_shape_type(Shape.POLYGON)
    canvas.set_editing(False)
    # Keep all vertices well outside snap epsilon (24 px) from vertex 0 so finalise() checks simplicity.
    for x, y in [(10, 10), (120, 10), (120, 120), (60, 0), (10, 120)]:
        canvas.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, canvas, x, y))
    assert canvas.current is not None and len(canvas.current) == 5
    canvas.finalise()
    assert canvas.shapes == []
    assert canvas.current is None


# ---------------------------------------------------------------------------
# COCO I/O, validation, overflow safety, degenerate fallback
# ---------------------------------------------------------------------------

def test_coco_classify_and_validate_edge_cases(tmp_path):
    names = {1: 'person'}
    # _validate_dataset admits finite [x, y, 0, 0]
    ok_data = {'images': [], 'categories': [], 'annotations': [
        {'id': 1, 'image_id': 1, 'category_id': 1, 'bbox': [10, 20, 0, 0]},
    ]}
    assert _validate_dataset(ok_data, str(tmp_path / 'a.json')) is ok_data

    # Non-point [x, y, 0, 0] remains 'rectangle'
    crowd, label, pts, stype, vis = _classify(
        {'id': 1, 'image_id': 1, 'category_id': 1, 'bbox': [10, 20, 0, 0]}, names)
    assert (crowd, label, stype, vis) == (False, 'person', 'rectangle', None)
    assert pts is not None

    # Unsupported visibility & malformed num_keypoints stay 'rectangle'
    for bad_row in [
        {'id': 2, 'image_id': 1, 'category_id': 1, 'bbox': [10, 20, 0, 0], 'keypoints': [10, 20, 0], 'num_keypoints': 1},
        {'id': 3, 'image_id': 1, 'category_id': 1, 'bbox': [10, 20, 0, 0], 'keypoints': [10, 20, 3], 'num_keypoints': 1},
        {'id': 4, 'image_id': 1, 'category_id': 1, 'bbox': [10, 20, 0, 0], 'keypoints': [10, 20, 1.5], 'num_keypoints': 1},
        {'id': 5, 'image_id': 1, 'category_id': 1, 'bbox': [10, 20, 0, 0], 'keypoints': [10, 20, True], 'num_keypoints': 1},
        {'id': 6, 'image_id': 1, 'category_id': 1, 'bbox': [10, 20, 0, 0], 'keypoints': [10, 20, 2], 'num_keypoints': True},
        {'id': 7, 'image_id': 1, 'category_id': 1, 'bbox': [10, 20, 0, 0], 'keypoints': [10, 20, 2], 'num_keypoints': 1.0},
    ]:
        _, _, _, stype, vis = _classify(bad_row, names)
        assert stype == 'rectangle' and vis is None

    # Zero-size / negative width or height single-ring segmentation rows stay 'rectangle'
    for deg_bbox in ([10, 10, 0, 0], [10, 10, -10, 5], [10, 10, 10, -5]):
        row = {'id': 8, 'image_id': 1, 'category_id': 1, 'bbox': deg_bbox,
               'segmentation': [[10, 10, 20, 10, 20, 20]]}
        _, _, _, stype, vis = _classify(row, names)
        assert stype == 'rectangle' and vis is None

    # Missing / malformed bboxes return safely without raising
    for bad_bbox in (None, [1, 2], [1, 2, 0, '0'], [1, 2, float('nan'), 0]):
        row = {'id': 9, 'image_id': 1, 'category_id': 1}
        if bad_bbox is not None:
            row['bbox'] = bad_bbox
        _, label, pts, stype, vis = _classify(row, names)
        assert label is None and pts is None and stype == 'rectangle' and vis is None

    # (a) Oversized JSON int in bbox raises COCOParseError in _validate_dataset, safe in _classify
    with pytest.raises(COCOParseError):
        _validate_dataset({'images': [], 'categories': [], 'annotations': [
            {'id': 10, 'image_id': 1, 'category_id': 1, 'bbox': [10**400, 0, 10, 10]},
        ]}, str(tmp_path / 'bad.json'))
    _, label, pts, stype, _ = _classify(
        {'id': 10, 'image_id': 1, 'category_id': 1, 'bbox': [10**400, 0, 10, 10]}, names)
    assert label is None and pts is None and stype == 'rectangle'

    # (b) Endpoint overflow [1e308, 0, 1e308, 10] returns hidden-row safely
    _, label, pts, stype, _ = _classify(
        {'id': 11, 'image_id': 1, 'category_id': 1, 'bbox': [1e308, 0, 1e308, 10]}, names)
    assert label is None and pts is None and stype == 'rectangle'

    # (c) Oversized segmentation coordinate falls back to 'rectangle'
    _, label, pts, stype, _ = _classify(
        {'id': 12, 'image_id': 1, 'category_id': 1, 'bbox': [0, 0, 10, 10],
         'segmentation': [[10**400, 0, 10, 0, 10, 10]]}, names)
    assert label == 'person' and pts is not None and stype == 'rectangle'

    # (d) Oversized keypoints coordinate falls back to 'rectangle'
    _, label, pts, stype, vis = _classify(
        {'id': 13, 'image_id': 1, 'category_id': 1, 'bbox': [0, 0, 0, 0],
         'keypoints': [10**400, 0, 2], 'num_keypoints': 1}, names)
    assert label == 'person' and pts is not None and stype == 'rectangle' and vis is None

    # (e) Distinct large ints rounding to same float (2^53 vs 2^53 + 1) stay 'rectangle'
    _, label, pts, stype, vis = _classify(
        {'id': 14, 'image_id': 1, 'category_id': 1, 'bbox': [9007199254740992, 0, 0, 0],
         'keypoints': [9007199254740993, 0, 1], 'num_keypoints': 1}, names)
    assert label == 'person' and pts is not None and stype == 'rectangle' and vis is None
    # Unrepresentable matching large int (2^53 + 1 == 2^53 + 1) also stays 'rectangle'
    _, label, pts, stype, vis = _classify(
        {'id': 15, 'image_id': 1, 'category_id': 1, 'bbox': [9007199254740993, 0, 0, 0],
         'keypoints': [9007199254740993, 0, 1], 'num_keypoints': 1}, names)
    assert label == 'person' and pts is not None and stype == 'rectangle' and vis is None

    # (f) Polygon ring containing unrepresentable int (2^53 + 1) falls back to 'rectangle'
    _, label, pts, stype, vis = _classify(
        {'id': 16, 'image_id': 1, 'category_id': 1, 'bbox': [0, 0, 10, 10],
         'segmentation': [[9007199254740993, 0, 10, 0, 10, 10]]}, names)
    assert label == 'person' and pts is not None and stype == 'rectangle' and vis is None

    # (g) Valid bbox with overflowing polygon ring extent falls back to 'rectangle'
    _, label, pts, stype, vis = _classify(
        {'id': 17, 'image_id': 1, 'category_id': 1, 'bbox': [0, 0, 10, 10],
         'segmentation': [[-1e308, 0, 1e308, 0, 0, 10]]}, names)
    assert label == 'person' and pts is not None and stype == 'rectangle' and vis is None

    # (h) Finite extents with overflowing polygon area fall back to 'rectangle'
    _, label, pts, stype, vis = _classify(
        {'id': 18, 'image_id': 1, 'category_id': 1, 'bbox': [0, 0, 1e200, 1e200],
         'segmentation': [[0, 0, 1e200, 0, 1e200, 1e200, 0, 1e200]]}, names)
    assert label == 'person' and pts is not None and stype == 'rectangle' and vis is None

    # (i) Collapsed zero-extent ring with positive supplied bbox falls back to 'rectangle'
    _, label, pts, stype, vis = _classify(
        {'id': 19, 'image_id': 1, 'category_id': 1, 'bbox': [0, 0, 10, 10],
         'segmentation': [[10, 10, 10, 10, 10, 10]]}, names)
    assert label == 'person' and pts is not None and stype == 'rectangle' and vis is None


def test_coco_writer_polygon_and_point_validation(tmp_path):
    img_path = tmp_path / 'a.png'
    target = tmp_path / 'annotations.json'
    writer = COCOWriter(str(tmp_path), 'a.png', (100, 100, 3), local_img_path=str(img_path))

    # Overflowing bbox extent rejected by COCOWriter
    writer.add_polygon([(-1e308, 0.0), (1e308, 0.0), (1e308, 1e-308)], 'person', 0)
    with pytest.raises(ValueError):
        writer.save(target_file=str(target), class_list=['person'])
    assert not target.exists()

    # Self-intersecting polygon with nonzero shoelace area rejected
    writer = COCOWriter(str(tmp_path), 'a.png', (100, 100, 3), local_img_path=str(img_path))
    writer.add_polygon([(0, 0), (20, 0), (20, 20), (5, -5), (0, 20)], 'person', 0)
    with pytest.raises(ValueError):
        writer.save(target_file=str(target), class_list=['person'])
    assert not target.exists()

    # Lossy integer coordinates (2^53 + 1) rejected on write path for both point and polygon
    writer = COCOWriter(str(tmp_path), 'a.png', (100, 100, 3), local_img_path=str(img_path))
    writer.add_point(9007199254740993, 0, 'person', 0)
    with pytest.raises(ValueError):
        writer.save(target_file=str(target), class_list=['person'])
    assert not target.exists()

    writer = COCOWriter(str(tmp_path), 'a.png', (100, 100, 3), local_img_path=str(img_path))
    writer.add_polygon([(9007199254740993, 0), (9007199254740993 + 10, 0), (9007199254740993, 10)], 'person', 0)
    with pytest.raises(ValueError):
        writer.save(target_file=str(target), class_list=['person'])
    assert not target.exists()

    # Undersized triangle whose float-rounded area equals 0.5 rejected by COCOWriter
    writer = COCOWriter(str(tmp_path), 'a.png', (100, 100, 3), local_img_path=str(img_path))
    writer.add_polygon([(0, 0), (1, 2**-55), (1, 1)], 'person', 0)
    with pytest.raises(ValueError):
        writer.save(target_file=str(target), class_list=['person'])
    assert not target.exists()

    # Valid polygon + sub-1px-extent valid polygon (0.5625) + large-coord polygon (1e9) + points
    writer = COCOWriter(str(tmp_path), 'a.png', (100, 100, 3), local_img_path=str(img_path))
    writer.add_polygon([(10, 10), (50, 10), (50, 40), (20, 45)], 'person', 0)
    writer.add_polygon([(1e9, 1e9), (1e9 + 10.0, 1e9), (1e9 + 10.0, 1e9 + 10.0), (1e9, 1e9 + 10.0)], 'person', 0)
    writer.add_polygon([(10.0, 10.0), (10.75, 10.0), (10.75, 10.75), (10.0, 10.75)], 'person', 0)
    writer.add_point(25.5, 30.5, 'person', 0, existing_visibility=1)
    writer.add_point(60.0, 70.0, 'car', 0)
    writer.save(target_file=str(target), class_list=['person', 'car'])

    saved_data = _read_json(target)
    assert saved_data['annotations'][1]['area'] == 100.0
    assert saved_data['annotations'][2]['area'] == 0.5625
    reader = COCOReader(str(target), str(img_path))
    assert reader.shape_types == ['polygon', 'polygon', 'polygon', 'point', 'point']
    assert reader.point_visibilities == [None, None, None, 1, 2]
    assert len(reader.shapes[0][1]) == 4
    assert reader.shapes[3][1] == [(25.5, 30.5)]
    assert reader.shapes[4][1] == [(60.0, 70.0)]


# ---------------------------------------------------------------------------
# MainWindow end-to-end COCO preservation, label-only edits, baseline, Save As
# ---------------------------------------------------------------------------

def test_mainwindow_coco_preservation_and_overflow_guards(dataset, open_session, monkeypatch):  # noqa: F811
    root, output = dataset
    (img,) = _make_images_100(root, 'a.png')
    target = output / 'annotations.json'
    original_rows = [
        {'id': 1, 'image_id': 1, 'category_id': 1, 'bbox': [10, 10, 20, 20],
         'segmentation': [[10, 10, 30, 10, 30, 30]], 'area': 200, 'custom': 'poly'},
        {'id': 2, 'image_id': 1, 'category_id': 1, 'bbox': [40, 40, 0, 0],
         'keypoints': [40, 40, 1], 'num_keypoints': 1, 'area': 0, 'custom': 'occ'},
        # Unchanged positive-bbox degenerate zero-area polygon
        {'id': 3, 'image_id': 1, 'category_id': 1, 'bbox': [5, 5, 10, 10],
         'segmentation': [[5, 5, 10, 10, 15, 15]], 'area': 0, 'custom': 'deg'},
        # Unchanged external self-intersecting polygon
        {'id': 4, 'image_id': 1, 'category_id': 1, 'bbox': [50, 50, 20, 25],
         'segmentation': [[50, 50, 70, 50, 70, 70, 55, 45, 50, 70]], 'area': 100, 'custom': 'cross'},
        # Composite row (must stay untouched)
        {'id': 10, 'image_id': 1, 'category_id': 1, 'bbox': [70, 10, 15, 15],
         'segmentation': [[70, 10, 85, 10, 85, 25]], 'keypoints': [75, 15, 2], 'num_keypoints': 1, 'area': 112.5},
        # Endpoint overflow row (hidden, preserved untouched)
        {'id': 11, 'image_id': 1, 'category_id': 1, 'bbox': [1e308, 0, 1e308, 10], 'custom': 'ovf_bbox'},
        # Oversized segmentation coordinate (valid bbox, falls back to rectangle, preserved untouched)
        {'id': 12, 'image_id': 1, 'category_id': 1, 'bbox': [1, 1, 5, 5],
         'segmentation': [[10**400, 0, 10, 0, 10, 10]], 'custom': 'ovf_seg'},
        # Oversized keypoints coordinate (valid bbox, falls back to rectangle, preserved untouched)
        {'id': 13, 'image_id': 1, 'category_id': 1, 'bbox': [2, 2, 0, 0],
         'keypoints': [10**400, 0, 2], 'num_keypoints': 1, 'custom': 'ovf_kp'},
        # Unrelated rectangle to edit
        {'id': 20, 'image_id': 1, 'category_id': 2, 'bbox': [5, 70, 20, 20], 'area': 400},
    ]
    _write_coco_dataset(target, img, deepcopy(original_rows))
    session = open_session(root, output, format_=FORMAT_COCO)
    w = session.window
    _no_prompt(w, monkeypatch)

    # Edit only rectangle id=20
    rect_shape = next(s for s in w.canvas.shapes if s.label == 'car')
    for i in range(4):
        rect_shape.points[i] = rect_shape.points[i] + QPointF(2, 0)
    w.set_dirty()
    assert w.save_file()

    saved = _read_json(target)
    by_id = {row['id']: row for row in saved['annotations']}
    for keep_id in (1, 2, 3, 4, 10, 11, 12, 13):
        assert by_id[keep_id] == next(r for r in original_rows if r['id'] == keep_id)
    assert by_id[20]['bbox'] == [7, 70, 20, 20]

    # Label-only edits on polygon (1), occluded point (2), degenerate polygon (3), and self-intersecting polygon (4)
    shapes_by_ordinal = {rec.ordinal: shape for shape, rec in w._coco_context.records.items()}
    shapes_by_ordinal[0].label = 'car'  # id=1 polygon
    shapes_by_ordinal[1].label = 'car'  # id=2 occluded point (v=1)
    shapes_by_ordinal[2].label = 'car'  # id=3 degenerate polygon
    shapes_by_ordinal[3].label = 'car'  # id=4 external self-intersecting polygon
    w.set_dirty()
    assert w.save_file()

    saved2 = _read_json(target)
    by_id2 = {row['id']: row for row in saved2['annotations']}
    for row_id in (1, 2, 3, 4):
        orig = next(r for r in original_rows if r['id'] == row_id)
        expected = deepcopy(orig)
        expected['category_id'] = 2
        assert by_id2[row_id] == expected

    # Moving occluded point id=2 (v=1, geometry_changed=True) preserves visibility v=1 in bound Save
    occ_pt = shapes_by_ordinal[1]
    occ_pt.points[0] = QPointF(42.5, 43.5)
    w.set_dirty()
    assert w.save_file()
    saved3 = _read_json(target)
    by_id3 = {row['id']: row for row in saved3['annotations']}
    assert by_id3[2]['keypoints'] == [42.5, 43.5, 1]
    assert by_id3[2]['num_keypoints'] == 1
    assert by_id3[2]['bbox'] == [42.5, 43.5, 0, 0]

    # Sub-1e-9 bound POINT edit must update both bbox and keypoints while keeping v=1
    new_x = 42.5 + 5e-10
    occ_pt.points[0] = QPointF(new_x, 43.5)
    w.set_dirty()
    assert w.save_file()
    saved3b = _read_json(target)
    by_id3b = {row['id']: row for row in saved3b['annotations']}
    assert by_id3b[2]['bbox'] == [new_x, 43.5, 0, 0]
    assert by_id3b[2]['keypoints'] == [new_x, 43.5, 1]

    # Editing degenerate polygon id=3 so it remains degenerate fails cleanly without touching disk
    before_fail = target.read_bytes()
    deg_poly = shapes_by_ordinal[2]
    deg_poly.points = [QPointF(6, 6), QPointF(12, 12), QPointF(18, 18)]
    w.set_dirty()
    assert not w.save_file()
    assert target.read_bytes() == before_fail


def test_mainwindow_interior_vertex_edit_baseline_and_retry(dataset, open_session, monkeypatch):  # noqa: F811
    root, output = dataset
    (img,) = _make_images_100(root, 'a.png')
    target = output / 'annotations.json'
    orig_poly = {'id': 1, 'image_id': 1, 'category_id': 1, 'bbox': [10, 10, 40, 40],
                 'segmentation': [[10, 10, 50, 10, 50, 50, 10, 50]], 'area': 1600}
    _write_coco_dataset(target, img, [orig_poly])
    session = open_session(root, output, format_=FORMAT_COCO)
    w = session.window
    _no_prompt(w, monkeypatch)

    poly = w.canvas.shapes[0]
    assert poly.shape_type == Shape.POLYGON
    orig_pt = QPointF(poly.points[1])

    # Interior vertex edit triggers geometry_changed=True without spurious spatial-loss notice
    poly.points[1] = QPointF(45, 22)
    w.set_dirty()
    assert w.save_file()
    assert 'segmentation/keypoint' not in w.statusBar().currentMessage()
    saved1 = _read_json(target)['annotations'][0]
    assert saved1['segmentation'] == [[10.0, 10.0, 45.0, 22.0, 50.0, 50.0, 10.0, 50.0]]

    # Revert back to original -> save writes reverted geometry (single authoritative baseline)
    poly.points[1] = orig_pt
    w.set_dirty()
    assert w.save_file()
    saved2 = _read_json(target)['annotations'][0]
    assert saved2['segmentation'] == [[10.0, 10.0, 50.0, 10.0, 50.0, 50.0, 10.0, 50.0]]

    # Spy on _guard_annotation_save to verify invalid edited/new COCO shapes fail BEFORE overwrite prompt.
    guard_calls = []
    orig_guard = w._guard_annotation_save
    monkeypatch.setattr(w, '_guard_annotation_save', lambda *a, **kw: (guard_calls.append(a), orig_guard(*a, **kw))[1])

    # Failed save (dragging vertex across edge -> self-intersecting) leaves disk & baseline intact
    before_bytes = target.read_bytes()
    poly.points[1] = QPointF(25, 65)
    w.set_dirty()
    assert not w.save_file()
    assert guard_calls == []
    assert target.read_bytes() == before_bytes
    assert w._coco_context.records[poly].geometry_key == (
        Shape.POLYGON, ((10.0, 10.0), (50.0, 10.0), (50.0, 50.0), (10.0, 50.0)))

    # Overflowing bbox extent rejected before overwrite guard, disk & baseline intact
    poly.points[1] = QPointF(1e308, 0.0)
    poly.points[0] = QPointF(-1e308, 0.0)
    poly.points[2] = QPointF(1e308, 1e-308)
    poly.points[3] = QPointF(-1e308, 1e-308)
    assert not w.save_file()
    assert guard_calls == []
    assert target.read_bytes() == before_bytes

    # Restore valid polygon, then test newly added <1px COCO rect and invalid NaN point fail before guard
    poly.points = [QPointF(10, 10), QPointF(42, 10), QPointF(50, 50), QPointF(10, 50)]
    tiny_rect = Shape(label='tiny', shape_type=Shape.RECT)
    for x, y in ((30, 0), (70, 0), (70, 0.4), (30, 0.4)):
        tiny_rect.add_point(QPointF(x, y))
    tiny_rect.close()
    w.canvas.shapes.append(tiny_rect)
    w.add_label(tiny_rect)
    assert not w.save_file()
    assert guard_calls == []
    assert target.read_bytes() == before_bytes
    w.canvas.shapes.remove(tiny_rect)
    w.remove_label(tiny_rect)

    bad_pt = _point_shape('badpt', float('nan'), 1.0)
    w.canvas.shapes.append(bad_pt)
    w.add_label(bad_pt)
    assert not w.save_file()
    assert guard_calls == []
    assert target.read_bytes() == before_bytes
    w.canvas.shapes.remove(bad_pt)
    w.remove_label(bad_pt)

    # Unsupported shape type (e.g. diagonal LINE) must be rejected before overwrite guard
    line_shape = Shape(label='line', shape_type=Shape.LINE)
    line_shape.add_point(QPointF(10, 10))
    line_shape.add_point(QPointF(40, 40))
    w.canvas.shapes.append(line_shape)
    w.add_label(line_shape)
    assert not w.save_file()
    assert guard_calls == []
    assert target.read_bytes() == before_bytes
    w.canvas.shapes.remove(line_shape)
    w.remove_label(line_shape)

    # Empty RECT and NaN-coordinate RECT must fail cleanly before overwrite guard
    empty_rect = Shape(label='empty', shape_type=Shape.RECT)
    w.canvas.shapes.append(empty_rect)
    w.add_label(empty_rect)
    assert not w.save_file()
    assert guard_calls == []
    assert target.read_bytes() == before_bytes
    w.canvas.shapes.remove(empty_rect)
    w.remove_label(empty_rect)

    nan_rect = Shape(label='nanrect', shape_type=Shape.RECT)
    for x, y in ((10.0, 10.0), (float('nan'), 1.0), (20.0, 20.0), (10.0, 20.0)):
        nan_rect.add_point(QPointF(x, y))
    nan_rect.close()
    w.canvas.shapes.append(nan_rect)
    w.add_label(nan_rect)
    assert not w.save_file()
    assert guard_calls == []
    assert target.read_bytes() == before_bytes
    w.canvas.shapes.remove(nan_rect)
    w.remove_label(nan_rect)

    # Failed-save retry with valid edit publishes cleanly and invokes _guard_annotation_save
    w.set_dirty()
    assert w.save_file()
    assert len(guard_calls) == 1
    saved3 = _read_json(target)['annotations'][0]
    assert saved3['segmentation'] == [[10.0, 10.0, 42.0, 10.0, 50.0, 50.0, 10.0, 50.0]]

    # Bound RECT with NaN in a non-leading vertex must NOT bypass validation via min/max ignoring NaN
    rect_target = output / 'bound_rect.json'
    _write_coco_dataset(rect_target, img, [
        {'id': 1, 'image_id': 1, 'category_id': 1, 'bbox': [10, 10, 30, 30], 'area': 900},
    ])
    _open_picker(monkeypatch, rect_target)
    assert w.import_coco_dialog()
    bound_rect = w.canvas.shapes[0]
    before_rect = rect_target.read_bytes()
    rect_guard_calls = []
    orig_rect_guard = w._guard_annotation_save
    monkeypatch.setattr(w, '_guard_annotation_save',
                        lambda *a, **kw: (rect_guard_calls.append(a), orig_rect_guard(*a, **kw))[1])
    bound_rect.points[1] = QPointF(float('nan'), 10.0)
    w.set_dirty()
    assert not w.save_file()
    assert rect_guard_calls == []
    assert rect_target.read_bytes() == before_rect

    # Sub-1e-9 vertex edit on a bound triangle dropping area below 0.5 MUST fail validation
    tri_target = output / 'tiny_tri.json'
    _write_coco_dataset(tri_target, img, [
        {'id': 1, 'image_id': 1, 'category_id': 1, 'bbox': [0, 0, 1, 1],
         'segmentation': [[0, 0, 1, 0, 0, 1]], 'area': 0.5},
    ])
    _open_picker(monkeypatch, tri_target)
    assert w.import_coco_dialog()
    tri = w.canvas.shapes[0]
    before_tri = tri_target.read_bytes()
    orig_key = w._shape_geometry_key(tri)
    tri.points[2] = QPointF(0.0, 0.9999999995)
    assert w._geometry_changed(w._shape_geometry_key(tri), orig_key)
    w.set_dirty()
    assert not w.save_file()
    assert tri_target.read_bytes() == before_tri
    assert w._coco_context.records[tri].geometry_key == orig_key


def test_mainwindow_point_v1_copy_and_save_as(dataset, open_session, monkeypatch):  # noqa: F811
    root, output = dataset
    (img,) = _make_images_100(root, 'a.png')
    src = output / 'src.json'
    dst = output / 'dst.json'
    _write_coco_dataset(src, img, [
        {'id': 1, 'image_id': 1, 'category_id': 1, 'bbox': [10, 10, 30, 30],
         'segmentation': [[10, 10, 40, 10, 40, 40]], 'area': 450},
        {'id': 2, 'image_id': 1, 'category_id': 1, 'bbox': [50, 60, 0, 0],
         'keypoints': [50, 60, 1], 'num_keypoints': 1, 'area': 0},
    ])
    session = open_session(root, output, format_=FORMAT_COCO)
    w = session.window
    _no_prompt(w, monkeypatch)
    _open_picker(monkeypatch, src)
    assert w.import_coco_dialog()

    pt = next(s for s in w.canvas.shapes if s.shape_type == Shape.POINT)
    assert pt.point_visibility == 1
    assert pt.copy().point_visibility == 1

    # Save As to new COCO dataset preserves occluded point v=1 & polygon
    _save_picker(monkeypatch, dst)
    assert w.save_file_as()
    dst_data = _read_json(dst)
    kp_rows = [r for r in dst_data['annotations'] if 'keypoints' in r]
    poly_rows = [r for r in dst_data['annotations'] if 'segmentation' in r]
    assert len(kp_rows) == 1 and kp_rows[0]['keypoints'][2] == 1
    assert len(poly_rows) == 1

    # Save As with unchanged degenerate external polygon to a new dataset fails closed
    deg_src = output / 'deg_src.json'
    deg_dst = output / 'deg_dst.json'
    _write_coco_dataset(deg_src, img, [
        {'id': 1, 'image_id': 1, 'category_id': 1, 'bbox': [5, 5, 10, 10],
         'segmentation': [[5, 5, 10, 10, 15, 15]], 'area': 0},
    ])
    _open_picker(monkeypatch, deg_src)
    assert w.import_coco_dialog()
    _save_picker(monkeypatch, deg_dst)
    assert not w.save_file_as()
    assert not deg_dst.exists()


def test_cross_format_and_non_coco_fail_closed(dataset, open_session, monkeypatch, tmp_path):  # noqa: F811
    root, output = dataset
    (img,) = _make_images_100(root, 'a.png')
    src_coco = output / 'annotations.json'
    _write_coco_dataset(src_coco, img, [
        {'id': 1, 'image_id': 1, 'category_id': 1, 'bbox': [10, 10, 30, 30],
         'segmentation': [[10, 10, 40, 10, 40, 40]], 'area': 450},
    ])
    session = open_session(root, output, format_=FORMAT_COCO)
    w = session.window
    _no_prompt(w, monkeypatch)

    # Guard must NOT be called before non-COCO fail-closed rejection
    guard_calls = []
    orig_guard = w._guard_annotation_save
    monkeypatch.setattr(w, '_guard_annotation_save', lambda *a, **kw: (guard_calls.append(a), orig_guard(*a, **kw))[1])

    for fmt, ext in ((FORMAT_PASCALVOC, '.xml'), (FORMAT_YOLO, '.txt'), (FORMAT_CREATEML, '.json')):
        out_path = output / ('blocked' + ext)
        w.set_format(fmt)
        assert not w.save_labels(str(out_path))
        assert not out_path.exists()
    assert guard_calls == []

    # Direct LabelFile guard tests
    lf = LabelFile()
    non_rect = [{'label': 'p', 'points': [(10, 10), (30, 10), (30, 30)],
                 'difficult': False, 'shape_type': 'polygon'}]
    with pytest.raises(LabelFileError):
        lf.save_pascal_voc_format(str(tmp_path / 'a.xml'), non_rect, str(img), None)
    with pytest.raises(LabelFileError):
        lf.save_yolo_format(str(tmp_path / 'a.txt'), non_rect, str(img), None, ['p'])
    with pytest.raises(LabelFileError):
        lf.save_create_ml_format(str(tmp_path / 'a.json'), non_rect, str(img), None, ['p'])
    with pytest.raises(LabelFileError):
        lf.save_coco_format(str(tmp_path / 'line.json'),
                            [{'label': 'l', 'points': [(10, 10), (40, 40)], 'difficult': False, 'shape_type': 'line'}],
                            str(img), None, ['l'])
    from libs.coco_io import COCOBoxEdit
    with pytest.raises(LabelFileError):
        lf.save_coco_format(str(tmp_path / 'line_edit.json'),
                            [{'label': 'l', 'points': [(10, 10), (40, 40)], 'difficult': False,
                              'shape_type': 'line', 'coco_edit': COCOBoxEdit(1, 0, False, True)}],
                            str(img), None, ['l'])

    # One-shot generators of valid rectangles must NOT be exhausted by _require_rectangles
    valid_rect = {'label': 'person', 'points': [(10, 10), (40, 10), (40, 40), (10, 40)], 'difficult': False}
    gen_voc = tmp_path / 'gen.xml'
    gen_yolo = tmp_path / 'gen.txt'
    gen_cml = tmp_path / 'gen.json'
    lf.save_pascal_voc_format(str(gen_voc), (s for s in [valid_rect]), str(img), None)
    assert '<name>person</name>' in gen_voc.read_text(encoding='utf-8')
    lf.save_yolo_format(str(gen_yolo), (s for s in [valid_rect]), str(img), None, ['person'])
    assert gen_yolo.read_text(encoding='utf-8').strip().startswith('0 ')
    lf.save_create_ml_format(str(gen_cml), (s for s in [valid_rect]), str(img), None, ['person'])
    cml_data = _read_json(gen_cml)
    assert len(cml_data[0]['annotations']) == 1

    # Cross-format save: VOC -> COCO writes cleanly with edit=None
    voc_path = output / 'a.xml'
    rect_lf = LabelFile()
    rect_lf.save_pascal_voc_format(
        str(voc_path),
        [{'label': 'person', 'points': [(10, 10), (40, 10), (40, 40), (10, 40)], 'difficult': False}],
        str(img), None)
    w.set_format(FORMAT_PASCALVOC)
    _select(w, img)
    target_coco = output / 'from_voc.json'
    w.set_format(FORMAT_COCO)
    _save_picker(monkeypatch, target_coco)
    assert w.save_file_as()
    assert len(_read_json(target_coco)['annotations']) == 1

    # With the 1-px edge clamp removed (#6), (30, 0)-(70, 1) saves cleanly in both YOLO and PascalVOC.
    edge_shape = Shape(label='person', shape_type=Shape.RECT)
    for x, y in ((30, 0), (70, 0), (70, 1), (30, 1)):
        edge_shape.add_point(QPointF(x, y))
    edge_shape.close()
    w.canvas.load_shapes([edge_shape])
    w.label_list.clear()
    w.items_to_shapes.clear()
    w.shapes_to_items.clear()
    w.add_label(edge_shape)
    w._loaded_box_bounds = {}
    w.set_format(FORMAT_YOLO)
    yolo_out = output / 'edge.txt'
    assert w.save_labels(str(yolo_out))
    assert yolo_out.exists()
    w.set_format(FORMAT_PASCALVOC)
    voc_out = output / 'edge.xml'
    assert w.save_labels(str(voc_out))
    assert '<ymin>0</ymin>' in voc_out.read_text(encoding='utf-8')
    # Sub-1px box (30, 0)-(70, 0.5) must still be refused in PascalVOC.
    sub_shape = Shape(label='person', shape_type=Shape.RECT)
    for x, y in ((30, 0), (70, 0), (70, 0.5), (30, 0.5)):
        sub_shape.add_point(QPointF(x, y))
    sub_shape.close()
    w.canvas.load_shapes([sub_shape])
    w.label_list.clear()
    w.items_to_shapes.clear()
    w.shapes_to_items.clear()
    w.add_label(sub_shape)
    w._loaded_box_bounds = {}
    sub_voc = output / 'sub.xml'
    assert not w.save_labels(str(sub_voc))
    assert not sub_voc.exists()


# ---------------------------------------------------------------------------
# Milestone A SAM overlay seam & MainWindow non-bypass guards
# ---------------------------------------------------------------------------

def test_sam_prompt_overlay_seam_and_mainwindow_guards(dataset, open_session, monkeypatch):  # noqa: F811
    root, output = dataset
    (img,) = _make_images_100(root, 'a.png')
    target = output / 'annotations.json'
    _write_coco_dataset(target, img, [
        {'id': 1, 'image_id': 1, 'category_id': 1, 'bbox': [10, 10, 30, 30], 'area': 900},
    ])
    session = open_session(root, output, format_=FORMAT_COCO)
    w = session.window
    canvas = w.canvas
    _no_prompt(w, monkeypatch)

    # Verify shortcut bindings
    assert w.actions.createPolygon.shortcut().toString() == 'Ctrl+P'
    assert w.actions.createPoint.shortcut().toString() == 'Ctrl+K'

    # Start a polygon draft mid-way via action trigger in beginner mode
    canvas.hide_background_shapes(True)
    w.actions.createPolygon.trigger()
    canvas.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, canvas, 20, 20))
    assert canvas.current is not None and canvas._hide_background
    assert not w.actions.create.isEnabled()
    assert not w.actions.createMode.isEnabled()
    assert not w.actions.createPolygon.isEnabled()
    assert not w.actions.createPoint.isEnabled()
    # Saving mid-draft in beginner mode must keep creation actions disabled and draft intact
    draft = canvas.current
    w.set_dirty()
    assert w.save_file()
    assert canvas.current is draft
    assert not w.actions.create.isEnabled()
    assert not w.actions.createMode.isEnabled()
    assert not w.actions.createPolygon.isEnabled()
    assert not w.actions.createPoint.isEnabled()

    # Entering SAM mid-polygon cancels draft, restores background visibility, re-enables actions
    canvas.set_prompt_mode(True)
    assert canvas.prompt_mode
    assert canvas.current is None
    assert not canvas._hide_background
    assert w.actions.create.isEnabled()
    assert w.actions.createMode.isEnabled()
    assert w.actions.createPolygon.isEnabled()
    assert w.actions.createPoint.isEnabled()
    assert w.actions.editMode.isEnabled()

    # Leaving SAM preserves restored state
    canvas.set_prompt_mode(False)
    assert not canvas.prompt_mode
    assert not canvas._hide_background
    assert w.actions.createPolygon.isEnabled()

    # Prompt clicks (fg left, bg right, bg shift+left) and keys (Backspace/Esc/Return)
    events = []
    canvas.samPromptClicked.connect(lambda x, y, lbl: events.append(('click', x, y, lbl)))
    canvas.samPromptUndo.connect(lambda: events.append(('undo',)))
    canvas.samPromptCancelled.connect(lambda: events.append(('cancel',)))
    canvas.samPromptAccepted.connect(lambda: events.append(('accept',)))

    canvas.set_prompt_mode(True)
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QContextMenuEvent
    ctx_ev = QContextMenuEvent(QContextMenuEvent.Mouse, QPoint(20, 20))
    ctx_ev.ignore()
    canvas.contextMenuEvent(ctx_ev)
    assert ctx_ev.isAccepted()
    canvas.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, canvas, 15, 15, Qt.LeftButton))
    canvas.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, canvas, 20, 20, Qt.RightButton))
    canvas.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, canvas, 25, 25, Qt.LeftButton, modifiers=Qt.ShiftModifier))
    canvas.keyPressEvent(_key_event(Qt.Key_Backspace))
    canvas.keyPressEvent(_key_event(Qt.Key_Return))
    canvas.keyPressEvent(_key_event(Qt.Key_Escape))
    assert [e[0] for e in events] == ['click', 'click', 'click', 'undo', 'accept', 'cancel']
    assert [e[3] for e in events[:3]] == [1, 0, 0]

    # Overlay preview & prompt_points render cleanly and never enter canvas.shapes or label_list
    preview = _polygon_shape('preview', [(5, 5), (25, 5), (25, 25)])
    canvas.set_prompt_points([(15.0, 15.0, 1), (25.0, 25.0, 0)])
    canvas.set_prompt_preview(preview)
    render_img = QImage(120, 120, QImage.Format_ARGB32)
    render_img.fill(Qt.transparent)
    canvas.render(render_img)
    before_shapes = list(canvas.shapes)
    before_count = w.label_list.count()
    assert canvas.prompt_preview_shape is preview
    assert preview not in canvas.shapes

    # Suppress mouse move, release, and double-click during prompt_mode
    orig_shape = canvas.shapes[0]
    orig_pts = [(p.x(), p.y()) for p in orig_shape.points]
    canvas.mouseMoveEvent(_mouse_event(QEvent.MouseMove, canvas, 20, 20, buttons=Qt.LeftButton))
    canvas.mouseReleaseEvent(_mouse_event(QEvent.MouseButtonRelease, canvas, 20, 20, Qt.LeftButton))
    canvas.mouseReleaseEvent(_mouse_event(QEvent.MouseButtonRelease, canvas, 20, 20, Qt.RightButton))
    canvas.mouseDoubleClickEvent(_mouse_event(QEvent.MouseButtonDblClick, canvas, 20, 20, Qt.LeftButton))
    assert canvas.h_shape is None
    assert canvas.selected_shape is None
    assert [(p.x(), p.y()) for p in orig_shape.points] == orig_pts
    assert list(canvas.shapes) == before_shapes

    # Suppressed keys during prompt_mode must be accepted so Qt never propagates them to parents
    from PySide6.QtWidgets import QApplication
    for key in (Qt.Key_Left, Qt.Key_Delete):
        k_ev = QKeyEvent(QEvent.KeyPress, key, Qt.NoModifier)
        k_ev.ignore()
        QApplication.sendEvent(canvas, k_ev)
        assert k_ev.isAccepted()
    assert [(p.x(), p.y()) for p in orig_shape.points] == orig_pts
    assert list(canvas.shapes) == before_shapes

    # Non-bypass guards while prompt_mode is True (each assertion kills its corresponding guard)
    monkeypatch.setattr(w.label_dialog, 'pop_up', lambda *a, **kw: 'HACKED')
    w.label_list.setCurrentRow(0)
    w.diffc_button.setChecked(True)
    w.button_state()
    w.label_selection_changed()
    assert canvas.selected_shape is None
    w.edit_label()
    assert orig_shape.label == 'person'
    canvas.selected_shape = orig_shape
    w.copy_selected_shape()
    w.delete_selected_shape()
    canvas.selected_shape = None
    assert orig_shape.difficult is False
    assert orig_shape.label == 'person'
    assert list(canvas.shapes) == before_shapes
    assert w.label_list.count() == before_count

    # save_labels never persists unaccepted prompt_preview_shape
    guard_out = output / 'guard_check.json'
    _save_picker(monkeypatch, guard_out)
    assert w.save_file_as()
    saved = _read_json(guard_out)
    assert len(saved['annotations']) == 1

    # create_shape / toggle_draw_mode(False) exits prompt_mode and emits samPromptCancelled
    events.clear()
    canvas.set_prompt_mode(True)
    canvas.set_prompt_preview(preview)
    w.create_shape(Shape.RECT)
    assert not canvas.prompt_mode
    assert canvas.prompt_preview_shape is None
    assert ('cancel',) in events

    events.clear()
    canvas.set_prompt_mode(True)
    canvas.set_prompt_preview(preview)
    w.toggle_draw_mode(False)
    assert not canvas.prompt_mode
    assert canvas.prompt_preview_shape is None
    assert ('cancel',) in events

    # Advanced mode: triggering createPolygon action disables create/createMode/createPolygon/createPoint
    w.toggle_advanced_mode(True)
    w.actions.createPolygon.trigger()
    canvas.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, canvas, 20, 20))
    assert not w.actions.create.isEnabled()
    assert not w.actions.createMode.isEnabled()
    assert not w.actions.createPolygon.isEnabled()
    assert not w.actions.createPoint.isEnabled()
    # Saving mid-draft in advanced mode must keep creation actions disabled and draft intact
    adv_draft = canvas.current
    w.set_dirty()
    assert w.save_file()
    assert canvas.current is adv_draft
    assert not w.actions.create.isEnabled()
    assert not w.actions.createMode.isEnabled()
    assert not w.actions.createPolygon.isEnabled()
    assert not w.actions.createPoint.isEnabled()
    canvas.set_prompt_mode(True)
    assert w.actions.create.isEnabled()
    assert w.actions.createMode.isEnabled()
    assert w.actions.createPolygon.isEnabled()
    assert w.actions.createPoint.isEnabled()
    # createPoint action trigger works in advanced mode and set_edit_mode restores actions
    w.actions.createPoint.trigger()
    assert not canvas.prompt_mode
    assert canvas.create_shape_type == Shape.POINT
    assert not w.actions.create.isEnabled()
    w.set_edit_mode()
    assert w.actions.create.isEnabled()
    assert w.actions.createPolygon.isEnabled()
    assert w.actions.createPoint.isEnabled()
    canvas.set_prompt_mode(True)
    events.clear()
    w.set_create_mode()
    assert not canvas.prompt_mode
    assert ('cancel',) in events
    assert w.label_file_format == LabelFileFormat.COCO

    # Switching create_shape_type mid-draft cancels mismatched draft instead of corrupting it
    canvas.set_create_shape_type(Shape.POLYGON)
    canvas.set_editing(False)
    canvas.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, canvas, 15, 15))
    assert canvas.current is not None and canvas.current.shape_type == Shape.POLYGON
    canvas.set_create_shape_type(Shape.RECT)
    assert canvas.current is None


def test_mainwindow_ui_create_label_save_and_rect_draft_lockout(dataset, open_session, monkeypatch):  # noqa: F811
    import labelImg as labelimg

    root, output = dataset
    (img,) = _make_images_100(root, 'a.png')
    target = output / 'annotations.json'
    _write_coco_dataset(target, img, [])
    session = open_session(root, output, format_=FORMAT_COCO)
    w = session.window
    canvas = w.canvas
    _no_prompt(w, monkeypatch)

    labels = iter(['poly_cls', 'pt_cls'])
    monkeypatch.setattr(labelimg.LabelDialog, 'pop_up', lambda *a, **kw: next(labels))

    # End-to-end UI polygon creation, labeling, and action restore in beginner mode
    w.actions.createPolygon.trigger()
    for x, y in ((10, 10), (60, 10), (35, 60)):
        canvas.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, canvas, x, y))
        canvas.mouseReleaseEvent(_mouse_event(QEvent.MouseButtonRelease, canvas, x, y))
    canvas.keyPressEvent(_key_event(Qt.Key_Return))
    assert canvas.shapes[-1].shape_type == Shape.POLYGON
    assert canvas.shapes[-1].label == 'poly_cls'
    assert w.label_list.count() == 1
    assert w.actions.create.isEnabled()
    assert w.actions.createPolygon.isEnabled()
    assert w.actions.createPoint.isEnabled()

    # End-to-end UI point creation and labeling
    w.actions.createPoint.trigger()
    canvas.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, canvas, 70, 75))
    canvas.mouseReleaseEvent(_mouse_event(QEvent.MouseButtonRelease, canvas, 70, 75))
    assert canvas.shapes[-1].shape_type == Shape.POINT
    assert canvas.shapes[-1].label == 'pt_cls'
    assert w.label_list.count() == 2

    # Save and reload via COCOReader to confirm native types and default point visibility 2
    assert w.save_file()
    reader = COCOReader(str(target), str(img))
    assert reader.shape_types == ['polygon', 'point']
    assert reader.point_visibilities == [None, 2]
    assert [s[0] for s in reader.shapes] == ['poly_cls', 'pt_cls']

    # Rectangle draft lockout in beginner mode (including saving mid-draft)
    w.actions.create.trigger()
    canvas.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, canvas, 15, 15))
    draft_beg = canvas.current
    assert draft_beg is not None and draft_beg.shape_type == Shape.RECT
    assert not w.actions.create.isEnabled()
    assert not w.actions.createMode.isEnabled()
    assert not w.actions.createPolygon.isEnabled()
    assert not w.actions.createPoint.isEnabled()
    w.set_dirty()
    assert w.save_file()
    assert canvas.current is draft_beg
    assert not w.actions.create.isEnabled()
    assert not w.actions.createMode.isEnabled()
    assert not w.actions.createPolygon.isEnabled()
    assert not w.actions.createPoint.isEnabled()
    canvas.keyPressEvent(_key_event(Qt.Key_Escape))
    assert canvas.current is None
    assert w.actions.create.isEnabled()
    assert w.actions.createMode.isEnabled()
    assert w.actions.createPolygon.isEnabled()
    assert w.actions.createPoint.isEnabled()

    # Switching beginner -> advanced mode mid-draft cancels draft and enables all 4 creation actions
    w.actions.createPolygon.trigger()
    canvas.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, canvas, 15, 15))
    assert canvas.current is not None
    w.toggle_advanced_mode(True)
    assert canvas.current is None
    assert w.actions.create.isEnabled()
    assert w.actions.createMode.isEnabled()
    assert w.actions.createPolygon.isEnabled()
    assert w.actions.createPoint.isEnabled()

    # Rectangle draft lockout in advanced mode (including saving mid-draft)
    w.actions.createMode.trigger()
    canvas.mousePressEvent(_mouse_event(QEvent.MouseButtonPress, canvas, 20, 20))
    draft_adv = canvas.current
    assert draft_adv is not None and draft_adv.shape_type == Shape.RECT
    assert not w.actions.create.isEnabled()
    assert not w.actions.createMode.isEnabled()
    assert not w.actions.createPolygon.isEnabled()
    assert not w.actions.createPoint.isEnabled()
    w.set_dirty()
    assert w.save_file()
    assert canvas.current is draft_adv
    assert not w.actions.create.isEnabled()
    assert not w.actions.createMode.isEnabled()
    assert not w.actions.createPolygon.isEnabled()
    assert not w.actions.createPoint.isEnabled()
    canvas.keyPressEvent(_key_event(Qt.Key_Escape))
    assert canvas.current is None
    assert w.actions.create.isEnabled()
    assert w.actions.createMode.isEnabled()
    assert w.actions.createPolygon.isEnabled()
    assert w.actions.createPoint.isEnabled()
