import json
import os
import string
import subprocess
from copy import deepcopy
from types import SimpleNamespace

import pytest
from PyQt5.QtCore import QEvent, QPointF, Qt
from PyQt5.QtGui import QImage, QKeyEvent, QMouseEvent, QPainter
from PyQt5.QtWidgets import QFileDialog, QMessageBox

import labelImg as labelimg
from libs import coco_io
from libs.coco_io import dataset_relative_name
from libs.constants import FORMAT_COCO, FORMAT_CREATEML, FORMAT_PASCALVOC, FORMAT_YOLO
from libs.inference.types import Detection
from libs.labelFile import LabelFile, LabelFileFormat
from libs.yolo_io import YoloReader
from test_save_integrity import _make_images, _select, _voc_file, dataset, open_session, qt_app
from test_sidecar_priority import _confirm, _dir_picker, _no_prompt, _open_picker


BASE_PAIRS = [(10, 7), (90, 8), (11, 7), (12, 7), (13, 7), (14, 7), (101, 7)]
SPATIAL_KEYS = {'segmentation', 'keypoints', 'num_keypoints', 'score'}


def _write(path, value):
    path.write_text(json.dumps(value, separators=(',', ':'), ensure_ascii=False), encoding='utf-8')


def _read(path):
    return json.loads(path.read_bytes())


def _structural(value):
    # A separate oracle for ordered arrays, unordered object keys, and JSON scalar types.
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _pairs(data):
    return [(row.get('id'), row.get('image_id')) for row in data['annotations']]


def _bbox(window, shape):
    x1, y1, x2, y2 = LabelFile.convert_points_to_bnd_box([(p.x(), p.y()) for p in shape.points])
    return [x1, y1, x2 - x1, y2 - y1]


def _fresh(annotation_id, image_id, category_id, bbox):
    return dict(id=annotation_id, image_id=image_id, category_id=category_id,
                bbox=bbox, area=bbox[2] * bbox[3], iscrowd=0)


def _expected_patch(row, bbox):
    patched = {key: value for key, value in row.items() if key not in SPATIAL_KEYS}
    patched.update(bbox=bbox, area=bbox[2] * bbox[3], iscrowd=0)
    return patched


def _assert_output(case, path, expected, pairs, counts):
    actual = _read(path)
    assert _pairs(actual) == pairs
    assert _structural(actual) == _structural(expected)
    assert case.results[-1].records_written == counts


@pytest.fixture
def corpus(dataset, open_session, monkeypatch):
    root, output = dataset

    def make(*, names=('a.png', 'b.png'), change=None):
        first, second = _make_images(root, *names)
        target = output / 'annotations.json'
        data = {
            'info': {'description': '보존', 'schema': [1, True, 1.0]},
            'images': [
                {'id': 7, 'file_name': dataset_relative_name(first, target), 'width': 16, 'height': 16,
                 'license': 3, 'coco_url': 'https://example.invalid/a', 'date_captured': '2020-01-02'},
                {'id': 8, 'file_name': dataset_relative_name(second, target), 'width': 16, 'height': 16},
            ],
            'categories': [{'id': 1, 'name': 'person', 'aliases': ['사람'], 'custom': {'priority': 1}},
                           {'id': 2, 'name': 'vehicle'}, {'id': 3, 'name': 42}],
            'annotations': [
                {'id': 10, 'image_id': 7, 'category_id': 1, 'bbox': [-0.25, 1.25, 8.5, 6.75],
                 'segmentation': [[0, 2, 7, 2, 7, 8]], 'keypoints': [2, 4, 2], 'num_keypoints': 1,
                 'area': 23.5, 'score': 0.9, 'attributes': {'reviewed': True, 'values': [1, 1.0]}},
                {'id': 90, 'image_id': 8, 'category_id': 2, 'bbox': [3, 4, 6, 6], 'extra': 'image b'},
                {'id': 11, 'image_id': 7, 'category_id': 1, 'bbox': [9, 9, 5, 5], 'iscrowd': 1,
                 'segmentation': {'size': [16, 16], 'counts': [5, 10, 241]}, 'extra': 'locked'},
                {'id': 12, 'image_id': 7, 'category_id': 1, 'segmentation': [[1, 1, 2, 2, 3, 3]], 'area': 2},
                {'id': 13, 'image_id': 7, 'category_id': 4, 'bbox': [0, 2, 3, 4]},
                {'id': 14, 'image_id': 7, 'category_id': 3, 'bbox': [0, 3, 4, 4]},
                {'id': 101, 'image_id': 7, 'category_id': 1, 'bbox': [-0.25, 1.25, 8.5, 6.75],
                 'score': 0.42, 'attributes': {'distinct': True}},
            ],
        }
        if change is not None:
            change(data)
        _write(target, data)
        session = open_session(root, output, format_=FORMAT_COCO)
        window = session.window
        window.label_hist = ['person', 'predefined']
        writes = []
        save_coco = LabelFile.save_coco_format

        def observe_write(label_file, *args, **kwargs):
            result = save_coco(label_file, *args, **kwargs)
            writes.append(result)
            return result

        monkeypatch.setattr(LabelFile, 'save_coco_format', observe_write)
        return SimpleNamespace(window=window, errors=session.errors, target=target, data=data,
                               first=first, second=second, output=output, results=writes)

    return make


def _ordinary(window):
    return [shape for shape in window.canvas.shapes if not shape.coco_crowd]


def _crowd(window):
    return next(shape for shape in window.canvas.shapes if shape.coco_crowd)


def _save_picker(monkeypatch, target):
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *args: (str(target), ''))


def _cursor_event(canvas, x, y, buttons=Qt.NoButton):
    position = (QPointF(x, y) + canvas.offset_to_center()) * canvas.scale
    return QMouseEvent(QEvent.MouseMove, position, Qt.NoButton, buttons, Qt.NoModifier)


def _draw(window, label):
    window.use_default_label_checkbox.setChecked(True)
    window.default_label = label
    canvas = window.canvas
    canvas.set_editing(False)
    canvas.handle_drawing(QPointF(3, 4))
    canvas.line[1] = QPointF(7, 8)
    canvas.handle_drawing(QPointF(7, 8))
    return canvas.shapes[-1]


def _fresh_dataset(case, target, labels, *, predefined=False):
    categories = [{'id': 1, 'name': 'person', 'supercategory': ''}]
    if predefined:
        categories.append({'id': 2, 'name': 'predefined', 'supercategory': ''})
    return {
        'images': [dict(id=1, file_name=dataset_relative_name(case.first, target), width=16, height=16)],
        'annotations': [_fresh(i, 1, 1, box) for i, box in enumerate(labels, 1)],
        'categories': categories,
    }


@pytest.mark.parametrize('load_via', ['automatic', 'import'])
def test_corpus_no_edit_and_repeat_save(corpus, monkeypatch, load_via):
    c = corpus()
    w = c.window
    if load_via == 'import':
        _open_picker(monkeypatch, c.target)
        assert w.import_coco_dialog()
    else:
        w.set_format(FORMAT_PASCALVOC)
        _select(w, c.first)
        assert w.label_file_format == LabelFileFormat.COCO
    assert len(_ordinary(w)) == 2 and w.label_list.count() == 3
    assert _crowd(w).label == 'person' and '3 COCO annotations' in w.statusBar().currentMessage()
    assert c.target.read_bytes() != json.dumps(c.data, indent=2, ensure_ascii=False).encode()
    ordinary = _ordinary(w)[0]
    w.shapes_to_items[ordinary].setCheckState(Qt.Unchecked)
    w.canvas.select_shape(ordinary)
    ordinary.difficult = True
    _no_prompt(w, monkeypatch)
    w.set_clean()
    for _ in range(2):
        assert w.save_file()
        _assert_output(c, c.target, c.data, BASE_PAIRS, (2, 7, 3))
    assert not c.errors and 'segmentation/keypoint' not in w.statusBar().currentMessage()


@pytest.mark.parametrize('scenario', ['move-relabel', 'delete-copy-draw', 'delete-both', 'duplicate-id',
                                      'missing-id', 'global-id', 'new-category', 'orphan'])
def test_corpus_key_conservation(corpus, monkeypatch, scenario):
    def change(data):
        if scenario == 'duplicate-id':
            data['annotations'][-1]['id'] = 10
        elif scenario == 'missing-id':
            del data['annotations'][-1]['id']
        elif scenario == 'global-id':
            data['annotations'][1]['id'] = 120
        elif scenario == 'orphan':
            data['annotations'].append(dict(id=110, image_id=9, category_id=4, bbox=[2, 3, 4, 5]))

    c = corpus(change=change)
    w = c.window
    first, last = _ordinary(w)
    crowd = _crowd(w)
    expected = deepcopy(c.data)
    rows = expected['annotations']
    counts = (2, 7, 3)
    _no_prompt(w, monkeypatch)
    if scenario == 'move-relabel':
        w.canvas.select_shape(first)
        w.canvas.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Right, Qt.NoModifier))
        w.shapes_to_items[last].setText('vehicle')
        rows[0] = _expected_patch(rows[0], _bbox(w, first))
        rows[-1]['category_id'] = 2
    elif scenario in ('delete-copy-draw', 'global-id'):
        w.canvas.select_shape(last)
        w.delete_selected_shape()
        w.canvas.select_shape(first)
        w.set_clean()
        w.copy_selected_shape()
        assert not w.dirty
        clone = w.canvas.shapes[-1]
        drawn = _draw(w, 'person')
        rows.pop()
        next_id = 121 if scenario == 'global-id' else 102
        rows.extend([_fresh(next_id, 7, 1, _bbox(w, clone)), _fresh(next_id + 1, 7, 1, _bbox(w, drawn))])
        counts = (2, 8, 3)
    elif scenario == 'delete-both':
        for shape in (first, last):
            w.canvas.select_shape(shape)
            w.delete_selected_shape()
        rows[:] = rows[1:-1]
        counts = (2, 5, 3)
    elif scenario == 'duplicate-id':
        w.canvas.select_shape(first)
        w.delete_selected_shape()
        rows.pop(0)
        counts = (2, 6, 3)
    elif scenario == 'new-category':
        drawn = _draw(w, '새 라벨')
        expected['categories'].append(dict(id=5, name='새 라벨', supercategory=''))
        rows.append(_fresh(102, 7, 5, _bbox(w, drawn)))
        counts = (2, 8, 4)
    elif scenario == 'orphan':
        [new] = _make_images(c.first.parent, 'c.png')
        assert w.load_file(str(new))
        drawn = _draw(w, 'person')
        expected['images'].append(dict(id=10, file_name=dataset_relative_name(new, c.target), width=16, height=16))
        expected['categories'].append(dict(id=5, name='predefined', supercategory=''))
        rows.append(_fresh(111, 10, 1, _bbox(w, drawn)))
        counts = (3, 9, 4)

    assert w.save_file()
    _assert_output(c, c.target, expected, _pairs(expected), counts)
    if scenario == 'move-relabel':
        assert '1 edited boxes lost their segmentation/keypoint data' in w.statusBar().currentMessage()
    if scenario == 'delete-both':
        assert w._coco_context.records[crowd].ordinal == 0
    assert w.save_file()
    _assert_output(c, c.target, expected, _pairs(expected), counts)
    assert 'segmentation/keypoint' not in w.statusBar().currentMessage()


def test_corpus_relative_names_with_shared_basename(corpus, monkeypatch):
    c = corpus(names=('train/0001.png', 'val/0001.png'))
    w = c.window
    expected = deepcopy(c.data)
    _no_prompt(w, monkeypatch)
    points = []
    for index, image in enumerate((c.first, c.second)):
        _select(w, image)
        shape = _ordinary(w)[0]
        w.canvas.select_shape(shape)
        w.canvas.move_one_pixel('Right')
        points.append([(p.x(), p.y()) for p in shape.points])
        expected['annotations'][index] = _expected_patch(expected['annotations'][index], _bbox(w, shape))
        assert w.save_file()
        _assert_output(c, c.target, expected, BASE_PAIRS, (2, 7, 3))
    for image, edited_points in zip((c.first, c.second), points):
        _select(w, image)
        expected_bbox = LabelFile.convert_points_to_bnd_box(edited_points)
        actual_bbox = _bbox(w, _ordinary(w)[0])
        assert actual_bbox == [expected_bbox[0], expected_bbox[1],
                               expected_bbox[2] - expected_bbox[0], expected_bbox[3] - expected_bbox[1]]


@pytest.mark.parametrize('route', ['save-dir', 'autosave', 'import-absent', 'export-empty', 'format-toggle', 'verify'])
def test_unbound_destination_omits_displayed_crowd(corpus, monkeypatch, route):
    changes_save_dir = route not in ('import-absent', 'export-empty')

    def keep_boxes_in_bounds(data):
        # Store the same visible bounds without snapping the two boxes on load.
        for annotation in data['annotations']:
            if annotation['id'] in (10, 101):
                annotation['bbox'] = [0, 1.25, 8.25, 6.75]

    # D-SB1 discards dirty annotations when Change Save Dir is answered No.
    c = corpus(change=keep_boxes_in_bounds) if changes_save_dir else corpus()
    w = c.window
    if changes_save_dir:
        assert not w.dirty
    original = c.target.read_bytes()
    target = c.output.parent / 'other-labels' / 'annotations.json'
    target.parent.mkdir()
    bounds = [_bbox(w, shape) for shape in _ordinary(w)]
    crowd = _crowd(w)
    item = w.shapes_to_items[crowd]
    w.label_list.setCurrentItem(item)
    item.setCheckState(Qt.Unchecked)
    backup = w._coco_context
    _no_prompt(w, monkeypatch)
    expected = _fresh_dataset(c, target, bounds, predefined=route != 'export-empty')
    if route == 'import-absent':
        _write(target, {'images': [], 'annotations': [], 'categories': []})
        _open_picker(monkeypatch, target)
        assert w.import_coco_dialog()
    elif changes_save_dir:
        assert not w.dirty and not w.canvas.visible[crowd]
        _dir_picker(monkeypatch, target.parent)
        prompted_in = []
        with monkeypatch.context() as prompt_patch:
            prompt_patch.setattr(w, 'discard_changes_dialog',
                                 lambda: prompted_in.append(w.default_save_dir) or QMessageBox.No)
            assert w.change_save_dir_dialog()
        assert prompted_in == []
    assert w._coco_context is backup and w.shapes_to_items[crowd] is item
    if route == 'export-empty':
        w.label_hist = ['person']
        _save_picker(monkeypatch, target)
        assert w.export_coco_dialog()
    elif route == 'autosave':
        w.auto_saving.setChecked(True)
        w.set_dirty()
        w.open_next_image()
        assert w.file_path == str(c.second)
    elif route == 'verify':
        assert w.label_file is None
        assert w.verify_image()
        assert len(c.results) == 1 and w.canvas.verified
        assert 'COCO stores no verified/difficult flag' in w.statusBar().currentMessage()
    else:
        if route == 'format-toggle':
            w.set_format(FORMAT_CREATEML)
            w.set_format(FORMAT_COCO)
            assert w._coco_context is backup
        assert w.save_file()
    assert c.target.read_bytes() == original
    assert crowd not in w.canvas.shapes and crowd not in w.shapes_to_items and item not in w.items_to_shapes
    assert crowd not in w.canvas.visible and w.canvas.selected_shape is not crowd and w.canvas.h_shape is not crowd
    assert f'1 crowd annotations from {c.target} were not written to {target}' in w.statusBar().currentMessage()
    counts = (1, 2, 1 if route == 'export-empty' else 2)
    _assert_output(c, target, expected, [(1, 1), (2, 1)], counts)
    if route == 'autosave':
        _select(w, c.first)
    assert w.save_file()
    _assert_output(c, target, expected, [(1, 1), (2, 1)], counts)


def test_reader_only_basename_fallback_appends_without_touching_source(corpus, monkeypatch):
    c = corpus(change=lambda data: data['images'][0].update(file_name='other-root/a.png'))
    w = c.window
    assert w._coco_context is None and len(_ordinary(w)) == 2 and _crowd(w)
    _no_prompt(w, monkeypatch)
    expected = deepcopy(c.data)
    expected['images'].append(dict(id=9, file_name=dataset_relative_name(c.first, c.target), width=16, height=16))
    expected['categories'].append(dict(id=5, name='predefined', supercategory=''))
    for i, shape in enumerate(_ordinary(w), 102):
        expected['annotations'].append(_fresh(i, 9, 1, _bbox(w, shape)))
    assert w.save_file()
    _assert_output(c, c.target, expected, BASE_PAIRS + [(102, 9), (103, 9)], (3, 9, 4))
    assert f'from {c.target} were not written to {c.target}' in w.statusBar().currentMessage()


def test_save_as_same_coco_entry_keeps_bound_row_identities(corpus, monkeypatch):
    c = corpus()
    w = c.window
    assert w.coco_dataset_target() == str(c.target) and w._coco_context.entry.id == 7
    _save_picker(monkeypatch, c.target)
    calls = _confirm(monkeypatch, w, True)
    expected = deepcopy(c.data)
    expected['annotations'][0]['category_id'] = 2
    w.shapes_to_items[_ordinary(w)[0]].setText('vehicle')
    assert w.dirty
    assert w.save_file_as()
    _assert_output(c, c.target, expected, BASE_PAIRS, (2, 7, 3))
    assert w.coco_dataset_path == str(c.target) and not w.dirty and not calls
    assert w.save_file()
    _assert_output(c, c.target, expected, BASE_PAIRS, (2, 7, 3))
    assert not calls


def test_export_confirms_existing_destination(corpus, monkeypatch):
    c = corpus()
    w = c.window
    _open_picker(monkeypatch, c.target)
    assert w.import_coco_dialog()
    target = c.output / 'other.json'
    destination = deepcopy(c.data)
    destination['annotations'][2]['extra'] = 'destination crowd'
    _write(target, destination)
    original = target.read_bytes()
    source = c.target.read_bytes()
    _save_picker(monkeypatch, target)
    messages = []
    buttons = []

    def dialog_action(dialog):
        messages.append(dialog.text())
        button = (next(b for b in dialog.buttons() if b.text() == 'Overwrite')
                  if buttons else dialog.button(QMessageBox.Cancel))
        buttons.append(button)
        return 0

    monkeypatch.setattr(QMessageBox, 'exec_', dialog_action)
    monkeypatch.setattr(QMessageBox, 'clickedButton', lambda _: buttons[-1])
    w.set_dirty()
    assert w.export_coco_dialog() is False
    assert target.read_bytes() == original and w.dirty and not c.results
    assert w.coco_dataset_path == str(c.target) and _crowd(w)
    assert str(target) in messages[-1] and str(c.first) in messages[-1]
    assert 'This replaces the image entry’s editable rows and retains its protected rows.' in messages[-1]
    boxes = [_bbox(w, shape) for shape in _ordinary(w)]
    expected = deepcopy(destination)
    expected['annotations'] = expected['annotations'][1:-1] + [_fresh(i, 7, 1, bb) for i, bb in enumerate(boxes, 102)]
    expected['categories'].append(dict(id=5, name='predefined', supercategory=''))
    assert w.export_coco_dialog()
    assert c.target.read_bytes() == source and not any(shape.coco_crowd for shape in w.canvas.shapes)
    _assert_output(c, target, expected, [(90, 8), (11, 7), (12, 7), (13, 7), (14, 7), (102, 7), (103, 7)], (2, 7, 4))
    _no_prompt(w, monkeypatch)
    assert w.save_file()
    _assert_output(c, target, expected, _pairs(expected), (2, 7, 4))


@pytest.mark.parametrize('operation', ['subpixel', 'slight-drag', 'vertex', 'move-here', 'copy-here',
                                       'accepted', 'round-trip', 'score-only'])
def test_canvas_geometry_operations(corpus, monkeypatch, operation):
    def integer_bbox(data):
        if operation == 'subpixel':
            data['annotations'][0]['bbox'] = [2, 2, 6, 6]
        if operation == 'slight-drag':
            data['annotations'][0]['bbox'] = [0, 2, 8, 6]
        if operation == 'round-trip':
            data['annotations'][0]['bbox'] = [0.1, 2.3, 7.4, 5.8]

    c = corpus(change=integer_bbox)
    w, canvas = c.window, c.window.canvas
    first, last = _ordinary(w)
    expected = deepcopy(c.data)
    rows = expected['annotations']
    _no_prompt(w, monkeypatch)
    canvas.scale = 10
    monkeypatch.setattr(canvas, 'offset_to_center', QPointF)
    canvas.select_shape(first)
    if operation == 'subpixel':
        canvas.prev_point = QPointF(4, 4)
        canvas.calculate_offsets(first, canvas.prev_point)
        assert canvas.bounded_move_shape(first, QPointF(4.1, 4))
        assert w._shape_bounds(first)[0] == pytest.approx(2.1)
        assert _bbox(w, first) == rows[0]['bbox']
    elif operation == 'slight-drag':
        before = _bbox(w, first)
        canvas.h_shape, canvas.h_vertex = first, 0
        canvas.mouseMoveEvent(_cursor_event(canvas, 1, 2, Qt.LeftButton))
        assert w._shape_bounds(first)[0] == 1 and _bbox(w, first) == before
    elif operation == 'vertex':
        canvas.h_shape, canvas.h_vertex = first, 2
        canvas.mouseMoveEvent(_cursor_event(canvas, 12, 10, Qt.LeftButton))
        assert _bbox(w, first) == [1, 1, 11, 9]
    elif operation in ('move-here', 'copy-here'):
        canvas.prev_point = QPointF(4, 4)
        canvas.calculate_offsets(first, canvas.prev_point)
        canvas.mouseMoveEvent(_cursor_event(canvas, 4, 4, Qt.RightButton))
        canvas.mouseMoveEvent(_cursor_event(canvas, 6, 6, Qt.RightButton))
        if operation == 'move-here':
            w.move_shape()
            assert canvas.selected_shape is first
        else:
            w.copy_shape()
            assert canvas.selected_shape is not first
            rows.append(_fresh(102, 7, 1, _bbox(w, canvas.selected_shape)))
    elif operation == 'accepted':
        w.assist._detections = [Detection('person', (2, 4, 8, 10), 1.0)]
        w.assist._sync_suggestions()
        assert w.save_file()
        _assert_output(c, c.target, expected, BASE_PAIRS, (2, 7, 3))
        assert w.assist.accept_all() == 1
        rows.append(_fresh(102, 7, 1, [2, 4, 6, 6]))
    elif operation == 'round-trip':
        canvas.move_one_pixel('Right')
        canvas.move_one_pixel('Left')
        canvas.move_one_pixel('Down')
        canvas.move_one_pixel('Up')
    elif operation == 'score-only':
        canvas.select_shape(last)
        canvas.move_one_pixel('Right')
        rows[-1] = _expected_patch(rows[-1], _bbox(w, last))

    loses_data = operation in ('subpixel', 'slight-drag', 'vertex', 'move-here')
    if loses_data:
        rows[0] = _expected_patch(rows[0], _bbox(w, first))
    assert w.save_file()
    _assert_output(c, c.target, expected, _pairs(expected), (2, len(rows), 3))
    assert ('1 edited boxes lost their segmentation/keypoint data' in w.statusBar().currentMessage()) == loses_data
    assert w.save_file()
    _assert_output(c, c.target, expected, _pairs(expected), (2, len(rows), 3))
    assert 'segmentation/keypoint' not in w.statusBar().currentMessage()


@pytest.mark.parametrize('format_', [FORMAT_PASCALVOC, FORMAT_YOLO, FORMAT_CREATEML])
def test_crowd_lock_and_sidecar_save(corpus, monkeypatch, format_):
    c = corpus()
    w, canvas = c.window, c.window.canvas
    crowd = _crowd(w)
    item = w.shapes_to_items[crowd]
    original = c.target.read_bytes()
    assert item.text() == 'person' and 'Read-only' in item.toolTip()
    image = QImage(16, 16, QImage.Format_RGB32)
    painter = QPainter(image)
    try:
        with monkeypatch.context() as paint:
            paint.setattr(crowd, 'draw_vertex', lambda *args: pytest.fail('Crowd vertex painted'))
            crowd.paint(painter)
            style = painter.pen().style()
    finally:
        painter.end()
    assert style == Qt.DashLine

    w.set_clean()
    canvas.scale = 10
    canvas.epsilon = 1
    canvas.mouseMoveEvent(_cursor_event(canvas, 12, 12))
    assert canvas.h_shape is not crowd
    assert canvas.select_shape_point(QPointF(12, 12)) is None
    w.label_list.setCurrentItem(item)
    assert canvas.selected_shape is crowd
    assert not any(action.isEnabled() for action in (w.actions.edit, w.actions.copy, w.actions.delete))
    before = w._shape_bounds(crowd)
    canvas.prev_point = QPointF(12, 12)
    canvas.calculate_offsets(crowd, canvas.prev_point)
    canvas.mouseMoveEvent(_cursor_event(canvas, 13, 13, Qt.LeftButton))
    canvas.mouseMoveEvent(_cursor_event(canvas, 13, 13, Qt.RightButton))
    assert canvas.selected_shape_copy is None
    assert not canvas.bounded_move_shape(crowd, QPointF(13, 13))
    canvas.h_shape, canvas.h_vertex = crowd, 0
    canvas.bounded_move_vertex(QPointF(11, 11))
    canvas.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Left, Qt.NoModifier))
    canvas.selected_shape_copy = _ordinary(w)[0].copy()
    w.move_shape()
    w.copy_shape()
    w.copy_selected_shape()
    w.delete_selected_shape()
    monkeypatch.setattr(w.label_dialog, 'pop_up', lambda *args: pytest.fail('Crowd relabel dialog'))
    w.edit_label()
    item.setText('changed')
    assert crowd.label == item.text() == 'person'
    assert w._shape_bounds(crowd) == before and not w.dirty
    assert canvas.shapes[1] is crowd and len(canvas.shapes) == 3
    item.setCheckState(Qt.Unchecked)
    assert not canvas.isVisible(crowd)
    item.setCheckState(Qt.Checked)
    assert canvas.isVisible(crowd)

    w.set_format(format_)
    assert w.save_file()
    sidecar = c.output / (c.first.stem + LabelFile.suffix)
    if format_ == FORMAT_YOLO:
        shapes = YoloReader(str(sidecar), w.image).get_shapes()
        assert len(shapes) == 3
        assert any(points[0] == (9, 9) for _, points, *_ in shapes)
    elif format_ == FORMAT_CREATEML:
        annotations = _read(sidecar)[0]['annotations']
        assert len(annotations) == 3 and any(row['coordinates']['x'] == 11.5 for row in annotations)
    else:
        assert sidecar.read_bytes().count(b'<object>') == 3
        assert b'<xmin>9</xmin>' in sidecar.read_bytes()
    assert crowd.coco_crowd and canvas.selected_shape is crowd and c.target.read_bytes() == original
    assert not canvas.bounded_move_shape(crowd, QPointF(13, 13))


def test_protected_rows_survive_when_crowd_is_absent_from_canvas(corpus, monkeypatch):
    c = corpus()
    w = c.window
    crowd = _crowd(w)
    w.canvas.shapes.remove(crowd)
    w.remove_label(crowd)
    _no_prompt(w, monkeypatch)
    assert w.save_file()
    _assert_output(c, c.target, c.data, BASE_PAIRS, (2, 7, 3))


@pytest.mark.parametrize('source', ['broken', 'mixed', 'protected-only'])
def test_copy_previous_coco_protects_both_entries(corpus, monkeypatch, source):
    def change(data):
        data['annotations'][3]['iscrowd'] = '0'
        data['annotations'].append(dict(id=150, image_id=8, category_id=2, bbox=[9, 9, 4, 4], iscrowd=True))
        if source == 'protected-only':
            data['annotations'][0]['iscrowd'] = 1
            data['annotations'][-2]['iscrowd'] = 1

    c = corpus(change=change)
    w = c.window
    _select(w, c.second)
    before = (tuple(w.canvas.shapes), w._coco_context, w._annotation_provenance, w.dirty)
    original = c.target.read_bytes()
    saves = []
    save = w.save_file

    def observed_save():
        saves.append(tuple(w.canvas.shapes))
        assert w._coco_context is None and w._annotation_provenance is None and w.dirty
        assert [shape.label for shape in saves[-1]] == ['person', 'person']
        assert all(not shape.coco_crowd for shape in saves[-1])
        assert '2 crowd annotations' in w.statusBar().currentMessage()
        return save()

    monkeypatch.setattr(w, 'save_file', observed_save)
    if source == 'broken':
        c.target.write_bytes(b'{"images":null}')
        assert w.copy_previous_bounding_boxes() is False
        assert c.target.read_bytes() == b'{"images":null}' and c.errors
    elif source == 'protected-only':
        assert w.copy_previous_bounding_boxes() is False
        assert 'no editable COCO boxes' in w.statusBar().currentMessage()
        assert c.target.read_bytes() == original
    else:
        calls = _confirm(monkeypatch, w, True)
        assert w.copy_previous_bounding_boxes()
        assert calls == [(str(c.target), '')] and len(saves) == 1
        assert '2 crowd annotations' in w.statusBar().currentMessage()
        expected = deepcopy(c.data)
        expected['annotations'].pop(1)
        expected['annotations'].extend(_fresh(i, 8, 1, _bbox(w, shape))
                                       for i, shape in enumerate(saves[0], 151))
        expected['categories'].append(dict(id=5, name='predefined', supercategory=''))
        _assert_output(c, c.target, expected, BASE_PAIRS[:1] + BASE_PAIRS[2:] + [(150, 8), (151, 8), (152, 8)],
                       (2, 9, 4))
        return
    assert not saves and (tuple(w.canvas.shapes), w._coco_context, w._annotation_provenance, w.dirty) == before


@pytest.mark.parametrize('format_', [FORMAT_PASCALVOC, FORMAT_YOLO, FORMAT_CREATEML])
def test_copy_previous_sidecar_clears_coco_context(corpus, monkeypatch, format_):
    c = corpus()
    w = c.window
    _select(w, c.second)
    original = c.target.read_bytes()
    assert w._coco_context is not None
    if format_ == FORMAT_PASCALVOC:
        _voc_file(c.output / 'a.xml', c.first, label='person')
    elif format_ == FORMAT_YOLO:
        (c.output / 'classes.txt').write_text('person\n', encoding='utf-8')
        (c.output / 'a.txt').write_text('0 0.5 0.5 0.5 0.5\n', encoding='utf-8')
    else:
        _write(c.output / 'a.json', [{'image': 'a.png', 'annotations': [
            {'label': 'person', 'coordinates': {'x': 8, 'y': 8, 'width': 6, 'height': 6}}]}])
    observations = []

    def observed_save():
        observations.append((w._coco_context, w._annotation_provenance, w.dirty))
        return True

    monkeypatch.setattr(w, 'save_file', observed_save)
    assert w.copy_previous_bounding_boxes()
    assert observations == [(None, None, True)]
    assert [shape.label for shape in w.canvas.shapes] == ['person']
    assert c.target.read_bytes() == original


def test_string_image_identity_keeps_single_existing_row(corpus, monkeypatch):
    def change(data):
        data['images'][0]['id'] = '7'
        for row in data['annotations']:
            if row['image_id'] == 7:
                row['image_id'] = '7'

    c = corpus(change=change)
    w = c.window
    _no_prompt(w, monkeypatch)
    assert len(_ordinary(w)) == 2 and w._coco_context.entry.id == '7'
    assert w.save_file()
    _assert_output(c, c.target, c.data, _pairs(c.data), (2, 7, 3))


@pytest.mark.parametrize('change', ['annotation', 'category', 'number-type', 'boolean-type',
                                   'entry-removed', 'dataset-removed', 'ambiguous-name', 'ambiguous-id'])
def test_stale_entry_refuses_autosave_and_manual_save(corpus, monkeypatch, change):
    c = corpus()
    w = c.window
    old_context, old_provenance = w._coco_context, w._annotation_provenance
    external = deepcopy(c.data)
    if change == 'annotation':
        external['annotations'][0]['score'] = 0.8
    elif change == 'category':
        external['categories'][0]['custom']['priority'] = 2
    elif change == 'number-type':
        external['categories'][0]['custom']['priority'] = 1.0
    elif change == 'boolean-type':
        external['annotations'][0]['attributes']['reviewed'] = 1
    elif change == 'entry-removed':
        external['images'].pop(0)
    elif change == 'ambiguous-name':
        external['images'].append(dict(external['images'][0], id=99))
    elif change == 'ambiguous-id':
        external['images'].append(dict(external['images'][0], file_name='other.png'))
    if change == 'dataset-removed':
        c.target.unlink()
        original = None
    else:
        _write(c.target, external)
        original = c.target.read_bytes()
    _no_prompt(w, monkeypatch)
    w.set_dirty()
    w.auto_saving.setChecked(True)
    assert w.open_next_image() is False and w.file_path == str(c.first) and not c.errors
    assert 'The COCO entry changed after it was loaded.' in w.statusBar().currentMessage()
    assert w.save_file() is False
    assert 'Export COCO…' in c.errors[-1][1] and 'reload the image and discard edits' in c.errors[-1][1]
    assert (c.target.read_bytes() if c.target.exists() else None) == original
    assert len(c.results) == 0 and w.dirty and len(w.canvas.shapes) == 3
    assert w._coco_context is old_context and w._annotation_provenance is old_provenance


def test_foreign_open_confirmation_keeps_bound_row_identities(corpus, monkeypatch):
    c = corpus()
    w = c.window
    target = c.output / 'foreign.json'
    _write(target, c.data)
    _open_picker(monkeypatch, target)
    assert w.open_annotation_dialog()
    assert w._annotation_provenance.kind == 'FOREIGN'
    w.set_dirty()
    calls = _confirm(monkeypatch, w, True)
    assert w.save_file() and calls == [(str(target), '')]
    _assert_output(c, target, c.data, BASE_PAIRS, (2, 7, 3))


def test_foreign_open_coco_save_cancel_preserves_editing_state(corpus, monkeypatch):
    c = corpus()
    w = c.window
    target = c.output / 'foreign.json'
    _write(target, c.data)
    _open_picker(monkeypatch, target)
    assert w.open_annotation_dialog()
    context, provenance, pin = w._coco_context, w._annotation_provenance, w.coco_dataset_path
    assert context.entry.id == 7 and provenance.kind == 'FOREIGN' and pin == str(target)
    original = target.read_bytes()
    edited = _ordinary(w)[0]
    w.canvas.select_shape(edited)
    w.shapes_to_items[edited].setText('vehicle')
    assert w.dirty
    shapes = tuple(w.canvas.shapes)
    contents = [(shape.label, [(p.x(), p.y()) for p in shape.points]) for shape in shapes]
    calls = _confirm(monkeypatch, w, False)

    assert w.save_file() is False
    assert calls == [(str(target), '')]
    assert target.read_bytes() == original and not c.results
    assert tuple(w.canvas.shapes) == shapes and w.canvas.selected_shape is edited
    assert [(shape.label, [(p.x(), p.y()) for p in shape.points]) for shape in shapes] == contents
    assert w._coco_context is context and w._annotation_provenance is provenance
    assert w.coco_dataset_path == pin and w.dirty


def test_fresh_merge_read_leaves_guard_cache_untouched(corpus, monkeypatch):
    c = corpus()
    w = c.window
    external = deepcopy(c.data)
    other = external['annotations'].pop(1)
    external['annotations'].insert(0, dict(other, id=93, extra='new other row'))
    external['annotations'].append(other)
    external['images'][1]['width'] = 117
    _write(c.target, external)
    fresh_reads = []
    load = coco_io.load_coco_dataset

    def fresh_load(path):
        cached = w._coco_inspection[1]
        data = load(path)
        fresh_reads.append((cached, data, deepcopy(cached)))
        assert data is not cached and data == cached
        return data

    monkeypatch.setattr(coco_io, 'load_coco_dataset', fresh_load)
    _no_prompt(w, monkeypatch)
    edited = _ordinary(w)[0]
    w.shapes_to_items[edited].setText('vehicle')
    assert w.save_file()
    assert len(fresh_reads) == 1
    cached, data, snapshot = fresh_reads[0]
    assert cached == snapshot and data != cached
    external['annotations'][1]['category_id'] = 2
    _assert_output(c, c.target, external, _pairs(external), (2, 8, 3))


@pytest.mark.parametrize('stage', ['read', 'serialization'])
def test_destination_change_during_writer_preparation_aborts(corpus, monkeypatch, stage):
    c = corpus()
    w = c.window
    external = deepcopy(c.data)
    external['images'][1]['width'] = 117
    body = json.dumps(external).encode()
    if stage == 'read':
        load = coco_io.load_coco_dataset

        def race(path):
            data = load(path)
            c.target.write_bytes(body)
            return data

        monkeypatch.setattr(coco_io, 'load_coco_dataset', race)
    else:
        serialize = coco_io.json.dumps

        def race(*args, **kwargs):
            data = serialize(*args, **kwargs)
            c.target.write_bytes(body)
            return data

        monkeypatch.setattr(coco_io.json, 'dumps', race)
    before = w._coco_context
    w.set_dirty()
    _no_prompt(w, monkeypatch)
    monkeypatch.setattr(coco_io, 'atomic_write_bytes', lambda *args: pytest.fail('Publication despite race'))
    assert w.save_file() is False
    assert c.target.read_bytes() == body and w._coco_context is before and w.dirty and not c.results
    assert 'changed while saving' in c.errors[-1][1]


@pytest.mark.parametrize('via', ['save', 'verify'])
def test_atomic_replace_failure_can_retry_same_shape_ids(corpus, monkeypatch, via):
    c = corpus()
    w = c.window
    fresh = _draw(w, 'person')
    before = (w._coco_context, w._annotation_provenance, tuple(w.canvas.shapes), w.canvas.verified)
    original = c.target.read_bytes()
    _no_prompt(w, monkeypatch)
    entry_point = w.verify_image if via == 'verify' else w.save_file
    with monkeypatch.context() as patch:
        def fail(*args):
            raise PermissionError('injected replace failure')

        patch.setattr(os, 'replace', fail)
        assert entry_point() is False
    assert c.target.read_bytes() == original and not c.results and not list(c.output.glob('*.tmp'))
    assert (w._coco_context, w._annotation_provenance, tuple(w.canvas.shapes), w.canvas.verified) == before
    assert w.dirty and 'injected replace failure' in c.errors[-1][1]
    assert entry_point()
    expected = deepcopy(c.data)
    expected['annotations'].append(_fresh(102, 7, 1, _bbox(w, fresh)))
    _assert_output(c, c.target, expected, BASE_PAIRS + [(102, 7)], (2, 8, 3))
    assert w.save_file()
    _assert_output(c, c.target, expected, BASE_PAIRS + [(102, 7)], (2, 8, 3))


@pytest.mark.parametrize('failure', ['bound-mismatch', 'unbound-read-error'])
def test_readback_failure_requires_reload_and_keeps_active_state(corpus, monkeypatch, failure):
    c = corpus()
    w = c.window
    target = c.target
    run = w.save_file
    if failure == 'unbound-read-error':
        target = c.output / 'other.json'
        _save_picker(monkeypatch, target)
        w.set_format(FORMAT_CREATEML)
        run = w.export_coco_dialog
    w.set_dirty()
    original = (w._coco_context, w._annotation_provenance, tuple(w.canvas.shapes),
                w.coco_dataset_path, w.label_file_format, LabelFile.suffix, w.actions.save_format.text())
    _no_prompt(w, monkeypatch)
    with monkeypatch.context() as patch:
        load = labelimg.load_coco_dataset

        def fail(path):
            if failure == 'unbound-read-error':
                raise OSError('injected readback failure')
            data = load(path)
            data['annotations'][0]['area'] = 1
            return data

        patch.setattr(labelimg, 'load_coco_dataset', fail)
        assert run() is False
    assert len(c.results) == 1 and target.exists() and 'written but could not be verified' in c.errors[-1][1]
    assert (w._coco_context, w._annotation_provenance, tuple(w.canvas.shapes), w.coco_dataset_path,
            w.label_file_format, LabelFile.suffix, w.actions.save_format.text()) == original
    published = target.read_bytes()
    assert run() is False and w.dirty and 'Reload the image' in c.errors[-1][1]
    assert target.read_bytes() == published and len(c.results) == 1
    if failure == 'unbound-read-error':
        _open_picker(monkeypatch, target)
        assert w.import_coco_dialog()
    else:
        assert w.load_file(str(c.first))
    assert run() and len(c.results) == 2


def test_coco_read_refusal_survives_repair_until_reload(dataset, open_session, monkeypatch):
    root, output = dataset
    [image] = _make_images(root, 'a.png')
    target = output / 'annotations.json'
    target.write_bytes(b'{"images":null}')
    session = open_session(root, output)
    w = session.window
    w.set_format(FORMAT_COCO)
    calls = _confirm(monkeypatch, w, True)
    assert session.errors and w.save_file() is False
    image_row = dict(id=7, file_name=dataset_relative_name(image, target), width=16, height=16)
    _write(target, {'images': [image_row], 'annotations': [], 'categories': []})
    repaired = target.read_bytes()
    session.errors.clear()
    calls.clear()
    assert w.save_file() is False
    assert session.errors == [(
        'Error saving label data',
        f'Cannot overwrite "{target}" because it failed to load. '
        'Fix the file or move it aside and reload the image, or discard your edits.',
    )]
    assert target.read_bytes() == repaired and not calls
    assert w.load_file(str(image))
    drawn = _draw(w, 'person')
    assert w.save_file()
    saved = _read(target)
    assert saved['images'] == [image_row]
    assert len(saved['annotations']) == 1 and saved['annotations'][0]['bbox'] == _bbox(w, drawn)


def test_import_reads_one_observed_parse_and_rejects_racing_version(corpus, monkeypatch):
    c = corpus()
    w = c.window
    target = c.output / 'import.json'
    _write(target, c.data)
    _open_picker(monkeypatch, target)
    calls = []
    load = labelimg.load_coco_dataset

    def read(path):
        result = load(path)
        calls.append(path)
        return result

    monkeypatch.setattr(labelimg, 'load_coco_dataset', read)
    monkeypatch.setattr(coco_io, 'load_coco_dataset', lambda *_: pytest.fail('Reader reopened dataset'))
    assert w.import_coco_dialog() and calls == [str(target)]
    assert w.coco_dataset_path == str(target) and w._coco_context.entry.id == 7
    before = (w._coco_context, w._annotation_provenance, tuple(w.canvas.shapes), w.coco_dataset_path, w.dirty)

    racing_target = c.output / 'racing.json'
    _write(racing_target, c.data)
    _open_picker(monkeypatch, racing_target)

    def race(path):
        result = read(path)
        _write(racing_target, dict(result, info={'external': True}))
        return result

    monkeypatch.setattr(labelimg, 'load_coco_dataset', race)
    assert w.import_coco_dialog() is False and calls == [str(target), str(racing_target)]
    assert 'changed while reading' in c.errors[-1][1]
    assert (w._coco_context, w._annotation_provenance, tuple(w.canvas.shapes), w.coco_dataset_path, w.dirty) == before


def _one_box_dataset(name):
    return {
        'images': [dict(id=7, file_name=name, width=16, height=16)],
        'annotations': [_fresh(10, 7, 1, [4, 4, 6, 6])],
        'categories': [{'id': 1, 'name': 'person'}],
    }


@pytest.mark.parametrize('name,directory_decoy', [
    ('images/img1.png', False),
    (r'images\img1.png', False),
    ('./images/../images/img1.png', True),
], ids=['a1-1', 'backslashes', 'directory-decoy'])
def test_root_relative_coco_edit_updates_original_row(tmp_path, open_session, monkeypatch, name, directory_decoy):
    root = tmp_path / 'R'
    output = root / 'annotations'
    output.mkdir(parents=True)
    if directory_decoy:
        (output / 'images' / 'img1.png').mkdir(parents=True)
    [image] = _make_images(root, 'images/img1.png')
    target = output / 'annotations.json'
    data = _one_box_dataset(name)
    _write(target, data)
    w = open_session(root, output, format_=FORMAT_COCO).window
    assert w.file_path == str(image)
    [shape] = _ordinary(w)
    assert _bbox(w, shape) == [4, 4, 6, 6]
    assert w._coco_context.entry.id == 7
    w.canvas.select_shape(shape)
    w.canvas.move_one_pixel('Right')
    _no_prompt(w, monkeypatch)
    assert w.save_file()
    saved = _read(target)
    assert saved['images'] == data['images']
    assert saved['annotations'] == [_fresh(10, 7, 1, [5, 4, 6, 6])]
    assert w._annotation_provenance.entry.id == 7
    print('existing dataset', _pairs(saved), saved['images'], saved['annotations'][0]['bbox'])


def test_dataset_directory_image_owns_row_before_parent_image(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'R'
    direct, parent = _make_images(root, 'annotations/images/img1.png', 'images/img1.png')
    output = root / 'annotations'
    target = output / 'annotations.json'
    data = _one_box_dataset('images/img1.png')
    _write(target, data)
    direct_window = open_session(direct.parent, output, format_=FORMAT_COCO).window
    assert direct_window._coco_context.entry.id == 7
    assert [shape.label for shape in _ordinary(direct_window)] == ['person']
    w = open_session(parent.parent, output, format_=FORMAT_COCO).window
    assert w.m_img_list == [str(parent)] and not w.canvas.shapes
    shape = _draw(w, 'new')
    _no_prompt(w, monkeypatch)
    assert w.save_file()
    saved = _read(target)
    assert saved['images'] == data['images'] + [dict(id=8, file_name='../images/img1.png', width=16, height=16)]
    assert saved['annotations'] == data['annotations'] + [_fresh(11, 8, 2, _bbox(w, shape))]


@pytest.mark.parametrize('candidate', ['too-deep', 'missing-component'])
def test_coco_does_not_bind_without_existing_join(tmp_path, open_session, monkeypatch, candidate):
    root = tmp_path / 'R'
    output = root / 'annotations'
    output.mkdir(parents=True)
    inside_root = candidate == 'missing-component'
    [image] = _make_images(root if inside_root else tmp_path, 'images/img1.png')
    target = output / 'annotations.json'
    data = _one_box_dataset('missing/../images/img1.png' if inside_root else 'images/img1.png')
    _write(target, data)
    w = open_session(image.parent, output, format_=FORMAT_COCO).window
    assert [shape.label for shape in _ordinary(w)] == ['person']
    binds = inside_root and os.name == 'nt'
    assert (w._coco_context is not None) == binds
    if binds:
        _move_coco_box(w)
    _no_prompt(w, monkeypatch)
    assert w.save_file()
    saved = _read(target)
    if binds:
        assert saved['images'] == data['images']
        assert saved['annotations'] == [_fresh(10, 7, 1, [5, 4, 6, 6])]
    else:
        appended_name = '../images/img1.png' if inside_root else '../../images/img1.png'
        assert saved['images'] == data['images'] + [dict(id=8, file_name=appended_name, width=16, height=16)]
        assert saved['annotations'] == data['annotations'] + [_fresh(11, 8, 1, [4, 4, 6, 6])]


@pytest.mark.parametrize('owner', ['on-disk', 'scan-only'])
def test_tier_one_reserves_bare_row_for_its_owner(tmp_path, open_session, monkeypatch, owner):
    root = tmp_path / 'R'
    [image] = _make_images(root, 'sub/a.png')
    if owner == 'on-disk':
        _make_images(root, 'a.png')
    target = root / 'annotations.json'
    data = _one_box_dataset('a.png')
    _write(target, data)
    original = json.dumps(data['images'][0], separators=(',', ':')).encode()
    w = open_session(image.parent, root, format_=FORMAT_COCO).window
    assert w.m_img_list == [str(image)]
    if owner == 'scan-only':
        w.m_img_list.append(str(root / 'a.png'))
        _select(w, image, FORMAT_COCO)
    assert not w.canvas.shapes
    shape = _draw(w, 'new')
    _no_prompt(w, monkeypatch)
    assert w.save_file()
    saved = _read(target)
    assert json.dumps(saved['images'][0], separators=(',', ':')).encode() == original
    assert saved['images'][1:] == [dict(id=8, file_name='sub/a.png', width=16, height=16)]
    assert saved['annotations'] == data['annotations'] + [_fresh(11, 8, 2, _bbox(w, shape))]


@pytest.mark.parametrize('name', ['a..b.png', 'img..png', 'x...jpg'])
def test_tier_one_reserves_bare_row_with_dotdot_substring(tmp_path, open_session, monkeypatch, name):
    root = tmp_path / 'R'
    owner, image = _make_images(root, name, 'sub/' + name)
    target = root / 'annotations.json'
    data = _one_box_dataset(name)
    data['images'][0]['id'] = 1
    data['annotations'][0]['image_id'] = 1
    _write(target, data)
    w = open_session(root, root, format_=FORMAT_COCO).window
    assert set(w.m_img_list) == {str(owner), str(image)}
    owner.unlink()
    _select(w, image, FORMAT_COCO)
    assert not w.canvas.shapes

    shape = _draw(w, 'new')
    _no_prompt(w, monkeypatch)
    assert w.save_file()
    saved = _read(target)
    assert saved['images'] == data['images'] + [dict(id=2, file_name='sub/' + name, width=16, height=16)]
    assert saved['annotations'] == data['annotations'] + [_fresh(11, 2, 2, _bbox(w, shape))]


def test_first_gui_saver_adopts_bare_row_with_two_scanned_images(tmp_path, open_session, monkeypatch):
    train, val = _make_images(tmp_path, 'train/a.png', 'val/a.png')
    target = tmp_path / 'annotations.json'
    data = _one_box_dataset('a.png')
    _write(target, data)
    w = open_session(tmp_path, tmp_path, format_=FORMAT_COCO).window
    assert set(w.m_img_list) == {str(train), str(val)}
    _select(w, val)
    assert w._coco_context.entry.id == 7
    _no_prompt(w, monkeypatch)
    w.set_dirty()
    assert w.save_file()
    migrated = dict(data['images'][0], file_name='val/a.png')
    assert _read(target)['images'] == [migrated]
    w = open_session(val.parent, tmp_path, format_=FORMAT_COCO).window
    assert w._coco_context.entry.id == 7
    _move_coco_box(w)
    _no_prompt(w, monkeypatch)
    assert w.save_file()
    edited = _fresh(10, 7, 1, [5, 4, 6, 6])
    assert _read(target)['images'] == [migrated]
    assert _read(target)['annotations'] == [edited]
    w = open_session(train.parent, tmp_path, format_=FORMAT_COCO).window
    assert not w.canvas.shapes
    shape = _draw(w, 'new')
    assert w.save_file()
    saved = _read(target)
    assert saved['images'] == [migrated, dict(id=8, file_name='train/a.png', width=16, height=16)]
    assert saved['annotations'] == [edited, _fresh(11, 8, 2, _bbox(w, shape))]


@pytest.mark.parametrize('conflict', ['two-rows', 'two-images'])
def test_gui_refuses_ambiguous_coco_binding(tmp_path, open_session, monkeypatch, conflict):
    root = tmp_path / 'R'
    [image] = _make_images(root, 'images/img1.png')
    output = root / 'annotations'
    output.mkdir()
    target = output / 'annotations.json'
    data = _one_box_dataset('images/img1.png')
    if conflict == 'two-rows':
        data['images'].append(dict(id=8, file_name='./images/img1.png'))
    _write(target, data)
    before = target.read_bytes()
    session = open_session(root, output, format_=FORMAT_COCO)
    w = session.window
    if conflict == 'two-images':
        assert w._coco_context.entry.id == 7
        alias = str(image.parent) + os.sep + '.' + os.sep + image.name
        w.m_img_list.append(alias)
    else:
        assert not w.canvas.shapes
    _no_prompt(w, monkeypatch)
    _draw(w, 'new')
    assert w.save_file(autosave=True) is False
    message = w.statusBar().currentMessage()
    assert all(text in message for text in (str(target), "'images/img1.png' (id 7)"))
    assert w.save_file() is False
    message = session.errors[-1][1]
    assert all(text in message for text in (str(target), "'images/img1.png' (id 7)"))
    if conflict == 'two-rows':
        assert "'./images/img1.png' (id 8)" in message
    assert w.dirty and target.read_bytes() == before


@pytest.mark.parametrize('name', ['a.png', 'A.PNG'], ids=['exact-case', 'folded-case'])
def test_gui_refuses_append_name_collision_on_relpath_failure(tmp_path, open_session, monkeypatch, name):
    root = tmp_path / 'R'
    [owner, image] = _make_images(root, name, 'sub/a.png')
    target = root / 'annotations.json'
    _write(target, _one_box_dataset(name))
    before = target.read_bytes()
    match_key = coco_io._match_key
    monkeypatch.setattr(coco_io, '_match_key', lambda path: match_key(path).lower())
    session = open_session(image.parent, root, format_=FORMAT_COCO)
    w = session.window
    assert w.m_img_list == [str(image)] and owner.is_file() and not w.canvas.shapes
    _draw(w, 'new')
    _no_prompt(w, monkeypatch)
    relpath = os.path.relpath

    def cross_drive(path, start=None):
        if os.fspath(path) == str(image) and os.fspath(start) == str(root):
            raise ValueError('different drives')
        return relpath(path, start)

    with monkeypatch.context() as patch:
        patch.setattr(os.path, 'relpath', cross_drive)
        assert w.save_file() is False
    assert all(text in session.errors[-1][1] for text in (str(target), f'{name!r} (id 7)'))
    assert w.dirty and target.read_bytes() == before


@pytest.mark.skipif(os.name != 'posix', reason='POSIX treats a backslash as a literal file-name character')
def test_fresh_gui_dataset_conserves_distinct_file_names(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'R'
    names = ['train/a.png', 'val/a.png', 'case/A.PNG', 'case/a.png', r'a\b.png', 'a/b.png', 'a:b.png']
    names += [f'seq{i:02d}/000001.jpg' for i in range(12)]
    paths = _make_images(root, *names)
    if os.path.samefile(paths[2], paths[3]):
        pytest.skip('requires a case-sensitive file system')
    alias_dir = tmp_path / 'alias'
    _directory_alias(alias_dir, paths[0].parent)
    other_basename = root / 'train' / 'b.png'
    _hard_link(other_basename, paths[0])
    paths.append(other_basename)
    names.append('train/b.png')
    target = root / 'annotations.json'
    w = open_session(root, root, format_=FORMAT_COCO).window
    _no_prompt(w, monkeypatch)
    assert not target.exists()
    before = None
    for index, image in enumerate(paths, 1):
        _select(w, image, FORMAT_COCO)
        assert not w.canvas.shapes
        _draw(w, f'box-{index}')
        assert w.save_file()
        saved = _read(target)
        assert saved['images'] == [dict(id=i, file_name=name, width=16, height=16)
                                   for i, name in enumerate(names[:index], 1)]
        assert _pairs(saved) == [(i, i) for i in range(1, index + 1)]
        if index > 1:
            assert saved['annotations'][:-1] == before['annotations']
        before = saved
        print(f'write {names[index - 1]!r} id={index}')
    for index, image in enumerate(paths, 1):
        _select(w, image)
        assert [shape.label for shape in _ordinary(w)] == [f'box-{index}']
    w = open_session(alias_dir, root, format_=FORMAT_COCO).window
    assert w.file_path == str(alias_dir / 'a.png') and w._coco_context.entry.id == 1
    _move_coco_box(w)
    expected_bbox = _bbox(w, _ordinary(w)[0])
    _no_prompt(w, monkeypatch)
    assert w.save_file()
    saved = _read(target)
    assert saved['images'] == before['images']
    assert _pairs(saved) == [(index, index) for index in range(1, len(names) + 1)]
    assert saved['annotations'][1:] == before['annotations'][1:]
    assert saved['annotations'][0] == _expected_patch(before['annotations'][0], expected_bbox)
    edited = [row for row in saved['images'] if row['id'] == saved['annotations'][0]['image_id']]
    assert len(edited) == 1 and saved['annotations'][0] != before['annotations'][0]
    print('write alias/a.png id=1 in place')
    print(f'inputs={len(paths) + 1} records_written={len(saved["images"]) + len(edited)}')

    hard_link = root / 'hard' / 'a.png'
    _hard_link(hard_link, paths[0])
    session = open_session(hard_link.parent, root, format_=FORMAT_COCO)
    assert not session.window.canvas.shapes
    _refused_coco_save(session, target, monkeypatch, 'alias could not be verified', "'train/a.png' (id 1)")
    assert _read(target) == saved
    print("refused=1\nhard/a.png: alias could not be verified for 'train/a.png' (id 1)")
    print(f'total={len(paths) + 1} + 1')


def _move_coco_box(window):
    [shape] = _ordinary(window)
    window.canvas.select_shape(shape)
    window.canvas.move_one_pixel('Right')


def _refused_coco_save(session, target, monkeypatch, *message_parts):
    w = session.window
    before = target.read_bytes()
    _no_prompt(w, monkeypatch)
    w.set_dirty()
    with monkeypatch.context() as patch:
        patch.setattr(coco_io, 'atomic_write_bytes', lambda *_: pytest.fail('Publication despite binding refusal'))
        assert w.save_file(autosave=True) is False
        assert all(part in w.statusBar().currentMessage() for part in (str(target), *message_parts))
        assert w.save_file() is False
        assert all(part in session.errors[-1][1] for part in (str(target), *message_parts))
    assert w.dirty and target.read_bytes() == before


def _binding_case(tmp_path, *names):
    root = tmp_path / 'project'
    output = root / 'labels'
    output.mkdir(parents=True)
    return output / 'annotations.json', _make_images(root, *names)


def test_gui_own_tier_three_row_beats_bare_adoption(tmp_path, open_session, monkeypatch):
    target, (image,) = _binding_case(tmp_path, 'images/img1.png')
    data = _one_box_dataset('images/img1.png')
    data['images'].insert(0, dict(id=4, file_name='img1.png', custom='dangling'))
    _write(target, data)
    w = open_session(image.parent, target.parent, format_=FORMAT_COCO).window
    assert w._coco_context.entry.id == 7
    _move_coco_box(w)
    _no_prompt(w, monkeypatch)
    assert w.save_file()
    assert _read(target)['images'] == data['images']
    assert _read(target)['annotations'] == [_fresh(10, 7, 1, [5, 4, 6, 6])]


@pytest.mark.parametrize('bare_owner', [False, True], ids=['tier-one-and-three', 'owned-bare'])
def test_gui_corrupted_own_rows_are_named_and_refused(tmp_path, open_session, monkeypatch, bare_owner):
    target, (image,) = _binding_case(tmp_path, 'labels/img1.png' if bare_owner else 'images/img1.png')
    names = ('img1.png', './img1.png') if bare_owner else ('../images/img1.png', 'images/img1.png')
    data = _one_box_dataset(names[0])
    data['images'].append(dict(id=8, file_name=names[1]))
    _write(target, data)
    session = open_session(image.parent, target.parent, format_=FORMAT_COCO)
    w = session.window
    parts = tuple(f'{name!r} (id {id_})' for id_, name in zip((7, 8), names))
    assert w._coco_context is None and not w.canvas.shapes
    assert all(part in w.statusBar().currentMessage() for part in (str(target), *parts))
    _open_picker(monkeypatch, target)
    assert w.import_coco_dialog()
    assert all(part in w.statusBar().currentMessage() for part in (str(target), *parts))
    _refused_coco_save(session, target, monkeypatch, *parts)


def test_gui_permission_denied_tier_one_prevents_descent(tmp_path, open_session, monkeypatch):
    target, (image,) = _binding_case(tmp_path, 'images/img1.png')
    _write(target, _one_box_dataset('images/img1.png'))
    denied = target.parent / 'images' / 'img1.png'
    real_stat = os.stat
    attempted = []

    def stat(path, *args, **kwargs):
        if os.path.normpath(os.fspath(path)) == str(denied):
            attempted.append(path)
            raise PermissionError('injected inaccessible tier-1 join')
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(coco_io.os, 'stat', stat)
    session = open_session(image.parent, target.parent, format_=FORMAT_COCO)
    w = session.window
    assert attempted and not w.canvas.shapes and w._coco_context is None
    parts = ('ownership of row', "'images/img1.png' (id 7)", 'inaccessible: PermissionError')
    assert all(part in w.statusBar().currentMessage() for part in (str(target), *parts))
    _refused_coco_save(session, target, monkeypatch, *parts)


@pytest.mark.parametrize('own', [False, True], ids=['foreign-only', 'with-own-row'])
def test_gui_foreign_unc_row_is_never_probed(tmp_path, open_session, monkeypatch, own):
    target, (image,) = _binding_case(tmp_path, 'images/img1.png')
    foreign = dict(id=8, file_name=r'\\otherhost\share\img1.png')
    data = _one_box_dataset('../images/img1.png') if own else {'images': [], 'annotations': [], 'categories': []}
    data['images'].append(foreign)
    _write(target, data)
    probes = []

    def guard(call):
        def wrapped(path, *args, **kwargs):
            if 'otherhost' in os.fspath(path):
                probes.append(path)
                raise FileNotFoundError(path)
            return call(path, *args, **kwargs)
        return wrapped
    monkeypatch.setattr(coco_io.os, 'stat', guard(os.stat))
    monkeypatch.setattr(coco_io.os.path, 'realpath', guard(os.path.realpath))
    session = open_session(image.parent, target.parent, format_=FORMAT_COCO)
    w = session.window
    if own:
        assert w._coco_context.entry.id == 7
        _move_coco_box(w)
        _no_prompt(w, monkeypatch)
        assert w.save_file()
        assert _read(target)['images'] == data['images']
        assert _read(target)['annotations'] == [_fresh(10, 7, 1, [5, 4, 6, 6])]
    else:
        assert not w.canvas.shapes
        parts = (repr(foreign['file_name']), 'id 8', 'network path not probed')
        assert all(part in w.statusBar().currentMessage() for part in parts)
        _refused_coco_save(session, target, monkeypatch, *parts)
    assert not probes


def _directory_alias(alias, real):
    try:
        alias.symlink_to(real, target_is_directory=True)
    except OSError as error:
        if os.name == 'nt':
            result = subprocess.run(['cmd', '/d', '/c', 'mklink', '/J', str(alias), str(real)],
                                    capture_output=True, text=True)
            if result.returncode == 0:
                return
            pytest.skip(f'directory symlinks and junctions are unavailable: {error}, {result.stderr}')
        pytest.skip(f'directory symlinks are unavailable: {error}')


def _file_alias(alias, real):
    try:
        alias.symlink_to(real)
    except OSError as error:
        pytest.skip(f'file symlinks are unavailable: {error}')


def _zero_inode(monkeypatch, path):
    stat = os.stat
    raw = str(path).replace('\\', '/')

    def file_stat(spelling, *args, **kwargs):
        info = stat(spelling, *args, **kwargs)
        if os.fspath(spelling).replace('\\', '/') == raw:
            fields = list(info)
            fields[1] = 0
            return os.stat_result(fields)
        return info

    monkeypatch.setattr(coco_io.os, 'stat', file_stat)


@pytest.mark.parametrize('two_aliases,zero_inode', [(False, False), (True, False), (True, True)],
                         ids=['one-alias', 'two-unscanned-owner', 'two-with-zero-inode'])
def test_gui_aliases_of_unscanned_owner(tmp_path, open_session, monkeypatch, two_aliases, zero_inode):
    target, (real,) = _binding_case(tmp_path, 'real/img1.png')
    first = tmp_path / 'alias1'
    _directory_alias(first, real.parent)
    image = first / real.name
    data = _one_box_dataset('../real/img1.png')
    _write(target, data)
    session = open_session(first, target.parent, format_=FORMAT_COCO)
    w = session.window
    assert w.file_path == str(image) and str(real) not in w.m_img_list
    assert w._coco_context.entry.id == 7
    if two_aliases:
        second = tmp_path / 'alias2'
        _directory_alias(second, real.parent)
        other = second / real.name
        if zero_inode:
            _zero_inode(monkeypatch, other)
        # Retain both path spellings without asking the GUI to walk junctions.
        w.m_img_list.append(str(other))
        w.file_list_widget.addItem(str(other))
        for alias in (image, other):
            w.set_clean()
            _select(w, alias)
            assert not w.canvas.shapes
            assert 'multiple scanned spellings' in w.statusBar().currentMessage()
            _refused_coco_save(session, target, monkeypatch, 'multiple scanned spellings', 'id 7',
                               repr(str(image)), repr(str(other)))
    else:
        w.m_img_list.append(str(tmp_path / 'vanished' / image.name))
        _move_coco_box(w)
        _no_prompt(w, monkeypatch)
        assert w.save_file()
        assert _read(target)['images'] == data['images']
        assert _read(target)['annotations'] == [_fresh(10, 7, 1, [5, 4, 6, 6])]


def _hard_link(link, original):
    link.parent.mkdir(exist_ok=True)
    # os.link is unprivileged on the Windows CI runner. Let an unexpected
    # failure break CI so the hard-link assertions cannot disappear.
    os.link(original, link)
    assert link.samefile(original)


@pytest.mark.parametrize('two_rows', [False, True], ids=['append-would-duplicate', 'two-rows'])
def test_gui_same_basename_hard_link_is_unresolved(tmp_path, open_session, monkeypatch, two_rows):
    target, (train,) = _binding_case(tmp_path, 'train/a.png')
    val = train.parent.parent / 'val' / train.name
    _hard_link(val, train)
    data = _one_box_dataset('../train/a.png')
    if two_rows:
        data['images'].append(dict(id=8, file_name='../val/a.png', width=16, height=16))
        data['annotations'].append(_fresh(11, 8, 1, [6, 6, 3, 3]))
    _write(target, data)
    binding = coco_io._ImageBinding(target, val, ())
    assert os.path.samestat(train.stat(), val.stat())
    assert binding.canon(str(train)) != binding.canon(str(val))
    assert binding.identity(str(train), str(val)) is None
    print('Identity step (d): samestat=True, cpaths differ, unresolved')
    session = open_session(val.parent, target.parent, format_=FORMAT_COCO)
    w = session.window
    assert w._coco_context is None and not w.canvas.shapes
    parts = ('alias could not be verified', "'../train/a.png' (id 7)")
    assert all(part in w.statusBar().currentMessage() for part in parts)
    _refused_coco_save(session, target, monkeypatch, *parts)
    assert _read(target) == data


def test_gui_different_basename_hard_link_appends(tmp_path, open_session, monkeypatch):
    target, (old,) = _binding_case(tmp_path, 'train/a.png')
    image = old.parent.parent / 'val' / 'b.png'
    _hard_link(image, old)
    data = _one_box_dataset('../train/a.png')
    _write(target, data)
    w = open_session(image.parent, target.parent, format_=FORMAT_COCO).window
    assert not w.canvas.shapes and w._coco_context is None
    _draw(w, 'new')
    _no_prompt(w, monkeypatch)
    assert w.save_file()
    saved = _read(target)
    assert saved['images'] == data['images'] + [dict(id=8, file_name='../val/b.png', width=16, height=16)]
    assert saved['annotations'][:1] == data['annotations'] and _pairs(saved) == [(10, 7), (11, 8)]


def test_gui_zero_id_does_not_hide_second_own_dotdot_row(tmp_path, open_session, monkeypatch):
    [image] = _make_images(tmp_path, 'x.png')
    (tmp_path / 'sub').mkdir()
    raw = tmp_path / 'sub' / '..' / image.name
    assert raw.is_file()
    _zero_inode(monkeypatch, raw)
    target = tmp_path / 'annotations.json'
    second = 'sub/../x.png'
    data = _one_box_dataset('x.png')
    data['images'].append(dict(id=8, file_name=second))
    data['annotations'].append(_fresh(11, 8, 1, [6, 6, 3, 3]))
    _write(target, data)
    session = open_session(tmp_path, tmp_path, format_=FORMAT_COCO)
    w = session.window
    assert not w.canvas.shapes and w._coco_context is None
    parts = ('Ambiguous COCO image entry', "'x.png' (id 7)", "'sub/../x.png' (id 8)")
    assert all(part in w.statusBar().currentMessage() for part in parts)
    _refused_coco_save(session, target, monkeypatch, *parts)
    assert _read(target) == data


@pytest.mark.skipif(os.name != 'posix', reason='requires POSIX raw symlink traversal through ..')
@pytest.mark.parametrize('case', ['targeted', 'raw-targeted', 'unrelated', 'tier-three', 'same-stat'])
def test_gui_unknown_dotdot_veto_uses_identity_in_attempted_tier(tmp_path, open_session, monkeypatch, case):
    target, (other,) = _binding_case(tmp_path, 'outside/x.png')
    parent = target.parent.parent
    base = parent / 'images' if case == 'tier-three' else target.parent
    base.mkdir(exist_ok=True)
    (other.parent / 'nested').mkdir()
    _directory_alias(base / 'link', other.parent / 'nested')
    lex = base / other.name
    if case == 'same-stat':
        _hard_link(lex, other)
    else:
        _make_images(base, lex.name)
    if case == 'unrelated':
        [image] = _make_images(parent, 'private/x.png')
    else:
        image = other if case == 'raw-targeted' else lex
    name = ('images/' if case == 'tier-three' else '') + 'link/../x.png'
    data = _one_box_dataset(dataset_relative_name(image, target))
    data['images'].append(dict(id=8, file_name=name))
    data['annotations'].append(_fresh(11, 8, 1, [6, 6, 3, 3]))
    _write(target, data)
    session = open_session(save_dir=target.parent, format_=FORMAT_COCO)
    w = session.window
    _select(w, image, FORMAT_COCO)
    if case == 'unrelated':
        assert w._coco_context.entry.id == 7
        _move_coco_box(w)
        _no_prompt(w, monkeypatch)
        assert w.save_file()
        assert _read(target)['images'] == data['images']
        assert _read(target)['annotations'] == [_fresh(10, 7, 1, [5, 4, 6, 6]), data['annotations'][1]]
    else:
        reason = ('`..` identity could not be resolved' if case == 'same-stat'
                  else '`..` resolves to two different files')
        parts = (f'{name!r} (id 8)', reason)
        assert w._coco_context is None and not w.canvas.shapes
        assert all(part in w.statusBar().currentMessage() for part in parts)
        _refused_coco_save(session, target, monkeypatch, *parts)


@pytest.mark.skipif(os.name != 'posix', reason='requires POSIX symlinks and literal cpath comparison')
def test_gui_case_variant_symlink_cpaths_are_unresolved(tmp_path, open_session, monkeypatch):
    target, (image,) = _binding_case(tmp_path, 'real/x.png')
    # The resolver sees equal stat evidence with two case-preserving realpaths.
    variant = image.parent.parent / 'alias'
    _directory_alias(variant, image.parent)
    alias = variant / image.name
    realpath = os.path.realpath

    def resolve(path, **kwargs):
        if path == str(image):
            return '/ci/photo.png'
        if path == str(alias):
            return '/ci/Photo.png'
        return realpath(path, **kwargs)

    monkeypatch.setattr(coco_io.os.path, 'realpath', resolve)
    _write(target, _one_box_dataset(str(alias)))
    session = open_session(image.parent, target.parent, format_=FORMAT_COCO)
    assert not session.window.canvas.shapes
    _refused_coco_save(session, target, monkeypatch, 'alias could not be verified', 'id 7')


@pytest.mark.skipif(os.name != 'posix', reason='requires a POSIX bind mount')
def test_gui_bind_mount_preserves_existing_row_on_refusal(tmp_path, open_session, monkeypatch):
    target, (real,) = _binding_case(tmp_path, 'real/x.png')
    alias = tmp_path / 'bind'
    alias.mkdir()
    try:
        mount = subprocess.run(['mount', '--bind', str(real.parent), str(alias)], capture_output=True, text=True)
    except FileNotFoundError as error:
        pytest.skip(f'bind mount utility unavailable: {error}')
    if mount.returncode:
        pytest.skip(f'bind mount unavailable: {mount.stderr.strip()}')
    try:
        data = _one_box_dataset(str(real))
        _write(target, data)
        image = alias / real.name
        assert real.samefile(image) and os.path.realpath(real) != os.path.realpath(image)
        assert coco_io._ImageBinding(target, image, ()).identity(str(real), str(image)) is None
        session = open_session(alias, target.parent, format_=FORMAT_COCO)
        assert not session.window.canvas.shapes
        _refused_coco_save(session, target, monkeypatch, 'alias could not be verified', 'id 7')
        assert _read(target) == data
    finally:
        subprocess.run(['umount', str(alias)], check=True, capture_output=True)


@pytest.mark.skipif(os.name != 'nt', reason='requires Windows per-directory case sensitivity and junctions')
def test_windows_case_sensitive_junction_keeps_distinct_rows(tmp_path, open_session, monkeypatch):
    real = tmp_path / 'real'
    real.mkdir()
    enabled = subprocess.run(['fsutil', 'file', 'setCaseSensitiveInfo', str(real), 'enable'],
                             capture_output=True, text=True)
    if enabled.returncode:
        pytest.skip(f'per-directory case sensitivity unavailable: {(enabled.stderr or enabled.stdout).strip()}')
    upper, lower = _make_images(real, 'Photo.png', 'photo.png')
    if upper.samefile(lower):
        pytest.skip('fsutil reported success but both names reach one file')
    alias = tmp_path / 'alias'
    junction = subprocess.run(['cmd', '/d', '/c', 'mklink', '/J', str(alias), str(real)],
                              capture_output=True, text=True)
    if junction.returncode:
        pytest.skip(f'junction unavailable: {(junction.stderr or junction.stdout).strip()}')
    assert (alias / upper.name).samefile(upper)
    target = tmp_path / 'annotations.json'
    data = _one_box_dataset('alias/Photo.png')
    _write(target, data)
    w = open_session(save_dir=tmp_path, format_=FORMAT_COCO).window
    _select(w, lower, FORMAT_COCO)
    assert not w.canvas.shapes and w._coco_context is None
    _draw(w, 'lowercase')
    _no_prompt(w, monkeypatch)
    assert w.save_file()
    saved = _read(target)
    assert saved['images'] == data['images'] + [dict(id=8, file_name='real/photo.png', width=16, height=16)]
    assert saved['annotations'][:1] == data['annotations'] and _pairs(saved) == [(10, 7), (11, 8)]


@pytest.mark.skipif(os.name != 'nt', reason='requires Windows per-directory case sensitivity')
def test_windows_case_sensitive_tier_three_keeps_distinct_rows(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'R'
    images = root / 'images'
    images.mkdir(parents=True)
    try:
        enabled = subprocess.run(['fsutil.exe', 'file', 'setCaseSensitiveInfo', str(images), 'enable'],
                                 capture_output=True, text=True)
    except OSError as error:
        pytest.skip(f'fsutil unavailable: {error}')
    if enabled.returncode:
        pytest.skip(f'per-directory case sensitivity unavailable: {(enabled.stdout + enabled.stderr).strip()}')
    owner, image = _make_images(images, 'Photo.png', 'photo.png')
    assert not owner.samefile(image)

    output = root / 'annotations'
    output.mkdir()
    target = output / 'annotations.json'
    data = _one_box_dataset('images/Photo.png')
    data['images'][0]['id'] = 9
    data['annotations'][0]['image_id'] = 9
    _write(target, data)
    original = json.dumps([data['images'], data['annotations']], separators=(',', ':')).encode('utf-8')
    w = open_session(save_dir=output, format_=FORMAT_COCO).window
    _select(w, image, FORMAT_COCO)
    assert not w.canvas.shapes and w._coco_context is None

    shape = _draw(w, 'new')
    _no_prompt(w, monkeypatch)
    assert w.save_file()
    saved = _read(target)
    preserved = json.dumps([saved['images'][:1], saved['annotations'][:1]], separators=(',', ':')).encode('utf-8')
    assert preserved == original
    assert saved['images'][1:] == [dict(id=10, file_name='../images/photo.png', width=16, height=16)]
    assert saved['annotations'][1:] == [_fresh(11, 10, 2, _bbox(w, shape))]


@pytest.mark.skipif(os.name != 'nt', reason='requires native Windows loopback administrative shares')
def test_windows_loopback_own_share_refuses_when_stat_matches_and_cpaths_differ(tmp_path):
    local_target, (local_image,) = _binding_case(tmp_path, 'images/x.png')
    drive = local_target.drive.rstrip(':')
    if len(drive) != 1:
        pytest.skip('test directory is not on a drive-letter volume')
    host, ip = (type(tmp_path)(f'\\\\{server}\\{drive}$\\') for server in ('localhost', '127.0.0.1'))
    target = host / local_target.relative_to(local_target.anchor)
    row_path = host / local_image.relative_to(local_image.anchor)
    image = ip / local_image.relative_to(local_image.anchor)
    data = _one_box_dataset(str(row_path))
    _write(local_target, data)
    try:
        assert target.read_bytes() == local_target.read_bytes()
        first, second = row_path.stat(), image.stat()
    except OSError as error:
        print(f'loopback share reachable=False: {error}')
        pytest.skip(f'Windows loopback administrative shares unavailable: {error}')
    print('loopback share reachable=True')
    binding = coco_io._ImageBinding(target, image, ())
    assert binding.path_access(str(row_path)) is None
    left, right = binding.canon(str(row_path)), binding.canon(str(image))
    same_stat = os.path.samestat(first, second)
    different_cpaths = left is not None and right is not None and coco_io._cpath_key(left) != coco_io._cpath_key(right)
    print(f'loopback samestat={same_stat} different_cpaths={different_cpaths} cpaths={(left, right)!r}')
    if not (same_stat and different_cpaths):
        pytest.skip('reachable loopback spellings did not yield equal stats and distinct cpaths')
    assert binding.identity(str(row_path), str(image)) is None
    print('loopback Identity step (d): unresolved')
    reader = coco_io.COCOReader(target, image)
    assert reader.owned_entry is None and not reader.shapes
    assert 'alias could not be verified' in reader.binding_error and 'id 7' in reader.binding_error
    before = target.read_bytes()
    with pytest.raises(coco_io.COCOBindingError, match='alias could not be verified'):
        coco_io.COCOWriter('', image.name, (16, 16), local_img_path=image).save(target_file=target)
    assert target.read_bytes() == before and _read(target) == data


def test_gui_alias_realpath_resolution_failure_is_refused(tmp_path, open_session, monkeypatch):
    target, (real,) = _binding_case(tmp_path, 'real/img1.png')
    alias = tmp_path / 'alias'
    _directory_alias(alias, real.parent)
    image = alias / real.name
    assert image.samefile(real)
    _write(target, _one_box_dataset('../real/img1.png'))
    realpath = os.path.realpath

    def partial_resolution(path, *args, **kwargs):
        if os.fspath(path) == str(image):
            assert not args and not kwargs
            return str(image)
        return realpath(path, *args, **kwargs)

    monkeypatch.setattr(coco_io, '_STRICT_REALPATH', False)
    monkeypatch.setattr(coco_io.os.path, 'realpath', partial_resolution)
    session = open_session(alias, target.parent, format_=FORMAT_COCO)
    w = session.window
    assert not w.canvas.shapes and 'alias could not be verified' in w.statusBar().currentMessage()
    _refused_coco_save(session, target, monkeypatch, 'alias could not be verified', 'id 7')


def test_gui_opened_alias_uses_realpath_basename(tmp_path, open_session, monkeypatch):
    target, (real,) = _binding_case(tmp_path, 'images/Long Image Name.png')
    alias = None
    if os.name == 'nt':
        import ctypes
        buffer = ctypes.create_unicode_buffer(32768)
        size = ctypes.windll.kernel32.GetShortPathNameW(str(real), buffer, len(buffer))
        if 0 < size < len(buffer) and os.path.basename(buffer.value).lower() != real.name.lower():
            alias = type(real)(buffer.value)
    if alias is None:
        alias = tmp_path / 'short.png'
        _file_alias(alias, real)
    assert alias.samefile(real) and alias.name.lower() != real.name.lower()
    data = _one_box_dataset('../images/Long Image Name.png')
    _write(target, data)
    w = open_session(save_dir=target.parent, format_=FORMAT_COCO).window
    _select(w, alias, FORMAT_COCO)
    assert w._coco_context.entry.id == 7
    _move_coco_box(w)
    _no_prompt(w, monkeypatch)
    assert w.save_file()
    assert _read(target)['images'] == data['images']
    assert _pairs(_read(target)) == [(10, 7)]


def test_gui_differently_named_row_alias_is_outside_candidate_scope(tmp_path, open_session, monkeypatch):
    target, (real,) = _binding_case(tmp_path, 'images/real.png')
    alias = real.parent / 'other.png'
    _file_alias(alias, real)
    data = _one_box_dataset('../images/other.png')
    _write(target, data)
    w = open_session(save_dir=target.parent, format_=FORMAT_COCO).window
    _select(w, real, FORMAT_COCO)
    assert not w.canvas.shapes
    _draw(w, 'new')
    _no_prompt(w, monkeypatch)
    assert w.save_file()
    saved = _read(target)
    assert saved['images'] == data['images'] + [dict(id=8, file_name='../images/real.png', width=16, height=16)]
    assert saved['annotations'][:1] == data['annotations'] and _pairs(saved) == [(10, 7), (11, 8)]


@pytest.mark.skipif(os.name != 'posix', reason='raw symlink traversal through .. requires POSIX semantics')
@pytest.mark.parametrize('tier,lex_present', [(1, True), (1, False), (3, True), (3, False)])
def test_gui_coco_raw_dotdot_owner(tmp_path, open_session, monkeypatch, tier, lex_present):
    target, (raw, other) = _binding_case(tmp_path, 'outside/x.png', 'private/x.png')
    base = target.parent if tier == 1 else target.parent.parent / 'images'
    base.mkdir(exist_ok=True)
    outside = raw.parent / 'nested'
    outside.mkdir()
    _directory_alias(base / 'link', outside)
    lex = base / raw.name
    if lex_present:
        _make_images(base, raw.name)
        assert not lex.samefile(raw)
    name = 'link/../x.png' if tier == 1 else 'images/link/../x.png'
    data = _one_box_dataset(name)
    _write(target, data)
    session = open_session(raw.parent, target.parent, format_=FORMAT_COCO)
    w = session.window
    if lex_present:
        assert not w.canvas.shapes and w._coco_context is None
        _refused_coco_save(session, target, monkeypatch, repr(name), '`..` resolves to two different files')
    else:
        assert w._coco_context.entry.id == 7
        _move_coco_box(w)
        _no_prompt(w, monkeypatch)
        assert w.save_file()
        assert _read(target)['images'] == data['images']
        assert _read(target)['annotations'] == [_fresh(10, 7, 1, [5, 4, 6, 6])]
        w = open_session(other.parent, target.parent, format_=FORMAT_COCO).window
        assert not w.canvas.shapes
        _draw(w, 'new')
        _no_prompt(w, monkeypatch)
        assert w.save_file()
        saved = _read(target)
        assert saved['images'] == data['images'] + [dict(id=8, file_name='../private/x.png', width=16, height=16)]
        assert _pairs(saved) == [(10, 7), (11, 8)]


def test_gui_coco_sibling_dotdot_round_trip(tmp_path, open_session, monkeypatch):
    target, (image,) = _binding_case(tmp_path, 'images/x.png')
    w = open_session(image.parent, target.parent, format_=FORMAT_COCO).window
    _no_prompt(w, monkeypatch)
    _draw(w, 'person')
    assert w.save_file()
    before = _read(target)
    assert before['images'] == [dict(id=1, file_name='../images/x.png', width=16, height=16)]
    w = open_session(image.parent, target.parent, format_=FORMAT_COCO).window
    assert w._coco_context.entry.id == 1
    _move_coco_box(w)
    _no_prompt(w, monkeypatch)
    assert w.save_file()
    assert _read(target)['images'] == before['images']
    assert _pairs(_read(target)) == [(1, 1)] and _read(target)['annotations'] != before['annotations']


@pytest.mark.skipif(os.name != 'posix', reason='raw symlink traversal through .. requires POSIX semantics')
@pytest.mark.parametrize('second', ['raw-absent', 'raw-present', 'no-second', 'rename'])
def test_gui_coco_symlinked_dataset_directory(tmp_path, open_session, monkeypatch, second):
    anchor = tmp_path / 'A'
    outside = tmp_path / 'B'
    real_labels = outside / 'elsewhere' / 'labels'
    real_labels.mkdir(parents=True)
    [first] = _make_images(anchor, 'project/images/x.png')
    labels = anchor / 'project' / 'labels'
    _directory_alias(labels, real_labels)
    target = labels / 'annotations.json'
    name = 'x.png' if second == 'rename' else '../images/x.png'
    data = _one_box_dataset(name)
    _write(target, data)
    if second in ('raw-absent', 'raw-present'):
        [other] = _make_images(anchor, 'images/x.png')
    if second == 'raw-present':
        _make_images(outside, 'images/x.png')
    if second == 'rename':
        _make_images(outside / 'elsewhere', 'images/x.png')
    session = open_session(anchor, labels, format_=FORMAT_COCO)
    w = session.window
    _select(w, first, FORMAT_COCO)
    assert w._coco_context.entry.id == 7
    if second == 'rename':
        _refused_coco_save(session, target, monkeypatch, 'rename', "'x.png' (id 7)",
                           '../images/x.png', '`..` resolves to two different files')
    elif second == 'no-second':
        _move_coco_box(w)
        _no_prompt(w, monkeypatch)
        assert w.save_file()
        assert _read(target)['images'] == data['images']
        assert _read(target)['annotations'] == [_fresh(10, 7, 1, [5, 4, 6, 6])]
    else:
        assert not other.samefile(first) and str(other) in w.m_img_list
        _select(w, other, FORMAT_COCO)
        if second == 'raw-present':
            assert not w.canvas.shapes
            _refused_coco_save(session, target, monkeypatch, '../../images/x.png',
                               '`..` resolves to two different files')
        else:
            assert w._coco_context is None and not w.canvas.shapes
            _draw(w, 'new')
            _no_prompt(w, monkeypatch)
            assert w.save_file()
            saved = _read(target)
            assert saved['images'] == data['images'] + [dict(id=8, file_name='../../images/x.png', width=16, height=16)]
            assert saved['annotations'][:1] == data['annotations'] and _pairs(saved) == [(10, 7), (11, 8)]


def test_gui_coco_dotdot_with_two_anchors_reserves_tier_one(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'parent' / 'w' / 'R'
    output = root / 'ann'
    output.mkdir(parents=True)
    [direct] = _make_images(root.parent, 'photos/a.png')
    [other] = _make_images(root.parent.parent, 'photos/a.png')
    assert not direct.samefile(other)
    target = output / 'annotations.json'
    data = _one_box_dataset('../../photos/a.png')
    _write(target, data)
    w = open_session(other.parent, output, format_=FORMAT_COCO).window
    assert not w.canvas.shapes and w._coco_context is None and str(direct) not in w.m_img_list
    _draw(w, 'new')
    _no_prompt(w, monkeypatch)
    assert w.save_file()
    saved = _read(target)
    assert saved['images'] == data['images'] + [dict(id=8, file_name='../../../photos/a.png', width=16, height=16)]
    assert saved['annotations'][:1] == data['annotations'] and _pairs(saved) == [(10, 7), (11, 8)]


def test_gui_generated_coco_name_must_resolve_to_opened_image(tmp_path, open_session, monkeypatch):
    target, (image, other) = _binding_case(tmp_path, 'images/x.png', 'other/x.png')
    _write(target, _one_box_dataset('irrelevant.png'))
    session = open_session(image.parent, target.parent, format_=FORMAT_COCO)
    row_owner = coco_io._ImageBinding.row_owner

    def wrong_owner(binding, name):
        if name == '../images/x.png':
            return str(other), 1
        return row_owner(binding, name)

    monkeypatch.setattr(coco_io._ImageBinding, 'row_owner', wrong_owner)
    _refused_coco_save(session, target, monkeypatch, '../images/x.png', 'does not resolve to the opened image')


@pytest.mark.parametrize('zero_inode', [False, True], ids=['ordinary', 'unscanned-owner-with-zero-inode'])
def test_gui_append_refuses_two_scanned_aliases(tmp_path, open_session, monkeypatch, zero_inode):
    target, (image,) = _binding_case(tmp_path, 'images/x.png')
    alias_dir = tmp_path / 'alias'
    _directory_alias(alias_dir, image.parent)
    alias = alias_dir / image.name
    _write(target, _one_box_dataset('irrelevant.png'))
    if zero_inode:
        second_dir = tmp_path / 'alias2'
        _directory_alias(second_dir, image.parent)
        other = second_dir / image.name
        _zero_inode(monkeypatch, other)
        session = open_session(alias_dir, target.parent, format_=FORMAT_COCO)
        session.window.m_img_list.append(str(other))
        assert str(image) not in session.window.m_img_list
        monkeypatch.setattr(coco_io.COCOWriter, '_name_for', lambda *args: ('../images/x.png', False))
    else:
        session = open_session(image.parent, target.parent, format_=FORMAT_COCO)
        session.window.m_img_list.append(str(alias))
        other = image
    _refused_coco_save(session, target, monkeypatch, "new row '../images/x.png'", 'multiple scanned spellings',
                       repr(str(other)), repr(str(alias)))
    assert '(id None)' not in session.errors[-1][1]


@pytest.mark.parametrize('no_op', [False, True], ids=['rename', 'unchanged-name'])
def test_gui_coco_rename_collision_with_unusable_id(tmp_path, open_session, monkeypatch, no_op):
    target, (image,) = _binding_case(tmp_path, 'images/x.png')
    data = _one_box_dataset('x.png')
    collision = 'x.png' if no_op else '../images/x.png'
    data['images'].append(dict(id=[], file_name=collision))
    _write(target, data)
    session = open_session(image.parent, target.parent, format_=FORMAT_COCO)
    assert session.window._coco_context.entry.id == 7
    if no_op:
        monkeypatch.setattr(coco_io.COCOWriter, '_name_for', lambda *args: ('x.png', True))
    action = 'reuse' if no_op else 'rename'
    _refused_coco_save(session, target, monkeypatch, action, "'x.png' (id 7)", f'{collision!r} (unusable id)')
    if no_op:
        assert 'rename COCO image' not in session.errors[-1][1]


@pytest.mark.skipif(os.name != 'posix', reason='colons are literal file-name characters on POSIX')
@pytest.mark.parametrize('name,row_name', [
    ('0:00:01.jpg', '0:00:01.jpg'), ('a:b.png', 'a:b.png'), ('a:b.png', 'a:b.png/.'),
    ('00:01.jpg', '0:00:01.jpg'), ('nested/a:b.png', 'a:b.png'),
])
def test_gui_posix_colon_keys_save_and_rebind(tmp_path, open_session, monkeypatch, name, row_name):
    target = tmp_path / 'annotations.json'
    [image] = _make_images(tmp_path, name)
    data = _one_box_dataset(row_name)
    tail_collision = name == '00:01.jpg'
    if tail_collision:
        _make_images(tmp_path, row_name)
    _write(target, data)
    w = open_session(image.parent, target.parent, format_=FORMAT_COCO).window
    _select(w, image, FORMAT_COCO)
    if tail_collision:
        assert w._coco_context is None and not w.canvas.shapes
        shape = _draw(w, 'person')
        expected_images = data['images'] + [dict(id=8, file_name=name, width=16, height=16)]
        expected_annotations = data['annotations'] + [_fresh(11, 8, 1, _bbox(w, shape))]
    else:
        assert w._coco_context.entry.id == 7
        _move_coco_box(w)
        expected_images = [dict(data['images'][0], file_name=name if '/' in name else row_name)]
        expected_annotations = [_fresh(10, 7, 1, [5, 4, 6, 6])]
    _no_prompt(w, monkeypatch)
    assert w.save_file()
    saved = _read(target)
    expected_id = 8 if tail_collision else 7
    assert saved['images'] == expected_images
    assert saved['annotations'] == expected_annotations
    assert coco_io.COCOReader(target, image, scan_images=[image]).owned_entry.id == expected_id
    w.set_clean()
    _select(w, image, FORMAT_COCO)
    assert w._coco_context.entry.id == expected_id


@pytest.mark.parametrize('name', ['bad\0/x.png', 'bad\0/../x.png', 'x.png/.'])
def test_gui_invalid_raw_name_never_owns_or_falls_back(tmp_path, open_session, monkeypatch, name):
    [image] = _make_images(tmp_path, 'x.png')
    target = tmp_path / 'annotations.json'
    data = _one_box_dataset(name)
    _write(target, data)
    if '\0' not in name:
        real_stat = os.stat

        def file_stat(path, *args, **kwargs):
            if os.fspath(path).replace('\\', '/') == str(tmp_path).replace('\\', '/') + '/' + name:
                raise ValueError('injected path rejected by the stat API')
            return real_stat(path, *args, **kwargs)

        monkeypatch.setattr(coco_io.os, 'stat', file_stat)
    w = open_session(tmp_path, tmp_path, format_=FORMAT_COCO).window
    reader = coco_io.COCOReader(target, image, scan_images=[image])
    assert not reader.found_image and not reader.shapes and not reader.binding_error
    assert not w.canvas.shapes and w._coco_context is None
    _draw(w, 'new')
    _no_prompt(w, monkeypatch)
    assert w.save_file()
    saved = _read(target)
    assert saved['images'] == data['images'] + [dict(id=8, file_name='x.png', width=16, height=16)]
    assert saved['annotations'][:1] == data['annotations']
    assert _pairs(saved) == [(10, 7), (11, 8)]


def test_gui_imported_surrogate_refuses_at_serialization(tmp_path, open_session, monkeypatch):
    target, (image,) = _binding_case(tmp_path, 'images/x.png')
    target.write_bytes(json.dumps(_one_box_dataset('unpaired-\ud800.png')).encode('ascii'))
    session = open_session(image.parent, target.parent, format_=FORMAT_COCO)
    _draw(session.window, 'new')
    _refused_coco_save(session, target, monkeypatch, 'Could not serialize')


@pytest.mark.parametrize('cause', ['network', 'inaccessible', 'invalid-oserror', 'different-dotdot', 'unresolved-dotdot',
                                  'unverified-alias'])
def test_gui_generated_name_refusal_reports_cause(tmp_path, open_session, monkeypatch, cause):
    if cause.endswith('-dotdot') and os.name != 'posix':
        pytest.skip('requires POSIX raw symlink traversal through ..')
    target, (image, other) = _binding_case(tmp_path, 'images/x.png', 'real/x.png')
    _write(target, _one_box_dataset('irrelevant.png'))
    session = open_session(image.parent, target.parent, format_=FORMAT_COCO)
    if cause == 'network':
        name, reason = r'\\otherhost\share\x.png', 'network path not probed'
    elif cause in ('inaccessible', 'invalid-oserror'):
        error_type = PermissionError if cause == 'inaccessible' else OSError
        name, reason = 'x.png', f'inaccessible: {error_type.__name__}'
        stat = os.stat

        def file_stat(path, *args, **kwargs):
            if os.fspath(path) == str(target.parent / 'x.png'):
                raise error_type(path)
            return stat(path, *args, **kwargs)

        monkeypatch.setattr(coco_io.os, 'stat', file_stat)
    elif cause == 'unverified-alias':
        name, reason = 'x.png', 'alias could not be verified'
        _hard_link(target.parent / 'x.png', image)
    else:
        name = 'link/../x.png'
        (other.parent / 'nested').mkdir()
        _directory_alias(target.parent / 'link', other.parent / 'nested')
        if cause == 'different-dotdot':
            _make_images(target.parent, 'x.png')
            reason = '`..` resolves to two different files'
        else:
            _hard_link(target.parent / 'x.png', other)
            reason = '`..` identity could not be resolved'
    monkeypatch.setattr(coco_io.COCOWriter, '_name_for', lambda *args: (name, False))
    _refused_coco_save(session, target, monkeypatch, repr(name), reason)


def test_gui_binding_rebuilds_row_snapshot_between_saves(tmp_path, open_session, monkeypatch):
    target, (first, second) = _binding_case(tmp_path, 'train/a.png', 'val/a.png')
    root = target.parent.parent
    session = open_session(root, target.parent, format_=FORMAT_COCO)
    w = session.window
    _no_prompt(w, monkeypatch)
    _select(w, first, FORMAT_COCO)
    _draw(w, 'first')
    assert w.save_file()
    first_save = _read(target)
    assert first_save['images'] == [dict(id=1, file_name='../train/a.png', width=16, height=16)]
    assert _pairs(first_save) == [(1, 1)]

    _select(w, first, FORMAT_COCO)
    assert w._coco_context.entry.id == 1
    assert w.save_file()
    assert _read(target) == first_save

    external = deepcopy(first_save)
    external['images'].append(dict(id=23, file_name='unrelated.png', width=16, height=16))
    external['annotations'].append(_fresh(24, 23, 1, [6, 6, 3, 3]))
    _write(target, external)
    _select(w, second, FORMAT_COCO)
    assert not w.canvas.shapes
    _draw(w, 'second')
    assert w.save_file()
    saved = _read(target)
    assert saved['images'] == external['images'] + [dict(id=24, file_name='../val/a.png', width=16, height=16)]
    assert saved['annotations'][:2] == external['annotations']
    assert _pairs(saved) == [(1, 1), (24, 23), (25, 24)]

    _select(w, first, FORMAT_COCO)
    _move_coco_box(w)
    intervening = deepcopy(saved)
    intervening['images'].append(dict(id=26, file_name='../train/./a.png'))
    _write(target, intervening)
    _refused_coco_save(session, target, monkeypatch, 'Ambiguous COCO image entry', 'id 1', 'id 26')


@pytest.mark.skipif(os.name != 'nt', reason='requires Win32 extended-length path semantics')
def test_windows_extended_dotdot_probes_raw_and_stripped_lex(tmp_path, open_session, monkeypatch):
    target, (real,) = _binding_case(tmp_path, 'images/x.png')
    alias = tmp_path / 'alias'
    _directory_alias(alias, real.parent)
    image = alias / real.name
    raw = '\\\\?\\' + str(real.parent / 'missing' / '..' / real.name)
    lex = str(real)
    assert str(image) != lex
    probes = []
    regular_stat = coco_io._ImageBinding.regular_stat
    join_owner = coco_io._ImageBinding.join_owner

    def join(binding, spelling, tier, **kwargs):
        if spelling != raw:
            return join_owner(binding, spelling, tier, **kwargs)
        attempted = []
        with monkeypatch.context() as patch:
            def observe(binding, path, **kwargs):
                attempted.append(path)
                return regular_stat(binding, path, **kwargs)
            patch.setattr(coco_io._ImageBinding, 'regular_stat', observe)
            result = join_owner(binding, spelling, tier, **kwargs)
        probes.append(attempted)
        return result

    monkeypatch.setattr(coco_io._ImageBinding, 'join_owner', join)
    data = _one_box_dataset(raw)
    _write(target, data)
    w = open_session(image.parent, target.parent, format_=FORMAT_COCO).window
    assert probes and all(attempted == [raw, lex] for attempted in probes)
    assert w._coco_context.entry.id == 7
    _move_coco_box(w)
    _no_prompt(w, monkeypatch)
    probes.clear()
    assert w.save_file()
    assert probes and all(attempted == [raw, lex] for attempted in probes)
    assert _read(target)['images'] == data['images']
    assert _read(target)['annotations'] == [_fresh(10, 7, 1, [5, 4, 6, 6])]


@pytest.fixture
def second_drive(tmp_path):
    import ctypes
    physical = tmp_path / 'external'
    physical.mkdir()
    used_drives = ctypes.windll.kernel32.GetLogicalDrives()
    for index in range(25, 2, -1):
        if used_drives & (1 << index):
            continue
        drive = string.ascii_uppercase[index] + ':'
        proc = subprocess.run(['subst', drive, str(physical)], capture_output=True, text=True)
        if proc.returncode == 0:
            try:
                yield physical, type(tmp_path)(drive + '\\')
            finally:
                subprocess.run(['subst', drive, '/d'], check=True, capture_output=True)
            return
    pytest.skip('Windows subst could not create a second drive')


@pytest.mark.skipif(os.name != 'nt', reason='requires native Windows drive letters and subst')
def test_windows_gui_cross_drive_bare_append_and_second_adoption(tmp_path, open_session, monkeypatch, second_drive):
    physical, drive = second_drive
    [real] = _make_images(physical, 'train/a.png')
    image = drive / 'train' / real.name
    target, (second,) = _binding_case(tmp_path, 'val/a.png')
    assert not (target.parent / image.name).exists()
    assert image.samefile(real) and not image.samefile(second)
    assert target.parent.parent not in physical.parents
    assert image.drive != target.drive and image.drive != second.drive
    assert dataset_relative_name(image, target) == image.name
    _write(target, _one_box_dataset('ignored.png'))
    w = open_session(image.parent, target.parent, format_=FORMAT_COCO).window
    assert w.file_path == str(image) and not w.canvas.shapes
    _draw(w, 'first')
    _no_prompt(w, monkeypatch)
    assert w.save_file()
    row = dict(id=8, file_name='a.png', width=16, height=16)
    assert _read(target)['images'][1:] == [row]
    w = open_session(image.parent, target.parent, format_=FORMAT_COCO).window
    assert w._coco_context.entry.id == 8 and [shape.label for shape in _ordinary(w)] == ['first']
    w = open_session(second.parent, target.parent, format_=FORMAT_COCO).window
    assert w._coco_context.entry.id == 8
    _move_coco_box(w)
    _no_prompt(w, monkeypatch)
    assert w.save_file()
    assert _read(target)['images'][1:] == [dict(row, file_name='../val/a.png')]
    assert _pairs(_read(target)) == [(10, 7), (11, 8)]


@pytest.mark.skipif(os.name != 'nt', reason='requires native Windows drive letters and subst')
@pytest.mark.parametrize('name', [r'\data\img1.png', '/data/img1.png'])
def test_windows_gui_rooted_without_drive_uses_dataset_drive(tmp_path, open_session, monkeypatch, second_drive, name):
    _, drive = second_drive
    [image] = _make_images(tmp_path / 'images', 'img1.png')
    output = drive / 'labels'
    output.mkdir()
    target = output / 'annotations.json'
    assert target.drive != os.path.splitdrive(os.getcwd())[0]
    anchored = target.drive + name
    assert not os.path.exists(anchored)
    _write(target, _one_box_dataset(name))
    probes = []
    real_stat = os.stat

    def stat(path, *args, **kwargs):
        if path == anchored:
            probes.append(path)
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(coco_io.os, 'stat', stat)
    w = open_session(image.parent, output, format_=FORMAT_COCO).window
    assert probes and w._coco_context is None
    assert [shape.label for shape in _ordinary(w)] == ['person']
