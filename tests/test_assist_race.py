"""K2 and D-SB1 through the canvas, AI actions, and annotation writers."""

from xml.etree import ElementTree

import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QImage, QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from labelImg import get_main_app
from libs.coco_io import COCOWriter
from libs.constants import (FORMAT_YOLO, SETTING_CONF_THRESHOLD, SETTING_MODEL_BACKEND)
from libs.inference.stub import StubBackend
from libs.inference.types import Detection
from libs.inference.yolo_onnx import LAYOUT_V5, load_classes_txt, postprocess
from libs.labelDialog import LabelDialog
from libs.pascal_voc_io import PascalVocWriter
from libs.settings import Settings


APP = QApplication.instance() or QApplication([])


@pytest.fixture
def session(tmp_path, monkeypatch):
    images = tmp_path / 'images'
    images.mkdir()
    for name in ('a.png', 'b.png'):
        image = QImage(64, 64, QImage.Format_RGB32)
        image.fill(Qt.white)
        assert image.save(str(images / name))
    classes = tmp_path / 'predefined_classes.txt'
    classes.write_text('car\nperson\n', encoding='utf-8')
    dialogs, windows = [], []

    def record_and_return(answer):
        def record(*args, **kwargs):
            dialogs.append((args, kwargs))
            return answer
        return record

    for method in ('exec', 'warning', 'critical', 'information', 'question', 'about', 'aboutQt'):
        monkeypatch.setattr(QMessageBox, method, record_and_return(QMessageBox.Cancel))
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory', record_and_return(''))
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', record_and_return(('', '')))
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', record_and_return(('', '')))
    monkeypatch.setattr(LabelDialog, 'pop_up', record_and_return(None))

    def open_window():
        _, win = get_main_app(['labelImg.py', str(images), str(classes)])
        windows.append(win)
        win.assist.set_backend(StubBackend())
        requests = []
        monkeypatch.setattr(win.inference_service, 'predict_async',
                            lambda path, image: requests.append(path) or True)
        win.use_default_label_checkbox.setChecked(False)
        win.single_class_mode.setChecked(False)
        win.canvas.scale = 1
        monkeypatch.setattr(win.canvas, 'offset_to_center', QPointF)
        assert win.file_path == str(images / 'a.png')
        return win, requests

    yield images, open_window
    for win in windows:
        win.set_clean()
        win.close()
    APP.processEvents()
    assert not dialogs


def dispatch(win, requests):
    win.assist.action_auto.trigger()
    return requests.pop(0)


def detection(label='face', score=0.8, box=(0, 8, 16, 24)):
    return Detection(label=label, score=score, box=box)


def install(win, requests, *detections):
    win.assist.on_prediction_ready(dispatch(win, requests), detections)


def mouse_move(canvas, x, y, button):
    position = (QPointF(x, y) + canvas.offset_to_center()) * canvas.scale
    canvas.mouseMoveEvent(QMouseEvent(QEvent.MouseMove, position, Qt.NoButton,
                                     button, Qt.NoModifier))


def key(canvas, value):
    canvas.keyPressEvent(QKeyEvent(QEvent.KeyPress, value, Qt.NoModifier))


def select(win, shape):
    win.label_list.setCurrentItem(win.shapes_to_items[shape])
    win.canvas.select_shape(shape)


def start_box(win, position=(32, 32)):
    win.actions.create.trigger()
    win.canvas.handle_drawing(QPointF(*position))
    return win.canvas.current


def finish_box(win, end=QPointF(48, 48)):
    mouse_move(win.canvas, end.x(), end.y(), Qt.NoButton)
    win.canvas.handle_drawing(end)


def draw(win, monkeypatch, label, start=(32, 32), end=(48, 48)):
    answers = []
    monkeypatch.setattr(LabelDialog, 'pop_up',
                        lambda self, *, text: answers.append(text) or label)
    shape = start_box(win, start)
    finish_box(win, QPointF(*end))
    assert len(answers) == 1 and shape.label == label
    return shape


def write_voc(path, image_path, label):
    writer = PascalVocWriter(image_path.parent.name, image_path.name, (64, 64, 3),
                             local_img_path=str(image_path))
    writer.add_bnd_box(20, 20, 28, 28, label, False)
    writer.save(target_file=str(path))


def xml_rows(path):
    return [(item.find('name').text, tuple(int(item.findtext('bndbox/' + key))
                                         for key in ('xmin', 'ymin', 'xmax', 'ymax')))
            for item in ElementTree.parse(path).getroot().findall('object')]


@pytest.mark.parametrize('trigger', ['drag', 'vertex', 'move-here', 'nudge', 'relabel'])
def test_edit_promotes_only_the_edited_shape(session, monkeypatch, trigger):
    _, open_window = session
    win, requests = open_window()
    install(win, requests, detection(), detection('truck', box=(32, 4, 44, 16)))
    shape, other = win.canvas.shapes
    canvas = win.canvas
    select(win, shape)
    before = list(shape.points)
    replies = []
    if trigger == 'drag':
        canvas.prev_point = QPointF(8, 12)
        canvas.calculate_offsets(shape, canvas.prev_point)
        mouse_move(canvas, 12, 16, Qt.LeftButton)
    elif trigger == 'vertex':
        # The hovered vertex and selected box need not belong to the same shape.
        select(win, other)
        canvas.h_shape, canvas.h_vertex = shape, 2
        mouse_move(canvas, 20, 28, Qt.LeftButton)
    elif trigger == 'move-here':
        canvas.prev_point = QPointF(8, 12)
        canvas.calculate_offsets(shape, canvas.prev_point)
        mouse_move(canvas, 8, 12, Qt.RightButton)
        mouse_move(canvas, 12, 16, Qt.RightButton)
        next(action for action in canvas.menus[1].actions()
             if action.text() == '&Move here').trigger()
    elif trigger == 'nudge':
        key(canvas, Qt.Key_Right)
    else:
        monkeypatch.setattr(LabelDialog, 'pop_up',
                            lambda self, text: replies.append(text) or 'profile')
        win.actions.edit.trigger()

    if trigger == 'relabel':
        assert replies == ['face'] and shape.label == 'profile'
    else:
        assert shape.points != before
    assert not shape.provisional and other.provisional and win.dirty
    assert win.assist._shapes == {1: other}
    assert win.assist._dismissed == {0}


@pytest.mark.parametrize('trigger', ['drag', 'vertex', 'move-here', 'nudge', 'relabel'])
def test_no_op_leaves_suggestion_provisional_and_clean(session, monkeypatch, trigger):
    _, open_window = session
    win, requests = open_window()
    install(win, requests, detection())
    shape, = win.canvas.shapes
    canvas = win.canvas
    select(win, shape)
    before = list(shape.points)
    replies = []
    if trigger in ('drag', 'move-here'):
        canvas.prev_point = QPointF(8, 12)
        canvas.calculate_offsets(shape, canvas.prev_point)
        if trigger == 'drag':
            mouse_move(canvas, 8, 12, Qt.LeftButton)
        else:
            mouse_move(canvas, 8, 12, Qt.RightButton)
            next(action for action in canvas.menus[1].actions()
                 if action.text() == '&Move here').trigger()
    elif trigger == 'vertex':
        canvas.h_shape, canvas.h_vertex = shape, 2
        mouse_move(canvas, 16, 24, Qt.LeftButton)
    elif trigger == 'nudge':
        key(canvas, Qt.Key_Left)
    else:
        monkeypatch.setattr(LabelDialog, 'pop_up',
                            lambda self, text: replies.append(text) or text)
        win.actions.edit.trigger()
        assert replies == ['face']

    assert shape.points == before and shape.label == 'face'
    assert shape.provisional and not win.dirty
    assert win.assist._shapes == {0: shape} and not win.assist._dismissed


@pytest.mark.parametrize('bulk', ['accept', 'reject'])
def test_promoted_shape_leaves_tracking_and_survives_threshold_and_bulk(session, bulk):
    _, open_window = session
    win, requests = open_window()
    install(win, requests, detection(), detection('bus', score=0.95, box=(24, 8, 40, 24)))
    promoted = win.canvas.shapes[0]
    select(win, promoted)
    key(win.canvas, Qt.Key_Right)
    assert promoted not in win.assist._shapes.values()  # AC4 invariant
    win.assist.set_threshold(0.9)
    win.assist.set_threshold(0.5)
    assert win.canvas.shapes.count(promoted) == 1
    assert [shape.label for shape in win.canvas.shapes] == ['face', 'bus']
    assert not promoted.provisional
    getattr(win.assist, 'action_' + bulk).trigger()
    assert win.canvas.shapes[0] is promoted and not promoted.provisional
    assert [shape.label for shape in win.canvas.shapes] == (['face', 'bus'] if bulk == 'accept' else ['face'])


def test_deleted_promotion_stays_deleted_after_refilter(session):
    images, open_window = session
    win, requests = open_window()
    install(win, requests, detection(), detection('bus', score=0.7, box=(24, 8, 40, 24)))
    select(win, win.canvas.shapes[0])
    key(win.canvas, Qt.Key_Right)
    win.actions.delete.trigger()
    win.assist.set_threshold(0.95)
    win.assist.set_threshold(0.5)
    assert [shape.label for shape in win.canvas.shapes] == ['bus']
    assert set(win.assist._shapes) == {1} and win.assist._dismissed == {0}
    win.assist.action_accept.trigger()
    assert win.save_file()
    assert xml_rows(images / 'a.xml') == [('bus', (24, 8, 40, 24))]


@pytest.mark.parametrize('outcome', ['ready', 'failed'])
def test_result_dispatched_in_a_cannot_reappear_after_a_b_a(session, outcome):
    images, open_window = session
    win, requests = open_window()
    path = dispatch(win, requests)
    win.open_next_image()
    assert win.file_path == str(images / 'b.png')
    win.open_prev_image()
    assert win.file_path == path
    status = win.statusBar().currentMessage()

    if outcome == 'ready':
        win.assist.on_prediction_ready(path, [detection()])
    else:
        win.assist.on_prediction_failed(path, 'old request')

    assert not win.canvas.shapes and not win.shapes_to_items
    assert win.statusBar().currentMessage() == status


@pytest.mark.parametrize('route', ['save-dir', 'save-dir-empty', 'open', 'import', 'import-absent',
                                   'close-file', 'close-window'])
def test_pending_result_drops_on_same_image_replacement(session, monkeypatch, tmp_path, route):
    images, open_window = session
    win, requests = open_window()
    if route == 'close-file':
        install(win, requests, detection('bus'))
        start_box(win)
    path = dispatch(win, requests)
    target = tmp_path / 'other'
    target.mkdir()
    expected = []
    if route in ('close-file', 'close-window'):
        if route == 'close-file':
            win.actions.close.trigger()
            assert win.file_path is None and win.canvas.current is None
        else:
            assert win.close()
            assert win.file_path == path
    elif route in ('save-dir', 'save-dir-empty'):
        if route == 'save-dir':
            write_voc(target / 'a.xml', images / 'a.png', 'car')
            expected = ['car']
        choices = []
        monkeypatch.setattr(QFileDialog, 'getExistingDirectory',
                            lambda *args: choices.append(args) or str(target))
        assert win.change_save_dir_dialog()
        assert len(choices) == 1
    else:
        choices = []
        if route == 'open':
            annotation = target / 'external.xml'
            write_voc(annotation, images / 'a.png', 'car')
            action = win.open_annotation_dialog
            expected = ['car']
        else:
            annotation = target / 'external.json'
            filename = 'a.png' if route == 'import' else 'b.png'
            writer = COCOWriter('images', filename, (64, 64, 3),
                                local_img_path=str(images / filename))
            writer.add_bnd_box(20, 20, 28, 28, 'car', False)
            writer.save(class_list=['car'], target_file=str(annotation))
            action = win.import_coco_dialog
            if route == 'import':
                expected = ['car']
        monkeypatch.setattr(QFileDialog, 'getOpenFileName',
                            lambda *args: choices.append(args) or (str(annotation), ''))
        assert action()
        assert len(choices) == 1
    win.assist.on_prediction_ready(path, [detection()])

    assert [shape.label for shape in win.canvas.shapes] == expected
    assert list(win.shapes_to_items) == win.canvas.shapes


@pytest.mark.parametrize('exit_', ['escape', 'degenerate', 'navigate', 'rerun'])
def test_result_held_while_drawing_drains_or_is_invalidated(session, exit_):
    _, open_window = session
    win, requests = open_window()
    path = dispatch(win, requests)
    drawing = start_box(win)
    win.assist.on_prediction_ready(path, [detection()])
    assert win.canvas.current is drawing and drawing is not None
    assert not win.canvas.shapes
    expected = ['face']
    if exit_ == 'escape':
        key(win.canvas, Qt.Key_Escape)
    elif exit_ == 'degenerate':
        finish_box(win, QPointF(32, 32))
    elif exit_ == 'navigate':
        win.open_next_image()
        win.open_prev_image()
        expected = []
    else:
        newer = dispatch(win, requests)
        key(win.canvas, Qt.Key_Escape)
        assert not win.canvas.shapes
        win.assist.on_prediction_ready(newer, [detection('person')])
        expected = ['person']

    assert win.canvas.current is None
    assert [shape.label for shape in win.canvas.shapes] == expected
    assert not win.dirty


def test_threshold_waits_for_canvas_current_to_end(session):
    _, open_window = session
    win, requests = open_window()
    install(win, requests, detection(score=0.4))
    drawing = start_box(win)
    win.assist._threshold_slider.setValue(30)

    assert win.canvas.current is drawing and drawing is not None
    assert not win.canvas.shapes
    key(win.canvas, Qt.Key_Escape)
    assert [shape.label for shape in win.canvas.shapes] == ['face']


@pytest.mark.parametrize('answer', ['manual', None], ids=['label', 'cancel'])
def test_new_shape_drawing_dialog_drains_and_labels_the_finalised_shape(session, monkeypatch, answer):
    images, open_window = session
    win, requests = open_window()
    old = draw(win, monkeypatch, 'car', start=(20, 24), end=(28, 30))
    path = dispatch(win, requests)
    drawing = start_box(win)
    snapshots = []

    def label(self, *, text):
        win.assist.on_prediction_ready(path, [detection()])
        snapshots.append((text, list(win.canvas.shapes), drawing.label))
        # Reordering existing boxes must have no bearing on which one gets the answer.
        win.canvas.shapes[:] = [drawing] + [shape for shape in win.canvas.shapes if shape is not drawing]
        return answer

    monkeypatch.setattr(LabelDialog, 'pop_up', label)
    finish_box(win)

    assert snapshots == [('car', [old, drawing], None)]
    assert win.canvas.shapes == ([drawing, old] if answer else [old]) + win.assist.provisional_shapes()
    assert [shape.label for shape in win.assist.provisional_shapes()] == ['face']
    assert (drawing in win.shapes_to_items) == bool(answer)
    assert win.save_file()
    expected = [('manual', (32, 32, 48, 48))] if answer else []
    expected.append(('car', (20, 24, 28, 30)))
    assert xml_rows(images / 'a.xml') == expected


@pytest.mark.parametrize('route', ['threshold', 'clear', 'result', 'replacement'])
@pytest.mark.parametrize('answer', ['portrait', None], ids=['label', 'cancel'])
def test_relabel_dialog_holds_removals_and_insertions(session, monkeypatch, tmp_path, route, answer):
    _, open_window = session
    win, requests = open_window()
    install(win, requests, detection('face', score=0.7))
    face, = win.canvas.shapes
    select(win, face)
    item = win.shapes_to_items[face]
    snapshots = []

    def relabel(self, text):
        if route == 'threshold':
            win.assist._threshold_slider.setValue(90)
        elif route == 'clear':
            dispatch(win, requests)
        else:
            result_path = dispatch(win, requests)
            snapshots.append((list(win.canvas.shapes), face in win.shapes_to_items))
            win.assist.on_prediction_ready(result_path, [detection('person')])
            if route == 'replacement':
                win.change_save_dir_dialog()
        snapshots.append((list(win.canvas.shapes), face in win.shapes_to_items))
        return answer

    choices = []
    if route == 'replacement':
        target = tmp_path / 'other'
        target.mkdir()
        monkeypatch.setattr(QFileDialog, 'getExistingDirectory',
                            lambda *args: choices.append(args) or str(target))
    monkeypatch.setattr(LabelDialog, 'pop_up', relabel)
    win.actions.edit.trigger()

    assert snapshots == [([face], True)] * (2 if route in ('result', 'replacement') else 1)
    if route == 'replacement':
        assert len(choices) == 1
    if answer:
        assert win.shapes_to_items[face] is item and face.label == answer and not face.provisional
    should_keep_face = bool(answer) or route == 'replacement'
    expected = ([answer or 'face'] if should_keep_face else []) + (['person'] if route == 'result' else [])
    assert [shape.label for shape in win.canvas.shapes] == expected


@pytest.mark.parametrize('route', ['accept', 'edit'])
def test_discarded_ai_class_never_reaches_yolo_classes(session, monkeypatch, tmp_path, route):
    images, open_window = session
    win, requests = open_window()
    install(win, requests, detection('face'))
    if route == 'accept':
        win.assist.action_accept.trigger()
    else:
        select(win, win.canvas.shapes[0])
        key(win.canvas, Qt.Key_Right)
    assert win.dirty and 'face' in win.label_hist
    target = tmp_path / 'new-labels'
    target.mkdir()
    choices, prompts = [], []
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory',
                        lambda *args: choices.append(args) or str(target))
    monkeypatch.setattr(win, 'discard_changes_dialog',
                        lambda: prompts.append(win.default_save_dir) or QMessageBox.No)
    assert win.change_save_dir_dialog()
    assert len(choices) == len(prompts) == 1 and not win.canvas.shapes
    win.set_format(FORMAT_YOLO)
    draw(win, monkeypatch, '버스')

    assert win.save_file()

    assert (target / 'classes.txt').read_text(encoding='utf-8').splitlines() == ['car', 'person', '버스']
    assert (target / 'a.txt').read_text(encoding='utf-8').split()[0] == '2'
    assert not (images / 'classes.txt').exists() and not (images / 'a.txt').exists()


@pytest.mark.parametrize('existing', [False, True], ids=['new-install', 'existing-user'])
def test_state_reach_only_promoted_boxes_persist(session, tmp_path, existing):
    images, open_window = session
    annotation = images / 'a.xml'
    settings_path = tmp_path / '.labelImgSettings.pkl'
    expected = []
    if existing:
        write_voc(annotation, images / 'a.png', 'car')
        expected.append(('car', (20, 20, 28, 28)))
        settings = Settings()
        settings[SETTING_CONF_THRESHOLD] = 0.63
        assert settings.save()
    else:
        assert not settings_path.exists() and not annotation.exists()
    win, requests = open_window()
    install(win, requests, detection('face'), detection('bus', 0.75, (32, 8, 48, 24)))
    promoted, provisional = win.assist.provisional_shapes()
    select(win, promoted)
    key(win.canvas, Qt.Key_Right)
    assert win.save_file()

    expected.append(('face', (1, 8, 17, 24)))
    assert xml_rows(annotation) == expected
    assert provisional.provisional
    assert win.close()
    saved = Settings()
    assert saved.load()
    assert saved.get(SETTING_CONF_THRESHOLD) == (0.63 if existing else 0.5)
    assert SETTING_MODEL_BACKEND not in saved.data


@pytest.mark.parametrize('label', ['', ' \t'], ids=['empty', 'whitespace'])
def test_blank_class_slot_never_becomes_an_ai_suggestion(session, caplog, label):
    _, open_window = session
    win, requests = open_window()
    install(win, requests, Detection(label=label, score=0.9, box=(8, 8, 16, 16), class_id=1))
    run_status = win.statusBar().currentMessage()

    assert not win.assist.provisional_shapes()
    assert not win.assist.action_accept.isEnabled()
    assert win.assist.accept_all() == 0
    assert not win.dirty
    assert 'Skipping detection for class ID 1 with a blank label' in caplog.messages
    assert run_status == '0 suggestion(s) at >=50% (1 found), 1 skipped: blank class name'


@pytest.mark.parametrize('name', [b'bus', b'  bus  '], ids=['bus', 'surrounding-spaces'])
def test_ai_yolo_save_preserves_class_id_after_blank_slot(session, tmp_path, name):
    images, open_window = session
    (tmp_path / 'predefined_classes.txt').write_bytes(b'car\n')
    classes = images / 'classes.txt'
    classes_bytes = b'car\n\n' + name + b'\n'
    classes.write_bytes(classes_bytes)
    win, requests = open_window()
    win.set_format(FORMAT_YOLO)

    # YOLOv5 rows contain center, dimensions, objectness, then class scores.
    raw = [[[16, 16, 8, 8, 1, 0.1, 0.9, 0.1],
            [40, 40, 8, 8, 1, 0.1, 0.1, 0.8]]]
    detections = postprocess(raw, 64, 64, 64, 64, layout=LAYOUT_V5,
                             class_names=load_classes_txt(classes))
    assert [d.class_id for d in detections] == [1, 2]
    install(win, requests, *detections)
    assert win.statusBar().currentMessage() == (
        '1 suggestion(s) at >=50% (2 found), 1 skipped: blank class name')
    win.assist.action_accept.trigger()

    annotation = images / 'a.txt'
    assert not annotation.exists()
    assert win.save_file()
    rows = annotation.read_text(encoding='utf-8').splitlines()
    assert [int(row.split()[0]) for row in rows] == [2]
    assert [shape.label for shape in win.canvas.shapes] == [name.decode('utf-8')]
    assert classes.read_bytes() == classes_bytes


def test_prediction_status_has_no_skip_suffix_for_non_blank_class(session):
    _, open_window = session
    win, requests = open_window()
    install(win, requests, detection())

    threshold = win.assist._threshold_text()
    assert win.statusBar().currentMessage() == f'1 suggestion(s) at >={threshold} (1 found)'


def test_below_threshold_non_blank_detection_is_not_reported_as_blank_skipped(session):
    _, open_window = session
    win, requests = open_window()
    detection_below_threshold = detection(score=0.1)
    install(win, requests, detection_below_threshold)

    assert win.statusBar().currentMessage().endswith('(1 found)')
    assert 'skipped' not in win.statusBar().currentMessage()


def test_detection_equal_to_threshold_remains_visible(session):
    _, open_window = session
    win, requests = open_window()
    win.assist.set_threshold(0.8)
    install(win, requests, detection(score=0.8))

    assert len(win.canvas.shapes) == 1
    assert win.statusBar().currentMessage().startswith('1 suggestion(s)')


def test_threshold_refilter_does_not_clear_an_existing_document_edit(session):
    _, open_window = session
    win, requests = open_window()
    install(win, requests, detection(score=0.8))
    win.set_dirty()

    win.assist.set_threshold(0.9)

    assert win.dirty
    assert win.canvas.shapes == []
