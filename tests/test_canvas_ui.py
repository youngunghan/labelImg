"""Canvas and MainWindow behavior through Qt events and actions."""

import sys
from xml.etree import ElementTree

import pytest
from PyQt5 import sip
from PyQt5.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt5.QtGui import QFocusEvent, QImage, QKeyEvent, QKeySequence, QMouseEvent, QWheelEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QColorDialog, QDialog, QFileDialog, QInputDialog, QMessageBox, QToolButton

import labelImg
from labelImg import get_main_app
from libs.coco_io import COCO_DEFAULT_DATASET_NAME
from libs.constants import FORMAT_COCO, FORMAT_CREATEML, FORMAT_PASCALVOC, FORMAT_YOLO, SETTING_DRAW_SQUARE
from libs.inference.stub import StubBackend
from libs.inference.types import Detection
from libs.labelFile import LabelFile
from libs.labelDialog import LabelDialog
from libs.settings import Settings


FORMATS = {
    FORMAT_PASCALVOC: ('{stem}.xml', 'save_pascal_voc_format'),
    FORMAT_YOLO: ('{stem}.txt', 'save_yolo_format'),
    FORMAT_CREATEML: ('{stem}.json', 'save_create_ml_format'),
    FORMAT_COCO: (COCO_DEFAULT_DATASET_NAME, 'save_coco_format'),
}
CLASSES = ['car', 'legacy']


@pytest.fixture
def ui(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    dialogs, labels, exceptions, windows = [], [], [], []

    def reply(calls, name, answer):
        def record(*args, **kwargs):
            calls.append(name)
            return answer
        return record

    for name in ('warning', 'information', 'question', 'about', 'aboutQt'):
        monkeypatch.setattr(QMessageBox, name, reply(dialogs, name, QMessageBox.Cancel))
    monkeypatch.setattr(QMessageBox, 'exec_',
                        lambda box: dialogs.append((box.windowTitle(), box.text())) or QMessageBox.Cancel)
    monkeypatch.setattr(QMessageBox, 'critical',
                        lambda parent, title, message, *args: dialogs.append((title, message)) or QMessageBox.Cancel)
    for name, answer in (('getExistingDirectory', ''), ('getOpenFileName', ('', '')),
                         ('getSaveFileName', ('', '')), ('exec_', QDialog.Rejected)):
        monkeypatch.setattr(QFileDialog, name, reply(dialogs, name, answer))
    monkeypatch.setattr(QInputDialog, 'getMultiLineText', reply(dialogs, 'input', ('', False)))
    monkeypatch.setattr(QDialog, 'exec_', reply(dialogs, 'dialog', QDialog.Rejected))
    # Keep the unused color picker a Qt dialog without relying on private layout indices.
    monkeypatch.setattr(labelImg, 'ColorDialog', QColorDialog)
    monkeypatch.setattr(LabelDialog, 'pop_up', reply(labels, 'label', 'car'))
    monkeypatch.setattr(sys, 'excepthook', lambda _, error, __: exceptions.append(error))

    images = tmp_path / 'images'
    images.mkdir()
    image = QImage(640, 480, QImage.Format_RGB32)
    image.fill(Qt.white)
    for name in ('a.png', 'b.png'):
        assert image.save(str(images / name))
    classes = tmp_path / 'classes.txt'
    classes.write_text(''.join(name + '\n' for name in CLASSES), encoding='utf-8')

    def open_window(saved_square=None):
        if saved_square is not None:
            settings = Settings()
            settings[SETTING_DRAW_SQUARE] = saved_square
            assert settings.save()
        _, window = get_main_app(['labelImg.py', str(images), str(classes), str(images)])
        windows.append(window)
        window.resize(800, 600)
        app.setActiveWindow(window)
        window.canvas.setFocus()
        app.processEvents()
        window.set_zoom(200)
        app.processEvents()
        assert window.canvas.hasFocus()
        return window

    yield open_window, images, labels, dialogs
    for window in windows:
        window.set_clean()
        window.close()
    app.processEvents()
    assert exceptions == []


def _mouse(canvas, event_type, point, button=Qt.NoButton, buttons=Qt.NoButton):
    QApplication.sendEvent(canvas, QMouseEvent(event_type, QPointF(point), button, buttons,
                                                Qt.NoModifier))


def _widget_pos(canvas, x, y):
    return ((QPointF(x, y) + canvas.offset_to_center()) * canvas.scale).toPoint()


def _draw_box(window, screen_delta=QPoint(80, 80), origin=(50, 50)):
    canvas = window.canvas
    canvas.setFocus()
    QTest.keyClick(canvas, Qt.Key_W)
    assert canvas.drawing()
    start = _widget_pos(canvas, *origin)
    _mouse(canvas, QEvent.MouseButtonPress, start, Qt.LeftButton, Qt.LeftButton)
    end = start + screen_delta
    _mouse(canvas, QEvent.MouseMove, end, buttons=Qt.LeftButton)
    _mouse(canvas, QEvent.MouseButtonRelease, end, Qt.LeftButton)


def _drag_vertex(canvas, start, end):
    start, end = _widget_pos(canvas, *start), _widget_pos(canvas, *end)
    _mouse(canvas, QEvent.MouseMove, start)
    _mouse(canvas, QEvent.MouseButtonPress, start, Qt.LeftButton, Qt.LeftButton)
    _mouse(canvas, QEvent.MouseMove, end, buttons=Qt.LeftButton)
    _mouse(canvas, QEvent.MouseButtonRelease, end, Qt.LeftButton)


def _annotation_path(images, format_, stem='a'):
    return images / FORMATS[format_][0].format(stem=stem)


def _write_reference(images, format_, *boxes, stem='a', verified=False):
    """Run the unchanged format writer with explicit (label, bounds) inputs."""
    path = _annotation_path(images, format_, stem)
    image_path = str(images / (stem + '.png'))
    shapes = [dict(label=label, points=[(float(x1), float(y1)), (float(x2), float(y1)),
                                       (float(x2), float(y2)), (float(x1), float(y2))],
                   difficult=False)
              for label, (x1, y1, x2, y2) in boxes]
    writer = LabelFile()
    writer.verified = verified
    arguments = () if format_ == FORMAT_PASCALVOC else (CLASSES,)
    getattr(writer, FORMATS[format_][1])(str(path), shapes, image_path, None, *arguments)
    return path.read_bytes()


def _assert_box_refusal(window, dialogs, shape, coordinates):
    assert window.canvas.selected_shape is shape
    assert window.current_item() is window.shapes_to_items[shape]
    assert window.canvas.isVisible(shape)
    (title, message), = dialogs
    assert title == 'Error saving label data'
    assert f'"{shape.label}"' in message and coordinates in message
    assert 'Resize it before saving.' in message
    assert window.dirty and window.actions.save.isEnabled()


def test_copy_here_selects_duplicate_and_loaded_image(ui, monkeypatch):
    open_window, _, _, dialogs = ui
    window = open_window()
    _draw_box(window)
    canvas = window.canvas
    original, = canvas.shapes
    files = window.file_list_widget
    QTest.mouseClick(files.viewport(), Qt.LeftButton, pos=files.visualItemRect(files.item(1)).center())
    assert files.currentRow() == 1 and window.cur_img_idx == 0

    menu = canvas.menus[1]
    shown = []

    def copy_here(position):
        shown.append(position)
        action = next(action for action in menu.actions() if action.text() == '&Copy here')
        action.trigger()
        return action

    monkeypatch.setattr(menu, 'exec_', copy_here)
    start = _widget_pos(canvas, 70, 70)
    _mouse(canvas, QEvent.MouseButtonPress, start, Qt.RightButton, Qt.RightButton)
    for x, y in ((72, 72), (120, 120)):
        _mouse(canvas, QEvent.MouseMove, _widget_pos(canvas, x, y), buttons=Qt.RightButton)
    _mouse(canvas, QEvent.MouseButtonRelease, _widget_pos(canvas, 120, 120), Qt.RightButton)

    assert len(shown) == 1
    assert len(canvas.shapes) == 2
    duplicate = canvas.shapes[-1]
    assert canvas.selected_shape is duplicate and duplicate.points != original.points
    assert window.label_list.selectedItems() == [window.shapes_to_items[duplicate]]
    assert files.selectedItems() == [files.item(0)]
    assert dialogs == []


@pytest.mark.parametrize('saved_square', [None, False, True], ids=['fresh', 'saved-off', 'saved-on'])
def test_ctrl_from_focused_canvas_restores_draw_mode(ui, saved_square):
    open_window, _, _, dialogs = ui
    window = open_window(saved_square)
    canvas = window.canvas
    assert window.draw_squares_option.isChecked() is bool(saved_square)
    assert canvas.draw_square is bool(saved_square)
    QTest.keyPress(canvas, Qt.Key_Control)
    assert canvas.draw_square is True
    QTest.keyRelease(canvas, Qt.Key_Control)
    assert canvas.draw_square is bool(saved_square)
    assert dialogs == []


@pytest.mark.parametrize(('saved_square', 'canvas_focused'), [
    pytest.param(False, True, id='saved-off'),
    pytest.param(True, True, id='saved-on'),
    pytest.param(False, False, id='file-list-focused'),
])
def test_ctrl_released_in_dialog_restores_draw_mode(ui, saved_square, canvas_focused):
    open_window, _, _, dialogs = ui
    window = open_window(saved_square)
    canvas = window.canvas
    app = QApplication.instance()
    focus = canvas if canvas_focused else window.file_list_widget
    focus.setFocus()
    assert focus.hasFocus()
    QTest.keyPress(focus, Qt.Key_Control)
    assert canvas.draw_square

    dialog = QDialog(window)
    dialog.setModal(True)
    dialog.show()
    try:
        app.setActiveWindow(dialog)
        app.processEvents()
        assert dialog.isActiveWindow()
        QTest.keyRelease(dialog, Qt.Key_Control)
    finally:
        dialog.close()
        app.setActiveWindow(window)
        canvas.setFocus()
        app.processEvents()

    _draw_box(window, QPoint(120, 40))
    shape, = canvas.shapes
    bounds = shape.bounding_rect()
    assert (bounds.width(), bounds.height()) == (20 if saved_square else 60, 20)
    assert dialogs == []


def test_canvas_focus_loss_restores_draw_mode(ui):
    open_window, _, _, _ = ui
    window = open_window(False)
    canvas = window.canvas
    QTest.keyPress(canvas, Qt.Key_Control)
    assert canvas.draw_square
    window.file_list_widget.setFocus()
    try:
        assert window.isActiveWindow() and window.file_list_widget.hasFocus()
        assert not canvas.draw_square
    finally:
        QTest.keyRelease(window.file_list_widget, Qt.Key_Control)


@pytest.fixture(scope='session')
def restore_events_app():
    # Keep the application alive for later Qt tests in the same pytest run.
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize('event_type', [QEvent.ActivationChange, QEvent.FocusOut], ids=['activation', 'focus-out'])
@pytest.mark.parametrize(('attribute', 'deleted'), [
    pytest.param('canvas', False, id='missing-canvas'),
    pytest.param('draw_squares_option', False, id='missing-option'),
    pytest.param('canvas', True, id='deleted-canvas'),
    pytest.param('draw_squares_option', True, id='deleted-option'),
])
def test_draw_mode_restore_skips_unavailable_widgets(restore_events_app, tmp_path, monkeypatch, event_type,
                                                     attribute, deleted):
    exceptions = []
    messages = []
    monkeypatch.setattr(QMessageBox, 'critical',
                        lambda *args: messages.append(args) or QMessageBox.Ok)
    monkeypatch.setattr(sys, 'excepthook', lambda _, error, __: exceptions.append(error))
    monkeypatch.setattr(labelImg, 'ColorDialog', QColorDialog)
    window = labelImg.MainWindow(default_prefdef_class_file=str(tmp_path / 'classes.txt'))
    canvas = window.canvas
    canvas.set_drawing_shape_to_square(True)
    try:
        with monkeypatch.context() as patch:
            if deleted:
                # Keep the original canvas alive so Qt can deliver its focus event.
                child = type(getattr(window, attribute))(window)
                if attribute == 'canvas':
                    child.set_drawing_shape_to_square(True)
                sip.delete(child)
                patch.setattr(window, attribute, child)
            else:
                patch.delattr(window, attribute)

            if event_type == QEvent.ActivationChange:
                patch.setattr(window, 'isActiveWindow', lambda: False)
                restore_events_app.sendEvent(window, QEvent(event_type))
            else:
                restore_events_app.sendEvent(canvas, QFocusEvent(event_type))

        assert canvas.draw_square
        if deleted and attribute == 'canvas':
            assert child.draw_square
    finally:
        sip.delete(window)
    assert exceptions == []


def test_verify_accessible_in_advanced_mode(ui):
    open_window, images, _, dialogs = ui
    window = open_window()
    _draw_box(window)
    window.actions.advancedMode.trigger()
    assert window.advanced()
    buttons = [window.tools.widgetForAction(action) for action in window.tools.actions()]
    toolbar_verify = next((button.defaultAction() for button in buttons
                           if isinstance(button, QToolButton) and button.defaultAction() is not None
                           and button.defaultAction().shortcut() == QKeySequence(Qt.Key_Space)), None)
    assert toolbar_verify is not None
    assert toolbar_verify in window.menus.edit.actions()
    assert not window.canvas.verified
    QTest.keyClick(window.canvas, Qt.Key_Space)
    assert window.canvas.verified and not window.dirty
    assert ElementTree.parse(images / 'a.xml').getroot().get('verified') == 'yes'
    assert dialogs == []


def test_box_creation_rejects_dimensions_under_one_image_pixel(ui):
    open_window, images, labels, dialogs = ui
    window = open_window()
    for dx, dy in ((0, 40), (40, 0)):
        _draw_box(window, QPoint(dx, dy))
        assert window.canvas.current is None
        assert window.canvas.shapes == [], (dx, dy)
        assert not window.dirty and not window.actions.save.isEnabled()
    assert labels == []

    _draw_box(window, QPoint(1, 1))
    shape, = window.canvas.shapes
    assert (shape.bounding_rect().width(), shape.bounding_rect().height()) == (1, 1)
    assert labels == ['label']
    window.actions.save.trigger()
    assert len(ElementTree.parse(images / 'a.xml').findall('object')) == 1
    assert dialogs == []


def test_canvas_rejected_polygon_clears_hiding_and_cancel_signal(ui):
    open_window, _, _, _ = ui
    window = open_window()
    canvas = window.canvas
    emitted = []
    canvas.drawingPolygon.connect(emitted.append)
    canvas.hide_background = True
    _draw_box(window, QPoint(0, 40))
    assert canvas._hide_background is False
    assert emitted == [True, False]

    _draw_box(window)
    shape, = canvas.shapes
    emitted.clear()
    canvas.cancel_new_shape(shape)
    assert shape not in canvas.shapes
    assert emitted == [False]


def test_wheel_remainder_resets_when_scroll_direction_changes(ui):
    open_window, _, _, _ = ui
    canvas = open_window().canvas
    assert canvas._wheel_step(Qt.Vertical, 70) == 0
    assert canvas._wheel_step(Qt.Vertical, -70) == 0
    assert canvas._wheel_remainders[Qt.Vertical] == -70
    assert canvas._wheel_step(Qt.Vertical, -60) == -120
    assert canvas._wheel_remainders[Qt.Vertical] == -10


def test_canvas_ignores_unhandled_key_press(ui):
    open_window, _, _, _ = ui
    event = QKeyEvent(QEvent.KeyPress, Qt.Key_F2, Qt.NoModifier)

    open_window().canvas.keyPressEvent(event)

    assert not event.isAccepted()


def test_deactivation_restores_square_mode_when_canvas_is_not_focused(ui, monkeypatch):
    open_window, _, _, _ = ui
    window = open_window(saved_square=True)
    other = window.label_list
    other.setFocus()
    QApplication.processEvents()
    assert not window.canvas.hasFocus()
    window.canvas.set_drawing_shape_to_square(False)
    monkeypatch.setattr(window, 'isActiveWindow', lambda: False)
    QApplication.sendEvent(window, QEvent(QEvent.ActivationChange))
    assert window.canvas.draw_square
    assert window.draw_squares_option.isChecked()


def test_edit_label_abandons_replaced_item_after_dialog(ui, monkeypatch):
    open_window, _, _, _ = ui
    window = open_window()
    _draw_box(window)
    shape, = window.canvas.shapes
    old_item = window.shapes_to_items[shape]
    window.label_list.setCurrentItem(old_item)
    old_image = window.file_path
    window.canvas.set_editing(True)

    def replace_document(_original):
        assert window.load_file(str(window.m_img_list[1]))
        return 'renamed'

    monkeypatch.setattr(window.label_dialog, 'pop_up', replace_document)
    window.edit_label()
    assert window.file_path != old_image
    assert old_item not in window.items_to_shapes
    assert not window.dirty


def test_new_shape_abandons_canvas_shape_removed_during_label_dialog(ui, monkeypatch):
    open_window, _, labels, _ = ui
    window = open_window()
    window.use_default_label_checkbox.setChecked(False)
    canvas = window.canvas
    from libs.shape import Shape
    shape = Shape()
    shape.add_point(QPointF(10, 10))
    shape.add_point(QPointF(30, 10))
    shape.add_point(QPointF(30, 30))
    shape.add_point(QPointF(10, 30))
    shape.close()
    canvas.shapes.append(shape)

    def replace_document(**_kwargs):
        assert window.load_file(str(window.m_img_list[1]))
        return 'stale label'

    monkeypatch.setattr(LabelDialog, 'pop_up', lambda self, **kwargs: replace_document(**kwargs))
    window.new_shape(shape)
    assert window.canvas.shapes == []
    assert window.label_list.count() == 0
    assert labels == []


def test_promote_shape_does_not_restyle_or_register_committed_box(ui):
    open_window, _, _, _ = ui
    window = open_window()
    _draw_box(window)
    shape, = window.canvas.shapes
    before = shape.label, shape.line_color, shape.fill_color, list(window.label_hist)
    window.set_clean()

    assert window.assist.promote_shape(shape) is False

    assert (shape.label, shape.line_color, shape.fill_color, list(window.label_hist)) == before
    assert not window.dirty


def test_rejected_draw_shows_background_shapes(ui):
    open_window, _, labels, dialogs = ui
    window = open_window(False)
    canvas = window.canvas
    window.set_zoom(300)
    _draw_box(window)
    background, = canvas.shapes
    canvas.hide_background_shapes(True)
    sample = _widget_pos(canvas, 65, 50)
    visible = canvas.grab().toImage().pixel(sample)

    QTest.keyClick(canvas, Qt.Key_W)
    assert canvas.drawing()
    start = _widget_pos(canvas, 120, 120)
    _mouse(canvas, QEvent.MouseButtonPress, start, Qt.LeftButton, Qt.LeftButton)
    assert canvas.grab().toImage().pixel(sample) != visible
    end = start + QPoint(1, 40)
    _mouse(canvas, QEvent.MouseMove, end, buttons=Qt.LeftButton)
    _mouse(canvas, QEvent.MouseButtonRelease, end, Qt.LeftButton)

    assert canvas.current is None and canvas.shapes == [background]
    assert canvas.grab().toImage().pixel(sample) == visible
    assert labels == ['label'] and dialogs == []


@pytest.mark.parametrize('format_', FORMATS)
@pytest.mark.parametrize('edit', ['draw', 'nudge', 'duplicate', 'resize'])
def test_rounded_edge_edits_save_master_geometry(ui, format_, edit):
    open_window, images, _, dialogs = ui
    path = _annotation_path(images, format_)
    box = ('car', (0, 30, 2, 70))
    expected_boxes = {'draw': [box], 'nudge': [box], 'resize': [box],
                      'duplicate': [('car', (2, 32, 4, 72)), box]}
    expected = _write_reference(images, format_, *expected_boxes[edit])
    path.unlink()
    window = open_window()
    window.set_format(format_)
    canvas = window.canvas
    if edit == 'draw':
        _draw_box(window, QPoint(3, 80), origin=(0, 30))
    elif edit == 'nudge':
        _draw_box(window, QPoint(3, 80), origin=(1, 30))
        QTest.mouseClick(canvas, Qt.LeftButton, pos=_widget_pos(canvas, 2, 50))
        QTest.keyClick(canvas, Qt.Key_Left)
    elif edit == 'duplicate':
        _draw_box(window, QPoint(3, 80), origin=(2, 32))
        QTest.mouseClick(canvas, Qt.LeftButton, pos=_widget_pos(canvas, 3, 52))
        QTest.keyClick(canvas, Qt.Key_D, Qt.ControlModifier)
    else:
        _draw_box(window, origin=(0, 30))
        _drag_vertex(canvas, (40, 30), (1.5, 30))
    assert [(shape.label, window._shape_bounds(shape)) for shape in canvas.shapes] == expected_boxes[edit]
    window.actions.save.trigger()
    assert not window.dirty and dialogs == []
    assert path.read_bytes() == expected


@pytest.mark.parametrize('format_', FORMATS)
@pytest.mark.parametrize('route', ['save', 'verify', 'next', 'prev'])
def test_untouched_legacy_box_survives_saving_another_edit(ui, format_, route):
    open_window, images, _, dialogs = ui
    stem = 'b' if route == 'prev' else 'a'
    path = _annotation_path(images, format_, stem)
    legacy = ('legacy', (12, 20, 12.5 if format_ == FORMAT_CREATEML else 12, 60))
    expected = _write_reference(images, format_, legacy, ('car', (51, 50, 91, 90)),
                                stem=stem, verified=route == 'verify')
    path.unlink()
    before = _write_reference(images, format_, legacy, ('car', (50, 50, 90, 90)), stem=stem)
    window = open_window()
    if route == 'prev':
        QTest.keyClick(window.canvas, Qt.Key_D)
    assert window.file_path == str(images / (stem + '.png'))
    assert window.actions.save_format.text() == format_
    assert path.read_bytes() == before
    old, normal = window.canvas.shapes
    assert (old.label, window._shape_bounds(old)) == legacy
    QTest.mouseClick(window.canvas, Qt.LeftButton, pos=_widget_pos(window.canvas, 70, 70))
    assert window.canvas.selected_shape is normal
    QTest.keyClick(window.canvas, Qt.Key_Right)
    assert window.dirty
    if route == 'verify':
        QTest.keyClick(window.canvas, Qt.Key_Space)
        assert window.canvas.verified
    elif route == 'save':
        QTest.keyClick(window.canvas, Qt.Key_S, Qt.ControlModifier)
    else:
        window.auto_saving.trigger()
        QTest.keyClick(window.canvas, Qt.Key_D if route == 'next' else Qt.Key_A)
        assert window.file_path == str(images / ('b.png' if route == 'next' else 'a.png'))
    assert not window.dirty and dialogs == []
    assert path.read_bytes() == expected and expected != before
    if format_ == FORMAT_YOLO:
        assert (images / 'classes.txt').read_bytes() == b'car\nlegacy\n'


@pytest.mark.parametrize('format_', FORMATS)
def test_moving_a_loaded_degenerate_box_requires_repair(ui, format_):
    open_window, images, _, dialogs = ui
    path = _annotation_path(images, format_)
    before = _write_reference(images, format_, ('legacy', (12, 20, 12, 60)))
    window = open_window()
    shape, = window.canvas.shapes
    _mouse(window.canvas, QEvent.MouseMove, _widget_pos(window.canvas, 12, 20))
    QTest.mouseClick(window.canvas, Qt.LeftButton, pos=_widget_pos(window.canvas, 12, 20))
    assert window.canvas.selected_shape is shape
    QTest.keyClick(window.canvas, Qt.Key_Right)
    assert window._shape_bounds(shape) == (13, 20, 13, 60)
    window.actions.save.trigger()
    _assert_box_refusal(window, dialogs, shape, '(13, 20)–(13, 60)')
    assert path.read_bytes() == before


@pytest.mark.parametrize('format_', FORMATS)
def test_boundary_height_is_checked_before_overwrite(ui, monkeypatch, format_):
    open_window, images, _, dialogs = ui
    window = open_window()
    window.set_format(format_)
    path = _annotation_path(images, format_)
    _draw_box(window, QPoint(80, 2), origin=(30, 0))
    shape, = window.canvas.shapes
    assert window._shape_bounds(shape) == (30, 0, 70, 1)
    if format_ in (FORMAT_CREATEML, FORMAT_YOLO):
        window.actions.save.trigger()
        assert not window.dirty and dialogs == []
        output = path.read_bytes()
        assert output == _write_reference(images, format_, ('car', (30, 0, 70, 1)))
        return

    # This destination appeared after the image was opened and would prompt for overwrite.
    before = _write_reference(images, format_, ('legacy', (12, 20, 22, 60)))
    item = window.shapes_to_items[shape]
    item.setCheckState(Qt.Unchecked)
    assert not window.canvas.isVisible(shape)
    if format_ == FORMAT_PASCALVOC:
        picked = []

        def accept_picker(dialog):
            picked.append(dialog.testOption(QFileDialog.DontConfirmOverwrite))
            monkeypatch.setattr(dialog, 'selectedFiles', lambda: [str(path)])
            return QDialog.Accepted

        monkeypatch.setattr(QFileDialog, 'exec_', accept_picker)
        window.actions.saveAs.trigger()
        assert picked == [True]
    else:
        window.actions.save.trigger()
    _assert_box_refusal(window, dialogs, shape, '(30, 0)–(70, 1)')
    assert 'after this format clamps it at the image edge' in dialogs[0][1]
    assert path.read_bytes() == before


@pytest.mark.parametrize('format_', FORMATS)
def test_accept_all_names_degenerate_detection_and_keeps_annotation_bytes(ui, monkeypatch, format_):
    open_window, images, _, dialogs = ui
    path = _annotation_path(images, format_)
    before = _write_reference(images, format_, ('car', (50, 50, 90, 90)))
    window = open_window()
    window.assist.set_backend(StubBackend())
    requests = []
    monkeypatch.setattr(window.inference_service, 'predict_async', lambda path, image: requests.append(path) or True)
    window.assist.action_auto.trigger()
    request, = requests
    window.inference_service.predictionReady.emit(request, [Detection('flat', (24, 30, 24, 60), 0.9)])
    normal, detection = window.canvas.shapes
    assert detection.provisional
    window.assist.action_accept.trigger()
    assert not detection.provisional
    QTest.mouseClick(window.canvas, Qt.LeftButton, pos=_widget_pos(window.canvas, 70, 70))
    assert window.canvas.selected_shape is normal
    QTest.keyClick(window.canvas, Qt.Key_S, Qt.ControlModifier)
    _assert_box_refusal(window, dialogs, detection, '(24, 30)–(24, 60)')
    assert 'would be smaller than one pixel in this format' in dialogs[0][1]
    assert path.read_bytes() == before
    if format_ == FORMAT_YOLO:
        assert (images / 'classes.txt').read_bytes() == b'car\nlegacy\n'


def test_previous_image_copy_is_new_geometry(ui):
    open_window, images, _, dialogs = ui
    before = _write_reference(images, FORMAT_PASCALVOC, ('legacy', (12, 20, 12, 60)))
    window = open_window()
    QTest.keyClick(window.canvas, Qt.Key_D)
    assert window.file_path == str(images / 'b.png')
    QTest.keyClick(window.canvas, Qt.Key_V, Qt.ControlModifier)
    shape, = window.canvas.shapes
    _assert_box_refusal(window, dialogs, shape, '(12, 20)–(12, 60)')
    assert (images / 'a.xml').read_bytes() == before
    assert not (images / 'b.xml').exists()


def test_vertex_drag_rejects_dimensions_under_one_image_pixel(ui):
    open_window, _, _, dialogs = ui
    window = open_window()
    _draw_box(window)
    window.actions.save.trigger()
    canvas = window.canvas
    shape, = canvas.shapes
    original = list(shape.points)
    corner = _widget_pos(canvas, 90, 90)
    _mouse(canvas, QEvent.MouseMove, corner)
    _mouse(canvas, QEvent.MouseButtonPress, corner, Qt.LeftButton, Qt.LeftButton)
    for x, y in ((50, 90), (90, 50)):
        _mouse(canvas, QEvent.MouseMove, _widget_pos(canvas, x, y), buttons=Qt.LeftButton)
        assert shape.points == original
        assert not window.dirty
    _mouse(canvas, QEvent.MouseMove, _widget_pos(canvas, 50.5, 55), buttons=Qt.LeftButton)
    _mouse(canvas, QEvent.MouseButtonRelease, _widget_pos(canvas, 50.5, 55), Qt.LeftButton)
    assert shape.bounding_rect().width() == 1 and window.dirty
    assert dialogs == []


def _wheel(canvas, x, y, modifiers=Qt.NoModifier):
    center = canvas.rect().center()
    event = QWheelEvent(QPointF(center), QPointF(canvas.mapToGlobal(center)), QPoint(), QPoint(x, y),
                        Qt.NoButton, modifiers, Qt.NoScrollPhase, False)
    QApplication.sendEvent(canvas, event)


def test_wheel_accumulates_signed_zoom_steps_and_remainder(ui):
    open_window, _, _, dialogs = ui
    window = open_window()
    for delta in (30, 30, 30):
        _wheel(window.canvas, 0, delta, Qt.ControlModifier)
        assert window.zoom_widget.value() == 200
    for delta, zoom in ((30, 210), (120, 220), (100, 220), (-120, 210), (-240, 190),
                        (-119, 190), (90, 190), (30, 200)):
        _wheel(window.canvas, 0, delta, Qt.ControlModifier)
        assert window.zoom_widget.value() == zoom
    assert dialogs == []


def test_wheel_keeps_each_scroll_axis_and_zoom_independent(ui):
    open_window, _, _, dialogs = ui
    window = open_window()
    horizontal = window.scroll_bars[Qt.Horizontal]
    vertical = window.scroll_bars[Qt.Vertical]
    for bar in (horizontal, vertical):
        assert bar.maximum() > 2 * bar.singleStep()
        bar.setValue(bar.maximum() // 2)
    x, y = horizontal.value(), vertical.value()

    _wheel(window.canvas, 60, -80)
    assert (horizontal.value(), vertical.value()) == (x, y)
    _wheel(window.canvas, 0, 80, Qt.ControlModifier)
    assert window.zoom_widget.value() == 200
    _wheel(window.canvas, 60, -40)
    assert horizontal.value() == x - horizontal.singleStep()
    assert vertical.value() == y + vertical.singleStep()
    _wheel(window.canvas, 0, 40, Qt.ControlModifier)
    assert window.zoom_widget.value() == 210
    assert dialogs == []


def test_wheel_reverses_each_scroll_axis_independently(ui):
    open_window, _, _, dialogs = ui
    window = open_window()
    horizontal = window.scroll_bars[Qt.Horizontal]
    vertical = window.scroll_bars[Qt.Vertical]
    for bar in (horizontal, vertical):
        assert bar.maximum() > 2 * bar.singleStep()
        bar.setValue(bar.maximum() // 2)
    x, y = horizontal.value(), vertical.value()

    _wheel(window.canvas, 100, -100)
    _wheel(window.canvas, 0, 20)
    assert (horizontal.value(), vertical.value()) == (x, y)
    _wheel(window.canvas, -120, 100)
    assert horizontal.value() == x + horizontal.singleStep()
    assert vertical.value() == y - vertical.singleStep()
    assert window.zoom_widget.value() == 200 and dialogs == []


def test_canvas_ignores_unhandled_keys_for_scroll_area(ui):
    open_window, _, _, dialogs = ui
    window = open_window()
    canvas = window.canvas
    vertical = window.scroll_bars[Qt.Vertical]
    assert canvas.hasFocus() and canvas.selected_shape is None
    assert vertical.maximum() > vertical.singleStep()
    vertical.setValue(0)
    QTest.keyClick(canvas, Qt.Key_Down)
    assert vertical.value() == vertical.singleStep()
    QTest.keyClick(canvas, Qt.Key_PageDown)
    assert vertical.value() > vertical.singleStep()
    QTest.keyClick(canvas, Qt.Key_PageUp)
    assert vertical.value() == 0
    assert dialogs == []


def test_difficult_without_selection_preserves_label_and_clean_state(ui):
    open_window, _, _, dialogs = ui
    window = open_window()
    checkbox = window.diffc_button
    for checked in (True, False):
        QTest.mouseClick(checkbox, Qt.LeftButton, pos=QPoint(5, checkbox.height() // 2))
        assert checkbox.isChecked() is checked and not window.dirty

    _draw_box(window)
    window.actions.save.trigger()
    canvas = window.canvas
    shape, = canvas.shapes
    QTest.mouseClick(canvas, Qt.LeftButton, pos=_widget_pos(canvas, 70, 70))
    assert window.current_item() is window.shapes_to_items[shape]
    QTest.mouseClick(canvas, Qt.LeftButton, pos=_widget_pos(canvas, 140, 140))
    assert canvas.selected_shape is None and window.current_item() is None
    QTest.mouseClick(checkbox, Qt.LeftButton, pos=QPoint(5, checkbox.height() // 2))
    assert checkbox.isChecked() and not shape.difficult
    assert not window.dirty and not window.actions.save.isEnabled()

    QTest.mouseClick(canvas, Qt.LeftButton, pos=_widget_pos(canvas, 70, 70))
    assert not checkbox.isChecked()
    QTest.mouseClick(checkbox, Qt.LeftButton, pos=QPoint(5, checkbox.height() // 2))
    assert shape.difficult and window.dirty and window.actions.save.isEnabled()
    assert dialogs == []
