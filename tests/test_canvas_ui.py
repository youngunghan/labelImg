"""Canvas and MainWindow behavior through Qt events and actions."""

import sys
from xml.etree import ElementTree

import pytest
from PyQt5.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt5.QtGui import QImage, QKeySequence, QMouseEvent, QWheelEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QDialog, QFileDialog, QInputDialog, QMessageBox, QToolButton

from labelImg import get_main_app
from libs.constants import SETTING_DRAW_SQUARE
from libs.labelDialog import LabelDialog
from libs.settings import Settings


@pytest.fixture
def ui(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    dialogs, labels, exceptions, windows = [], [], [], []

    def reply(calls, name, answer):
        def record(*args, **kwargs):
            calls.append(name)
            return answer
        return record

    for name in ('exec_', 'warning', 'critical', 'information', 'question', 'about', 'aboutQt'):
        monkeypatch.setattr(QMessageBox, name, reply(dialogs, name, QMessageBox.Cancel))
    for name, answer in (('getExistingDirectory', ''), ('getOpenFileName', ('', '')),
                         ('getSaveFileName', ('', '')), ('exec_', QDialog.Rejected)):
        monkeypatch.setattr(QFileDialog, name, reply(dialogs, name, answer))
    monkeypatch.setattr(QInputDialog, 'getMultiLineText', reply(dialogs, 'input', ('', False)))
    monkeypatch.setattr(QDialog, 'exec_', reply(dialogs, 'dialog', QDialog.Rejected))
    monkeypatch.setattr(LabelDialog, 'pop_up', reply(labels, 'label', 'car'))
    monkeypatch.setattr(sys, 'excepthook', lambda _, error, __: exceptions.append(error))

    images = tmp_path / 'images'
    images.mkdir()
    image = QImage(640, 480, QImage.Format_RGB32)
    image.fill(Qt.white)
    for name in ('a.png', 'b.png'):
        assert image.save(str(images / name))
    classes = tmp_path / 'classes.txt'
    classes.write_text('car\n', encoding='utf-8')

    def open_window(saved_square=None):
        if saved_square is not None:
            settings = Settings()
            settings[SETTING_DRAW_SQUARE] = saved_square
            assert settings.save()
        _, window = get_main_app(['labelImg.py', str(images), str(classes)])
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
    for dx, dy in ((0, 40), (40, 0), (1, 40), (40, 1)):
        _draw_box(window, QPoint(dx, dy))
        assert window.canvas.current is None
        assert window.canvas.shapes == [], (dx, dy)
        assert not window.dirty and not window.actions.save.isEnabled()
    assert labels == []

    _draw_box(window, QPoint(2, 2))
    shape, = window.canvas.shapes
    assert (shape.bounding_rect().width(), shape.bounding_rect().height()) == (1, 1)
    assert labels == ['label']
    window.actions.save.trigger()
    assert len(ElementTree.parse(images / 'a.xml').findall('object')) == 1
    assert dialogs == []


def test_save_rejects_box_collapsed_by_format_boundary_clamp(ui):
    open_window, images, _, dialogs = ui
    window = open_window()
    _draw_box(window, QPoint(2, 2), origin=(0, 0))
    assert len(window.canvas.shapes) == 1 and window.dirty
    window.actions.save.trigger()
    assert not (images / 'a.xml').exists()
    assert window.dirty and window.actions.save.isEnabled()
    assert dialogs == ['critical']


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
    for x, y in ((50.5, 90), (90, 50.5)):
        _mouse(canvas, QEvent.MouseMove, _widget_pos(canvas, x, y), buttons=Qt.LeftButton)
        assert shape.points == original
        assert not window.dirty
    _mouse(canvas, QEvent.MouseMove, _widget_pos(canvas, 51, 55), buttons=Qt.LeftButton)
    _mouse(canvas, QEvent.MouseButtonRelease, _widget_pos(canvas, 51, 55), Qt.LeftButton)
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
    for delta in (80, -40, 70):
        _wheel(window.canvas, 0, delta, Qt.ControlModifier)
        assert window.zoom_widget.value() == 200
    for delta, zoom in ((30, 210), (100, 220), (-119, 220), (-1, 210), (-240, 190)):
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
