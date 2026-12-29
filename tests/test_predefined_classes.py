import pytest
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QMessageBox

from labelImg import get_main_app
from libs.labelDialog import LabelDialog
from libs.shape import Shape
from test_save_integrity import _canvas_labels, _make_images, qt_app


@pytest.fixture
def open_classes(qt_app, tmp_path, monkeypatch):
    [image] = _make_images(tmp_path, 'a.png')
    classes = tmp_path / 'predefined_classes.txt'
    dialogs, windows = [], []

    def unexpected_dialog(*args):
        dialogs.append(args)
        return QMessageBox.Cancel

    monkeypatch.setattr(QMessageBox, 'warning', unexpected_dialog)
    monkeypatch.setattr(QMessageBox, 'critical', unexpected_dialog)

    def open_window(data):
        classes.write_bytes(data)
        _, window = get_main_app(['labelImg.py', str(image), str(classes)])
        windows.append(window)
        return window

    yield open_window
    for window in windows:
        window.set_clean()
        window.close()
    assert not dialogs


def _finish_box(window):
    shape = Shape()
    for point in ((4, 4), (12, 4), (12, 12), (4, 12)):
        shape.add_point(QPointF(*point))
    shape.close()
    window.canvas.shapes.append(shape)
    return shape


def test_windows_predefined_classes_strip_bom_and_skip_blank_lines(open_classes, monkeypatch):
    window = open_classes('\ufeffcar\r\n\r\n \t\r\n 버스 \r\n'.encode('utf-8'))
    prompts = []
    monkeypatch.setattr(LabelDialog, 'pop_up', lambda *args, **kwargs: prompts.append(kwargs) or None)
    combo = window.default_label_combo_box.cb
    assert window.label_hist == ['car', '버스']
    assert [combo.itemText(i) for i in range(combo.count())] == ['car', '버스']
    window.use_default_label_checkbox.setChecked(True)
    _finish_box(window)

    window.new_shape()

    assert not prompts
    assert _canvas_labels(window) == ['car'] and window.dirty


@pytest.mark.parametrize('default', [None, ''], ids=['unset', 'empty'])
def test_all_blank_predefined_classes_prompt_with_use_default_checked(open_classes, monkeypatch, default):
    window = open_classes(b' \r\n\t\r\n\r\n')
    assert window.label_hist == [] and window.default_label_combo_box.cb.count() == 0
    if default is not None:
        window.default_label = default
        window.single_class_mode.setChecked(True)
        window.lastLabel = 'previous-single-class'
    prompts = []
    monkeypatch.setattr(LabelDialog, 'pop_up',
                        lambda self, *, text: prompts.append(text) or 'manual')
    window.use_default_label_checkbox.setChecked(True)
    _finish_box(window)

    window.new_shape()

    assert prompts == ['']
    assert _canvas_labels(window) == ['manual'] and window.label_hist == ['manual'] and window.dirty


def test_new_shape_prompts_with_use_default_unchecked(open_classes, monkeypatch):
    window = open_classes(b'car\n')
    assert window.default_label == 'car'
    window.use_default_label_checkbox.setChecked(False)
    prompts = []
    monkeypatch.setattr(LabelDialog, 'pop_up',
                        lambda self, *, text: prompts.append(text) or 'manual')
    _finish_box(window)

    window.new_shape()

    assert prompts == ['']
    assert _canvas_labels(window) == ['manual'] and window.dirty


def test_new_shape_discards_blank_label(open_classes, monkeypatch):
    window = open_classes(b' \n')
    prompts = []
    monkeypatch.setattr(LabelDialog, 'pop_up',
                        lambda self, *, text: prompts.append(text) or '')
    _finish_box(window)

    window.new_shape()

    assert prompts == ['']
    assert not window.canvas.shapes and not window.dirty and not window.label_hist


def test_canvas_ignores_empty_last_label(open_classes):
    window = open_classes(b'car\n')
    shape = _finish_box(window)
    shape.label = 'car'

    assert window.canvas.set_last_label('') is None
    assert window.canvas.shapes == [shape] and shape.label == 'car'
