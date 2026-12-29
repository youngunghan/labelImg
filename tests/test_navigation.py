import sys
from types import SimpleNamespace

import pytest
from PySide6.QtGui import QImage, QImageReader, QKeySequence
from PySide6.QtWidgets import QFileDialog, QMessageBox, QToolButton

from labelImg import get_main_app
from libs.constants import SETTING_RECENT_FILES
from libs.settings import Settings
from test_save_integrity import _document_state, _edit, _make_images, _voc_file, qt_app


@pytest.fixture
def navigation(qt_app, monkeypatch):
    windows, dialogs, exceptions = [], [], []

    def reply(kind, answer):
        def record(*args):
            dialogs.append((kind, args[1:]))
            return answer

        return record

    for name, answer in [('warning', QMessageBox.No), ('critical', QMessageBox.Ok),
                         ('question', QMessageBox.No), ('information', QMessageBox.Ok),
                         ('exec', QMessageBox.Cancel)]:
        monkeypatch.setattr(QMessageBox, name, reply(name, answer))
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', reply('file picker', ('', '')))
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory', reply('directory picker', ''))
    monkeypatch.setattr(sys, 'excepthook', lambda _, error, __: exceptions.append(error))

    def launch(path=None):
        _, window = get_main_app(['labelImg.py'] + ([str(path)] if path is not None else []))
        windows.append(window)
        qt_app.processEvents()
        return window

    yield launch, dialogs, exceptions
    for window in reversed(windows):
        window.set_clean()
        window.close()


def _step(window, direction):
    shortcut = QKeySequence({'prev': 'a', 'next': 'd'}[direction])
    buttons = window.tools.findChildren(QToolButton)
    next(button for button in buttons
         if button.defaultAction() is not None and button.defaultAction().shortcut() == shortcut).click()


def _seed_recent(path):
    settings = Settings()
    settings[SETTING_RECENT_FILES] = [str(path)]
    assert settings.save()


def _open_path(window, path, entry, monkeypatch):
    if entry == 'open':
        monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *args: (str(path), ''))
        window.actions.open.trigger()
    else:
        window.menus.file.aboutToShow.emit()
        [action] = [action for action in window.menus.recentFiles.actions()
                    if action.text().endswith(' ' + path.name)]
        action.trigger()


def _assert_folder_position(window, path, index, count):
    assert (window.file_path, window.cur_img_idx, window.img_count) == (str(path), index, count)
    widget = window.file_list_widget
    assert widget.currentRow() == index
    assert [widget.row(item) for item in widget.selectedItems()] == [index]
    assert window.windowTitle().endswith(f'[{index + 1} / {count}]')


def test_previous_from_second_image_reaches_first(navigation, tmp_path):
    launch, dialogs, exceptions = navigation
    root = tmp_path / 'photos'
    first, second = _make_images(root, 'a.png', 'b.png')
    window = launch(root)
    _step(window, 'next')
    _assert_folder_position(window, second, 1, 2)

    _step(window, 'prev')

    _assert_folder_position(window, first, 0, 2)
    assert not dialogs and not exceptions


def test_previous_at_first_image_stays_at_first(navigation, tmp_path):
    launch, dialogs, exceptions = navigation
    root = tmp_path / 'photos'
    first, _second = _make_images(root, 'a.png', 'b.png')
    window = launch(root)

    _step(window, 'prev')

    _assert_folder_position(window, first, 0, 2)
    assert not dialogs and not exceptions


def test_next_at_last_image_stays_at_last(navigation, tmp_path):
    launch, dialogs, exceptions = navigation
    root = tmp_path / 'photos'
    _first, last = _make_images(root, 'a.png', 'b.png')
    window = launch(root)
    _step(window, 'next')

    _step(window, 'next')

    _assert_folder_position(window, last, 1, 2)
    assert not dialogs and not exceptions


@pytest.mark.parametrize('direction', ['prev', 'next'])
def test_navigation_without_folder_does_not_open_autosave_picker(navigation, tmp_path, direction):
    launch, dialogs, exceptions = navigation
    [image] = _make_images(tmp_path / 'photos', 'single.png')
    window = launch(image)
    window.auto_saving.setChecked(True)

    _step(window, direction)

    assert not dialogs and not exceptions
    assert window.file_path == str(image) and window.cur_img_idx == window.img_count == 0


def test_open_file_picker_lists_only_qt_image_formats(navigation):
    launch, dialogs, exceptions = navigation
    window = launch()

    window.actions.open.trigger()

    [(kind, (caption, _, filters))] = dialogs
    assert kind == 'file picker' and 'Choose Image file' in caption
    patterns = {'*.' + fmt.data().decode('ascii').lower() for fmt in QImageReader.supportedImageFormats()}
    assert set(filters.partition('(')[2].partition(')')[0].split()) == patterns
    assert window.file_path is None and not exceptions


def test_load_file_absolutizes_relative_path_and_escapes_error_message(navigation, tmp_path, monkeypatch):
    launch, dialogs, exceptions = navigation
    monkeypatch.chdir(tmp_path)
    window = launch()
    image = QImage(8, 8, QImage.Format_RGB32)
    image.fill(0xffffffff)
    assert image.save('relative.png')

    assert window.load_file('relative.png')
    assert window.file_path == str(tmp_path / 'relative.png')
    bad = '<missing&image>.png'
    assert not window.load_file(bad)
    [(kind, args)] = dialogs
    assert kind == 'critical'
    assert '&lt;missing&amp;image&gt;.png' in args[-1]
    assert exceptions == []


@pytest.mark.parametrize('entry', ['open', 'recent'])
def test_open_image_in_folder_updates_index_and_selection(navigation, tmp_path, monkeypatch, entry):
    launch, dialogs, exceptions = navigation
    root = tmp_path / 'photos'
    _, second, third = _make_images(root, 'a.png', 'b.png', 'c.png')
    if entry == 'recent':
        _seed_recent(second)
    window = launch(root)

    _open_path(window, second, entry, monkeypatch)

    _assert_folder_position(window, second, 1, 3)
    _step(window, 'next')
    _assert_folder_position(window, third, 2, 3)
    assert not dialogs and not exceptions


def test_double_click_uses_shared_index_update(navigation, tmp_path, monkeypatch):
    launch, dialogs, exceptions = navigation
    root = tmp_path / 'photos'
    _, second = _make_images(root, 'a.png', 'b.png')
    window = launch(root)
    updates = []
    position = window.set_image_list_position

    def update(index, **kwargs):
        updates.append((window.cur_img_idx, index))
        position(index, **kwargs)

    monkeypatch.setattr(window, 'set_image_list_position', update)

    window.file_list_widget.itemDoubleClicked.emit(window.file_list_widget.item(1))

    assert updates == [(0, 1)]
    _assert_folder_position(window, second, 1, 2)
    assert not dialogs and not exceptions


@pytest.mark.parametrize('entry', ['open', 'recent'])
def test_open_image_outside_folder_clears_navigation(navigation, tmp_path, monkeypatch, entry):
    launch, dialogs, exceptions = navigation
    root = tmp_path / 'photos'
    _make_images(root, 'a.png', 'b.png')
    [standalone] = _make_images(tmp_path / 'other', 'one.png')
    if entry == 'recent':
        _seed_recent(standalone)
    window = launch(root)
    _step(window, 'next')

    _open_path(window, standalone, entry, monkeypatch)

    assert window.file_path == str(standalone)
    assert window.m_img_list == [] and window.cur_img_idx == window.img_count == 0
    assert window.file_list_widget.count() == 0
    assert window.windowTitle().endswith('[1 / 1]')
    _step(window, 'prev')
    _step(window, 'next')
    assert window.file_path == str(standalone) and not dialogs and not exceptions


@pytest.mark.parametrize('direction, target', [('prev', 0), ('next', 2)])
def test_navigation_steps_from_unreadable_image(navigation, tmp_path, direction, target):
    launch, dialogs, exceptions = navigation
    root = tmp_path / 'photos'
    images = _make_images(root, 'a.png', 'b.png', 'c.png')
    window = launch(root)
    images[1].write_bytes(b'unreadable image')

    _step(window, 'next')

    assert window.file_path is None and window.cur_img_idx == window.file_list_widget.currentRow() == 1
    _step(window, direction)
    _assert_folder_position(window, images[target], target, 3)
    assert [kind for kind, _ in dialogs] == ['critical'] and not exceptions


def test_failed_load_disables_image_actions(navigation, tmp_path):
    launch, dialogs, exceptions = navigation
    root = tmp_path / 'photos'
    _, broken = _make_images(root, 'a.png', 'b.png')
    window = launch(root)
    broken.write_bytes(b'unreadable image')
    _edit(SimpleNamespace(window=window), [], 'pending')
    assert window.actions.save.isEnabled() and window.actions.saveAs.isEnabled()

    _step(window, 'next')

    actions = ((window.actions.save,) + window.actions.onShapesPresent + window.actions.onLoadActive
               + window.actions.zoomActions + window.actions.lightActions)
    assert not any(action.isEnabled() for action in actions)
    assert not window.canvas.isEnabled() and window.image.isNull() and window.canvas.pixmap is None
    assert [kind for kind, _ in dialogs] == ['warning', 'critical'] and not exceptions


@pytest.mark.parametrize('fit, scaler', [('fitWindow', 'scale_fit_window'), ('fitWidth', 'scale_fit_width')])
def test_close_image_leaves_safe_fit_scalers(navigation, tmp_path, fit, scaler):
    launch, dialogs, exceptions = navigation
    [image] = _make_images(tmp_path / 'photos', 'sample.png')
    window = launch(image)
    getattr(window.actions, fit).trigger()

    window.actions.close.trigger()
    window.resize(window.width() + 20, window.height() + 20)

    assert window.image.isNull() and window.canvas.pixmap is None
    assert getattr(window, scaler)() == 1.0
    zoom = window.zoom_widget
    zoom.setValue(zoom.minimum() if zoom.value() != zoom.minimum() else zoom.maximum())
    assert not exceptions and not dialogs


@pytest.mark.parametrize('entry, suffix', [('open', '.XML'), ('cli', '.txt'), ('recent', '.json')])
def test_image_entry_points_reject_label_paths(navigation, tmp_path, monkeypatch, entry, suffix):
    launch, dialogs, exceptions = navigation
    root = tmp_path / 'photos'
    first, second = _make_images(root, 'a.png', 'b.png')
    label = tmp_path / ('label' + suffix)
    if suffix.lower() == '.xml':
        _voc_file(label, first, 'box')
    else:
        label.write_text('0 0.5 0.5 0.5 0.5\n' if suffix == '.txt' else '[]', encoding='utf-8')
    original_bytes = label.read_bytes()

    if entry == 'cli':
        window = launch(label)
        assert window.file_path is None and window.image.isNull()
        assert not window.recent_files
    else:
        if entry == 'recent':
            _seed_recent(label)
        window = launch(root)
        _step(window, 'next')
        before = _document_state(window)

        _open_path(window, label, entry, monkeypatch)

        assert _document_state(window) == before
        _assert_folder_position(window, second, 1, 2)
    [(kind, (title, message))] = dialogs
    assert kind == 'critical' and title == 'Error opening file'
    assert 'Choose an image file' in message and 'Open Annotation' in message and 'Import COCO' in message
    assert label.read_bytes() == original_bytes and not exceptions
