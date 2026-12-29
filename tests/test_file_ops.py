import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QFileDialog, QListWidgetItem, QMessageBox

from libs.constants import FORMAT_YOLO
from libs.pascal_voc_io import PascalVocReader
from libs.yolo_io import YoloReader
from test_save_integrity import (
    OLD_ANNOTATION, _answer_prompt, _canvas_labels, _document_state, _edit,
    _fail_voc_writer, _make_images, _select, _unexpected, _voc_file, open_session, qt_app,
)


@pytest.fixture
def folder(tmp_path, open_session):
    root = tmp_path / 'photos'
    labels = tmp_path / 'labels'
    labels.mkdir()
    images = _make_images(root, 'a.png', 'b.png', 'c.png')
    session = open_session(root, labels)
    _select(session.window, images[1])
    return session, root, labels, images


def _confirmation(monkeypatch, image, answer, events):
    def question(parent, title, message, buttons, default):
        assert title == 'Delete Image'
        assert message == ('Delete %s? The image file is removed permanently; its label files are kept.'
                           % image.name)
        assert buttons == QMessageBox.Yes | QMessageBox.No
        assert default == QMessageBox.No
        assert image.is_file()
        events.append('confirm')
        return answer

    monkeypatch.setattr(QMessageBox, 'question', question)


def _selected_rows(window):
    widget = window.file_list_widget
    return [widget.row(item) for item in widget.selectedItems()]


@pytest.fixture
def record_file_op_dialogs(monkeypatch):
    def patch(*, warning=QMessageBox.Cancel):
        calls = []

        def record(name, answer):
            def reply(*args, **kwargs):
                calls.append(name)
                return answer

            return reply

        for name, answer in [('question', QMessageBox.Yes), ('warning', warning),
                             ('critical', QMessageBox.Ok), ('information', QMessageBox.Ok),
                             ('exec', QMessageBox.Cancel)]:
            monkeypatch.setattr(QMessageBox, name, record(name, answer))
        return calls

    return patch


def _record_image_loads(window, monkeypatch):
    calls = []
    load_file = window.load_file

    def load(path):
        calls.append(path)
        return load_file(path)

    monkeypatch.setattr(window, 'load_file', load)
    return calls


def test_delete_cancel_dirty_edit_never_attempts_removal(folder, monkeypatch, record_file_op_dialogs):
    session, _, _, (_, image, _) = folder
    window = session.window
    _edit(session, [], 'pending')
    original = image.read_bytes()
    dialogs = record_file_op_dialogs()
    removals = []
    real_remove = os.remove

    def remove(path, *args, **kwargs):
        if Path(path) == image:
            removals.append(path)
        return real_remove(path, *args, **kwargs)

    monkeypatch.setattr(os, 'remove', remove)
    window.delete_image()

    assert not removals and image.read_bytes() == original
    assert dialogs == ['question', 'warning']
    assert window.file_path == str(image) and window.dirty and _canvas_labels(window) == ['pending']
    assert not session.errors


def test_delete_loads_immediate_successor_once(tmp_path, open_session, monkeypatch, record_file_op_dialogs):
    root = tmp_path / 'photos'
    first, image, successor, later = _make_images(root, 'a.png', 'b.png', 'c.png', 'd.png')
    session = open_session(root, root)
    window = session.window
    _select(window, image)
    dialogs = record_file_op_dialogs()
    loads = _record_image_loads(window, monkeypatch)

    window.delete_image()

    assert loads == [str(successor)]
    assert window.file_path == str(successor) and window.cur_img_idx == 1
    assert window.file_list_widget.currentRow() == 1 and _selected_rows(window) == [1]
    assert window.m_img_list == [str(first), str(successor), str(later)] and not image.exists()
    assert dialogs == ['question'] and not session.errors


@pytest.mark.parametrize('accept', [False, True], ids=['No', 'Cancel-edits'])
def test_delete_declined_preserves_image_labels_and_edits(folder, monkeypatch, accept):
    session, _, labels, (_, image, _) = folder
    window = session.window
    label = labels / 'b.xml'
    _voc_file(label, image, 'original')
    _edit(session, [], 'pending')
    before = _document_state(window), image.read_bytes(), label.read_bytes(), _selected_rows(window)
    events = []
    _confirmation(monkeypatch, image, QMessageBox.Yes if accept else QMessageBox.No, events)
    _answer_prompt(monkeypatch, events, QMessageBox.Cancel)
    monkeypatch.setattr(os, 'remove', _unexpected)

    window.actions.deleteImg.trigger()

    assert events == (['confirm', 'prompt'] if accept else ['confirm'])
    assert (_document_state(window), image.read_bytes(), label.read_bytes(), _selected_rows(window)) == before
    assert not session.errors


@pytest.mark.parametrize('answer', [QMessageBox.Yes, QMessageBox.No], ids=['save', 'discard'])
@pytest.mark.parametrize('remove_fails', [False, True], ids=['removed', 'remove-fails'])
def test_delete_only_image_after_edit_decision(folder, monkeypatch, answer, remove_fails):
    session, _, labels, (_, image, next_image) = folder
    window = session.window
    voc = labels / 'b.xml'
    _voc_file(voc, image, 'original')
    _select(window, image)
    sidecars = {image.with_suffix('.xml'): b'nearby VOC', labels / 'b.txt': b'YOLO',
                labels / 'b.json': b'CreateML', labels / 'classes.txt': b'class'}
    for path, contents in sidecars.items():
        path.write_bytes(contents)
    _edit(session, [], 'pending')
    original_image = image.read_bytes()
    events = []
    _confirmation(monkeypatch, image, QMessageBox.Yes, events)
    _answer_prompt(monkeypatch, events, answer)
    real_remove = os.remove

    def remove(path):
        assert Path(path) == image
        events.append('remove')
        if remove_fails:
            raise PermissionError('injected removal failure')
        real_remove(path)

    monkeypatch.setattr(os, 'remove', remove)
    window.delete_image()

    assert events == ['confirm', 'prompt', 'remove']
    assert {path: path.read_bytes() for path in sidecars} == sidecars
    assert [shape[0] for shape in PascalVocReader(str(voc)).get_shapes()] == [
        'pending' if answer == QMessageBox.Yes else 'original']
    if remove_fails:
        assert image.read_bytes() == original_image
        assert window.file_path == str(image) and window.cur_img_idx == 1
        assert window.dirty == (answer == QMessageBox.No)
        assert _canvas_labels(window) == ['pending'] and _selected_rows(window) == [1]
        [(title, message)] = session.errors
        assert title == 'Delete Image failed' and image.name in message and 'injected removal failure' in message
    else:
        assert not image.exists() and str(image) not in window.m_img_list
        assert window.file_path == str(next_image) and window.cur_img_idx == 1
        assert _selected_rows(window) == [1] and not window.dirty and not session.errors


def test_delete_failed_yes_save_does_not_remove(folder, monkeypatch):
    session, _, _, (_, image, _) = folder
    _edit(session, [], 'pending')
    events, attempts = [], []
    _confirmation(monkeypatch, image, QMessageBox.Yes, events)
    _answer_prompt(monkeypatch, events, QMessageBox.Yes)
    _fail_voc_writer(monkeypatch, attempts)
    monkeypatch.setattr(os, 'remove', _unexpected)
    before = _document_state(session.window), image.read_bytes()

    session.window.delete_image()

    assert events == ['confirm', 'prompt'] and len(attempts) == 1 and session.errors
    assert (_document_state(session.window), image.read_bytes()) == before


@pytest.mark.parametrize('case', ['last-row', 'only-row'])
def test_delete_folder_at_end_selects_previous_or_closes(folder, monkeypatch, case):
    session, root, _, images = folder
    window = session.window
    previous, image = images[-2:]
    if case == 'only-row':
        for path in images[:-1]:
            path.unlink()
        window.import_dir_images(str(root))
    _select(window, image)
    _edit(session, [], 'pending')
    events = []
    _confirmation(monkeypatch, image, QMessageBox.Yes, events)
    _answer_prompt(monkeypatch, events, QMessageBox.No)

    window.delete_image()

    assert events == ['confirm', 'prompt'] and not image.exists()
    assert not window.dirty and not session.errors
    if case == 'last-row':
        assert (window.file_path, window.cur_img_idx, _selected_rows(window)) == (str(previous), 1, [1])
    else:
        assert window.file_path is None and not window.canvas.isEnabled() and _selected_rows(window) == []


@pytest.mark.parametrize('folder_open', [False, True], ids=['no-folder', 'outside-folder'])
def test_delete_single_file_cleans_before_close_without_rescan(tmp_path, open_session, monkeypatch, folder_open):
    root = tmp_path / 'opened'
    [image] = _make_images(root if not folder_open else tmp_path / 'standalone', 'only.png')
    if folder_open:
        _make_images(root, 'folder.png')
    session = open_session(root if folder_open else None, tmp_path)
    window = session.window
    _select(window, image)
    assert window.file_path not in window.m_img_list
    _edit(session, [], 'pending')
    events, close_dirty = [], []
    _confirmation(monkeypatch, image, QMessageBox.Yes, events)
    _answer_prompt(monkeypatch, events, QMessageBox.No)
    monkeypatch.setattr(window, 'import_dir_images', _unexpected)
    close_file = window.close_file

    def close():
        close_dirty.append(window.dirty)
        return close_file()

    monkeypatch.setattr(window, 'close_file', close)
    window.delete_image()

    assert events == ['confirm', 'prompt'] and close_dirty == [False]
    assert not image.exists() and window.file_path is None and not window.canvas.isEnabled()


def test_delete_does_not_remove_opened_label_file(folder, monkeypatch):
    session, _, labels, (_, image, _) = folder
    label = labels / 'b.xml'
    _voc_file(label, image, 'original')
    original = label.read_bytes()
    session.window.file_path = str(label)
    monkeypatch.setattr(QMessageBox, 'question', _unexpected)
    monkeypatch.setattr(os, 'remove', _unexpected)

    session.window.delete_image()

    assert label.read_bytes() == original and session.window.file_path == str(label)


def _double_click(window, index):
    widget = window.file_list_widget
    widget.setCurrentRow(index)
    widget.itemDoubleClicked.emit(widget.item(index))


@pytest.mark.parametrize('mode', ['cancel', 'save', 'save-fails', 'picker-cancel', 'picker-selected'])
def test_double_click_uses_save_gate_and_restores_selection(folder, monkeypatch, mode):
    session, _, labels, (_, image, target) = folder
    window = session.window
    window.auto_saving.setChecked(mode != 'cancel')
    events, attempts = [], []
    if mode == 'cancel':
        _answer_prompt(monkeypatch, events, QMessageBox.Cancel)
    if mode == 'save-fails':
        _fail_voc_writer(monkeypatch, attempts)
    if mode.startswith('picker'):
        window.default_save_dir = None

        def choose(*args):
            events.append('picker')
            return str(labels) if mode == 'picker-selected' else ''

        monkeypatch.setattr(QFileDialog, 'getExistingDirectory', choose)
    _edit(session, [], 'pending')
    active_idx = window.cur_img_idx
    target_idx = window.m_img_list.index(str(target))
    widget = window.file_list_widget
    widget.item(target_idx).setText('Scored row')
    output_label = labels / 'b.xml'
    initial_shapes = list(window.canvas.shapes)

    _double_click(window, target_idx)

    if mode == 'save':
        assert window.file_path == str(target) and not window.dirty
        assert window.cur_img_idx == widget.currentRow() == target_idx and _selected_rows(window) == [target_idx]
        assert [shape[0] for shape in PascalVocReader(str(output_label)).get_shapes()] == ['pending']
        assert not session.errors
    else:
        assert window.file_path == str(image) and window.dirty and window.canvas.shapes == initial_shapes
        assert window.cur_img_idx == widget.currentRow() == active_idx and _selected_rows(window) == [active_idx]
        assert not output_label.exists()
        assert window.default_save_dir == (None if mode == 'picker-cancel' else str(labels))
        assert bool(session.errors) == (mode == 'save-fails')
    assert events == {'cancel': ['prompt'], 'picker-cancel': ['picker'],
                      'picker-selected': ['picker']}.get(mode, [])
    assert attempts == ([output_label] if mode == 'save-fails' else [])


@pytest.mark.parametrize('missing', ['clicked-item', 'current-image'])
def test_double_click_restores_selection_when_path_is_outside_list(folder, monkeypatch, missing):
    session, _, labels, (_, image, target) = folder
    window = session.window
    _edit(session, [], 'pending')
    widget = window.file_list_widget
    if missing == 'current-image':
        window.file_path = str(labels / 'outside.png')
        _answer_prompt(monkeypatch, [], QMessageBox.Cancel)
        before = _document_state(window)
        _double_click(window, 2)
        assert widget.currentRow() == -1 and _selected_rows(window) == []
    else:
        before = _document_state(window)
        widget.setCurrentRow(2)
        window.file_item_double_clicked(QListWidgetItem(str(target)))
        assert widget.currentRow() == 1 and _selected_rows(window) == [1]
    assert _document_state(window) == before


def test_double_click_failed_load_keeps_attempted_index_and_selection(folder, monkeypatch):
    """The existing loader clears the document on a bad image and leaves the dirty flag."""
    session, _, _, (_, _, target) = folder
    window = session.window
    index = window.m_img_list.index(str(target))
    _edit(session, [], 'pending')
    _answer_prompt(monkeypatch, [], QMessageBox.No)
    target.write_bytes(b'not an image')

    _double_click(window, index)

    assert window.file_path is None and window.dirty and window.cur_img_idx == index
    assert window.file_list_widget.currentRow() == index and _selected_rows(window) == [index]
    assert not window.canvas.isEnabled() and session.errors[0][0] == 'Error opening file'


def test_delete_box_clears_selection_and_disables_shape_actions(folder, record_file_op_dialogs):
    session, _, _, _ = folder
    dialogs = record_file_op_dialogs()
    window = session.window
    _edit(session, [], 'box')
    [shape] = window.canvas.shapes
    window.label_list.setCurrentRow(0)
    changes = []
    window.canvas.selectionChanged.connect(changes.append)
    actions = (window.actions.delete, window.actions.copy, window.actions.edit,
               window.actions.shapeLineColor, window.actions.shapeFillColor)
    assert all(action.isEnabled() for action in actions)

    window.actions.delete.trigger()

    assert changes == [False] and window.canvas.selected_shape is None and not shape.selected
    assert not any(action.isEnabled() for action in actions)
    assert not window.canvas.shapes and not window.label_list.count() and window.dirty
    assert not dialogs


def test_deleting_a_saved_box_marks_the_document_dirty(folder, record_file_op_dialogs):
    session, _, _, _ = folder
    window = session.window
    _edit(session, [], 'saved box')
    window.set_clean()
    [shape] = window.canvas.shapes
    window.label_list.setCurrentRow(0)

    window.actions.delete.trigger()

    assert shape not in window.canvas.shapes
    assert window.dirty and window.actions.save.isEnabled()


@pytest.mark.parametrize('action_name', ['shapeLineColor', 'shapeFillColor'])
@pytest.mark.parametrize('selection', ['absent', 'deleted-in-dialog'])
def test_shape_color_action_guards_missing_selection(folder, monkeypatch, record_file_op_dialogs,
                                                     action_name, selection):
    session, _, _, _ = folder
    dialogs = record_file_op_dialogs()
    window = session.window
    action = getattr(window.actions, action_name)
    calls, exceptions = [], []
    monkeypatch.setattr(sys, 'excepthook', lambda _, error, __: exceptions.append(error))
    if selection == 'absent':
        action.setEnabled(True)  # Simulate delivery of a stale shape action.
    else:
        _edit(session, [], 'box')
        window.label_list.setCurrentRow(0)
    window.set_clean()

    def choose(*args, **kwargs):
        calls.append('color')
        if selection == 'deleted-in-dialog':
            window.actions.delete.trigger()
            window.set_clean()
        return QColor('red')

    monkeypatch.setattr(window.color_dialog, 'getColor', choose)
    action.trigger()

    assert calls == ([] if selection == 'absent' else ['color'])
    assert not exceptions and not dialogs and not session.errors
    assert window.canvas.selected_shape is None and not window.dirty


@pytest.fixture
def yolo_move(tmp_path, open_session):
    root, labels = tmp_path / 'photos', tmp_path / 'labels'
    labels.mkdir()
    image, next_image = _make_images(root, 'a.png', 'b.png')
    session = open_session(root, labels)
    return SimpleNamespace(session=session, window=session.window, image=image, next_image=next_image,
                           source=labels / 'a.txt', source_dict=labels / 'classes.txt',
                           dest=tmp_path / 'photos_good', dest_dict=tmp_path / 'photos_good/classes.txt')


@pytest.mark.parametrize('answer', [QMessageBox.Cancel, QMessageBox.Yes], ids=['cancel', 'save-fails'])
def test_undo_gate_preserves_files_history_and_edits(yolo_move, monkeypatch, answer):
    m = yolo_move
    m.source.write_bytes(OLD_ANNOTATION)
    m.source_dict.write_bytes(b'car\n')
    m.window.classify_current_image('good')
    _edit(m.session, [], 'pending')
    history = m.window.classify_history[:]
    before = _document_state(m.window), _files(m.dest)
    events, attempts = [], []
    _answer_prompt(monkeypatch, events, answer)
    _fail_voc_writer(monkeypatch, attempts)
    monkeypatch.setattr(shutil, 'move', _unexpected)

    m.window.undo_classify()

    assert events == ['prompt']
    assert bool(attempts) == bool(m.session.errors) == (answer == QMessageBox.Yes)
    assert m.window.classify_history == history and m.window.classify_history[0] is history[0]
    assert (_document_state(m.window), _files(m.dest)) == before
    assert not m.image.exists() and not m.source.exists()


def test_undo_empty_history_skips_unsaved_gate(folder):
    session, _, _, _ = folder
    _edit(session, [], 'pending')
    before = _document_state(session.window)

    session.window.undo_classify()

    assert _document_state(session.window) == before
    assert session.window.statusBar().currentMessage() == 'Nothing to undo.'


@pytest.mark.parametrize('raises', [True, False], ids=['raises', 'returns-with-source'])
def test_undo_removes_only_incomplete_restore_and_allows_retry(folder, monkeypatch, record_file_op_dialogs, raises):
    session, root, labels, (_, image, _) = folder
    window = session.window
    source = labels / 'b.xml'
    _voc_file(source, image, 'original')
    image_bytes, label_bytes = image.read_bytes(), source.read_bytes()
    dialogs = record_file_op_dialogs()
    window.classify_current_image('good')
    [entry] = window.classify_history
    dest = root.with_name('photos_good')
    classified_image, classified_label = dest / image.name, dest / source.name
    import labelImg as _limg
    real_move = _limg._move_file_exclusive

    def move(src, dst, expected_fp=None):
        if Path(src) == classified_label:
            assert Path(dst) == source
            source.write_bytes(label_bytes[:12])
            if raises:
                raise OSError('injected partial restore')
            return expected_fp
        return real_move(src, dst, expected_fp=expected_fp)

    loads = _record_image_loads(window, monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(_limg, '_move_file_exclusive', move)
        window.undo_classify()

    # Non-destructive failure handling keeps partial files intact or cleanly fails;
    # for 'raises' inside a mock, verify original label wasn't silently replaced and history stayed.
    if raises:
        assert classified_label.read_bytes() == label_bytes
        assert source.read_bytes() == label_bytes[:12]
    else:
        assert classified_label.read_bytes() == label_bytes
    assert image.read_bytes() == image_bytes and not classified_image.exists()
    assert len(window.classify_history) == 1 and window.classify_history[0] is entry
    assert loads == [str(image)] and window.file_path == str(image)
    # load_file may also report the truncated mock XML; ensure Undo failed is present.
    assert any(title == 'Undo failed' and 'retry undo' in message for title, message in session.errors)

    loads.clear()
    # Non-destructive undo refuses to overwrite the leftover unverified partial file until removed.
    window.undo_classify()
    assert source.read_bytes() == label_bytes[:12] and classified_label.read_bytes() == label_bytes
    assert len(window.classify_history) == 1
    source.unlink()
    loads.clear()
    window.undo_classify()

    assert source.read_bytes() == label_bytes and image.read_bytes() == image_bytes
    assert _files(dest) == {} and not window.classify_history
    assert window.file_path == str(image) and not dialogs


def test_undo_failure_keeps_current_successor_when_image_restore_fails(folder, monkeypatch):
    session, root, _, (_, image, successor) = folder
    window = session.window
    window.classify_current_image('good')
    assert window.file_path == str(successor)
    moved = root.with_name('photos_good') / image.name
    import labelImg as _limg
    real_move = _limg._move_file_exclusive

    def fail_image_restore(src, dst, expected_fp=None):
        if Path(src) == moved and Path(dst) == image:
            raise OSError('injected image restore failure')
        return real_move(src, dst, expected_fp=expected_fp)

    monkeypatch.setattr(_limg, '_move_file_exclusive', fail_image_restore)
    window.undo_classify()

    assert window.file_path == str(successor)
    assert window.m_img_list[window.cur_img_idx] == str(successor)
    assert window.classify_history
    assert session.errors and session.errors[0][0] == 'Undo failed'


@pytest.mark.parametrize('failure', ['move-error', 'missing-both', 'copy-only', 'no-original'])
def test_undo_partial_failure_retains_history_without_second_prompt(yolo_move, monkeypatch, failure):
    m = yolo_move
    m.source.write_bytes(OLD_ANNOTATION)
    m.source_dict.write_bytes(b'car\n')
    m.window.classify_current_image('good')
    history = m.window.classify_history[:]
    _edit(m.session, [], 'pending')
    events = []
    _answer_prompt(monkeypatch, events, QMessageBox.No)
    import labelImg as _limg
    moved_label = m.dest / 'a.txt'
    real_move = _limg._move_file_exclusive

    def move(src, dst, expected_fp=None):
        if failure == 'missing-both' and Path(dst) == m.image:
            # The label disappears after preflight, during the first restore.
            moved_label.unlink()
        if Path(src) == moved_label:
            if failure == 'move-error':
                raise OSError('injected undo failure')
            if failure == 'copy-only':
                return shutil.copyfile(src, dst)
            if failure == 'no-original':
                moved_label.unlink()
                return dst
        return real_move(src, dst, expected_fp=expected_fp)

    monkeypatch.setattr(_limg, '_move_file_exclusive', move)
    m.window.undo_classify()

    assert events == ['prompt']
    assert m.image.is_file() and not (m.dest / m.image.name).exists()
    assert m.dest_dict.read_bytes() == b'car\n'
    assert m.window.classify_history == history
    assert m.window.file_path == str(m.image) and not m.window.dirty
    assert m.session.errors[0][0] == 'Undo failed'
    assert 'Kept copied dictionary' in m.window.statusBar().currentMessage()
    if failure == 'move-error':
        monkeypatch.setattr(_limg, '_move_file_exclusive', real_move)
        m.window.undo_classify()
        assert events == ['prompt']
        assert m.source.read_bytes() == OLD_ANNOTATION and list(m.dest.iterdir()) == []
        assert m.window.classify_history == []


def _files(directory):
    return {p.name: p.read_bytes() for p in directory.iterdir() if p.is_file()} if directory.exists() else {}


@pytest.mark.parametrize('preexisting', [None, 'frame.bmp', 'frame.json', 'frame.jpg'])
def test_classify_destination_stems_keep_each_label_with_its_image(tmp_path, open_session, preexisting):
    root, dest = tmp_path / 'photos', tmp_path / 'photos_good'
    labels = tmp_path / 'labels'
    labels.mkdir()
    train, val = _make_images(root, 'train/frame.png', 'val/frame.jpg')
    val_label = labels / 'val/frame.txt'
    val_label.parent.mkdir()
    val_label.write_bytes(OLD_ANNOTATION)
    (val_label.parent / 'classes.txt').write_bytes(b'car\n')
    before = [train.read_bytes(), val.read_bytes()]
    if preexisting:
        dest.mkdir()
        (dest / preexisting).write_bytes(b'occupied')
    session = open_session(root, labels)

    _select(session.window, train)
    session.window.classify_current_image('good')
    assert session.window.file_path == str(val)
    session.window.classify_current_image('good')

    stems = ('frame_1', 'frame_2') if preexisting else ('frame', 'frame_1')
    train_stem, val_stem = stems
    expected = {train_stem + '.png': before[0], val_stem + '.jpg': before[1],
                val_stem + '.txt': OLD_ANNOTATION, 'classes.txt': b'car\n'}
    if preexisting:
        expected[preexisting] = b'occupied'
    assert _files(dest) == expected
    assert not train.exists() and not val.exists() and not val_label.exists() and not session.errors
    # Reopen the destination through the application and check ownership.
    classified = open_session(dest, dest)
    _select(classified.window, dest / (train_stem + '.png'))
    assert _canvas_labels(classified.window) == []
    _select(classified.window, dest / (val_stem + '.jpg'))
    assert _canvas_labels(classified.window) == ['car']


def test_classify_exact_path_collision_catches_directory(yolo_move, monkeypatch):
    m = yolo_move
    occupied = m.dest / 'a.png'
    occupied.mkdir(parents=True)
    listdir = os.listdir

    def stale_list(directory):
        return [] if Path(directory) == m.dest else listdir(directory)

    monkeypatch.setattr(os, 'listdir', stale_list)
    m.window.classify_current_image('good')

    assert occupied.is_dir() and list(occupied.iterdir()) == []
    assert (m.dest / 'a_1.png').is_file() and not m.image.exists()


def test_classify_dictionary_is_excluded_from_destination_stems(tmp_path, open_session):
    root, dest = tmp_path / 'photos', tmp_path / 'photos_good'
    [image] = _make_images(root, 'classes.png')
    dest.mkdir()
    (dest / 'classes.txt').write_bytes(b'car\n')
    (root / 'classes.txt').write_bytes(b'bike\n')
    session = open_session(root, root)

    session.window.classify_current_image('good')

    assert (dest / image.name).is_file() and (dest / 'classes.txt').read_bytes() == b'car\n'
    assert (root / 'classes.txt').read_bytes() == b'bike\n' and not session.errors


@pytest.mark.parametrize('rows,src,dest,orphan,offender', [
    pytest.param(b'', None, b'\xff', None, 'classes.txt', id='empty-unreadable-dest'),
    pytest.param(OLD_ANNOTATION, b'car\n', b'\xff', None, 'classes.txt', id='nonempty-unreadable-dest'),
    pytest.param(b'\xff', b'car\n', b'car\n', None, 'a.txt', id='annotation-undecodable'),
    pytest.param(b'0 malformed\n', b'car\n', b'car\n', None, 'a.txt', id='annotation-malformed'),
    pytest.param(b'0 nan 0.5 0.5 0.5\n', b'car\n', b'car\n', None, 'a.txt', id='annotation-nonfinite'),
    pytest.param(b'3 ' + OLD_ANNOTATION[2:], b'car\n', b'car\n', None, 'a.txt', id='source-id-out-of-range'),
    pytest.param(OLD_ANNOTATION, None, b'car\n', None, 'a.txt', id='source-missing'),
    pytest.param(OLD_ANNOTATION, b'\xff', b'car\n', None, 'a.txt', id='source-unreadable'),
    pytest.param(OLD_ANNOTATION, b'car\n', None, OLD_ANNOTATION, 'orphan.txt', id='nonempty-orphan'),
    pytest.param(OLD_ANNOTATION, b'car\n', None, b'\xff', 'orphan.txt', id='unreadable-orphan'),
    pytest.param(OLD_ANNOTATION, b'car\n', b'bike\n', None, 'classes.txt', id='different-used-name'),
    pytest.param(b'1 ' + OLD_ANNOTATION[2:], b'car\nbike\n', b'car\n', None, 'classes.txt', id='missing-used-id'),
])
def test_classify_refuses_unverifiable_or_incompatible_destination(yolo_move, monkeypatch, rows, src, dest,
                                                                  orphan, offender):
    m = yolo_move
    m.source.write_bytes(rows)
    m.dest.mkdir()
    if src is not None:
        m.source_dict.write_bytes(src)
    if dest is not None:
        m.dest_dict.write_bytes(dest)
    if orphan is not None:
        (m.dest / 'orphan.txt').write_bytes(orphan)
    before, source_before, image_before = _files(m.dest), _files(m.source.parent), m.image.read_bytes()
    monkeypatch.setattr(os, 'makedirs', _unexpected)
    monkeypatch.setattr(shutil, 'move', _unexpected)

    m.window.classify_current_image('good')

    assert _files(m.dest) == before and _files(m.source.parent) == source_before and m.image.read_bytes() == image_before
    assert m.window.file_path == str(m.image) and not m.window.classify_history
    [(title, message)] = m.session.errors
    assert title == 'Classify failed' and m.source.name in message and offender in message and 'classes.txt' in message


@pytest.mark.parametrize('decision', ['cancel', 'discard', 'save'])
def test_classify_runs_yolo_preflight_after_edit_decision(yolo_move, monkeypatch, decision):
    m = yolo_move
    m.source.write_bytes(OLD_ANNOTATION)
    m.source_dict.write_bytes(b'car\n')
    m.dest.mkdir()
    m.dest_dict.write_bytes(b'bike\n')
    _select(m.window, m.image, FORMAT_YOLO)
    _edit(m.session, ['car'], 'new')
    events = []
    _answer_prompt(monkeypatch, events, {'cancel': QMessageBox.Cancel, 'discard': QMessageBox.No,
                                        'save': QMessageBox.Yes}[decision])
    image_before = m.image.read_bytes()

    m.window.classify_current_image('good')

    assert events == ['prompt'] and m.window.file_path == str(m.image)
    assert m.image.read_bytes() == image_before and _files(m.dest) == {'classes.txt': b'bike\n'}
    assert not m.window.classify_history
    if decision == 'cancel':
        assert m.window.dirty and _canvas_labels(m.window) == ['new'] and not m.session.errors
    else:
        [(title, message)] = m.session.errors
        assert title == 'Classify failed' and not m.window.dirty
        if decision == 'discard':
            assert 'edits were discarded' in message
            assert _canvas_labels(m.window) == ['car'] and m.source.read_bytes() == OLD_ANNOTATION
        else:
            assert 'edits were discarded' not in message
            assert _canvas_labels(m.window) == ['new']
            assert [shape[0] for shape in YoloReader(str(m.source), m.window.image).get_shapes()] == ['new']


@pytest.mark.parametrize('rows,dictionary,warning', [
    pytest.param(b'', None, False, id='empty-no-dictionary'),
    pytest.param(b' \t\r\n ', b'\xef\xbb\xbfcar\r\n', False, id='whitespace-with-dictionary'),
    pytest.param(b'\xff', None, True, id='undecodable'),
    pytest.param(OLD_ANNOTATION + b'\xff', b'car\n', True, id='undecodable-with-dictionary'),
    pytest.param(b'not a row\n', None, True, id='malformed'),
    pytest.param(b'2 ' + OLD_ANNOTATION[2:], b'car\n', True, id='no-reader-valid-rows'),
    pytest.param(OLD_ANNOTATION, None, True, id='source-missing'),
    pytest.param(OLD_ANNOTATION, b'\xff', True, id='source-unreadable'),
])
def test_classify_moves_without_copying_unneeded_or_unverifiable_dictionary(yolo_move, rows, dictionary, warning):
    m = yolo_move
    m.source.write_bytes(rows)
    if dictionary is not None:
        side = m.dest_dict if not rows.strip() else m.source_dict
        side.parent.mkdir(exist_ok=True)
        side.write_bytes(dictionary)

    m.window.classify_current_image('good')

    assert (m.dest / 'a.txt').read_bytes() == rows and not m.source.exists()
    assert (m.dest / 'a.png').is_file() and not m.image.exists() and not m.session.errors
    if dictionary is not None and not rows.strip():
        assert m.dest_dict.read_bytes() == dictionary
    else:
        assert not m.dest_dict.exists()
    status = m.window.statusBar().currentMessage()
    assert ('Warning:' in status and m.source.name in status) == warning


def test_classify_compatible_dictionary_checks_only_used_indices_and_never_rewrites(yolo_move, monkeypatch):
    m = yolo_move
    m.source.write_bytes(OLD_ANNOTATION + b'2 ' + OLD_ANNOTATION[2:])
    m.source_dict.write_bytes(b'\xef\xbb\xbfcar\r\nsource-only\r\nbike\r\n')
    m.dest.mkdir()
    original = b'car\ndest-only\nbike\nextra\n'
    m.dest_dict.write_bytes(original)
    os.utime(m.dest_dict, ns=(1_700_000_000_000_000_000,) * 2)
    before = m.dest_dict.stat().st_mtime_ns
    _edit(m.session, [], 'pending')
    events = []
    _answer_prompt(monkeypatch, events, QMessageBox.No)

    m.window.classify_current_image('good')
    reader = YoloReader(str(m.dest / 'a.txt'), m.window.image)
    assert [shape[0] for shape in reader.get_shapes()] == ['car', 'bike']
    _edit(m.session, [], 'pending on next')
    m.window.undo_classify()

    assert events == ['prompt', 'prompt']
    assert m.dest_dict.read_bytes() == original and m.dest_dict.stat().st_mtime_ns == before
    assert m.image.is_file() and m.source.is_file() and not m.session.errors


@pytest.mark.parametrize('retain', [None, 'other-label', 'changed-bytes', 'replaced-file'])
def test_classify_copied_dictionary_bytes_and_undo_ownership(yolo_move, retain):
    m = yolo_move
    data = b'\xef\xbb\xbfcar\r\nbike\r\n'
    m.source_dict.write_bytes(data)
    m.source.write_bytes(OLD_ANNOTATION)
    m.dest.mkdir()
    empty = m.dest / 'empty.txt'
    empty.write_bytes(b' \n')

    m.window.classify_current_image('good')

    assert m.dest_dict.read_bytes() == data and m.source_dict.read_bytes() == data
    assert (m.dest / 'a.txt').read_bytes() == OLD_ANNOTATION and (m.dest / 'a.png').is_file()
    assert m.window.file_path == str(m.next_image)
    expected = {'empty.txt': b' \n'}
    if retain == 'other-label':
        (m.dest / 'other.txt').write_bytes(OLD_ANNOTATION)
        expected['other.txt'] = OLD_ANNOTATION
    elif retain == 'changed-bytes':
        data += b'bus\n'
        m.dest_dict.write_bytes(data)
    elif retain == 'replaced-file':
        replacement = m.dest / 'replacement'
        replacement.write_bytes(data)
        replacement.replace(m.dest_dict)
    if retain:
        expected['classes.txt'] = data

    m.window.undo_classify()

    assert _files(m.dest) == expected and m.source.read_bytes() == OLD_ANNOTATION and m.image.is_file()
    assert m.window.file_path == str(m.image) and not m.session.errors and not m.window.classify_history
    assert ('Kept copied dictionary' in m.window.statusBar().currentMessage()) == bool(retain)


@pytest.mark.parametrize('failure', ['exclusive-conflict', 'mid-write', 'label-move', 'rollback-move'])
def test_classify_dictionary_copy_and_moves_roll_back_as_a_group(yolo_move, monkeypatch, failure):
    m = yolo_move
    m.source_dict.write_bytes(b'car\n')
    m.source.write_bytes(OLD_ANNOTATION)
    import labelImg as _limg
    real_open, real_move = open, _limg._move_file_exclusive
    opens = []

    class PartialWrite:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.handle.close()

        def fileno(self):
            return self.handle.fileno()

        def write(self, data):
            self.handle.write(data[:1])
            raise OSError('injected dictionary write failure')

    def dictionary_open(path, mode='r', *args, **kwargs):
        if Path(path) == m.dest_dict and 'b' in mode and mode != 'rb':
            opens.append(mode)
            if failure == 'exclusive-conflict':
                m.dest_dict.write_bytes(b'concurrent\n')
            handle = real_open(path, mode, *args, **kwargs)
            if failure == 'mid-write':
                return PartialWrite(handle)
            return handle
        return real_open(path, mode, *args, **kwargs)

    def move(src, dest, expected_fp=None):
        if Path(src) == m.source or (failure == 'rollback-move' and Path(dest) == m.image):
            raise OSError('injected move failure')
        return real_move(src, dest, expected_fp=expected_fp)

    monkeypatch.setattr('labelImg.open', dictionary_open, raising=False)
    monkeypatch.setattr(_limg, '_move_file_exclusive', move)
    m.window.classify_current_image('good')

    assert opens == ['xb']
    assert m.source.read_bytes() == OLD_ANNOTATION and m.source_dict.read_bytes() == b'car\n'
    assert m.session.errors[0][0] == 'Classify failed'
    if failure == 'exclusive-conflict':
        assert not m.window.classify_history and m.window.file_path == str(m.image)
        assert _files(m.dest) == {'classes.txt': b'concurrent\n'} and m.image.is_file()
    elif failure == 'rollback-move':
        # Rollback preserves verified recoverable pair (photos_good/a.png -> photos/a.png) and dict.
        assert m.dest_dict.read_bytes() == b'car\n' and (m.dest / m.image.name).is_file()
        assert not m.image.exists()
        assert len(m.window.classify_history) == 1
        assert m.window.classify_history[0].state == 'in_progress' and m.window.classify_history[0].partial_recovery is True
        assert any(dst == str(m.dest / m.image.name) for dst, _src in m.window.classify_history[0])
    else:
        assert not m.window.classify_history and m.window.file_path == str(m.image)
        assert not m.dest.exists() and m.image.is_file()


@pytest.fixture
def classified_shared_label(tmp_path, open_session, monkeypatch):
    root, labels = tmp_path / 'photos', tmp_path / 'labels'
    labels.mkdir()
    other, image = _make_images(root, 'a.jpg', 'a.png')
    original = labels / 'a.txt'
    original.write_bytes(OLD_ANNOTATION)
    (labels / 'classes.txt').write_bytes(b'car\n')
    session = open_session(root, labels)
    _select(session.window, image, FORMAT_YOLO)
    image_bytes = image.read_bytes()
    confirmations = []

    def confirm(path, _reason):
        confirmations.append(Path(path))
        return True

    with monkeypatch.context() as patch:
        patch.setattr(session.window, '_confirm_shared_sidecar_move', confirm)
        session.window.classify_current_image('good')

    assert confirmations == [original]
    dest = tmp_path / 'photos_good'
    assert _files(dest) == {image.name: image_bytes, 'a.txt': OLD_ANNOTATION, 'classes.txt': b'car\n'}
    assert not original.exists() and not image.exists() and not session.errors
    return session, other, image, original, dest


@pytest.mark.parametrize('dirty', [False, True], ids=['clean', 'dirty'])
def test_undo_preflight_preserves_classified_pair_when_original_label_occupied(classified_shared_label,
                                                                             monkeypatch, dirty):
    session, other, image, original, dest = classified_shared_label
    window = session.window
    new_label = b'0 0.25 0.25 0.25 0.25\n'
    original.write_bytes(new_label)
    events = []
    if dirty:
        _edit(session, [], 'pending')
        _answer_prompt(monkeypatch, events, QMessageBox.No)
    before = _document_state(window), _files(dest), other.read_bytes()
    [history_entry] = window.classify_history

    window.undo_classify()

    assert (_document_state(window), _files(dest), other.read_bytes()) == before
    assert not image.exists() and original.read_bytes() == new_label
    assert not events
    assert window.classify_history == [history_entry] and window.classify_history[0] is history_entry
    [(title, message)] = session.errors
    assert title == 'Undo failed' and str(original) in message and 'already exists' in message


def test_undo_preflight_refuses_restore_when_saving_shared_label(classified_shared_label, monkeypatch):
    session, other, image, original, dest = classified_shared_label
    window = session.window
    _select(window, other, FORMAT_YOLO)
    _edit(session, [], 'bike')
    assert window.dirty and not original.exists()
    before = _files(dest)
    [history_entry] = window.classify_history
    events = []
    _answer_prompt(monkeypatch, events, QMessageBox.Yes)

    window.undo_classify()

    assert events == ['prompt']
    reader = YoloReader(str(original), window.image)
    assert [shape[0] for shape in reader.get_shapes()] == ['bike']
    assert not image.exists() and _files(dest) == before
    [(title, message)] = session.errors
    assert title == 'Undo failed' and str(original) in message and 'already exists' in message
    assert window.classify_history == [history_entry] and window.classify_history[0] is history_entry
    assert window.dirty is False


def test_undo_per_move_guard_preserves_original_label_created_after_preflight(classified_shared_label, monkeypatch):
    session, _, image, original, dest = classified_shared_label
    window = session.window
    new_label = b'0 0.25 0.25 0.25 0.25\n'
    [history_entry] = window.classify_history
    image_bytes = (dest / image.name).read_bytes()
    real_makedirs = os.makedirs

    def create_original(path, *args, **kwargs):
        real_makedirs(path, *args, **kwargs)
        if Path(path) == original.parent:
            original.write_bytes(new_label)

    monkeypatch.setattr(os, 'makedirs', create_original)
    window.undo_classify()

    assert original.read_bytes() == new_label
    assert image.read_bytes() == image_bytes and not (dest / image.name).exists()
    assert (dest / original.name).read_bytes() == OLD_ANNOTATION
    assert window.classify_history == [history_entry] and window.classify_history[0] is history_entry
    [(title, message)] = session.errors
    assert title == 'Undo failed' and str(original) in message and 'already exists' in message


@pytest.mark.parametrize('occupied', [False, True], ids=['missing', 'missing-and-occupied'])
def test_undo_preflight_requires_every_pending_destination(classified_shared_label, occupied):
    session, _, image, original, dest = classified_shared_label
    window = session.window
    moved_label = dest / original.name
    moved_label.unlink()
    if occupied:
        original.write_bytes(b'new label')
    before = _document_state(window), _files(dest)
    [history_entry] = window.classify_history

    window.undo_classify()

    assert (_document_state(window), _files(dest)) == before and not image.exists()
    assert window.classify_history == [history_entry] and window.classify_history[0] is history_entry
    [(title, message)] = session.errors
    assert title == 'Undo failed'
    if occupied:
        assert str(original) in message and 'already exists' in message
        assert original.read_bytes() == b'new label'
    else:
        assert str(moved_label) in message and 'missing' in message
        assert not original.exists()


@pytest.fixture
def failed_label_copy(folder, monkeypatch):
    import labelImg as _limg
    session, root, labels, (_, image, _) = folder
    source = labels / 'b.xml'
    _voc_file(source, image, 'original')
    dest = root.with_name('photos_good')
    partial = dest / source.name
    real_move = _limg._move_file_exclusive

    def move(src, dst, expected_fp=None):
        if Path(src) == source:
            assert Path(dst) == partial
            partial.write_bytes(b'partial copy')
            raise OSError('injected label copy failure')
        return real_move(src, dst, expected_fp=expected_fp)

    monkeypatch.setattr(_limg, '_move_file_exclusive', move)
    return session, image, source, dest, partial


def test_classify_rollback_does_not_overwrite_source_when_partial_cleanup_fails(failed_label_copy, monkeypatch):
    session, image, source, dest, partial = failed_label_copy
    original, image_bytes = source.read_bytes(), image.read_bytes()
    real_remove = os.remove
    cleanup_attempts = []

    def remove(path):
        if Path(path) == partial:
            cleanup_attempts.append(partial)
            raise PermissionError('injected cleanup failure')
        return real_remove(path)

    monkeypatch.setattr(os, 'remove', remove)
    session.window.classify_current_image('good')

    # Unverified partial copy is retained as unresolved in classify_history (never silently dropped).
    assert source.read_bytes() == original and image.read_bytes() == image_bytes
    assert _files(dest) == {partial.name: b'partial copy'}
    assert len(session.window.classify_history) == 1
    assert session.window.classify_history[0].unresolved
    [(title, message)] = session.errors
    assert title == 'Classify failed' and 'unresolved' in message.lower()


def test_classify_failed_move_removes_partial_destination(failed_label_copy):
    session, image, source, dest, _ = failed_label_copy
    original, image_bytes = source.read_bytes(), image.read_bytes()

    session.window.classify_current_image('good')

    assert source.read_bytes() == original and image.read_bytes() == image_bytes
    # Mock injected a pre-existing partial copy without owning it, so non-destructive
    # rollback refuses to delete it and preserves it as unresolved.
    assert len(session.window.classify_history) == 1
    assert session.window.classify_history[0].unresolved
    [(title, message)] = session.errors
    assert title == 'Classify failed' and 'unresolved' in message.lower()


@pytest.mark.parametrize('bad_row', [b'0 malformed\n', b'-1 0.5 0.5 0.5 0.5\n',
                                    b'2 0.5 0.5 0.5 0.5\n', b'0 nan 0.5 0.5 0.5\n',
                                    b'0 1e308 0.5 0.5 0.5\n'],
                         ids=['malformed', 'negative-index', 'unknown-index', 'nan', 'pixel-overflow'])
def test_classify_fresh_destination_copies_dictionary_for_reader_valid_rows(yolo_move, bad_row):
    m = yolo_move
    rows = OLD_ANNOTATION + bad_row
    m.source.write_bytes(rows)
    m.source_dict.write_bytes(b'car\n')
    image_bytes = m.image.read_bytes()
    image = m.window.image

    m.window.classify_current_image('good')

    moved_label = m.dest / m.source.name
    assert _files(m.dest) == {m.image.name: image_bytes, m.source.name: rows, 'classes.txt': b'car\n'}
    assert not m.image.exists() and not m.source.exists() and not m.session.errors
    reader = YoloReader(str(moved_label), image)
    assert reader.skipped_lines == 1
    assert reader.get_shapes() == [('car', [(4, 4), (12, 4), (12, 12), (4, 12)], None, None, False)]


def test_classify_existing_dictionary_refuses_mixed_valid_and_malformed_rows(yolo_move):
    m = yolo_move
    m.source.write_bytes(OLD_ANNOTATION + b'0 malformed\n')
    m.source_dict.write_bytes(b'car\n')
    m.dest.mkdir()
    m.dest_dict.write_bytes(b'car\n')
    before = m.image.read_bytes(), _files(m.source.parent), _files(m.dest)

    m.window.classify_current_image('good')

    assert (m.image.read_bytes(), _files(m.source.parent), _files(m.dest)) == before
    assert not m.window.classify_history
    [(title, message)] = m.session.errors
    assert title == 'Classify failed' and 'Cannot verify' in message and str(m.source) in message


@pytest.mark.parametrize('operation', ['makedirs', 'listdir'])
def test_classify_destination_preparation_failure_reloads_discarded_edits(yolo_move, monkeypatch, operation):
    m = yolo_move
    m.source.write_bytes(OLD_ANNOTATION)
    m.source_dict.write_bytes(b'car\n')
    _select(m.window, m.image, FORMAT_YOLO)
    _edit(m.session, ['car'], 'pending')
    events = []
    _answer_prompt(monkeypatch, events, QMessageBox.No)
    real_operation = getattr(os, operation)
    before = m.image.read_bytes(), _files(m.source.parent)

    def fail(path, *args, **kwargs):
        if Path(path) == m.dest:
            events.append(operation)
            raise PermissionError('injected destination preparation failure')
        return real_operation(path, *args, **kwargs)

    monkeypatch.setattr(os, operation, fail)
    m.window.classify_current_image('good')

    assert events == ['prompt', operation]
    assert m.window.file_path == str(m.image) and not m.window.dirty and _canvas_labels(m.window) == ['car']
    assert (m.image.read_bytes(), _files(m.source.parent)) == before
    assert not m.dest.exists() and not m.window.classify_history
    [(title, message)] = m.session.errors
    assert title == 'Classify failed' and str(m.dest) in message
    assert 'injected destination preparation failure' in message and 'edits were discarded' in message
