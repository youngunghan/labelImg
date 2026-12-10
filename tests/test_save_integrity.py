import io
import os
import stat
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from lxml import etree
from PyQt5.QtCore import QEvent, QObject, QPointF
from PyQt5.QtGui import QImage
from PyQt5.QtWidgets import QApplication

import labelImg as labelimg
from labelImg import get_main_app
from libs import atomic_io, yolo_io
from libs.constants import FORMAT_YOLO
from libs.labelFile import LabelFile
from libs.shape import Shape
from libs.yolo_io import SAVE_REFUSAL_HINT, YOLOWriter, YoloParseError, YoloReader


ROW = b'0.500000 0.500000 0.500000 0.500000\n'
OLD_ANNOTATION = b'0 ' + ROW


@pytest.fixture
def yolo_session(qt_app, tmp_path, monkeypatch, request):
    stem = getattr(request, 'param', 'sample')
    photos = tmp_path / 'photos'
    destination = tmp_path / 'labels'
    photos.mkdir()
    destination.mkdir()
    image_path = photos / (stem + '.png')
    image = QImage(16, 16, QImage.Format_RGB32)
    image.fill(0xffffffff)
    assert image.save(str(image_path))
    assert image.save(str(photos / 'sibling.png'))
    monkeypatch.setattr(LabelFile, 'suffix', LabelFile.suffix)
    with monkeypatch.context() as settings_patch:
        settings_patch.setattr(os.path, 'expanduser', lambda _: str(tmp_path))
        _, window = get_main_app(['labelImg.py'])
    errors = []
    monkeypatch.setattr(window, 'error_message', lambda title, message: errors.append((title, message)))
    monkeypatch.setattr(window, 'discard_changes_dialog', lambda: pytest.fail('Unexpected discard prompt'))
    window.default_save_dir = str(destination)
    window.load_file(str(image_path))
    window.set_format(FORMAT_YOLO)
    assert window.file_path == str(image_path)

    try:
        yield SimpleNamespace(window=window, target=destination / (stem + '.txt'),
                              dictionary=destination / 'classes.txt', sibling=destination / 'sibling.txt',
                              errors=errors)
    finally:
        window.set_clean()
        window.close()


@pytest.fixture(scope='module')
def qt_app():
    return QApplication.instance() or QApplication([])


def _edit(session, history, *labels):
    window = session.window
    window.label_hist = list(history)
    shapes = []
    for label in labels:
        shape = Shape(label=label)
        for x, y in ((4, 4), (12, 4), (12, 12), (4, 12)):
            shape.add_point(QPointF(x, y))
        shape.close()
        shapes.append(shape)
        window.add_label(shape)
    window.canvas.load_shapes(shapes)
    window.set_dirty()


def test_non_square_gui_voc_save_writes_dimensions_and_stable_bytes(open_session, tmp_path):
    image_path = tmp_path / 'photos' / 'wide.png'
    image_path.parent.mkdir()
    image = QImage(200, 100, QImage.Format_RGB32)
    image.fill(0xffffffff)
    assert image.save(str(image_path))
    output = tmp_path / 'labels'
    output.mkdir()
    session = open_session()
    window = session.window
    window.default_save_dir = str(output)
    assert window.load_file(str(image_path))
    _edit(session, [], 'box')

    assert window.save_file()

    target = output / 'wide.xml'
    first_save = target.read_bytes()
    assert b'<width>200</width>' in first_save
    assert b'<height>100</height>' in first_save
    window.set_dirty()
    assert window.save_file()
    assert target.read_bytes() == first_save


def _read_labels(session, path):
    return [shape[0] for shape in YoloReader(str(path), session.window.image).get_shapes()]


def _row_ids(path):
    return [int(row.split()[0]) for row in path.read_bytes().splitlines()]


def _assert_save_error(session, message):
    assert session.errors == [('Error saving label data', '<b>%s</b>' % message)]
    assert session.window.dirty
    assert not list(session.target.parent.glob('*.tmp'))


@pytest.fixture
def record_publication(monkeypatch):
    def record(*, fail_stage=None, fail_replace=None):
        temporary_file = tempfile.NamedTemporaryFile
        replace_file = os.replace
        unlink_file = os.unlink
        calls = []
        staged_paths = []

        def stage(*args, **kwargs):
            calls.append(('stage', Path(kwargs['dir'])))
            if fail_stage == len(staged_paths) + 1:
                raise PermissionError('injected stage failure')
            handle = temporary_file(*args, **kwargs)
            staged_paths.append(Path(handle.name))
            return handle

        def replace(source, destination):
            source, destination = Path(source), Path(destination)
            calls.append(('replace', destination))
            assert source in staged_paths
            assert source.parent == destination.parent
            assert source.suffix == '.tmp'
            if destination == fail_replace:
                raise PermissionError('injected replace failure')
            replace_file(source, destination)

        def unlink(path, *args, **kwargs):
            if Path(path) in staged_paths:
                calls.append(('unlink', Path(path)))
            unlink_file(path, *args, **kwargs)

        monkeypatch.setattr(tempfile, 'NamedTemporaryFile', stage)
        monkeypatch.setattr(os, 'replace', replace)
        monkeypatch.setattr(os, 'unlink', unlink)
        return calls, staged_paths

    return record


def test_yolo_merge_preserves_existing_slots_and_history(yolo_session):
    """[must-fail-on-base] Extend existing indices and preserve the caller's history."""
    s = yolo_session
    original_entries = ['차', '차', '', '버스', ' 화물 ']
    history = ['버스', '차', '역사', '역사', ' 화물 ', 'BUS', 'bus']
    sibling_ids = [1, 2, 3, 4]
    s.dictionary.write_bytes(('\n'.join(original_entries) + '\n').encode('utf-8'))
    sibling_rows = b''.join(('%d ' % index).encode('ascii') + ROW for index in sibling_ids)
    s.sibling.write_bytes(sibling_rows)
    labels = ['차', '버스', '새', '차', ' 화물 ']
    _edit(s, history, *labels)

    s.window.save_file()

    assert not s.errors and not s.window.dirty
    reader = YoloReader(str(s.target), s.window.image)
    assert reader.classes == original_entries + ['역사', 'BUS', 'bus', '새']
    assert _row_ids(s.target) == [0, 3, 8, 0, 4]
    assert s.sibling.read_bytes() == sibling_rows
    assert _read_labels(s, s.sibling) == [original_entries[i] for i in sibling_ids]
    assert s.window.label_hist == history


def test_yolo_second_replace_failure_keeps_old_annotation_readable(yolo_session, record_publication, monkeypatch):
    """[must-fail-on-base] The annotation stays readable when its replacement fails."""
    s = yolo_session
    s.dictionary.write_bytes(b'old\n')
    s.target.write_bytes(OLD_ANNOTATION)
    monkeypatch.setattr(s.window, '_confirm_overwrite', lambda path, reason: path == str(s.target))
    _edit(s, ['old'], 'new')
    calls, staged = record_publication(fail_replace=s.target)

    s.window.save_file()

    _assert_save_error(s, 'injected replace failure')
    assert len(staged) == 2 and staged[0] != staged[1]
    attempts = 6 if atomic_io._WINDOWS else 1
    assert calls == [('stage', s.target.parent), ('stage', s.target.parent),
                     ('replace', s.dictionary)] + [('replace', s.target)] * attempts + [('unlink', staged[1])]
    assert s.dictionary.read_bytes() == b'old\nnew\n'
    assert s.target.read_bytes() == OLD_ANNOTATION
    assert _read_labels(s, s.target) == ['old']


def test_yolo_first_replace_failure_preserves_both_files(yolo_session, record_publication, monkeypatch):
    """[must-fail-on-base] A dictionary replacement failure stops publication."""
    s = yolo_session
    s.dictionary.write_bytes(b'old\n')
    s.target.write_bytes(OLD_ANNOTATION)
    monkeypatch.setattr(s.window, '_confirm_overwrite', lambda path, reason: path == str(s.target))
    _edit(s, ['old'], 'new')
    calls, staged = record_publication(fail_replace=s.dictionary)

    s.window.save_file()

    _assert_save_error(s, 'injected replace failure')
    assert len(staged) == 2 and staged[0] != staged[1]
    attempts = 6 if atomic_io._WINDOWS else 1
    assert calls == ([('stage', s.target.parent), ('stage', s.target.parent)]
                     + [('replace', s.dictionary)] * attempts + [('unlink', staged[0]), ('unlink', staged[1])])
    assert s.dictionary.read_bytes() == b'old\n'
    assert s.target.read_bytes() == OLD_ANNOTATION


def test_yolo_stage_failure_precedes_any_replace(yolo_session, record_publication, monkeypatch):
    """[must-fail-on-base] A failed second stage leaves both destinations intact."""
    s = yolo_session
    s.dictionary.write_bytes(b'old\n')
    s.target.write_bytes(OLD_ANNOTATION)
    monkeypatch.setattr(s.window, '_confirm_overwrite', lambda path, reason: path == str(s.target))
    _edit(s, ['old'], 'new')
    calls, staged = record_publication(fail_stage=2)

    s.window.save_file()

    _assert_save_error(s, 'injected stage failure')
    assert len(staged) == 1
    assert calls == [('stage', s.target.parent), ('stage', s.target.parent), ('unlink', staged[0])]
    assert s.dictionary.read_bytes() == b'old\n'
    assert s.target.read_bytes() == OLD_ANNOTATION


@pytest.mark.parametrize('yolo_session', ['classes', 'ClAsSeS'] if os.name == 'nt' else ['classes'],
                         indirect=True)
def test_yolo_classes_stem_is_reserved(yolo_session):
    """[must-fail-on-base] An image named classes cannot overwrite the dictionary."""
    s = yolo_session
    s.dictionary.write_bytes(b'old\n')
    _edit(s, ['old'], 'new')

    s.window.save_file()

    _assert_save_error(s, 'Cannot save YOLO annotation "%s": that path is reserved for classes.txt.'
                          % s.target + SAVE_REFUSAL_HINT)
    assert s.dictionary.read_bytes() == b'old\n'


@pytest.mark.parametrize('unsafe', [b'', b'\xef\xbb\xbf', b'\n\n', b' \t\n \n'],
                         ids=['empty', 'bom-only', 'blank', 'whitespace'])
def test_yolo_refuses_unsafe_existing_class_files(yolo_session, unsafe):
    """[must-fail-on-base] Existing dictionaries without names block a save."""
    s = yolo_session
    s.dictionary.write_bytes(unsafe)
    s.sibling.write_bytes(OLD_ANNOTATION)
    _edit(s, ['old'], 'new')

    s.window.save_file()

    _assert_save_error(s, 'Cannot save YOLO: "%s" has no non-whitespace class names. '
                          'Existing class indices may be in use.' % s.dictionary + SAVE_REFUSAL_HINT)
    assert s.dictionary.read_bytes() == unsafe
    assert s.sibling.read_bytes() == OLD_ANNOTATION
    assert not s.target.exists()


@pytest.mark.parametrize('padded', [b'\n\none\ntwo\n', b'one\ntwo\n\n\n'], ids=['leading', 'trailing'])
@pytest.mark.parametrize('extension', [False, True], ids=['equal-view', 'extend'])
def test_yolo_accepts_boundary_blank_lines_without_shifting_ids(yolo_session, padded, extension):
    """[must-fail-on-base] Boundary blanks do not allocate indices or force a rewrite."""
    s = yolo_session
    s.dictionary.write_bytes(padded)
    sibling_rows = OLD_ANNOTATION + b'1 ' + ROW
    s.sibling.write_bytes(sibling_rows)
    _edit(s, ['two', 'one'], 'three' if extension else 'two')

    s.window.save_file()

    assert not s.errors and not s.window.dirty
    assert _row_ids(s.target) == [2 if extension else 1]
    assert _read_labels(s, s.sibling) == ['one', 'two']
    assert s.sibling.read_bytes() == sibling_rows
    assert s.dictionary.read_bytes() == (b'one\ntwo\nthree\n' if extension else padded)


@pytest.mark.parametrize('history', [('a\rb',), ('a\nb',), ('\ufeffname',), ('',)],
                         ids=['cr', 'lf', 'leading-bom', 'empty-name'])
def test_yolo_rejects_candidate_that_does_not_round_trip(yolo_session, record_publication, history):
    """[must-fail-on-base] The save refuses unrepresentable class lists before staging."""
    s = yolo_session
    _edit(s, history)
    calls, staged = record_publication()

    s.window.save_file()

    _assert_save_error(s, 'Cannot save YOLO: the proposed class list for "%s" does not '
                          'round-trip through the YOLO reader. To keep working, choose No to '
                          'discard changes at the save prompt, turn off Auto Save, or switch '
                          'annotation format.' % s.dictionary)
    assert calls == staged == []
    assert list(s.target.parent.iterdir()) == []


def test_yolo_writer_dictionary_bom_and_crlf_round_trip(yolo_session):
    """[must-fail-on-base] A BOM and CRLF do not alter existing non-ASCII IDs."""
    s = yolo_session
    s.dictionary.write_bytes('\ufeff기차\r\n버스\r\n'.encode('utf-8'))
    s.sibling.write_bytes(b'1 ' + ROW)
    _edit(s, ['버스', '기차'], '버스', '택시', '기차')

    s.window.save_file()

    assert not s.errors and not s.window.dirty
    assert s.dictionary.read_bytes() == '기차\n버스\n택시\n'.encode('utf-8')
    assert _row_ids(s.sibling) == [1]
    assert _read_labels(s, s.sibling) == ['버스']
    assert _row_ids(s.target) == [1, 2, 0]
    assert _read_labels(s, s.target) == ['버스', '택시', '기차']


# Handoff (b): GUI entry points, mirrored paths and retained legacy sidecars.
import json

from PyQt5.QtWidgets import QFileDialog, QMessageBox

from libs.constants import FORMAT_COCO, FORMAT_CREATEML, FORMAT_PASCALVOC
from libs.create_ml_io import CreateMLReader
from libs.pascal_voc_io import PascalVocReader, PascalVocWriter


SIDECAR_CASES = [(FORMAT_PASCALVOC, '.xml'), (FORMAT_YOLO, '.txt'), (FORMAT_CREATEML, '.json')]
SAME_STEM_IMAGES = ('train/0001.png', 'val/0001.png', '0001.png')


def _make_images(root, *names):
    image = QImage(16, 16, QImage.Format_RGB32)
    image.fill(0xffffffff)
    paths = []
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        assert image.save(str(path))
        paths.append(path)
    return paths


def _unexpected(*args, **kwargs):
    pytest.fail('Unexpected UI call: %r %r' % (args, kwargs))


@pytest.fixture
def open_session(qt_app, tmp_path, monkeypatch):
    assert qt_app.platformName() == 'offscreen'
    sessions = []
    monkeypatch.setattr(LabelFile, 'suffix', LabelFile.suffix)
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory', _unexpected)
    monkeypatch.setattr(QFileDialog, 'exec_', _unexpected)
    monkeypatch.setattr(QMessageBox, 'warning', _unexpected)

    def open_window(root=None, save_dir=None, *, cli=False, format_=FORMAT_PASCALVOC):
        settings_dir = tmp_path / ('settings-%d' % len(sessions))
        settings_dir.mkdir()
        errors = []
        monkeypatch.setattr(QMessageBox, 'critical',
                            lambda parent, title, message: errors.append((title, message)))
        args = ['labelImg.py']
        if cli:
            seed_file = settings_dir / 'seed.txt'
            seed_file.write_text('bike\n', encoding='utf-8')
            args += [str(root), str(seed_file), str(save_dir)]
        with monkeypatch.context() as settings_patch:
            settings_patch.setattr(os.path, 'expanduser', lambda _: str(settings_dir))
            _, window = get_main_app(args)
        sessions.append(window)
        monkeypatch.setattr(window, 'error_message', lambda title, message: errors.append((title, message)))
        if root is not None and not cli:
            window._cli_save_dir = str(save_dir)
            window.open_dir_dialog(dir_path=str(root), silent=True)
        elif save_dir is not None and not cli:
            window.default_save_dir = str(save_dir)
        window.set_format(format_)
        return SimpleNamespace(window=window, errors=errors)

    yield open_window
    for window in reversed(sessions):
        window.set_clean()
        if window.isVisible():
            window.close()


@pytest.fixture
def dataset(tmp_path):
    root, output = tmp_path / 'photos', tmp_path / 'labels'
    output.mkdir()
    return root, output


def _select(window, path, format_=None):
    if str(path) in window.m_img_list:
        window.cur_img_idx = window.m_img_list.index(str(path))
    assert window.load_file(str(path))
    if format_ is not None:
        window.set_format(format_)


def _canvas_labels(window):
    return [shape.label for shape in window.canvas.shapes]


def _assert_saved_yolo(session, target, classes, ids, labels):
    reader = YoloReader(str(target), session.window.image)
    assert Path(reader.class_list_path) == target.parent / 'classes.txt'
    assert reader.classes == classes
    assert _row_ids(target) == ids
    assert [shape[0] for shape in reader.get_shapes()] == labels


def _yolo_files(path, classes, rows=OLD_ANNOTATION):
    path.parent.mkdir(parents=True, exist_ok=True)
    (path.parent / 'classes.txt').write_bytes(classes)
    path.write_bytes(rows)


def test_yolo_dataset_ids_survive_opposite_encounter_order(dataset, open_session):
    """[must-fail-on-base] Governed folders allocate the same IDs across different encounter orders."""
    root, output = dataset
    train, val = _make_images(root, *SAME_STEM_IMAGES[:2])
    s = open_session(root, output, format_=FORMAT_YOLO)
    targets = [output / 'train/0001.txt', output / 'val/0001.txt']
    steps = [(train, targets[0], ['bus', 'car'], ['bus', 'car'], [0, 1]),
             (val, targets[1], ['car', 'bike', 'bus'], ['bus', 'car', 'bike'], [1, 2, 0]),
             (train, targets[0], ['bike'], ['bus', 'car', 'bike'], [2])]
    for image, target, labels, classes, ids in steps:
        _select(s.window, image, FORMAT_YOLO)
        _edit(s, [], *labels)

        saved = s.window.save_file()

        assert target.is_file()
        assert saved is True and not s.errors
        _assert_saved_yolo(s, target, classes, ids, labels)
        assert (output / 'classes.txt').read_text(encoding='utf-8').splitlines() == classes
        if image == val:
            _assert_saved_yolo(s, targets[0], ['bus', 'car'], [0, 1], ['bus', 'car'])


@pytest.mark.parametrize('root_classes', [None, b'bus\n'], ids=['missing-root', 'shorter-root'])
def test_yolo_dataset_adopts_compatible_existing_child_seed(dataset, open_session, root_classes):
    """[must-fail-on-base] A compatible child can extend or seed the allocator."""
    root, output = dataset
    train, val = _make_images(root, *SAME_STEM_IMAGES[:2])
    child = output / 'train/0001.txt'
    _yolo_files(child, b'bus\ncar\n', b'1 ' + ROW)
    if root_classes is not None:
        (output / 'classes.txt').write_bytes(root_classes)
    s = open_session(root, output, format_=FORMAT_YOLO)
    _select(s.window, val, FORMAT_YOLO)
    _edit(s, ['bike', 'car'], 'car', 'bike')

    saved = s.window.save_file()

    assert (output / 'classes.txt').read_bytes() == b'bus\ncar\nbike\n'
    assert saved is True and not s.errors
    _assert_saved_yolo(s, output / 'val/0001.txt', ['bus', 'car', 'bike'], [1, 2], ['car', 'bike'])
    _assert_saved_yolo(s, child, ['bus', 'car'], [1], ['car'])


def test_yolo_dataset_refuses_conflicting_child_mapping(dataset, open_session, record_publication):
    """[must-fail-on-base] A conflicting scanned sibling blocks publication in another folder."""
    root, output = dataset
    train, val = _make_images(root, *SAME_STEM_IMAGES[:2])
    root_dict = output / 'classes.txt'
    root_dict.write_bytes(b'bus\ncar\n')
    child = output / 'train/0001.txt'
    _yolo_files(child, b'car\nbus\n')
    s = open_session(root, output, format_=FORMAT_YOLO)
    _select(s.window, val, FORMAT_YOLO)
    _edit(s, ['bus', 'car'], 'bike')
    before = {path: path.read_bytes() for path in output.rglob('*.txt')}
    calls, staged = record_publication()

    result = s.window.save_file()

    assert calls == staged == []
    assert result is False and s.window.dirty
    [(title, message)] = s.errors
    assert title == 'Error saving label data'
    for text in (str(root_dict), str(child.parent / 'classes.txt'), 'ID 0',
                 'sub-folder', 'Reconcile the dictionaries manually'):
        assert text in message
    assert {path: path.read_bytes() for path in output.rglob('*.txt')} == before


def test_yolo_root_extension_is_safe_when_child_replace_fails(dataset, open_session, monkeypatch):
    """[must-fail-on-base] A published root extension cannot invalidate old child or flat rows."""
    root, output = dataset
    train, flat_image = _make_images(root, 'train/0001.png', '0002.png')
    child, flat = output / 'train/0001.txt', output / '0002.txt'
    _yolo_files(child, b'bus\ncar\n', b'1 ' + ROW)
    _yolo_files(flat, b'bus\ncar\n')
    s = open_session(root, output, format_=FORMAT_YOLO)
    _select(s.window, train, FORMAT_YOLO)
    _edit(s, ['car', 'bus'], 'bike')
    replace_file = os.replace
    calls = []

    def replace(source, destination):
        source, destination = Path(source), Path(destination)
        assert source.parent == destination.parent and source.suffix == '.tmp'
        calls.append(destination)
        if destination == child.parent / 'classes.txt':
            raise PermissionError('injected child dictionary failure')
        replace_file(source, destination)

    with monkeypatch.context() as fault:
        fault.setattr(os, 'replace', replace)
        result = s.window.save_file()

    attempts = 6 if atomic_io._WINDOWS else 1
    assert calls == [output / 'classes.txt'] + [child.parent / 'classes.txt'] * attempts
    assert result is False and s.window.dirty
    [(title, message)] = s.errors
    assert title == 'Error saving label data' and 'injected child dictionary failure' in message
    assert not list(output.rglob('*.tmp'))
    assert flat.read_bytes() == OLD_ANNOTATION
    assert child.read_bytes() == b'1 ' + ROW
    _assert_saved_yolo(s, flat, ['bus', 'car', 'bike'], [0], ['bus'])
    _assert_saved_yolo(s, child, ['bus', 'car'], [1], ['car'])

    assert s.window.save_file() is True
    _assert_saved_yolo(s, child, ['bus', 'car', 'bike'], [2], ['bike'])


@pytest.mark.parametrize('fail_second_sync', [False, True], ids=['publish', 'second-sync-error'])
def test_yolo_writer_syncs_all_complete_stages_before_publishing(tmp_path, monkeypatch, fail_second_sync):
    target, dictionary = tmp_path / 'a.txt', tmp_path / 'classes.txt'
    target.write_bytes(OLD_ANNOTATION)
    dictionary.write_bytes(b'car\n')
    writer = YOLOWriter('photos', 'a.png', (16, 16, 3))
    writer.add_bnd_box(4, 4, 12, 12, 'bus', False)
    by_fd, synced = {}, []
    real_stage = tempfile.NamedTemporaryFile

    def stage(*args, **kwargs):
        handle = real_stage(*args, **kwargs)
        by_fd[handle.fileno()] = Path(handle.name)
        return handle

    def sync(fd):
        path = by_fd[fd]
        synced.append((path.read_bytes(), dictionary.read_bytes(), target.read_bytes()))
        if fail_second_sync and len(synced) == 2:
            raise OSError('second sync failed')
        os.fsync(fd)

    monkeypatch.setattr(yolo_io, 'tempfile', SimpleNamespace(NamedTemporaryFile=stage))
    monkeypatch.setattr(yolo_io, 'os', SimpleNamespace(**dict(vars(os), fsync=sync)))

    error = None
    try:
        writer.save(target_file=target)
    except OSError as failure:
        error = failure

    assert synced == [(b'car\nbus\n', b'car\n', OLD_ANNOTATION),
                      (b'1 ' + ROW, b'car\n', OLD_ANNOTATION)]
    if fail_second_sync:
        assert isinstance(error, OSError) and str(error) == 'second sync failed'
        assert dictionary.read_bytes() == b'car\n' and target.read_bytes() == OLD_ANNOTATION
    else:
        assert error is None
        assert dictionary.read_bytes() == b'car\nbus\n' and target.read_bytes() == b'1 ' + ROW
    assert set(tmp_path.iterdir()) == {target, dictionary}


def test_yolo_retry_replaces_external_target_and_cleans_stage(yolo_session, monkeypatch):
    s = yolo_session
    s.dictionary.write_bytes(b'car\nbus\n')
    s.target.write_bytes(OLD_ANNOTATION)
    _edit(s, ['car', 'bus'], 'bus')
    confirms = []
    monkeypatch.setattr(s.window, '_confirm_overwrite', lambda *args: confirms.append(args) or True)
    real_replace = os.replace
    attempts, sleeps = [], []
    external = s.target.with_suffix('.external')
    external_bytes = b'0 0.25 0.25 0.25 0.25\n'

    def replace(source, target):
        if Path(target) == s.target:
            attempts.append((Path(source), s.target.read_bytes()))
            if len(attempts) == 1:
                raise PermissionError('target busy')
        real_replace(source, target)

    def sleep(delay):
        sleeps.append(delay)
        external.write_bytes(external_bytes)
        real_replace(external, s.target)

    monkeypatch.setattr(atomic_io, '_WINDOWS', True)
    monkeypatch.setattr(atomic_io, 'time', SimpleNamespace(sleep=sleep))
    monkeypatch.setattr(os, 'replace', replace)

    saved = s.window.save_file()

    assert saved is True and not s.window.dirty and not s.errors
    assert len(confirms) == 1 and confirms[0][0] == str(s.target)
    assert len(attempts) == 2 and sleeps == [0.1]
    (stage, before), (retry_stage, between) = attempts
    assert stage == retry_stage and stage.parent == s.target.parent and stage.suffix == '.tmp'
    assert (before, between) == (OLD_ANNOTATION, external_bytes)
    assert s.target.read_bytes() == b'1 ' + ROW and s.dictionary.read_bytes() == b'car\nbus\n'
    assert set(s.target.parent.iterdir()) == {s.target, s.dictionary}


def test_yolo_writer_seeds_dictionary_over_bom_only_target(yolo_session):
    s = yolo_session
    s.target.write_bytes(b'\xef\xbb\xbf \r\n')
    _edit(s, ['car'], 'car')
    confirms = []
    s.window._confirm_overwrite = lambda *args: confirms.append(args) or True

    assert s.window.save_file() is True and not s.errors
    assert len(confirms) == 1 and confirms[0][0] == str(s.target)
    assert s.target.read_bytes() == OLD_ANNOTATION and s.dictionary.read_bytes() == b'car\n'


@pytest.mark.parametrize('orphan_kind', ['target', 'mapped-sibling', 'old-flat', 'root-document', 'adjacent'])
def test_yolo_refuses_to_seed_over_orphan_annotation(dataset, open_session, orphan_kind, monkeypatch):
    """[must-fail-on-base] A missing dictionary is never seeded over a candidate orphan."""
    root, output = dataset
    if orphan_kind == 'adjacent':
        image, sibling = _make_images(output, 'current.png', 'sibling.png')
        orphan = sibling.with_suffix('.txt')
        s = open_session(save_dir=output, format_=FORMAT_YOLO)
    else:
        image, sibling = _make_images(root, 'train/current.png', 'train/notes.png')
        orphan = {
            'target': output / 'train/current.txt',
            'mapped-sibling': output / 'train/notes.txt',
            'old-flat': output / 'notes.txt',
            'root-document': root / 'notes.txt',
        }[orphan_kind]
        if orphan_kind == 'root-document':
            output = root
        s = open_session(root, output, format_=FORMAT_YOLO)
    _select(s.window, image, FORMAT_YOLO)
    orphan.parent.mkdir(parents=True, exist_ok=True)
    original = b'notes for this dataset\n' if orphan_kind == 'root-document' else OLD_ANNOTATION
    orphan.write_bytes(original)
    if orphan_kind == 'target':
        monkeypatch.setattr(s.window, '_confirm_overwrite', lambda path, reason: path == str(orphan))
    _edit(s, [], 'bike')

    result = s.window.save_file()

    assert not list(output.rglob('classes.txt'))
    assert result is False and s.window.dirty
    [(title, message)] = s.errors
    assert title == 'Error saving label data'
    assert 'Cannot seed "%s"' % (orphan.parent / 'classes.txt') in message
    assert 'existing YOLO annotation "%s" has no class dictionary' % orphan in message
    assert list(output.rglob('*.txt')) == [orphan]
    assert orphan.read_bytes() == original
    assert not list(output.rglob('*.tmp'))


def test_yolo_direct_subfolder_uses_same_adjacent_dictionary(dataset, open_session):
    """[must-fail-on-base] The direct session extends the same local dictionary independently."""
    root, output = dataset
    train, val = _make_images(root, *SAME_STEM_IMAGES[:2])
    parent = open_session(root, output, format_=FORMAT_YOLO)
    _select(parent.window, train, FORMAT_YOLO)
    _edit(parent, [], 'bus', 'car')

    saved = parent.window.save_file()

    train_target = output / 'train/0001.txt'
    assert train_target.is_file()
    assert saved is True
    _assert_saved_yolo(parent, train_target, ['bus', 'car'], [0, 1], ['bus', 'car'])
    direct = open_session(train.parent, train_target.parent, format_=FORMAT_YOLO)
    assert _canvas_labels(direct.window) == ['bus', 'car']
    _edit(direct, ['car', 'bus'], 'car', 'bike')
    assert direct.window.save_file() is True
    _assert_saved_yolo(direct, train_target, ['bus', 'car', 'bike'], [1, 2], ['car', 'bike'])
    assert (output / 'classes.txt').read_bytes() == b'bus\ncar\n'

    _select(parent.window, val, FORMAT_YOLO)
    _edit(parent, ['van'], 'van', 'bike')
    assert parent.window.save_file() is True
    assert (output / 'classes.txt').read_bytes() == b'bus\ncar\nbike\nvan\n'
    _assert_saved_yolo(parent, output / 'val/0001.txt', ['bus', 'car', 'bike', 'van'], [3, 2], ['van', 'bike'])
    assert parent.errors == direct.errors == []


def test_yolo_new_root_first_nested_save_creates_adjacent_dictionary(dataset, open_session):
    """[must-fail-on-base] Real CLI startup reaches the first nested save in a new dataset."""
    root, _ = dataset
    [image] = _make_images(root, 'train/0001.png')
    s = open_session(root, root, cli=True, format_=FORMAT_YOLO)
    assert s.window.dir_name == s.window.default_save_dir == str(root)
    _select(s.window, image, FORMAT_YOLO)
    assert _canvas_labels(s.window) == []
    _edit(s, ['bike'], 'bike')

    saved = s.window.save_file()

    assert (root / 'train/classes.txt').read_bytes() == (root / 'classes.txt').read_bytes() == b'bike\n'
    assert saved is True and not s.errors
    _assert_saved_yolo(s, root / 'train/0001.txt', ['bike'], [0], ['bike'])
    assert not (root / '0001.txt').exists()


def test_yolo_existing_flat_root_seeds_first_nested_dictionary(dataset, open_session):
    """[must-fail-on-base] Real CLI startup preserves a historical flat root mapping."""
    root, _ = dataset
    image, flat_image = _make_images(root, 'train/0001.png', '0002.png')
    old_classes, old_rows = b'bus\ncar\n', b'1 ' + ROW
    flat = flat_image.with_suffix('.txt')
    _yolo_files(flat, old_classes, old_rows)
    s = open_session(root, root, cli=True, format_=FORMAT_YOLO)
    assert _canvas_labels(s.window) == ['car']
    _select(s.window, image, FORMAT_YOLO)
    _edit(s, ['bike', 'car', 'bus'], 'bike')

    saved = s.window.save_file()

    final = (root / 'classes.txt').read_bytes()
    assert (root / 'train/classes.txt').read_bytes() == final
    assert final == old_classes + b'bike\n'
    assert saved is True and not s.errors
    assert flat.read_bytes() == old_rows
    _assert_saved_yolo(s, flat, ['bus', 'car', 'bike'], [1], ['car'])
    _assert_saved_yolo(s, root / 'train/0001.txt', ['bus', 'car', 'bike'], [2], ['bike'])
    assert not (root / '0001.txt').exists()


@pytest.fixture
def dirty_directory(dataset, open_session):
    root, output = dataset
    images = _make_images(root, 'train/a.png', 'train/b.png', 'train/c.png')
    s = open_session(root, output)
    _select(s.window, images[1])
    _edit(s, [], 'pending')
    return s, images, output


def _document_state(window):
    return (window.file_path, tuple(window.canvas.shapes), window.dirty, window.cur_img_idx,
            tuple(window.m_img_list), window.dir_name, window.last_open_dir, window.default_save_dir,
            tuple(window.file_list_widget.item(i).text() for i in range(window.file_list_widget.count())))


def _open_dir_picker(monkeypatch, events, path):
    def pick(*args):
        events.append('picker')
        return str(path)

    monkeypatch.setattr(QFileDialog, 'getExistingDirectory', pick)


def _answer_prompt(monkeypatch, events, answer):
    def ask(*args):
        events.append('prompt')
        return answer

    monkeypatch.setattr(QMessageBox, 'warning', ask)


def _fail_voc_writer(monkeypatch, attempts):
    def fail(writer, target_file=None):
        attempts.append(Path(target_file))
        raise PermissionError('injected VOC writer failure')

    monkeypatch.setattr(PascalVocWriter, 'save', fail)


def test_open_dir_picker_cancellation_never_prompts_or_changes_dirty_state(dirty_directory, monkeypatch):
    """[must-fail-on-base] Cancelling the directory picker leaves the current document alone."""
    s, _, _ = dirty_directory
    events = []
    _open_dir_picker(monkeypatch, events, '')
    _answer_prompt(monkeypatch, events, QMessageBox.No)
    before = _document_state(s.window)

    action = next(item for item in s.window.menus.file.actions() if item.shortcut().toString() == 'Ctrl+U')
    action.trigger()

    assert events == ['picker']
    assert _document_state(s.window) == before
    assert not s.errors


def test_open_dir_yes_writes_using_old_root_and_save_dir(dirty_directory, tmp_path, monkeypatch):
    """[must-fail-on-base] A Yes saves against the old state before the new import."""
    s, images, output = dirty_directory
    window = s.window
    [first] = _make_images(tmp_path / 'new', 'first.png')
    events = []
    _open_dir_picker(monkeypatch, events, first.parent)
    _answer_prompt(monkeypatch, events, QMessageBox.Yes)
    old_state = _document_state(window)
    save_file = window.save_file
    import_images = window.import_dir_images

    def save():
        events.append('save')
        assert _document_state(window) == old_state
        return save_file()

    def import_dir(*args, **kwargs):
        events.append('import')
        return import_images(*args, **kwargs)

    monkeypatch.setattr(window, 'save_file', save)
    monkeypatch.setattr(window, 'import_dir_images', import_dir)

    window.open_dir_dialog()

    assert events == ['picker', 'prompt', 'save', 'import']
    target = output / 'train' / images[1].with_suffix('.xml').name
    assert [shape[0] for shape in PascalVocReader(str(target)).get_shapes()] == ['pending']
    assert window.file_path == str(first) and window.default_save_dir == str(first.parent)
    assert not window.dirty and not s.errors


def test_open_dir_no_discards_once_and_loads_first_image(dirty_directory, tmp_path, monkeypatch):
    """[must-fail-on-base] No consents once and directory startup bypasses autosave."""
    s, _, output = dirty_directory
    window = s.window
    first, second = _make_images(tmp_path / 'new', '1.png', '2.png')
    events = []
    _open_dir_picker(monkeypatch, events, first.parent)
    _answer_prompt(monkeypatch, events, QMessageBox.No)
    window.auto_saving.setChecked(True)
    monkeypatch.setattr(window, 'save_file', lambda: events.append('unexpected save'))

    window.open_dir_dialog()

    assert events == ['picker', 'prompt']
    assert window.file_path == str(first) and window.cur_img_idx == 0
    assert window.m_img_list == [str(first), str(second)]
    assert window.last_open_dir == window.dir_name == window.default_save_dir == str(first.parent)
    assert not window.dirty and not _canvas_labels(window)
    assert list(output.iterdir()) == [] and not s.errors


@pytest.mark.parametrize('outcome', ['cancel', 'writer-failure', 'cancel-save-picker'])
def test_open_dir_cancel_or_yes_failed_save_does_not_switch(dirty_directory, tmp_path, monkeypatch, outcome):
    """[must-fail-on-base] Cancel and unsuccessful Yes preserve the old state."""
    s, _, _ = dirty_directory
    window = s.window
    [first] = _make_images(tmp_path / 'new', 'first.png')
    events, attempts = [], []
    _open_dir_picker(monkeypatch, events, first.parent)
    _answer_prompt(monkeypatch, events, QMessageBox.Cancel if outcome == 'cancel' else QMessageBox.Yes)
    if outcome == 'writer-failure':
        _fail_voc_writer(monkeypatch, attempts)
    elif outcome == 'cancel-save-picker':
        [standalone] = _make_images(tmp_path / 'standalone', 'solo.png')
        window.dir_name = window.default_save_dir = None
        window.m_img_list.clear()
        window.file_list_widget.clear()
        _select(window, standalone)
        _edit(s, [], 'pending')

        def cancel_save(**kwargs):
            events.append('save picker')
            return ''

        monkeypatch.setattr(window, 'save_file_dialog', cancel_save)
    before = _document_state(window)

    window.open_dir_dialog()

    assert events == ['picker', 'prompt'] + (['save picker'] if outcome == 'cancel-save-picker' else [])
    assert _document_state(window) == before
    if outcome == 'writer-failure':
        assert len(attempts) == 1
        assert s.errors == [('Error saving label data', '<b>injected VOC writer failure</b>')]
    else:
        assert not attempts and not s.errors


@pytest.fixture
def close_case(dataset, open_session, monkeypatch):
    root, output = dataset
    [image] = _make_images(root, 'single.png')
    s = open_session(root, output)
    target = output / 'single.xml'
    _voc_file(target, image, 'old')
    _select(s.window, image)
    _edit(s, [], 'pending')
    settings_calls = []
    save_settings = s.window.settings.save

    def persist():
        settings_calls.append(True)
        return save_settings()

    monkeypatch.setattr(s.window.settings, 'save', persist)
    return s, target, settings_calls


@pytest.mark.parametrize('existing_settings', [True, False], ids=['existing-settings', 'absent-settings'])
def test_close_yes_failed_save_keeps_window_open_and_annotation_intact(close_case, monkeypatch, existing_settings):
    """A refused close preserves edits and leaves the settings path untouched."""
    s, target, settings_calls = close_case
    settings_path = Path(s.window.settings.path)
    if existing_settings:
        settings_path.write_bytes(b'pre-existing settings bytes')
    settings_before = settings_path.read_bytes() if existing_settings else None
    events, attempts = [], []
    _answer_prompt(monkeypatch, events, QMessageBox.Yes)
    _fail_voc_writer(monkeypatch, attempts)
    before, original = _document_state(s.window), target.read_bytes()
    assert s.window.isVisible()

    result = s.window.close()

    assert events == ['prompt'] and attempts == [target]
    assert s.errors == [('Error saving label data', '<b>injected VOC writer failure</b>')]
    assert result is False and s.window.isVisible()
    assert _document_state(s.window) == before
    assert target.read_bytes() == original
    assert settings_calls == []
    assert (settings_path.read_bytes() if settings_path.exists() else None) == settings_before


def test_close_no_persists_settings_without_saving_labels(close_case, monkeypatch):
    """[regression-guard] A real close after No writes settings and leaves labels alone."""
    s, target, settings_calls = close_case
    events = []
    _answer_prompt(monkeypatch, events, QMessageBox.No)
    monkeypatch.setattr(s.window, 'save_file', lambda: events.append('unexpected save'))
    original = target.read_bytes()
    assert s.window.isVisible()

    assert s.window.close() is True

    assert events == ['prompt'] and not s.window.isVisible()
    assert target.read_bytes() == original and not s.errors
    assert settings_calls == [True] and Path(s.window.settings.path).is_file()


@pytest.mark.parametrize('decision', ['discard', 'cancel', 'save-fails', 'close-veto'])
@pytest.mark.parametrize('frozen', [False, True], ids=['source', 'frozen'])
def test_reset_all_waits_for_accepted_close(close_case, monkeypatch, decision, frozen):
    session, target, settings_calls = close_case
    window = session.window
    monkeypatch.setattr(sys, 'frozen', frozen, raising=False)
    settings_path = Path(window.settings.path)
    window.settings['reset-test'] = 'persisted value'
    assert window.settings.save()
    settings_calls.clear()
    original_settings, original_annotation = settings_path.read_bytes(), target.read_bytes()
    original_state = _document_state(window)
    events, attempts, exceptions = [], [], []
    answer = {'discard': QMessageBox.No, 'cancel': QMessageBox.Cancel,
              'save-fails': QMessageBox.Yes, 'close-veto': QMessageBox.No}[decision]
    _answer_prompt(monkeypatch, events, answer)
    _fail_voc_writer(monkeypatch, attempts)
    monkeypatch.setattr(sys, 'excepthook', lambda _, error, __: exceptions.append(error))
    for name in ('critical', 'question', 'information', 'exec_'):
        monkeypatch.setattr(QMessageBox, name, lambda *args: events.append('unexpected dialog') or QMessageBox.Cancel)
    check_changes = window.may_continue
    reset = window.settings.reset

    def may_continue():
        events.append('may_continue')
        return check_changes()

    def reset_settings():
        events.append(('reset', window.isVisible(), settings_path.is_file()))
        return reset()

    def restart(*args):
        events.append(('restart', args, settings_path.exists()))
        return True, 1234

    monkeypatch.setattr(window, 'may_continue', may_continue)
    monkeypatch.setattr(window.settings, 'reset', reset_settings)
    monkeypatch.setattr(labelimg.QProcess, 'startDetached', restart)

    class VetoClose(QObject):
        def eventFilter(self, receiver, event):
            if event.type() == QEvent.Close:
                event.ignore()
                return True
            return False

    veto = VetoClose()
    if decision == 'close-veto':
        window.installEventFilter(veto)

    window.actions.resetAll.trigger()

    assert not exceptions and not settings_calls
    assert events[:2] == ['may_continue', 'prompt']
    assert target.read_bytes() == original_annotation
    if decision == 'discard':
        assert events[2:] == [('reset', False, True),
                              ('restart', (sys.executable,
                                           [] if frozen else [os.path.abspath(labelimg.__file__)]), False)]
        assert not window.isVisible() and not settings_path.exists() and window.settings.data == {}
    else:
        assert events[2:] == [] and window.isVisible() and settings_path.read_bytes() == original_settings
        assert _document_state(window) == original_state
        assert window.settings['reset-test'] == 'persisted value'
    if decision == 'save-fails':
        assert attempts == [target] and session.errors == [
            ('Error saving label data', '<b>injected VOC writer failure</b>')]
    else:
        assert not attempts and not session.errors
    if decision == 'close-veto':
        window.removeEventFilter(veto)
        window.set_clean()
        assert window.close() is True and settings_calls == [True]


@pytest.mark.parametrize('direction', ['prev', 'next'])
def test_autosave_failure_blocks_next_and_previous_without_prompt(dirty_directory, monkeypatch, direction):
    """[must-fail-on-base] Failed autosave stops navigation before the discard prompt."""
    s, images, output = dirty_directory
    window = s.window
    window.auto_saving.setChecked(True)
    events, attempts = [], []
    _answer_prompt(monkeypatch, events, QMessageBox.No)
    _fail_voc_writer(monkeypatch, attempts)
    before = _document_state(window)

    getattr(window, 'open_%s_image' % direction)()

    assert len(attempts) == 1
    assert events == []
    assert attempts == [output / 'train' / images[1].with_suffix('.xml').name]
    assert s.errors == [('Error saving label data', '<b>injected VOC writer failure</b>')]
    assert _document_state(window) == before


@pytest.mark.parametrize('direction', ['prev', 'next'])
@pytest.mark.parametrize('selected', [False, True], ids=['cancelled', 'selected'])
def test_autosave_save_dir_picker_preserves_pending_shapes(dirty_directory, monkeypatch, direction, selected):
    """[must-fail-on-base] Choosing a destination preserves pending boxes for the next action."""
    s, images, output = dirty_directory
    window = s.window
    window.auto_saving.setChecked(True)
    window.default_save_dir = None
    target = output / 'train/b.xml'
    _voc_file(target, images[1], 'existing')
    # The adjacent file exposes the base's unwanted reload even on cancellation.
    _voc_file(images[1].with_suffix('.xml'), images[1], 'adjacent')
    _voc_file(output / 'b.xml', images[1], 'flat')
    selected_bytes = target.read_bytes()
    events = []
    _open_dir_picker(monkeypatch, events, output if selected else '')
    monkeypatch.setattr(window, '_confirm_overwrite', lambda *args: pytest.fail('Autosave must not prompt'))
    before = _document_state(window)
    navigate = getattr(window, 'open_%s_image' % direction)

    navigate()

    expected = list(before)
    if selected:
        expected[7] = str(output)
    assert events == ['picker']
    assert _document_state(window) == tuple(expected)
    assert _canvas_labels(window) == ['pending'] and target.read_bytes() == selected_bytes
    if selected:
        # U3-PRIO autosave pauses at an existing destination that needs overwrite confirmation.
        navigate()
        assert events == ['picker']
        assert window.statusBar().currentMessage() == (
            f'Auto Save paused: rewriting "{target}" requires confirmation. Use Save to review.')
        assert window.cur_img_idx == 1 and window.file_path == str(images[1])
        assert window.dirty and _canvas_labels(window) == ['pending']
        assert _document_state(window) == tuple(expected)
        assert target.read_bytes() == selected_bytes
    assert not s.errors


@pytest.mark.parametrize('direction', ['prev', 'next'])
@pytest.mark.parametrize('dirty', [False, True], ids=['clean', 'dirty'])
@pytest.mark.parametrize('selected', [False, True], ids=['cancelled', 'selected'])
def test_autosave_without_save_dir_returns_after_picker(dirty_directory, monkeypatch, direction, dirty, selected):
    """[regression-guard] No-directory autosave always stops after the picker."""
    s, images, output = dirty_directory
    window = s.window
    window.auto_saving.setChecked(True)
    window.default_save_dir = None
    if not dirty:
        window.set_clean()
    events = []
    _open_dir_picker(monkeypatch, events, output if selected else '')
    monkeypatch.setattr(window, 'save_file', lambda: events.append('unexpected save'))

    getattr(window, 'open_%s_image' % direction)()

    assert events == ['picker']
    assert window.file_path == str(images[1]) and window.cur_img_idx == 1


@pytest.mark.parametrize('format_', [FORMAT_COCO, FORMAT_PASCALVOC])
@pytest.mark.parametrize('configured', [False, True], ids=['unconfigured', 'configured'])
def test_save_file_without_loaded_image_is_successful_noop(dataset, open_session, monkeypatch, format_, configured):
    """[must-fail-on-base] Save with no image succeeds without a writer or picker."""
    _, output = dataset
    s = open_session(save_dir=output if configured else None, format_=format_)
    calls = []
    monkeypatch.setattr(s.window, 'save_file_dialog', lambda **kwargs: calls.append('picker'))
    monkeypatch.setattr(s.window, 'save_labels', lambda *args: calls.append('writer'))
    dataset_target = s.window.coco_dataset_target

    def track_dataset_target(*args):
        calls.append('dataset target')
        return dataset_target(*args)

    monkeypatch.setattr(s.window, 'coco_dataset_target', track_dataset_target)
    assert not s.window.file_path

    assert s.window.save_file() is True

    assert calls == [] and not s.errors and list(output.iterdir()) == []


def test_cancelled_or_failed_first_save_keeps_picker_retryable(dataset, open_session, monkeypatch):
    """[must-fail-on-base] Cancellation and first-write failure both allow another picker attempt."""
    root, output = dataset
    [image] = _make_images(root, 'single.png')
    s = open_session()
    window = s.window
    _select(window, image)
    _edit(s, [], 'pending')
    blocked, final = output / 'blocked.xml', output / 'final'
    choices = iter(['', str(blocked), str(final)])
    picked = []
    save_voc = PascalVocWriter.save

    def pick(**kwargs):
        picked.append(kwargs)
        return next(choices)

    def write(writer, target_file=None):
        if Path(target_file) == blocked:
            raise PermissionError('injected first write failure')
        return save_voc(writer, target_file)

    monkeypatch.setattr(window, 'save_file_dialog', pick)
    monkeypatch.setattr(PascalVocWriter, 'save', write)
    results = []
    for _ in range(2):
        results.append(window.save_file())
        assert window.dirty and list(output.iterdir()) == []
    results.append(window.save_file())

    assert picked == [{'remove_ext': False}] * 3
    assert results == [False, False, True]
    assert not window.dirty and window.label_file is not None
    assert s.errors == [('Error saving label data', '<b>injected first write failure</b>')]
    target = final.with_suffix('.xml')
    assert list(output.iterdir()) == [target]
    assert str(target) in window.statusBar().currentMessage()


@pytest.mark.parametrize('format_, suffix', SIDECAR_CASES)
def test_save_file_conserves_three_same_stem_images(dataset, open_session, format_, suffix):
    """[must-fail-on-base] Three same-stem images retain independent records and geometry."""
    root, output = dataset
    images = _make_images(root, *SAME_STEM_IMAGES)
    s = open_session(root, output, format_=format_)
    expected = {}
    for i, image in enumerate(images):
        _select(s.window, image, format_)
        assert _canvas_labels(s.window) == []
        label = 'label-%d' % i
        points = [(2 + i, 4), (10 + i, 4), (10 + i, 12), (2 + i, 12)]
        _edit(s, [], label)
        s.window.canvas.shapes[0].points = [QPointF(x, y) for x, y in points]
        target = output / image.relative_to(root).with_suffix(suffix)

        saved = s.window.save_file()

        assert target.is_file()
        assert saved is True and not s.errors
        expected[image] = (target, label, points)

    paths = {path for path in output.rglob('*' + suffix) if path.name != 'classes.txt'}
    assert paths == {target for target, _, _ in expected.values()}
    assert len(images) == len(paths) == 3
    records = 0
    for image, (target, label, points) in expected.items():
        _select(s.window, image)
        [shape] = s.window.canvas.shapes
        assert shape.label == label and [(p.x(), p.y()) for p in shape.points] == points
        if suffix == '.xml':
            reader = PascalVocReader(str(target))
        elif suffix == '.txt':
            reader = YoloReader(str(target), s.window.image)
            assert Path(reader.class_list_path) == target.parent / 'classes.txt'
        else:
            reader = CreateMLReader(str(target), str(image))
            [entry] = json.loads(target.read_bytes())
            assert entry['image'] == image.name and len(entry['annotations']) == 1
        shapes = reader.get_shapes()
        records += len(shapes)
        [decoded] = shapes
        assert decoded[:2] == (label, points)
    assert records == 3


def test_save_file_mirrors_case_unicode_and_final_extension(dataset, open_session):
    """[must-fail-on-base] Mirroring keeps source spelling and appends the full format suffix."""
    root, output = dataset
    [image] = _make_images(root, 'Tráin/검수/report.xml.png')
    s = open_session(root, output)
    if os.name == 'nt':
        s.window.dir_name = str(root).swapcase().replace('\\', '/')
    _edit(s, [], 'pending')

    saved = s.window.save_file()

    target = output / 'Tráin/검수/report.xml.xml'
    assert target.is_file()
    assert saved is True and not s.errors
    assert [path.name for path in output.iterdir()] == ['Tráin']
    assert [path.name for path in target.parent.parent.iterdir()] == ['검수']
    assert list(output.rglob('*.xml')) == [target]
    assert str(target) in s.window.statusBar().currentMessage()
    assert [shape[0] for shape in PascalVocReader(str(target)).get_shapes()] == ['pending']


@pytest.fixture(params=['sibling-prefix', 'different-drive'])
def flat_fallback(dataset, open_session, monkeypatch, request):
    root, output = dataset
    _make_images(root, 'base.png')
    s = open_session(root, output)
    image_root = root.with_name(root.name + '-other') if request.param == 'sibling-prefix' else root
    [image] = _make_images(image_root, 'nested/current.png')
    _select(s.window, image)

    if request.param == 'different-drive':
        original = os.path.commonpath

        def commonpath(paths):
            if list(paths) == [os.path.normcase(str(root)), os.path.normcase(str(image))]:
                raise ValueError('injected different drives')
            return original(paths)

        monkeypatch.setattr(os.path, 'commonpath', commonpath)
    _edit(s, [], 'pending')
    return s, output / 'current.xml'


def test_save_file_outside_root_or_drive_falls_back_flat(flat_fallback):
    """[regression-guard] An outside path still has the exact flat destination."""
    s, target = flat_fallback

    s.window.save_file()

    assert list(target.parent.rglob('*.xml')) == [target]
    assert [shape[0] for shape in PascalVocReader(str(target)).get_shapes()] == ['pending']
    assert not s.errors


def test_save_file_outside_root_or_drive_reports_success(flat_fallback):
    """[must-fail-on-base] A successful flat fallback returns True."""
    s, target = flat_fallback

    result = s.window.save_file()

    assert target.is_file()
    assert result is True


def test_save_file_makedirs_failure_reports_and_keeps_dirty(dirty_directory, monkeypatch):
    """[must-fail-on-base] A mirrored parent creation error stops before the writer."""
    s, _, output = dirty_directory
    existing = output / 'b.xml'
    existing.write_bytes(b'existing flat file')
    attempted, writer_calls = [], []
    makedirs = os.makedirs

    def mkdir(path, *args, **kwargs):
        if Path(path) == output / 'train':
            attempted.append((Path(path), kwargs))
            raise PermissionError('injected parent creation failure')
        return makedirs(path, *args, **kwargs)

    monkeypatch.setattr(os, 'makedirs', mkdir)
    monkeypatch.setattr(PascalVocWriter, 'save', lambda *args, **kwargs: writer_calls.append(kwargs))
    before = _document_state(s.window)

    result = s.window.save_file()

    assert attempted == [(output / 'train', {'exist_ok': True})]
    assert result is False and not writer_calls
    assert _document_state(s.window) == before
    [(title, message)] = s.errors
    assert title == 'Error saving label data'
    assert str(output / 'train/b.xml') in message and 'injected parent creation failure' in message
    assert list(output.iterdir()) == [existing] and existing.read_bytes() == b'existing flat file'


def _voc_file(path, image, label, provenance=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = PascalVocWriter(image.parent.name, image.name, [16, 16, 3], local_img_path=provenance)
    writer.add_bnd_box(4, 4, 12, 12, label, 0)
    writer.save(str(path))


def _legacy_file(path, image, label='legacy', provenance=None):
    if path.suffix == '.xml':
        _voc_file(path, image, label, provenance)
    elif path.suffix == '.txt':
        _yolo_files(path, (label + '\n').encode('utf-8'))
    else:
        path.write_text(json.dumps([{'image': image.name, 'annotations': [
            {'label': label, 'coordinates': {'x': 8, 'y': 8, 'width': 8, 'height': 8}}
        ]}]), encoding='utf-8')
    return path.read_bytes()


@pytest.mark.parametrize('primary', ['yolo', 'empty-yolo', 'relocated-voc'])
def test_mirrored_location_precedes_legacy_format(dataset, open_session, primary):
    """[must-fail-on-base] The first present primary slot masks any legacy format."""
    root, output = dataset
    [image] = _make_images(root, 'train/0001.png')
    flat = output / '0001.xml'
    original = _legacy_file(flat, image, provenance=str(image))
    if primary == 'relocated-voc':
        _voc_file(output / 'train/0001.xml', image, 'mirrored', str(root.parent / 'previous/0001.png'))
    else:
        rows = b'' if primary == 'empty-yolo' else OLD_ANNOTATION
        _yolo_files(output / 'train/0001.txt', b'mirrored\n', rows)

    s = open_session(root, output)

    assert _canvas_labels(s.window) == ([] if primary == 'empty-yolo' else ['mirrored'])
    assert flat.read_bytes() == original and not s.errors


def test_primary_formats_keep_xml_txt_json_priority(dataset, open_session):
    """Exact primary mtime ties prefer XML, then TXT, then JSON."""
    root, output = dataset
    [image] = _make_images(root, '0001.png')
    paths = [output / ('0001' + suffix) for _, suffix in SIDECAR_CASES]
    for path in paths:
        _legacy_file(path, image, label=path.suffix)
        os.utime(path, ns=(1_700_000_000_000_000_000,) * 2)
    s = open_session(root, output)
    for path in paths:
        _select(s.window, image)
        assert _canvas_labels(s.window) == [path.suffix]
        path.unlink()
    assert not s.errors


@pytest.mark.parametrize('format_, suffix', SIDECAR_CASES)
@pytest.mark.parametrize('with_legacy', [False, True], ids=['fresh', 'legacy'])
def test_unique_legacy_sidecar_loads_and_nested_save_leaves_it(dataset, open_session, format_, suffix, with_legacy):
    """[must-fail-on-base] First nested saves use the mirrored path with or without historical labels."""
    root, output = dataset
    [image] = _make_images(root, 'train/0001.png')
    flat = output / ('0001' + suffix)
    if with_legacy:
        original = _legacy_file(flat, image)
    s = open_session(root, output, format_=format_)
    assert _canvas_labels(s.window) == (['legacy'] if with_legacy else [])
    _edit(s, [], 'current')

    saved = s.window.save_file()

    mirrored = output / ('train/0001' + suffix)
    assert mirrored.is_file()
    assert saved is True and not s.errors
    if with_legacy:
        assert flat.read_bytes() == original
    else:
        assert not flat.exists()
    _select(s.window, image)
    assert _canvas_labels(s.window) == ['current']


@pytest.mark.parametrize('suffix', ['.xml', '.txt', '.json'])
def test_unique_legacy_sidecar_loads(dataset, open_session, suffix):
    """[regression-guard] An eligible flat annotation remains readable for a unique nested stem."""
    root, output = dataset
    [image] = _make_images(root, 'train/0001.png')
    _legacy_file(output / ('0001' + suffix), image)

    s = open_session(root, output)

    assert _canvas_labels(s.window) == ['legacy'] and not s.errors


@pytest.mark.parametrize('suffix', ['.xml', '.txt', '.json'])
def test_ambiguous_legacy_sidecars_without_provenance_are_ignored(dataset, open_session, suffix):
    """[must-fail-on-base] Ambiguous stems never inherit an unowned flat label."""
    root, output = dataset
    images = _make_images(root, *SAME_STEM_IMAGES[:2])
    flat = output / ('0001' + suffix)
    original = _legacy_file(flat, images[0])
    s = open_session(root, output)
    for image in images:
        _select(s.window, image)
        assert _canvas_labels(s.window) == []
    assert flat.read_bytes() == original and not s.errors


@pytest.mark.parametrize('alias', [False, True] if os.name == 'nt' else [False], ids=lambda alias: 'windows-alias' if alias else 'exact')
def test_legacy_voc_path_identifies_one_image_with_ambiguous_stem(dataset, open_session, alias):
    """[must-fail-on-base] Absolute legacy VOC provenance disambiguates a repeated stem."""
    root, output = dataset
    train, val = _make_images(root, *SAME_STEM_IMAGES[:2])
    provenance = str(train)
    if alias:
        provenance = provenance.swapcase().replace('\\', '/')
    _legacy_file(output / '0001.xml', train, provenance=provenance)
    s = open_session(root, output)

    _select(s.window, train)
    assert _canvas_labels(s.window) == ['legacy']
    _select(s.window, val)
    assert _canvas_labels(s.window) == [] and not s.errors


@pytest.mark.parametrize('provenance', ['mismatched', 'empty', 'relative'])
def test_legacy_voc_path_mismatch_allows_lower_priority_owned_txt(dataset, open_session, provenance):
    """[must-fail-on-base] Invalid or mismatched VOC leaves an eligible flat TXT visible."""
    root, output = dataset
    [image] = _make_images(root, 'train/0001.png')
    stored = {'mismatched': str(root / 'other/0001.png'), 'empty': '', 'relative': 'train/0001.png'}
    xml = output / '0001.xml'
    original = _legacy_file(xml, image, label='voc', provenance=stored[provenance])
    _legacy_file(output / '0001.txt', image, label='yolo')

    s = open_session(root, output)

    assert _canvas_labels(s.window) == ['yolo'] and not s.errors
    assert xml.read_bytes() == original


def _classify_destination(root):
    return root.with_name(root.name + '_good')


@pytest.mark.parametrize('with_flat', [False, True], ids=['no-flat', 'flat-retained'])
def test_classify_moves_primary_sidecars_from_the_mirrored_location(dataset, open_session, with_flat):
    """[must-fail-on-base] Classify moves both mirrored formats and Undo restores their paths."""
    root, output = dataset
    train, val = _make_images(root, *SAME_STEM_IMAGES[:2])
    primary = [output / 'train/0001.xml', output / 'train/0001.txt']
    originals = [_legacy_file(path, train, provenance=str(train)) for path in primary]
    flat = output / '0001.xml'
    if with_flat:
        flat_bytes = _legacy_file(flat, train, label='flat', provenance=str(train))
    s = open_session(root, output)
    _select(s.window, train)

    s.window.classify_current_image('good')

    dest = _classify_destination(root)
    assert (dest / train.name).is_file() and not train.exists()
    for path, original in zip(primary, originals):
        assert (dest / path.name).read_bytes() == original and not path.exists()
    status = s.window.statusBar().currentMessage()
    assert 'Ctrl+Z to undo' in status
    if with_flat:
        assert flat.read_bytes() == flat_bytes and 'label left at %s' % flat in status
    else:
        assert 'label left at' not in status
    assert s.window.file_path == str(val) and not s.errors

    s.window.undo_classify()

    assert train.is_file() and s.window.file_path == str(train)
    assert [path.read_bytes() for path in primary] == originals
    assert list(dest.iterdir()) == []


@pytest.mark.parametrize('matched', [True, False], ids=['matched', 'mismatched'])
def test_classify_moves_only_matched_legacy_voc_and_reports_retained_paths(dataset, open_session, matched):
    """[must-fail-on-base] Only selected flat VOC with matching provenance may follow the image."""
    root, output = dataset
    train, val = _make_images(root, *SAME_STEM_IMAGES[:2])
    flat = [output / ('0001' + suffix) for _, suffix in SIDECAR_CASES]
    originals = [_legacy_file(path, train, provenance=str(train if matched else val)) for path in flat]
    s = open_session(root, output)
    _select(s.window, train)

    s.window.classify_current_image('good')

    retained = flat[1:] if matched else flat
    dest = _classify_destination(root)
    assert (dest / train.name).is_file() and not train.exists()
    assert (dest / flat[0].name).is_file() == matched
    assert flat[0].is_file() != matched
    assert not any((dest / path.name).exists() for path in flat[1:])
    status = s.window.statusBar().currentMessage()
    markers = ['label left at %s' % path for path in retained]
    positions = [status.index(marker) for marker in markers]
    assert positions == sorted(positions) and all(status.count(marker) == 1 for marker in markers)
    assert 'Ctrl+Z to undo' in status and not s.errors
    for path in retained:
        assert path.read_bytes() == originals[flat.index(path)]
    if matched:
        assert (dest / flat[0].name).read_bytes() == originals[0]

    s.window.undo_classify()

    assert train.is_file() and [path.read_bytes() for path in flat] == originals
    assert list(dest.iterdir()) == []


def test_classify_rescan_does_not_give_other_image_mismatched_voc(dataset, open_session):
    """[must-fail-on-base] A masked flat VOC remains ineligible after its owner leaves the scan."""
    root, output = dataset
    train, val = _make_images(root, *SAME_STEM_IMAGES[:2])
    flat = output / '0001.xml'
    original = _legacy_file(flat, train, provenance=str(train))
    _voc_file(output / 'train/0001.xml', train, 'mirrored', str(train))
    s = open_session(root, output)
    _select(s.window, train)

    s.window.classify_current_image('good')

    assert flat.read_bytes() == original
    assert 'label left at %s' % flat in s.window.statusBar().currentMessage()
    assert s.window.m_img_list == [str(val)] and s.window.file_path == str(val)
    assert _canvas_labels(s.window) == [] and not s.errors


@pytest.mark.parametrize('suffix', ['.xml', '.txt', '.json'])
def test_classify_rescan_can_admit_unproven_unique_legacy(dataset, open_session, suffix):
    """[must-fail-on-base] Retained legacy paths can become loadable after a real rescan."""
    root, output = dataset
    train, val = _make_images(root, *SAME_STEM_IMAGES[:2])
    flat = output / ('0001' + suffix)
    original = _legacy_file(flat, train)
    s = open_session(root, output)
    _select(s.window, train)
    assert _canvas_labels(s.window) == []

    s.window.classify_current_image('good')

    assert flat.read_bytes() == original
    assert 'label left at %s' % flat in s.window.statusBar().currentMessage()
    assert s.window.m_img_list == [str(val)] and s.window.file_path == str(val)
    assert _canvas_labels(s.window) == ['legacy'] and not s.errors


def test_coincident_top_level_voc_still_loads_and_classifies(dataset, open_session):
    """[regression-guard] Top-level primary VOC ignores legacy provenance constraints."""
    root, output = dataset
    [image] = _make_images(root, '0001.png')
    source = output / '0001.xml'
    original = _legacy_file(source, image, provenance=str(root / 'previous/0001.png'))
    s = open_session(root, output)
    assert _canvas_labels(s.window) == ['legacy']

    s.window.classify_current_image('good')

    dest = _classify_destination(root)
    assert (dest / image.name).is_file()
    assert (dest / source.name).read_bytes() == original and not source.exists()
    assert not s.errors


def test_docs_record_mirrored_sidecars_and_retained_legacy_files():
    """[must-fail-on-base] The README and format reference explain mirrored and retained labels."""
    repository = Path(__file__).resolve().parents[1]
    readme = (repository / 'README.rst').read_text(encoding='utf-8')
    reference = (repository / 'docs/reference/formats.md').read_text(encoding='utf-8')
    for document in (readme, reference):
        assert all('S/%s/0001.' % folder in document for folder in ('train', 'val'))
        assert '플랫' in document and '그대로 남' in document
    assert '학습 파이프라인' in readme
    assert '<path>' in reference and '절대 경로가 일치' in reference
    assert '스캔 목록' in reference and '유일' in reference


# Fix round 1: keep the windows hidden and use only fixture-local UI spies.
@pytest.fixture
def open_hidden_session(open_session, monkeypatch):
    monkeypatch.setattr(labelimg.MainWindow, 'show', lambda window: None)
    sessions = []

    def open_window(*args, **kwargs):
        session = open_session(*args, **kwargs)
        sessions.append(session)
        return session

    yield open_window
    for session in reversed(sessions):
        session.window.set_clean()
        session.window.close()


def test_save_succeeds_when_cp949_stdout_cannot_log_path(dataset, open_hidden_session, monkeypatch):
    """[must-fail-on-base] A legacy console cannot turn a published save into a failure."""
    root, output = dataset
    [image] = _make_images(root, '🦊/sample.png')
    s = open_hidden_session(root, output, format_=FORMAT_YOLO)
    _edit(s, ['bus'], 'bus')

    with io.TextIOWrapper(io.BytesIO(), encoding='cp949', errors='strict') as console:
        with pytest.raises(UnicodeEncodeError):
            console.write(str(image))
        with monkeypatch.context() as patch:
            patch.setattr(sys, 'stdout', console)
            result = s.window.save_file()

    assert result is True and not s.window.dirty and not s.errors
    assert (output / '🦊/sample.txt').read_bytes() == OLD_ANNOTATION


@pytest.mark.parametrize('folder', ['train', ''], ids=['nested', 'top-level'])
def test_classes_image_load_and_classify_leave_yolo_dictionaries(dataset, open_hidden_session, folder):
    """[must-fail-on-base] The reserved dictionary is never loaded or moved as a sidecar."""
    root, _ = dataset
    image, reserved = _make_images(root, str(Path(folder) / 'a.png'), str(Path(folder) / 'classes.png'))
    s = open_hidden_session(root, root, format_=FORMAT_YOLO)
    _select(s.window, image, FORMAT_YOLO)
    _edit(s, ['bus'], 'bus')
    assert s.window.save_file() is True
    dictionaries = {root / 'classes.txt', image.parent / 'classes.txt'}
    assert all(path.read_bytes() == b'bus\n' for path in dictionaries)

    _select(s.window, reserved)
    assert _canvas_labels(s.window) == [] and not s.errors
    assert s.window.statusBar().currentMessage() == 'Loaded ' + reserved.name
    s.window.classify_current_image('good')

    assert sorted(p.name for p in _classify_destination(root).iterdir()) == ['classes.png']
    assert not reserved.exists()
    assert all(path.read_bytes() == b'bus\n' for path in dictionaries)
    assert 'label left at' not in s.window.statusBar().currentMessage()
    _select(s.window, image)
    assert _canvas_labels(s.window) == ['bus'] and not s.errors


def test_classify_classes_image_with_primary_voc_leaves_both_yolo_dictionaries(dataset, open_hidden_session):
    """[must-fail-on-base] Selecting a real primary sidecar still excludes both dictionaries."""
    root, output = dataset
    [image] = _make_images(root, 'train/classes.png')
    xml = output / 'train/classes.xml'
    original = _legacy_file(xml, image)
    dictionaries = [output / 'classes.txt', xml.parent / 'classes.txt']
    for dictionary in dictionaries:
        dictionary.write_bytes(b'bus\n')
    s = open_hidden_session(root, output)
    assert _canvas_labels(s.window) == ['legacy'] and not s.errors

    s.window.classify_current_image('good')

    destination = _classify_destination(root)
    assert (destination / 'classes.png').is_file()
    assert (destination / 'classes.xml').read_bytes() == original
    assert all(path.read_bytes() == b'bus\n' for path in dictionaries)
    assert not (destination / 'classes.txt').exists()
    assert 'label left at' not in s.window.statusBar().currentMessage()


@pytest.mark.skipif(os.name == 'nt', reason='requires POSIX permissions and umask')
def test_yolo_publish_preserves_dictionary_mode_and_uses_umask_for_new_label(dataset, open_hidden_session):
    """[must-fail-on-base] Replacements preserve mode and new files inherit the umask."""
    root, output = dataset
    _make_images(root, 'sample.png')
    dictionary = output / 'classes.txt'
    dictionary.write_bytes(b'bus\n')
    dictionary.chmod(0o664)
    target = output / 'sample.txt'
    s = open_hidden_session(root, output, format_=FORMAT_YOLO)
    _edit(s, ['bus'], 'bike')

    previous_mask = os.umask(0o027)
    try:
        result = s.window.save_file()
    finally:
        os.umask(previous_mask)

    assert result is True and not s.errors
    assert dictionary.read_bytes() == b'bus\nbike\n'
    assert stat.S_IMODE(dictionary.stat().st_mode) == 0o664
    assert stat.S_IMODE(target.stat().st_mode) == (0o666 & ~0o027)


def test_yolo_unreadable_sibling_dictionary_error_names_path_and_encoding(dataset, open_hidden_session):
    """[must-fail-on-base] One diagnostic identifies the undecodable sibling dictionary."""
    root, output = dataset
    train, _ = _make_images(root, 'train/a.png', 'val/b.png')
    dictionary = output / 'val/classes.txt'
    dictionary.parent.mkdir()
    contents = '버스\n'.encode('cp949')
    dictionary.write_bytes(contents)
    s = open_hidden_session(root, output, format_=FORMAT_YOLO)
    _select(s.window, train, FORMAT_YOLO)
    _edit(s, [], 'bus')

    assert s.window.save_file() is False

    [(title, message)] = s.errors
    assert title == 'Error saving label data'
    assert 'cannot read class dictionary "%s":' % dictionary in message
    assert 'Save it as UTF-8 (labelImg reads class lists as UTF-8).' in message
    assert s.window.dirty and dictionary.read_bytes() == contents
    assert list(output.rglob('*.txt')) == [dictionary]


def test_yolo_saves_reuse_scan_mapping_until_rescan(dataset, open_hidden_session, monkeypatch):
    """[must-fail-on-base] Per-image mapping work happens once per scan."""
    root, output = dataset
    count = 32
    images = _make_images(root, *('train/image-%02d.png' % index for index in range(count)))
    real_stems = labelimg.annotation_stems
    calls = []

    def record_stems(path, *args):
        calls.append(path)
        return real_stems(path, *args)

    monkeypatch.setattr(labelimg, 'annotation_stems', record_stems)
    s = open_hidden_session(root, output, format_=FORMAT_YOLO)
    assert s.window.file_path == str(images[0])
    for label in ('bus', 'bike'):
        _edit(s, [], label)
        calls.clear()
        assert s.window.save_file() is True
        assert len(calls) <= 2, 'Unexpected remapping during save for %s' % label

    [new_image] = _make_images(root, 'val/new.png')
    calls.clear()
    s.window.import_dir_images(str(root))
    assert str(new_image) in calls
    assert set(map(str, images)) <= set(calls)
    _select(s.window, new_image, FORMAT_YOLO)
    _edit(s, [], 'bike')
    calls.clear()
    assert s.window.save_file() is True and not s.errors
    assert len(calls) <= 2
    assert (output / 'val/classes.txt').read_bytes() == b'bus\nbike\n'


@pytest.mark.parametrize('kind', ['mismatched', 'ambiguous'])
def test_skipped_flat_sidecar_status_names_path_and_reason(dataset, open_hidden_session, kind):
    """[must-fail-on-base] The status bar explains a rejected existing flat label."""
    root, output = dataset
    train, val = _make_images(root, *SAME_STEM_IMAGES[:2])
    flat = output / '0001.xml'
    if kind == 'mismatched':
        _legacy_file(flat, train, provenance=str(val))
        reason = 'it records another image path (%s)' % val
    else:
        _legacy_file(flat, train)
        reason = '0001 is shared by 2 images and the file has no image path'
    s = open_hidden_session(root, output)
    _select(s.window, train)

    assert _canvas_labels(s.window) == [] and not s.errors
    assert s.window.statusBar().currentMessage() == 'Flat label %s not loaded: %s' % (flat, reason)


def test_no_skipped_flat_sidecar_status_when_none_exists(dataset, open_hidden_session):
    """[regression-guard] With no flat file the ordinary image status stays visible."""
    root, output = dataset
    train, _ = _make_images(root, *SAME_STEM_IMAGES[:2])
    s = open_hidden_session(root, output)
    _select(s.window, train)

    assert s.window.statusBar().currentMessage() == 'Loaded ' + train.name
    assert not s.errors


@pytest.mark.parametrize('refusal', ['incompatible', 'orphan', 'unreadable', 'non-round-trip'])
def test_persistent_yolo_refusal_keeps_guidance_and_offers_escape(dataset, open_hidden_session, refusal):
    """[must-fail-on-base] A persistent refusal tells the user how to continue working."""
    root, output = dataset
    train, _ = _make_images(root, 'train/a.png', 'val/b.png')
    if refusal == 'incompatible':
        (output / 'classes.txt').write_bytes(b'bus\ncar\n')
        _yolo_files(output / 'val/b.txt', b'car\nbus\n')
        guidance = 'Reconcile the dictionaries manually'
    elif refusal == 'orphan':
        guidance = 'has no class dictionary'
    elif refusal == 'unreadable':
        (output / 'classes.txt').write_bytes(b'\xff')
        guidance = 'Save it as UTF-8'
    else:
        guidance = 'does not round-trip through the YOLO reader'
    s = open_hidden_session(root, output, format_=FORMAT_YOLO)
    _select(s.window, train, FORMAT_YOLO)
    if refusal == 'orphan':
        (output / 'a.txt').write_bytes(OLD_ANNOTATION)
    _edit(s, ['bad\nname'] if refusal == 'non-round-trip' else [], 'bus')

    assert s.window.save_file() is False

    [(title, message)] = s.errors
    assert title == 'Error saving label data'
    assert 'choose No to discard changes at the save prompt' in message
    assert 'turn off Auto Save, or switch annotation format.' in message
    assert guidance in message and s.window.dirty


def test_non_xml_legacy_sidecar_is_excluded_before_loading(dataset, open_hidden_session):
    """[regression-guard] Real non-XML bytes cannot be interpreted as legacy VOC."""
    root, output = dataset
    [image] = _make_images(root, 'train/a.png')
    (output / 'a.xml').write_bytes(b'\xff\x00not XML')
    _yolo_files(output / 'a.txt', b'bus\n')
    s = open_hidden_session(root, output)
    _select(s.window, image)

    assert _canvas_labels(s.window) == ['bus'] and not s.errors


@pytest.mark.parametrize('exception', [etree.LxmlError, ValueError], ids=['lxml-error', 'value-error'])
def test_legacy_voc_parse_exceptions_do_not_escape_image_load(dataset, open_hidden_session, monkeypatch,
                                                              exception):
    """[must-fail-on-base] Non-syntax lxml failures and ValueError exclude legacy XML."""
    root, output = dataset
    [image] = _make_images(root, 'train/a.png')
    flat = output / 'a.xml'
    flat.write_bytes(b'\xff\x00not XML')
    _yolo_files(output / 'a.txt', b'bus\n')
    s = open_hidden_session(save_dir=output)
    parse = etree.parse

    def fail_legacy(path, *args, **kwargs):
        if Path(path) == flat:
            raise exception('injected legacy parse failure')
        return parse(path, *args, **kwargs)

    monkeypatch.setattr(etree, 'parse', fail_legacy)
    s.window.import_dir_images(str(root))

    assert s.window.file_path == str(image)
    assert _canvas_labels(s.window) == ['bus'] and not s.errors


def test_yolo_negative_image_saves_and_reloads_without_dictionary(dataset, open_hidden_session):
    """[must-fail-on-base] A fresh negative image needs an annotation but no classes.txt."""
    root, output = dataset
    [image] = _make_images(root, 'train/background.png')
    s = open_hidden_session(root, output, format_=FORMAT_YOLO)
    _edit(s, [])

    assert s.window.save_file() is True
    target = output / 'train/background.txt'
    assert target.read_bytes() == b''
    assert list(output.rglob('*.txt')) == [target]
    assert not s.window.dirty and not s.errors
    _select(s.window, image)
    assert _canvas_labels(s.window) == [] and not s.errors
    _edit(s, [])
    assert s.window.save_file() is True and not s.window.dirty and not s.errors
    assert target.read_bytes() == b'' and list(output.rglob('*.txt')) == [target]


def test_yolo_blank_lines_load_without_dictionary(dataset, open_hidden_session):
    """[must-fail-on-base] Whitespace-only annotations need no dictionary either."""
    root, output = dataset
    [image] = _make_images(root, 'background.png')
    (output / 'background.txt').write_bytes(b'\n \t\r\n')
    s = open_hidden_session(root, output)
    _select(s.window, image)

    assert _canvas_labels(s.window) == [] and not s.errors


def test_yolo_nonempty_annotation_still_requires_dictionary(tmp_path):
    """[regression-guard] A nonempty annotation needs its class index mapping."""
    target = tmp_path / 'sample.txt'
    target.write_bytes(OLD_ANNOTATION)

    with pytest.raises(YoloParseError, match='classes.txt not found'):
        YoloReader(str(target), QImage(16, 16, QImage.Format_RGB32))


def test_docs_disclose_save_and_flat_voc_residuals():
    """[must-fail-on-base] User docs and release notes describe the four residuals."""
    repository = Path(__file__).resolve().parents[1]
    reference = (repository / 'docs/reference/formats.md').read_text(encoding='utf-8')
    notes = (repository / 'FORK_CHANGES.md').read_text(encoding='utf-8')
    assert all(term in reference for term in ('os.replace', '심볼릭 링크', '일반 파일',
                                              'MAX_PATH', '편집을 유지'))
    assert all(term in notes for term in ('이동하거나 복사', '빈 캔버스', 'Flat label',
                                         '더블 클릭', '저장 여부를 묻지'))


@pytest.mark.parametrize('folder', ['', 'train'], ids=['root', 'subfolder'])
def test_yolo_negative_then_positive_save_seeds_dictionary(dataset, open_hidden_session, folder):
    """[must-fail-on-base] A saved negative image does not block the first positive save."""
    root, _ = dataset
    negative, positive = _make_images(root, Path(folder) / 'negative.png', Path(folder) / 'positive.png')
    s = open_hidden_session(root, root, format_=FORMAT_YOLO)
    _select(s.window, negative)
    _edit(s, [])

    assert s.window.save_file() is True
    negative_txt = negative.with_suffix('.txt')
    original = negative_txt.read_bytes()
    assert original == b''
    assert list(root.rglob('*.txt')) == [negative_txt]

    _select(s.window, positive)
    _edit(s, [], 'bus')

    assert s.window.save_file() is True, s.errors
    assert not s.errors
    assert (root / 'classes.txt').read_bytes() == b'bus\n'
    assert (positive.parent / 'classes.txt').read_bytes() == b'bus\n'
    _assert_saved_yolo(s, positive.with_suffix('.txt'), ['bus'], [0], ['bus'])
    assert negative_txt.read_bytes() == original
    _select(s.window, negative)
    assert _canvas_labels(s.window) == [] and not s.errors


@pytest.mark.parametrize('folder', ['', 'train'], ids=['root', 'subfolder'])
def test_yolo_whitespace_annotation_allows_dictionary_seed(dataset, open_hidden_session, folder):
    """[must-fail-on-base] Legacy whitespace-only annotations hold no class IDs."""
    root, _ = dataset
    background, positive = _make_images(root, Path(folder) / 'background.png', Path(folder) / 'positive.png')
    background_txt = background.with_suffix('.txt')
    original = b'\n \t\r\n'
    background_txt.write_bytes(original)
    s = open_hidden_session(root, root, format_=FORMAT_YOLO)
    _select(s.window, positive)
    _edit(s, [], 'bus')

    assert s.window.save_file() is True, s.errors
    assert not s.errors
    assert (root / 'classes.txt').read_bytes() == b'bus\n'
    assert (positive.parent / 'classes.txt').read_bytes() == b'bus\n'
    _assert_saved_yolo(s, positive.with_suffix('.txt'), ['bus'], [0], ['bus'])
    assert background_txt.read_bytes() == original
    _select(s.window, background)
    assert _canvas_labels(s.window) == [] and not s.errors


@pytest.mark.parametrize('folder', ['', 'train'], ids=['root', 'subfolder'])
@pytest.mark.parametrize('original', [OLD_ANNOTATION, b'\xff'], ids=['nonempty', 'undecodable'])
def test_yolo_orphan_annotation_still_blocks_dictionary_seed(dataset, open_hidden_session, folder, original):
    """[regression-guard] An orphan with class IDs or invalid UTF-8 still refuses a save."""
    root, _ = dataset
    positive, sibling = _make_images(root, Path(folder) / 'positive.png', Path(folder) / 'sibling.png')
    s = open_hidden_session(root, root, format_=FORMAT_YOLO)
    s.target = positive.with_suffix('.txt')
    _select(s.window, positive)
    orphan = sibling.with_suffix('.txt')
    orphan.write_bytes(original)
    _edit(s, [], 'bus')

    assert s.window.save_file() is False
    _assert_save_error(s, 'Cannot seed "%s": existing YOLO annotation "%s" has no class dictionary.'
                          % (orphan.parent / 'classes.txt', orphan) + SAVE_REFUSAL_HINT)
    assert list(root.rglob('*.txt')) == [orphan]
    assert orphan.read_bytes() == original


@pytest.mark.skipif(os.name == 'nt', reason='requires POSIX mode preservation')
def test_yolo_save_succeeds_when_chmod_fails(yolo_session, monkeypatch):
    """[must-fail-on-base] A filesystem that rejects chmod still receives the annotation."""
    s = yolo_session
    _edit(s, [], 'bus')

    def reject_chmod(*args):
        raise OSError('injected chmod failure')

    with monkeypatch.context() as chmod_patch:
        chmod_patch.setattr(os, 'chmod', reject_chmod)
        result = s.window.save_file()

    assert result is True, s.errors
    assert not s.errors
    assert s.dictionary.read_bytes() == b'bus\n'
    _assert_saved_yolo(s, s.target, ['bus'], [0], ['bus'])


def test_skipped_flat_voc_status_reports_nonabsolute_path(dataset, open_hidden_session):
    """[must-fail-on-base] A non-absolute VOC path is reported with its recorded value."""
    root, output = dataset
    [image] = _make_images(root, 'train/0001.png')
    flat = output / '0001.xml'
    recorded = 'other-machine/0001.png'
    _legacy_file(flat, image, provenance=recorded)
    s = open_hidden_session(root, output)
    _select(s.window, image)

    assert _canvas_labels(s.window) == [] and not s.errors
    assert s.window.statusBar().currentMessage() == (
        'Flat label %s not loaded: its recorded image path (%s) is not a path on this system '
        '(written on another computer or OS?)' % (flat, recorded))
