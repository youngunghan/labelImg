import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from PyQt5.QtCore import QPointF
from PyQt5.QtGui import QImage
from PyQt5.QtWidgets import QApplication

from labelImg import get_main_app
from libs.constants import FORMAT_YOLO
from libs.labelFile import LabelFile
from libs.shape import Shape
from libs.yolo_io import YoloReader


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


def test_yolo_second_replace_failure_keeps_old_annotation_readable(yolo_session, record_publication):
    """[must-fail-on-base] The annotation stays readable when its replacement fails."""
    s = yolo_session
    s.dictionary.write_bytes(b'old\n')
    s.target.write_bytes(OLD_ANNOTATION)
    _edit(s, ['old'], 'new')
    calls, staged = record_publication(fail_replace=s.target)

    s.window.save_file()

    _assert_save_error(s, 'injected replace failure')
    assert len(staged) == 2 and staged[0] != staged[1]
    assert calls == [('stage', s.target.parent), ('stage', s.target.parent),
                     ('replace', s.dictionary), ('replace', s.target), ('unlink', staged[1])]
    assert s.dictionary.read_bytes() == b'old\nnew\n'
    assert s.target.read_bytes() == OLD_ANNOTATION
    assert _read_labels(s, s.target) == ['old']


def test_yolo_first_replace_failure_preserves_both_files(yolo_session, record_publication):
    """[must-fail-on-base] A dictionary replacement failure stops publication."""
    s = yolo_session
    s.dictionary.write_bytes(b'old\n')
    s.target.write_bytes(OLD_ANNOTATION)
    _edit(s, ['old'], 'new')
    calls, staged = record_publication(fail_replace=s.dictionary)

    s.window.save_file()

    _assert_save_error(s, 'injected replace failure')
    assert len(staged) == 2 and staged[0] != staged[1]
    assert calls == [('stage', s.target.parent), ('stage', s.target.parent), ('replace', s.dictionary),
                     ('unlink', staged[0]), ('unlink', staged[1])]
    assert s.dictionary.read_bytes() == b'old\n'
    assert s.target.read_bytes() == OLD_ANNOTATION


def test_yolo_stage_failure_precedes_any_replace(yolo_session, record_publication):
    """[must-fail-on-base] A failed second stage leaves both destinations intact."""
    s = yolo_session
    s.dictionary.write_bytes(b'old\n')
    s.target.write_bytes(OLD_ANNOTATION)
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

    _assert_save_error(s, 'Cannot save YOLO annotation "%s": that path is reserved for classes.txt.' % s.target)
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
                          'Existing class indices may be in use.' % s.dictionary)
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


@pytest.mark.parametrize('history', [('a\rb',), ('a\nb',), ('\ufeffname',), ()],
                         ids=['cr', 'lf', 'leading-bom', 'empty-list'])
def test_yolo_rejects_candidate_that_does_not_round_trip(yolo_session, record_publication, history):
    """[must-fail-on-base] The save refuses unrepresentable class lists before staging."""
    s = yolo_session
    _edit(s, history)
    calls, staged = record_publication()

    s.window.save_file()

    _assert_save_error(s, 'Cannot save YOLO: the proposed class list for "%s" does not '
                          'round-trip through the YOLO reader.' % s.dictionary)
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
