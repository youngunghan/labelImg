import json
import os
from pathlib import Path

import pytest
from PySide6.QtCore import QPointF
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QDialog, QFileDialog, QLabel, QListWidget, QMessageBox

import labelImg as labelimg
from libs.coco_io import COCOReader, COCOWriter, dataset_relative_name, load_coco_dataset
from libs.constants import FORMAT_COCO, FORMAT_CREATEML, FORMAT_PASCALVOC, FORMAT_YOLO
from libs.labelDialog import LabelDialog
from libs.labelFile import LabelFile, LabelFileFormat
from libs.pascal_voc_io import PascalVocReader
from libs.shape import Shape
from libs.yolo_io import YoloReader
from test_format_integrity import BROKEN, VOC
from test_save_integrity import (
    OLD_ANNOTATION, _canvas_labels, _edit, _legacy_file, _make_images, _select, _voc_file,
    dataset, open_session, qt_app,
)


FORMATS = {'.xml': LabelFileFormat.PASCAL_VOC, '.txt': LabelFileFormat.YOLO,
           '.json': LabelFileFormat.CREATE_ML}


def _time(path, offset):
    ns = 1_700_000_000_000_000_000 + offset * 1_000_000_000
    os.utime(path, ns=(ns, ns))


def _sidecars(output, image, times, *, stem='frame'):
    paths = {}
    for suffix, offset in times.items():
        path = output / (stem + suffix)
        path.parent.mkdir(parents=True, exist_ok=True)
        _legacy_file(path, image, label=suffix)
        _time(path, offset)
        paths[suffix] = path
    return paths


def _confirm(monkeypatch, window, answer=False):
    calls = []

    def confirm(path, reason):
        calls.append((path, reason))
        return answer

    monkeypatch.setattr(window, '_confirm_overwrite', confirm)
    return calls


def _no_prompt(window, monkeypatch):
    monkeypatch.setattr(window, '_confirm_overwrite',
                        lambda *args: pytest.fail('Unexpected overwrite confirmation: %r' % (args,)))


def _open_picker(monkeypatch, path):
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *args: (str(path), ''))


def _save_picker(monkeypatch, window, path):
    monkeypatch.setattr(window, 'save_file_dialog', lambda **kwargs: str(path))


def _dir_picker(monkeypatch, path):
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory', lambda *args: str(path))


def _key(path):
    return labelimg._annotation_key(str(path))


def _annotation_state(window):
    return (tuple(window.canvas.shapes), window.canvas.verified, window.dirty, window.label_file_format,
            window.coco_dataset_path, window._annotation_provenance,
            set(window._unreadable_annotations), dict(window._annotation_refusals),
            tuple(window._annotation_choices), dict(window._competing_yolo_skips))


def _coco(path, images=(), *, boxes=False):
    rows = [{'id': id_, 'file_name': name, 'width': 16, 'height': 16} for id_, name in images]
    data = {'images': rows, 'categories': [{'id': 1, 'name': 'box'}], 'annotations': []}
    if boxes:
        data['annotations'] = [
            {'id': index, 'image_id': row['id'], 'category_id': 1, 'bbox': [4, 4, 8, 8]}
            for index, row in enumerate(rows, 1)
        ]
    path.write_text(json.dumps(data), encoding='utf-8')
    return path.read_bytes()


@pytest.mark.parametrize('times,winner', [
    ({'.xml': 2, '.txt': 1}, '.xml'), ({'.xml': 1, '.txt': 2}, '.txt'),
    ({'.txt': 2, '.json': 1}, '.txt'), ({'.txt': 1, '.json': 2}, '.json'),
    ({'.xml': 3, '.txt': 2, '.json': 1}, '.xml'),
    ({'.xml': 1, '.txt': 3, '.json': 2}, '.txt'),
    ({'.xml': 2, '.txt': 1, '.json': 3}, '.json'),
    ({'.xml': 1, '.txt': 1, '.json': 1}, '.xml'),
    ({'.txt': 1, '.json': 1}, '.txt'),
])
def test_priority_uses_mtime_and_exact_ties_across_navigation(dataset, open_session, times, winner):
    root, output = dataset
    a, frame, z = _make_images(root, 'a.png', 'frame.png', 'z.png')
    _sidecars(output, frame, times)
    session = open_session(root, output)
    window = session.window
    tied = list(times.values()).count(times[winner]) > 1
    for other, format_, navigate in [(a, FORMAT_CREATEML, window.open_next_image),
                                     (z, FORMAT_PASCALVOC, window.open_prev_image)]:
        _select(window, other)
        window.change_format()
        window.set_format(format_)
        window.set_clean()
        navigate()
        assert window.file_path == str(frame)
        assert _canvas_labels(window) == [winner]
        assert window.label_file_format == FORMATS[winner]
        status = window.statusBar().currentMessage()
        assert f'Loaded frame{winner}' + (' by format order.' if tied else '.') in status
        for suffix, time in times.items():
            if suffix != winner:
                timing = 'same modification time' if time == times[winner] else 'older'
                assert f'frame{suffix} ({timing})' in status
    assert not session.errors


def test_unavailable_stat_applies_format_order_to_entire_group(dataset, open_session, monkeypatch):
    root, output = dataset
    [frame] = _make_images(root, 'frame.png')
    paths = _sidecars(output, frame, {'.xml': 1, '.txt': 2, '.json': 3})
    session = open_session(root, output)
    stat = os.stat

    def unavailable(path, *args, **kwargs):
        if path == str(paths['.txt']):
            raise PermissionError('mtime unavailable')
        return stat(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, 'stat', unavailable)
        _select(session.window, frame)
    message = session.window.statusBar().currentMessage()
    assert _canvas_labels(session.window) == ['.xml']
    assert 'Loaded frame.xml by format order because a modification time is unavailable.' in message
    assert 'frame.txt (time unavailable)' in message
    assert 'frame.json (newer)' in message and not session.errors


def test_primary_masks_newer_flat_and_unowned_flat_is_excluded(dataset, open_session):
    root, output = dataset
    frame, other = _make_images(root, 'train/frame.png', 'val/frame.png')
    flat = output / 'frame.xml'
    _voc_file(flat, frame, 'owned flat', str(frame))
    _time(flat, 3)
    _sidecars(output, frame, {'.txt': 1}, stem='train/frame')
    _sidecars(output, frame, {'.json': 4})
    session = open_session(root, output)
    assert _canvas_labels(session.window) == ['.txt']
    _select(session.window, other)
    assert _canvas_labels(session.window) == []
    status = session.window.statusBar().currentMessage()
    assert str(flat) in status and 'another image path' in status
    assert str(output / 'frame.json') in status and 'shared by 2 images' in status


@pytest.mark.parametrize('suffix', ['.xml', '.json'])
@pytest.mark.parametrize('sibling', [False, True], ids=['sole', 'sibling'])
def test_zero_byte_voc_and_createml_are_unreadable(dataset, open_session, monkeypatch, suffix, sibling):
    root, output = dataset
    [frame] = _make_images(root, 'frame.png')
    bad = output / ('frame' + suffix)
    bad.touch()
    if sibling:
        yolo = _sidecars(output, frame, {'.txt': 1})['.txt']
        original = yolo.read_bytes()
    _time(bad, 2)
    session = open_session(root, output)
    window = session.window
    _select(window, frame)
    _no_prompt(window, monkeypatch)
    session.errors.clear()
    if sibling:
        assert _canvas_labels(window) == ['.txt']
        assert 'Annotation conflict:' in window.statusBar().currentMessage()
        assert window._unreadable_annotations == {_key(bad), _key(yolo)}
        assert window.save_file() is False and yolo.read_bytes() == original
    else:
        assert not _canvas_labels(window) and window.label_file_format == FORMATS[suffix]
        assert 'Error reading' in window.statusBar().currentMessage()
        assert window._unreadable_annotations == {_key(bad)}
        assert window.save_file() is False
        assert 'because it failed to load' in session.errors[-1][1]
    assert bad.read_bytes() == b''


@pytest.mark.parametrize('suffix,content,dictionary,verified', [
    ('.xml', b'<annotation verified="yes"/>', None, True),
    ('.json', b'[{"image":"frame.png","verified":true,"annotations":[]}]', None, True),
    ('.txt', b'', None, False),
    ('.txt', b'  \n\t', None, False),
    ('.txt', b'  \n\t', b'\xff', False),
])
def test_valid_zero_object_files_win_on_mtime(dataset, open_session, suffix, content, dictionary, verified):
    root, output = dataset
    [frame] = _make_images(root, 'frame.png')
    other = '.json' if suffix == '.xml' else '.xml'
    _sidecars(output, frame, {other: 1})
    target = output / ('frame' + suffix)
    target.write_bytes(content)
    if dictionary is not None:
        (output / 'classes.txt').write_bytes(dictionary)
    _time(target, 2)
    session = open_session(root, output)
    window = session.window
    _select(window, frame)
    assert _canvas_labels(window) == []
    assert window.label_file_format == FORMATS[suffix]
    assert window.canvas.verified is verified
    assert window._annotation_provenance.key == _key(target)
    assert window._annotation_provenance.version is not None
    assert not session.errors and not window._unreadable_annotations


@pytest.mark.parametrize('dictionary', [None, b'\xff'], ids=['missing', 'undecodable'])
def test_nonblank_yolo_with_bad_dictionary_remains_unreadable(dataset, open_session, dictionary):
    root, output = dataset
    [frame] = _make_images(root, 'frame.png')
    voc = _sidecars(output, frame, {'.xml': 1})['.xml']
    yolo = output / 'frame.txt'
    yolo.write_bytes(OLD_ANNOTATION)
    _time(yolo, 2)
    if dictionary is not None:
        (output / 'classes.txt').write_bytes(dictionary)
    session = open_session(root, output)
    assert _canvas_labels(session.window) == ['.xml']
    assert session.window._unreadable_annotations == {_key(voc), _key(yolo)}
    assert 'frame.txt (unreadable)' in session.window.statusBar().currentMessage()


@pytest.mark.parametrize('valid', [False, True], ids=['all-skipped', 'mixed'])
@pytest.mark.parametrize('competition', ['sole', 'selected', 'not-selected'])
def test_yolo_skips_prompt_only_for_rewriting_competing_txt(dataset, open_session, monkeypatch, valid, competition):
    root, output = dataset
    [frame] = _make_images(root, 'frame.png')
    times = {'.txt': 2}
    if competition != 'sole':
        times['.xml'] = 1 if competition == 'selected' else 3
    paths = _sidecars(output, frame, times)
    txt = paths['.txt']
    original = (OLD_ANNOTATION if valid else b'') + b'bad row\n'
    txt.write_bytes(original)
    _time(txt, 2)
    session = open_session(root, output)
    window = session.window
    _select(window, frame)
    if competition != 'not-selected':
        assert _canvas_labels(window) == (['.txt'] if valid else [])
        assert f'Skipped 1 malformed rows and recovered {int(valid)} boxes.' in window.statusBar().currentMessage()
    else:
        assert _canvas_labels(window) == ['.xml']
    window.set_format(FORMAT_YOLO)
    _edit(session, ['.txt'], '.txt')
    calls = _confirm(monkeypatch, window)
    if competition == 'sole':
        assert window.save_file() is True and not window.dirty and calls == []
        assert b'bad row' not in txt.read_bytes()
    else:
        assert window.save_file(autosave=True) is False and not calls
        assert window.save_file() is False
        assert calls == [(str(txt), 'Saving will discard 1 malformed YOLO rows.')]
        assert txt.read_bytes() == original and window.dirty and _canvas_labels(window) == ['.txt']
        original_voc = paths['.xml'].read_bytes()
        calls = _confirm(monkeypatch, window, True)
        assert window.save_file() is True
        assert calls == [(str(txt), 'Saving will discard 1 malformed YOLO rows.')]
        assert b'bad row' not in txt.read_bytes() and paths['.xml'].read_bytes() == original_voc
        _edit(session, ['.txt'], '.txt')
        _no_prompt(window, monkeypatch)
        assert window.save_file() is True


def test_uninspectable_slot_is_protected_and_special_file_is_skipped(dataset, open_session, monkeypatch):
    root, output = dataset
    [frame] = _make_images(root, 'frame.png')
    voc = _sidecars(output, frame, {'.xml': 1})['.xml']
    bad = output / 'frame.txt'
    bad.write_bytes(OLD_ANNOTATION)
    special = output / 'frame.json'
    special.mkdir()
    session = open_session(root, output)
    stat, lstat = os.stat, os.lstat

    def deny(func):
        def probe(path, *args, **kwargs):
            if path == str(bad):
                raise PermissionError('cannot inspect')
            return func(path, *args, **kwargs)
        return probe

    with monkeypatch.context() as patch:
        patch.setattr(os, 'stat', deny(stat))
        patch.setattr(os, 'lstat', deny(lstat))
        _select(session.window, frame)
    window = session.window
    assert _canvas_labels(window) == ['.xml']
    assert window._unreadable_annotations == {_key(voc), _key(bad)}
    status = window.statusBar().currentMessage()
    assert 'frame.txt (uninspectable)' in status and 'frame.json' not in status


def test_conflict_chooser_preserves_state_and_releases_only_repaired_choice(dataset, open_session, monkeypatch):
    root, output = dataset
    [frame] = _make_images(root, 'train/frame.png')
    paths = _sidecars(output, frame, {'.txt': 2, '.xml': 1}, stem='train/frame')
    xml, txt = paths['.xml'], paths['.txt']
    xml.write_bytes(BROKEN)
    flat = output / 'frame.xml'
    _voc_file(flat, frame, 'owned flat', str(frame))
    _time(flat, 3)
    dataset_path = output / 'annotations.json'
    _coco(dataset_path, [(4, dataset_relative_name(frame, dataset_path))], boxes=True)
    session = open_session(root, output)
    window = session.window
    assert _canvas_labels(window) == ['.txt']
    assert window._unreadable_annotations == {_key(xml), _key(txt), _key(flat)}
    assert f'{flat} (legacy, masked by primary)' in window.statusBar().currentMessage()
    window.set_format(FORMAT_YOLO)
    _edit(session, [], 'pending')
    before = _annotation_state(window)
    originals = {path: path.read_bytes() for path in (xml, txt, flat, dataset_path)}
    _no_prompt(window, monkeypatch)
    monkeypatch.chdir(output)
    _save_picker(monkeypatch, window, './train/frame.txt')
    assert window.save_file_as() is False
    assert session.errors.pop() == (
        'Error saving label data',
        f'Cannot overwrite "./train/frame.txt": another annotation file for this image could not be read ({xml}). '
        'Choose the file to edit with File → Open Annotation, fix or move the unreadable file aside and reload, '
        'or discard your edits.')
    assert _annotation_state(window) == before
    result = QDialog.Rejected

    def choose(dialog):
        assert dialog.windowTitle() == 'Choose annotation for this image'
        assert [label.text() for label in dialog.findChildren(QLabel)] == [
            'Loading the selected file will replace your unsaved edits.']
        items = dialog.findChild(QListWidget)
        texts = [items.item(i).text() for i in range(items.count())]
        assert any(str(txt) in text and 'readable' in text for text in texts)
        assert any(str(flat) in text and 'legacy, masked by primary' in text for text in texts)
        items.setCurrentRow(next(i for i, text in enumerate(texts) if text.startswith(str(xml))))
        return result

    monkeypatch.setattr(QDialog, 'exec', choose)
    assert window.open_annotation_dialog() is False and _annotation_state(window) == before
    result = QDialog.Accepted
    assert window.open_annotation_dialog() is False and _annotation_state(window) == before
    assert str(xml) in session.errors.pop()[1]
    assert {path: path.read_bytes() for path in originals} == originals
    xml.write_bytes(VOC)
    assert window.open_annotation_dialog() is True
    assert _canvas_labels(window) == ['existing'] and not window.dirty
    assert window._annotation_provenance.key == _key(xml)
    assert window._unreadable_annotations == {_key(txt), _key(flat)}
    assert window.save_file() is True


@pytest.mark.parametrize('sibling_suffix', [None, '.json', '.txt'],
                         ids=['sole-unreadable', 'all-unreadable', 'mixed'])
def test_unreadable_tier_blocks_flat_and_coco_fallback(dataset, open_session, monkeypatch, sibling_suffix):
    root, output = dataset
    [frame] = _make_images(root, 'train/frame.png')
    xml = output / 'train/frame.xml'
    xml.parent.mkdir()
    xml.write_bytes(BROKEN)
    sibling = xml.with_suffix(sibling_suffix) if sibling_suffix else None
    if sibling_suffix == '.json':
        sibling.touch()
    elif sibling_suffix == '.txt':
        _legacy_file(sibling, frame, label='primary')
    flat = output / 'frame.xml'
    _voc_file(flat, frame, 'flat', str(frame))
    coco = output / 'annotations.json'
    _coco(coco, [(1, dataset_relative_name(frame, coco))], boxes=True)
    session = open_session(root, output)
    window = session.window
    expected_refusals = {_key(xml), _key(flat)}
    if sibling is not None:
        expected_refusals.add(_key(sibling))
        assert not session.errors
    else:
        [(title, message)] = session.errors
        assert title == 'Error opening annotation' and str(xml) in message
    status = window.statusBar().currentMessage()
    assert f'{flat} (legacy, masked by primary)' in status
    assert window.coco_dataset_path is None
    assert window._unreadable_annotations == expected_refusals
    if sibling_suffix == '.txt':
        assert _canvas_labels(window) == ['primary']
        assert 'Annotation conflict:' in status
    else:
        assert not _canvas_labels(window) and window._annotation_provenance is None
        assert 'No annotation loaded:' in status
    _no_prompt(window, monkeypatch)
    window.set_format(FORMAT_PASCALVOC)
    _edit(session, [], 'pending')
    _save_picker(monkeypatch, window, flat)
    original = flat.read_bytes()
    assert window.save_file_as() is False and window.dirty and flat.read_bytes() == original
    assert session.errors[-1][0] == 'Error saving label data' and str(flat) in session.errors[-1][1]


def test_chooser_repaired_competing_yolo_still_requires_review(dataset, open_session, monkeypatch):
    root, output = dataset
    [frame] = _make_images(root, 'frame.png')
    paths = _sidecars(output, frame, {'.xml': 1, '.txt': 2})
    xml, txt = paths['.xml'], paths['.txt']
    (output / 'classes.txt').unlink()
    session = open_session(root, output)
    window = session.window
    assert window._unreadable_annotations == {_key(xml), _key(txt)}
    repaired = OLD_ANNOTATION + b'malformed\n'
    txt.write_bytes(repaired)
    (output / 'classes.txt').write_bytes(b'repaired\n')
    monkeypatch.setattr(window, '_choose_annotation',
                        lambda: next(item for item in window._annotation_choices if item.path == str(txt)))
    assert window.open_annotation_dialog() is True
    assert window._unreadable_annotations == {_key(xml)}
    assert _canvas_labels(window) == ['repaired'] and window.label_file_format == LabelFileFormat.YOLO
    _edit(session, [], 'pending')
    calls = _confirm(monkeypatch, window)
    assert window.save_file() is False
    assert calls == [(str(txt), 'Saving will discard 1 malformed YOLO rows.')]
    assert txt.read_bytes() == repaired and window.dirty


@pytest.mark.parametrize('approve_first', [False, True], ids=['decline', 'approve-then-decline'])
def test_foreign_open_and_save_as_require_confirmation_every_time(dataset, open_session, monkeypatch, approve_first):
    root, output = dataset
    [frame] = _make_images(root, 'frame.png')
    owned = _sidecars(output, frame, {'.xml': 1})['.xml']
    foreign = output / 'outside.xml'
    foreign.write_bytes(VOC)
    session = open_session(root, output)
    window = session.window
    assert window._annotation_provenance.key == _key(owned)
    _open_picker(monkeypatch, foreign)
    assert window.open_annotation_dialog() is True and _canvas_labels(window) == ['existing']
    assert window._annotation_provenance.kind == 'FOREIGN'
    _edit(session, [], 'first')
    _save_picker(monkeypatch, window, foreign)
    calls = _confirm(monkeypatch, window, approve_first)
    assert window.save_file_as() is approve_first
    assert calls == [(str(foreign), '')]
    if approve_first:
        original = foreign.read_bytes()
        assert b'<name>first</name>' in original and not window.dirty
        assert window._annotation_provenance.kind == 'FOREIGN'
        _edit(session, [], 'second')
        calls = _confirm(monkeypatch, window)
        assert window.save_file_as() is False and calls == [(str(foreign), '')]
        assert foreign.read_bytes() == original and _canvas_labels(window) == ['second']
    else:
        assert foreign.read_bytes() == VOC and _canvas_labels(window) == ['first']
    assert window.dirty and not session.errors


@pytest.mark.parametrize('location', ['primary', 'masked-legacy'])
def test_explicit_owned_open_and_nondefault_write_baseline(dataset, open_session, monkeypatch, location):
    root, output = dataset
    [frame] = _make_images(root, 'train/frame.png')
    primary = _sidecars(output, frame, {'.xml': 1}, stem='train/frame')['.xml']
    flat = output / 'frame.xml'
    _voc_file(flat, frame, 'flat', str(frame))
    opened = flat if location == 'masked-legacy' else primary
    session = open_session(root, output)
    window = session.window
    _open_picker(monkeypatch, opened)
    assert window.open_annotation_dialog() is True
    assert window._annotation_provenance.kind == 'owned read'
    assert window._annotation_provenance.key == _key(opened)
    _save_picker(monkeypatch, window, opened)
    _no_prompt(window, monkeypatch)
    _edit(session, [], 'first')
    assert window.save_file_as() is True
    original = opened.read_bytes()
    assert b'<name>first</name>' in original
    _edit(session, [], 'second')
    if opened == primary:
        assert window.save_file() is True
        assert b'<name>second</name>' in primary.read_bytes()
    else:
        calls = _confirm(monkeypatch, window)
        assert window._annotation_provenance.kind == 'FOREIGN'
        assert window.save_file_as() is False and calls == [(str(flat), '')]
        assert flat.read_bytes() == original and window.dirty


def test_first_save_picker_baseline_and_next_ordinary_save(dataset, open_session, monkeypatch):
    root, output = dataset
    [frame] = _make_images(root, 'frame.png')
    session = open_session()
    window = session.window
    _select(window, frame)
    target = output / 'picked.xml'
    picks = []

    def pick(remove_ext=True):
        picks.append(remove_ext)
        return str(target)

    monkeypatch.setattr(window, 'save_file_dialog', pick)
    _no_prompt(window, monkeypatch)
    _edit(session, [], 'first')
    assert window.save_file() is True and picks == [False]
    assert window._annotation_provenance.kind == 'successful write'
    assert window._annotation_provenance.key == _key(target)
    _edit(session, [], 'second')
    assert window.save_file_as() is True and picks == [False, True]
    assert b'<name>second</name>' in target.read_bytes()
    assert window._annotation_provenance.kind == 'FOREIGN'
    _edit(session, [], 'third')
    assert window.save_file() is True and picks == [False, True]
    assert b'<name>third</name>' in frame.with_suffix('.xml').read_bytes()


def test_format_switch_and_save_as_guard_suffix_resolved_target(dataset, open_session, monkeypatch):
    root, output = dataset
    [frame] = _make_images(root, 'frame.png')
    paths = _sidecars(output, frame, {'.xml': 1, '.txt': 2})
    session = open_session(root, output)
    window = session.window
    _select(window, frame)
    assert _canvas_labels(window) == ['.txt']
    window.set_format(FORMAT_PASCALVOC)
    _edit(session, [], 'pending')
    target = paths['.xml']
    original = target.read_bytes()
    calls = _confirm(monkeypatch, window)
    assert window.save_file() is False
    _save_picker(monkeypatch, window, output / 'frame')
    assert window.save_file_as() is False
    assert calls == [(str(target), '')] * 2
    assert target.read_bytes() == original and window.dirty and _canvas_labels(window) == ['pending']
    assert paths['.txt'].read_bytes() == OLD_ANNOTATION


@pytest.mark.parametrize('changed', [False, True], ids=['new-after-load', 'replaced-after-load'])
def test_save_reviews_new_or_replaced_target_without_reselecting(dataset, open_session, monkeypatch, changed):
    root, output = dataset
    [frame] = _make_images(root, 'frame.png')
    xml = output / 'frame.xml'
    if changed:
        xml.write_bytes(VOC)
        _time(xml, 1)
    session = open_session(root, output)
    window = session.window
    replacement = output / 'replacement.xml'
    replacement.write_bytes(VOC.replace(b'existing', b'external'))
    _time(replacement, 2)
    os.replace(replacement, xml)
    txt = _sidecars(output, frame, {'.txt': 3})['.txt']
    original = xml.read_bytes()
    _edit(session, [], 'pending')
    calls = _confirm(monkeypatch, window)
    assert window.save_file() is False and window.dirty
    assert calls == [(str(xml), 'This file changed after it was loaded.' if changed else '')]
    assert xml.read_bytes() == original and txt.read_bytes() == OLD_ANNOTATION
    assert _canvas_labels(window) == ['pending']
    calls = _confirm(monkeypatch, window, True)
    assert window.save_file() is True and len(calls) == 1 and calls[0][0] == str(xml)
    assert b'<name>pending</name>' in xml.read_bytes() and txt.read_bytes() == OLD_ANNOTATION


@pytest.mark.parametrize('when', ['during-confirmation', 'before-dispatch'])
def test_save_aborts_if_target_changes_after_guard_observation(dataset, open_session, monkeypatch, when):
    root, output = dataset
    [frame] = _make_images(root, 'frame.png')
    xml = output / 'frame.xml'
    session = open_session(root, output)
    window = session.window
    _edit(session, [], 'pending')
    external = VOC.replace(b'existing', b'external version')
    calls = []
    if when == 'during-confirmation':
        xml.write_bytes(VOC)
        guard = window._guard_annotation_save

        def guard_must_abort(path, autosave):
            observed = guard(path, autosave)
            assert observed is None
            return observed

        def confirm(path, reason):
            calls.append((path, reason))
            xml.write_bytes(external)
            return True

        monkeypatch.setattr(window, '_guard_annotation_save', guard_must_abort)
        monkeypatch.setattr(window, '_confirm_overwrite', confirm)
    else:
        _no_prompt(window, monkeypatch)
        guard = window._guard_annotation_save

        def guard_then_external_write(path, autosave):
            observed = guard(path, autosave)
            xml.write_bytes(external)
            return observed

        monkeypatch.setattr(window, '_guard_annotation_save', guard_then_external_write)
    monkeypatch.setattr(LabelFile, 'save_pascal_voc_format', lambda *args: pytest.fail('Writer dispatched'))
    assert window.save_file() is False
    assert calls == ([(str(xml), '')] if when == 'during-confirmation' else [])
    assert xml.read_bytes() == external and window.dirty and _canvas_labels(window) == ['pending']
    assert session.errors == [('Error saving label data', f'"{xml}" changed while saving. Review it and try again.')]


def test_read_version_changed_during_selection_requires_confirmation(dataset, open_session, monkeypatch):
    root, output = dataset
    [frame] = _make_images(root, 'frame.png')
    xml = output / 'frame.xml'
    xml.write_bytes(VOC)
    session = open_session(root, output)
    window = session.window
    read = window._read_annotation
    updated = VOC.replace(b'existing', b'updated on disk')

    def read_and_change(path, *args, **kwargs):
        result = read(path, *args, **kwargs)
        if path == str(xml):
            xml.write_bytes(updated)
        return result

    monkeypatch.setattr(window, '_read_annotation', read_and_change)
    _select(window, frame)
    assert _canvas_labels(window) == ['existing']
    assert window._annotation_provenance.version is None
    _edit(session, [], 'pending')
    calls = _confirm(monkeypatch, window)
    assert window.save_file() is False and calls == [(str(xml), '')]
    assert xml.read_bytes() == updated and window.dirty


def _link(link, target):
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip('symlinks unavailable')


@pytest.mark.parametrize('default_alias', [False, True], ids=['foreign-alias', 'default-symlink'])
def test_symlink_publication_recomputes_key_and_limits_authority(dataset, open_session, monkeypatch, default_alias):
    root, output = dataset
    [frame] = _make_images(root, 'frame.png')
    referent = output / ('original.xml' if default_alias else 'frame.xml')
    link = output / ('frame.xml' if default_alias else 'alias.xml')
    referent.write_bytes(VOC)
    _link(link, referent.name)
    session = open_session(root, output)
    window = session.window
    pre_key = _key(link)
    assert pre_key == _key(referent) == window._annotation_provenance.key
    other = output / 'other.xml'
    window._refuse_annotation(str(other))
    _edit(session, [], 'published')
    _no_prompt(window, monkeypatch)
    _save_picker(monkeypatch, window, link)
    assert window.save_file_as() is True and not link.is_symlink()
    assert referent.read_bytes() == VOC and b'<name>published</name>' in link.read_bytes()
    assert window._annotation_provenance.key == _key(link) != pre_key
    assert window._annotation_provenance.kind == ('successful write' if default_alias else 'FOREIGN')
    assert window._unreadable_annotations == {_key(other)}
    _edit(session, [], 'next')
    if default_alias:
        assert window.save_file() is True
        _save_picker(monkeypatch, window, referent)
        _edit(session, [], 'pending at old referent')
    original = (referent if default_alias else link).read_bytes()
    calls = _confirm(monkeypatch, window)
    assert window.save_file_as() is False and window.dirty
    target = referent if default_alias else link
    assert calls == [(str(target), '')] and target.read_bytes() == original


@pytest.mark.parametrize('entry', ['save', 'next', 'prev', 'continue', 'verify'])
def test_unowned_target_blocks_navigation_and_manual_save_entries(dataset, open_session, monkeypatch, entry):
    root, output = dataset
    _, frame, _ = _make_images(root, 'a.png', 'frame.png', 'z.png')
    session = open_session(root, output)
    window = session.window
    _select(window, frame)
    _edit(session, [], 'pending')
    xml = output / 'frame.xml'
    xml.write_bytes(VOC)
    before = _annotation_state(window)
    calls = _confirm(monkeypatch, window)
    if entry in ('next', 'prev'):
        window.auto_saving.setChecked(True)
        run = getattr(window, f'open_{entry}_image')
    else:
        monkeypatch.setattr(window, 'discard_changes_dialog', lambda: QMessageBox.Yes)
        run = {'save': window.save_file, 'continue': window.may_continue, 'verify': window.verify_image}[entry]
    assert run() is False
    if entry in ('next', 'prev'):
        assert calls == []
        assert window.statusBar().currentMessage() == (
            f'Auto Save paused: rewriting "{xml}" requires confirmation. Use Save to review.')
    else:
        assert calls == [(str(xml), '')]
    assert window.file_path == str(frame) and window.cur_img_idx == 1
    assert xml.read_bytes() == VOC and _annotation_state(window) == before
    assert window.label_file is None and not session.errors


@pytest.mark.parametrize('failure', ['writer', 'decline'])
def test_verify_second_save_restores_flags_after_initial_publication(dataset, open_session, monkeypatch, failure):
    root, output = dataset
    _make_images(root, 'frame.png')
    session = open_session(root, output)
    window = session.window
    _edit(session, [], 'pending')
    xml = output / 'frame.xml'
    write = LabelFile.save_pascal_voc_format
    writes = []

    def writer(label_file, path, *args, **kwargs):
        writes.append((path, label_file.verified))
        if len(writes) == 2:
            raise PermissionError('second write failed')
        write(label_file, path, *args, **kwargs)
        if failure == 'decline':
            _time(xml, 1)
            observe = window._record_annotation_write

            def baseline_then_external_change(*args):
                observe(*args)
                _time(xml, 2)

            monkeypatch.setattr(window, '_record_annotation_write', baseline_then_external_change)

    monkeypatch.setattr(LabelFile, 'save_pascal_voc_format', writer)
    calls = _confirm(monkeypatch, window)
    assert window.verify_image() is False
    assert b'<name>pending</name>' in xml.read_bytes() and b'verified=' not in xml.read_bytes()
    assert not window.label_file.verified and not window.canvas.verified and not window.dirty
    assert _canvas_labels(window) == ['pending']
    if failure == 'decline':
        assert calls == [(str(xml), 'This file changed after it was loaded.')]
        assert writes == [(str(xml), False)] and not session.errors
    else:
        assert calls == [] and writes == [(str(xml), False), (str(xml), True)]
        assert 'second write failed' in session.errors[-1][1]


@pytest.mark.parametrize('entry', ['export', 'save-as'])
@pytest.mark.parametrize('failure', ['decline', 'writer'])
def test_export_and_coco_save_as_restore_pin_and_format(dataset, open_session, monkeypatch, entry, failure):
    root, output = dataset
    [frame] = _make_images(root, 'frame.png')
    session = open_session(root, output)
    window = session.window
    previous = output / 'previous.json'
    window.coco_dataset_path = str(previous)
    if entry == 'save-as':
        window.set_format(FORMAT_COCO)
    before = (window.label_file_format, LabelFile.suffix, window.actions.save_format.text())
    target = output / 'export.json'
    original = _coco(target, [(7, dataset_relative_name(frame, target))])
    _edit(session, [], 'pending')
    calls = _confirm(monkeypatch, window, failure == 'writer')
    writes = []

    def pick(*args):
        assert args[-1] == QFileDialog.DontConfirmOverwrite
        return str(target.with_suffix('')), ''

    def fail(label_file, path, *args, **kwargs):
        writes.append(path)
        raise PermissionError('injected export failure')

    monkeypatch.setattr(QFileDialog, 'getSaveFileName', pick)
    monkeypatch.setattr(LabelFile, 'save_coco_format', fail)
    run = window.export_coco_dialog if entry == 'export' else window.save_file_as
    assert run() is False and calls == [(str(target), '')]
    assert writes == ([str(target)] if failure == 'writer' else [])
    assert window.coco_dataset_path == str(previous)
    assert (window.label_file_format, LabelFile.suffix, window.actions.save_format.text()) == before
    assert target.read_bytes() == original and window.dirty and _canvas_labels(window) == ['pending']


@pytest.mark.parametrize('replacement', ['missing', 'valid', 'invalid-sidecar', 'invalid-default'])
def test_save_directory_reload_updates_provenance_only_for_canvas_replacement(
        dataset, open_session, monkeypatch, replacement):
    root, output = dataset
    [frame] = _make_images(root, 'frame.png')
    _sidecars(output, frame, {'.xml': 1})
    session = open_session(root, output)
    window = session.window
    new = output.with_name('new-labels')
    new.mkdir()
    bad = None
    if replacement == 'valid':
        paths = _sidecars(new, frame, {'.xml': 2, '.txt': 3})
    elif replacement == 'invalid-sidecar':
        bad = new / 'frame.xml'
        bad.write_bytes(BROKEN)
    elif replacement == 'invalid-default':
        bad = new / 'annotations.json'
        bad.write_bytes(b'{"images":null}')
    _edit(session, [], 'pending')
    window.canvas.verified = True
    before = _annotation_state(window)
    _dir_picker(monkeypatch, new)
    prompted_in = []
    monkeypatch.setattr(window, 'discard_changes_dialog',
                        lambda: prompted_in.append(window.default_save_dir) or QMessageBox.No)
    assert window.change_save_dir_dialog() is True
    assert prompted_in == [str(output)]
    after = _annotation_state(window)
    if replacement == 'missing':
        assert not window.dirty and not _canvas_labels(window)
        assert not window.canvas.verified and window._annotation_provenance is None
    elif replacement == 'valid':
        assert _canvas_labels(window) == ['.txt']
        assert window._annotation_provenance.key == _key(paths['.txt'])
        assert 'Loaded frame.txt.' in window.statusBar().currentMessage()
    elif replacement == 'invalid-sidecar':
        assert not _canvas_labels(window) and window._annotation_provenance is None
        assert not window.canvas.verified and _key(bad) in window._unreadable_annotations
    else:
        # D-SB1 discards the pending canvas even when the new default is unreadable.
        assert not window.dirty and not _canvas_labels(window)
        assert not window.canvas.verified and window._annotation_provenance is None
        assert after[3:5] == before[3:5]
        assert window._unreadable_annotations == {_key(bad)}
        assert str(bad) in window.statusBar().currentMessage()
        window.set_format(FORMAT_COCO)
        _no_prompt(window, monkeypatch)
        _edit(session, [], 'new edit')
        assert window.save_file() is False and bad.read_bytes() == b'{"images":null}'
        assert 'because it failed to load' in window.statusBar().currentMessage()


@pytest.mark.parametrize('answer', [QMessageBox.Yes, QMessageBox.No, QMessageBox.Cancel],
                         ids=['yes', 'no', 'cancel'])
def test_change_save_dir_action_resolves_edits_before_switch(dataset, open_session, monkeypatch, answer):
    root, old = dataset
    [frame] = _make_images(root, 'frame.png')
    new = old.with_name('new-labels')
    old_target = _sidecars(old, frame, {'.xml': 1})['.xml']
    new_target = _sidecars(new, frame, {'.xml': 1})['.xml']
    old_bytes, new_bytes = old_target.read_bytes(), new_target.read_bytes()
    session = open_session(root, old)
    window = session.window
    _edit(session, [], 'pending')
    window._annotation_scan()
    cache = window._annotation_scan_cache
    calls = []

    def pick(*args):
        calls.append(('picker', window.default_save_dir, window._annotation_scan_cache is cache))
        return str(new)

    def prompt():
        calls.append(('prompt', window.default_save_dir, window._annotation_scan_cache is cache))
        return answer

    monkeypatch.setattr(QFileDialog, 'getExistingDirectory', pick)
    monkeypatch.setattr(window, 'discard_changes_dialog', prompt)
    overwrites = _confirm(monkeypatch, window)
    action = next(action for action in window.menus.file.actions()
                  if action.text() == window.string_bundle.get_string('changeSaveDir'))
    action.trigger()

    assert calls == [('picker', str(old), True), ('prompt', str(old), True)]
    assert not overwrites and not session.errors and new_target.read_bytes() == new_bytes
    if answer == QMessageBox.Cancel:
        assert window.default_save_dir == str(old) and window._annotation_scan_cache is cache
        assert window.dirty and _canvas_labels(window) == ['pending']
    else:
        assert window.default_save_dir == str(new) and _canvas_labels(window) == ['.xml']
    if answer == QMessageBox.Yes:
        assert not window.dirty and old_target.read_bytes() != old_bytes
        assert [shape[0] for shape in PascalVocReader(str(old_target)).get_shapes()] == ['pending']
    else:
        assert old_target.read_bytes() == old_bytes
        if answer == QMessageBox.No:
            assert not window.dirty


@pytest.mark.parametrize('format_,suffix', [(FORMAT_PASCALVOC, '.xml'), (FORMAT_YOLO, '.txt')],
                         ids=['voc', 'yolo'])
@pytest.mark.parametrize('annotated', [False, True], ids=['empty', 'annotated'])
@pytest.mark.parametrize('followup', ['save', 'autosave'])
def test_change_save_dir_no_discards_edits(
        dataset, open_session, monkeypatch, format_, suffix, annotated, followup):
    root, old = dataset
    frame, next_frame = _make_images(root, 'frame.png', 'next.png')
    new = old.with_name('new-labels')
    new.mkdir()
    old_target = old / ('frame' + suffix)
    new_target = new / old_target.name
    _legacy_file(old_target, frame, label='old box')
    if annotated:
        _legacy_file(new_target, frame, label='new box')
    session = open_session(root, old, format_=format_)
    window = session.window
    window.auto_saving.setChecked(followup == 'autosave')
    overwrites = _confirm(monkeypatch, window)
    labels = []

    def draw_box(label):
        labels.append(label)
        shape = Shape()
        for x, y in ((1, 1), (3, 1), (3, 3), (1, 3)):
            shape.add_point(QPointF(x, y))
        shape.close()
        window.canvas.shapes.append(shape)
        window.new_shape()

    label_prompts = []

    def pick_label(dialog, *, text):
        label_prompts.append(text)
        return labels[-1]

    monkeypatch.setattr(LabelDialog, 'pop_up', pick_label)
    draw_box('saved label')
    assert window.save_file()
    if annotated:
        draw_box('predefined label')
        window.reload_predefined_classes(window.label_hist)
    draw_box('discarded label')
    assert len(label_prompts) == (3 if annotated else 2)
    assert window.dirty and _canvas_labels(window)[-1] == 'discarded label'

    def directory_bytes(directory):
        return {path.name: path.read_bytes() for path in directory.iterdir()}

    old_bytes = directory_bytes(old)
    new_bytes = directory_bytes(new)
    calls = []
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory',
                        lambda *args: calls.append(('picker', window.default_save_dir)) or str(new))
    monkeypatch.setattr(window, 'discard_changes_dialog',
                        lambda: calls.append(('prompt', window.default_save_dir)) or QMessageBox.No)
    action = next(action for action in window.menus.file.actions()
                  if action.text() == window.string_bundle.get_string('changeSaveDir'))
    action.trigger()

    assert window.default_save_dir == str(new) and window.file_path == str(frame)
    assert not window.dirty and not window.actions.save.isEnabled()
    assert _canvas_labels(window) == (['new box'] if annotated else [])
    assert [window._shape_bounds(shape) for shape in window.canvas.shapes] == (
        [(4, 4, 12, 12)] if annotated else [])
    assert directory_bytes(new) == new_bytes

    if followup == 'save':
        assert window.save_file()
        reader = (YoloReader(str(new_target), window.image) if suffix == '.txt'
                  else PascalVocReader(str(new_target)))
        assert [shape[0] for shape in reader.get_shapes()] == (['new box'] if annotated else [])
        if suffix == '.txt':
            classes = (new / 'classes.txt').read_bytes().splitlines()
            assert b'discarded label' not in classes
            assert b'saved label' in classes
            assert (b'predefined label' in classes) == annotated
    else:
        saves = []
        save = window.save_file

        def record_save(*args, **kwargs):
            saves.append((args, kwargs))
            return save(*args, **kwargs)

        monkeypatch.setattr(window, 'save_file', record_save)
        window.open_next_image()
        assert window.file_path == str(next_frame)
        assert not saves and directory_bytes(new) == new_bytes

    assert calls == [('picker', str(old)), ('prompt', str(old))]
    assert directory_bytes(old) == old_bytes and not overwrites and not session.errors


def test_change_save_dir_no_leaves_clipped_annotation_clean(dataset, open_session, monkeypatch):
    root, old = dataset
    frame, next_frame = _make_images(root, 'frame.png', 'next.png')
    new = old.with_name('new-labels')
    new.mkdir()
    target = new / 'frame.xml'
    original = VOC.replace(b'<xmax>11</xmax>', b'<xmax>20</xmax>')
    target.write_bytes(original)
    session = open_session(root, old)
    window = session.window
    _edit(session, [], 'discarded label')
    window.auto_saving.setChecked(True)
    calls = []
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory',
                        lambda *args: calls.append('picker') or str(new))
    monkeypatch.setattr(window, 'discard_changes_dialog',
                        lambda: calls.append('prompt') or QMessageBox.No)
    overwrites = _confirm(monkeypatch, window)
    action = next(action for action in window.menus.file.actions()
                  if action.text() == window.string_bundle.get_string('changeSaveDir'))

    action.trigger()

    assert window.file_path == str(frame) and _canvas_labels(window) == ['existing']
    [shape] = window.canvas.shapes
    assert window._shape_bounds(shape) == (2, 3, 16, 12)
    assert not window.dirty and not window.actions.save.isEnabled()
    window.open_next_image()
    assert window.file_path == str(next_frame)
    assert calls == ['picker', 'prompt'] and not overwrites and not session.errors
    assert target.read_bytes() == original and not list(old.iterdir())


def test_autosave_directory_picker_keeps_edits_without_prompt(dataset, open_session, monkeypatch):
    root, output = dataset
    frame, _ = _make_images(root, 'a.png', 'b.png')
    target = _sidecars(output, frame, {'.xml': 1}, stem='a')['.xml']
    original = target.read_bytes()
    session = open_session(root, output)
    window = session.window
    window.default_save_dir = None
    window.auto_saving.setChecked(True)
    _edit(session, [], 'pending')
    calls = []
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory',
                        lambda *args: calls.append('picker') or str(output))
    monkeypatch.setattr(window, 'discard_changes_dialog',
                        lambda: calls.append('prompt') or QMessageBox.Cancel)

    window.open_next_image()

    assert calls == ['picker'] and not session.errors
    assert window.default_save_dir == str(output) and window.file_path == str(frame)
    assert window.dirty and _canvas_labels(window) == ['pending'] and target.read_bytes() == original


def test_window_loads_first_yolo_row_with_bom(dataset, open_session):
    root, output = dataset
    [frame] = _make_images(root, 'a.png')
    (output / 'classes.txt').write_bytes(b'car\nbus\n')
    rows = b'\xef\xbb\xbf' + OLD_ANNOTATION + b'1 0.5 0.5 0.5 0.5\r\n'
    target = output / 'a.txt'
    target.write_bytes(rows)
    session = open_session(root, output)
    window = session.window

    reader = YoloReader(str(target), window.image)

    assert reader.skipped_lines == 0 and [shape[0] for shape in reader.get_shapes()] == ['car', 'bus']
    assert window.file_path == str(frame) and _canvas_labels(window) == ['car', 'bus']
    assert not session.errors and target.read_bytes() == rows


def test_reader_accepts_bom_only_yolo_without_dictionary(tmp_path):
    target = tmp_path / 'a.txt'
    target.write_bytes(b'\xef\xbb\xbf')
    reader = YoloReader(str(target), QImage(16, 16, QImage.Format_RGB32))
    assert reader.classes == [] and reader.get_shapes() == [] and reader.skipped_lines == 0


def test_window_accepts_bom_only_yolo_with_unreadable_dictionary(dataset, open_session):
    root, output = dataset
    _make_images(root, 'a.png')
    (output / 'classes.txt').write_bytes(b'\xff')
    target = output / 'a.txt'
    target.write_bytes(b'\xef\xbb\xbf')

    session = open_session(root, output, format_=FORMAT_YOLO)

    assert not session.errors and session.window._annotation_provenance.key == _key(target)
    assert _canvas_labels(session.window) == []


def test_classify_yolo_with_bom_checks_indices_and_ignores_blank_destination_label(dataset, open_session):
    root, output = dataset
    [frame] = _make_images(root, 'a.png')
    source = output / 'a.txt'
    rows = b'\xef\xbb\xbf' + OLD_ANNOTATION
    source.write_bytes(rows)
    (output / 'classes.txt').write_bytes(b'car\n')
    destination = root.with_name(root.name + '_good')
    destination.mkdir()
    blank = destination / 'blank.txt'
    blank.write_bytes(b'\xef\xbb\xbf \r\n')
    session = open_session(root, output, format_=FORMAT_YOLO)

    session.window.classify_current_image('good')

    assert not session.errors and not frame.exists() and not source.exists()
    assert (destination / 'classes.txt').is_file()
    assert (destination / 'classes.txt').read_bytes() == b'car\n'
    assert (destination / frame.name).is_file() and (destination / source.name).read_bytes() == rows
    assert blank.read_bytes() == b'\xef\xbb\xbf \r\n'


def test_failed_unrelated_open_keeps_edits_and_source(dataset, open_session, monkeypatch):
    root, output = dataset
    [frame] = _make_images(root, 'frame.png')
    owned = _sidecars(output, frame, {'.xml': 1})['.xml']
    bad = output / 'foreign.xml'
    bad.write_bytes(BROKEN)
    session = open_session(root, output)
    window = session.window
    _edit(session, [], 'pending')
    before = _annotation_state(window)
    _open_picker(monkeypatch, bad)
    assert window.open_annotation_dialog() is False and _annotation_state(window) == before
    assert str(bad) in session.errors[-1][1] and bad.read_bytes() == BROKEN
    _no_prompt(window, monkeypatch)
    assert window.save_file() is True and b'<name>pending</name>' in owned.read_bytes()


@pytest.mark.parametrize('previous_decodable', [True, False], ids=['decodable', 'undecodable'])
def test_copy_previous_yolo_uses_current_dimensions(dataset, open_session, monkeypatch, previous_decodable):
    root, output = dataset
    previous, current = _make_images(root, 'a.png', 'b.png')
    image = QImage(64, 64, QImage.Format_RGB32)
    image.fill(0xffffffff)
    assert image.save(str(current))
    (output / 'a.txt').write_text('0 0.5 0.5 0.5 0.5\n', encoding='utf-8')
    (output / 'classes.txt').write_text('box\n', encoding='utf-8')
    session = open_session(root, output)
    window = session.window
    _select(window, current)
    if not previous_decodable:
        previous.write_bytes(b'not an image')
    _no_prompt(window, monkeypatch)

    copied = window.copy_previous_bounding_boxes()

    assert not session.errors
    assert copied is True
    assert _canvas_labels(window) == ['box']
    assert [(point.x(), point.y()) for point in window.canvas.shapes[0].points] == [
        (16, 16), (48, 16), (48, 48), (16, 48),
    ]


@pytest.mark.parametrize('failure', [False, True], ids=['readable', 'all-unreadable'])
def test_copy_previous_keeps_current_refusals_and_scopes_read_state(dataset, open_session, monkeypatch, failure):
    root, output = dataset
    previous, current = _make_images(root, 'a.png', 'b.png')
    first = _sidecars(output, previous, {'.xml': 1, '.txt': 2}, stem='a')
    first['.xml'].write_bytes(BROKEN)
    if failure:
        first['.txt'].write_bytes(OLD_ANNOTATION)
        (output / 'classes.txt').unlink()
    targets = _sidecars(output, current, {'.xml': 1, '.json': 2}, stem='b')
    targets['.xml'].write_bytes(BROKEN)
    if not failure:
        targets['.txt'] = output / 'b.txt'
        targets['.txt'].write_bytes(OLD_ANNOTATION)
        _time(targets['.txt'], 1)
    session = open_session(root, output)
    window = session.window
    _select(window, current)
    _edit(session, [], 'pending')
    window.canvas.verified = True
    window.coco_dataset_path = str(output / 'pinned.json')
    before = _annotation_state(window)
    originals = {path: path.read_bytes() for path in [*first.values(), *targets.values()]}
    _no_prompt(window, monkeypatch)
    assert window.copy_previous_bounding_boxes() is False
    after = _annotation_state(window)
    assert after[6:] == before[6:]
    assert {path: path.read_bytes() for path in originals} == originals
    if failure:
        assert after == before
        assert 'No annotation loaded:' in window.statusBar().currentMessage()
    else:
        assert _canvas_labels(window) == ['.txt'] and window.dirty and not window.canvas.verified
        assert window.coco_dataset_path == before[4] and window._annotation_provenance is None
        assert window.label_file_format == LabelFileFormat.YOLO
        assert 'Annotation conflict:' in window.statusBar().currentMessage()
        assert str(targets['.txt']) in session.errors[-1][1]


@pytest.mark.parametrize('source', ['missing', 'failed-coco'])
def test_copy_previous_fallback_saves_only_when_lookup_has_no_source(dataset, open_session, monkeypatch, source):
    root, _ = dataset
    previous, current = _make_images(root, 'a/frame.png', 'b/frame.png')
    session = open_session(root, root)
    window = session.window
    _select(window, current)
    window.default_save_dir = None
    destination = current.with_suffix('.xml')
    _save_picker(monkeypatch, window, destination)
    _edit(session, [], 'pending')
    before = _annotation_state(window)
    if source == 'failed-coco':
        broken = previous.with_name('annotations.json')
        broken.write_bytes(b'{"images":null}')
        assert window.copy_previous_bounding_boxes() is False
        assert _annotation_state(window) == before and not destination.exists()
        assert str(broken) in session.errors[-1][1]
    else:
        assert window.copy_previous_bounding_boxes() is True
        assert b'<name>pending</name>' in destination.read_bytes()
        assert not window.dirty


@pytest.mark.parametrize('format_', [FORMAT_PASCALVOC, FORMAT_COCO, 'voc-jpg-owns'])
def test_copy_previous_clears_authority_for_shared_sidecar_or_dataset(dataset, open_session, monkeypatch, format_):
    root, output = dataset
    jpg, png = _make_images(root, 'frame.jpg', 'frame.png')
    if format_ == FORMAT_COCO:
        target = output / 'annotations.json'
        original = _coco(target, [(1, dataset_relative_name(jpg, target)), (2, dataset_relative_name(png, target))],
                         boxes=True)
        copied_label = 'box'
    elif format_ == 'voc-jpg-owns':
        target = output / 'frame.xml'
        original = VOC.replace(b'<filename>frame.png</filename>', b'<filename>frame.jpg</filename>')
        target.write_bytes(original)
        copied_label = 'existing'
    else:
        target = output / 'frame.xml'
        target.write_bytes(VOC)
        original = VOC
        copied_label = 'existing'
    session = open_session(root, output)
    window = session.window
    first = window._annotation_provenance
    _select(window, png)
    second = window._annotation_provenance
    if format_ == FORMAT_COCO:
        assert (first.image_key, second.image_key) == (_key(jpg), _key(png))
        assert first.image_key != second.image_key and first.key == second.key == _key(target)
        assert (first.entry.id, second.entry.id) == (1, 2)
    elif format_ == 'voc-jpg-owns':
        assert (first.image_key, first.key) == (_key(jpg), _key(target)) and second is None
        _open_picker(monkeypatch, target)
        assert window.open_annotation_dialog() is True
        assert window._annotation_provenance.kind == 'FOREIGN'
        window.load_labels([])
        calls = _confirm(monkeypatch, window)
        assert window.copy_previous_bounding_boxes() is False and not calls
        assert session.errors and jpg.name in session.errors[-1][1]
        assert target.read_bytes() == original and window.dirty and _canvas_labels(window) == [copied_label]
        assert window._annotation_provenance is None and not window._unreadable_annotations
        return
    else:
        # K7: the JPG cannot load the XML. A stale record for the JPG still cannot authorize a save.
        assert first is None and (second.image_key, second.key) == (_key(png), _key(target))
        stale = second._replace(image_key=_key(jpg))
        window._annotation_provenance = stale
        calls = _confirm(monkeypatch, window)
        assert window.save_file() is False and calls == [(str(target), '')]
        calls.clear()
        assert window.copy_previous_bounding_boxes() is False and calls == [(str(target), '')]
        assert target.read_bytes() == original and not window.dirty and _canvas_labels(window) == [copied_label]
        assert window._annotation_provenance is stale and not window._unreadable_annotations
        return
    calls = _confirm(monkeypatch, window)
    assert window.copy_previous_bounding_boxes() is False and calls == [(str(target), '')]
    assert target.read_bytes() == original and window.dirty and _canvas_labels(window) == [copied_label]
    assert window._annotation_provenance is None and not window._unreadable_annotations


@pytest.mark.parametrize('variant', ['same-stem', 'same-stem-with-sidecar', 'non-coco-default', 'dynamic-default'])
def test_coco_lookup_routing_and_dynamic_default(dataset, open_session, monkeypatch, variant):
    root, output = dataset
    [frame] = _make_images(root, 'frame.png')
    target = output / ('frame.json' if variant.startswith('same-stem') else 'annotations.json')
    if variant == 'non-coco-default':
        target.write_bytes(b'{"other":true}')
    else:
        _coco(target, [(1, dataset_relative_name(frame, target))], boxes=True)
    if variant == 'same-stem-with-sidecar':
        _sidecars(output, frame, {'.xml': 1})
        _time(target, 2)
    session = open_session(root, output)
    window = session.window
    _select(window, frame)
    assert not session.errors
    if variant == 'non-coco-default':
        assert not _canvas_labels(window) and window._annotation_provenance is None
    elif variant == 'same-stem-with-sidecar':
        assert _canvas_labels(window) == ['.xml'] and window.coco_dataset_path is None
    elif variant == 'same-stem':
        assert _canvas_labels(window) == ['box'] and window.coco_dataset_path == str(target)
        assert window._annotation_provenance.entry.id == 1
    else:
        assert _canvas_labels(window) == ['box'] and window.coco_dataset_path is None
        new = output.with_name('new-labels')
        new.mkdir()
        new_target = new / 'annotations.json'
        _coco(new_target, [(2, dataset_relative_name(frame, new_target))])
        _dir_picker(monkeypatch, new)
        assert window.change_save_dir_dialog() is True
        assert not _canvas_labels(window) and window.coco_dataset_path is None
        assert window._annotation_provenance.entry.id == 2
        assert window.coco_dataset_target() == str(new_target)


@pytest.mark.parametrize('mode', ['open', 'import', 'missing-entry', 'invalid-import'])
def test_explicit_coco_import_and_foreign_open_have_distinct_authority(dataset, open_session, monkeypatch, mode):
    root, output = dataset
    [frame] = _make_images(root, 'frame.png')
    _sidecars(output, frame, {'.xml': 1})
    session = open_session(root, output)
    window = session.window
    target = output / 'foreign.json'
    matches = [] if mode == 'missing-entry' else [(1, dataset_relative_name(frame, target))]
    original = _coco(target, matches)
    if mode == 'invalid-import':
        target.write_bytes(b'{"images":null}')
    _edit(session, [], 'pending')
    if mode == 'open':
        window.set_format(FORMAT_CREATEML)
    before = _annotation_state(window)
    _open_picker(monkeypatch, target)
    run = window.open_annotation_dialog if mode == 'open' else window.import_coco_dialog
    if mode == 'invalid-import':
        assert run() is False and _annotation_state(window) == before
        assert str(target) in session.errors[-1][1]
        return
    assert run() is True and window.coco_dataset_path == str(target)
    assert window.label_file_format == LabelFileFormat.COCO
    if mode == 'missing-entry':
        assert _canvas_labels(window) == ['pending'] and window._annotation_provenance == before[5]
    else:
        assert not _canvas_labels(window)
        assert window._annotation_provenance.kind == ('FOREIGN' if mode == 'open' else 'owned read')
    _edit(session, [], 'pending')
    calls = _confirm(monkeypatch, window)
    assert window.save_file() is (mode != 'open')
    if mode == 'open':
        assert calls == [(str(target), '')] and target.read_bytes() == original and window.dirty
    else:
        assert not calls and not window.dirty
        [entry] = load_coco_dataset(target)['images']
        assert entry['id'] == 1


@pytest.mark.parametrize('match', ['append', 'exact-zero', 'bare-basename', 'reader-only-basename'])
def test_coco_writer_match_controls_entry_authority(dataset, open_session, monkeypatch, match):
    root, output = dataset
    [frame] = _make_images(root, 'train/frame.png')
    target = output / 'annotations.json'
    exact = dataset_relative_name(frame, target)
    name = {'append': 'other.png', 'bare-basename': 'frame.png',
            'exact-zero': exact, 'reader-only-basename': 'elsewhere/frame.png'}[match]
    _coco(target, [(4, name)], boxes=match == 'reader-only-basename')
    session = open_session(root, output)
    window = session.window
    if match == 'append':
        assert window._annotation_provenance is None
    elif match == 'reader-only-basename':
        assert _canvas_labels(window) == ['box'] and window._annotation_provenance.entry is None
    else:
        assert not _canvas_labels(window) and window._annotation_provenance.entry.id == 4
    window.set_format(FORMAT_COCO)
    _edit(session, [], 'pending')
    _no_prompt(window, monkeypatch)
    assert window.save_file() is True
    expected = 4 if match in ('bare-basename', 'exact-zero') else 5
    assert window._annotation_provenance.entry.id == expected
    rows = load_coco_dataset(target)['images']
    assert [(row['id'], row['file_name']) for row in rows if row['id'] == expected] == [(expected, exact)]
    assert len(rows) == (1 if expected == 4 else 2)


def test_coco_entry_snapshot_ignores_unrelated_edits_and_rechecks_confirmation(dataset, open_session, monkeypatch):
    root, output = dataset
    frame, other = _make_images(root, 'frame.png', 'other.png')
    target = output / 'annotations.json'
    _coco(target, [(7, dataset_relative_name(frame, target)), (8, dataset_relative_name(other, target))], boxes=True)
    session = open_session(root, output)
    window = session.window
    _select(window, frame)
    assert window._annotation_provenance.entry.id == 7
    external = load_coco_dataset(target)
    external['images'][1]['width'] = 123
    target.write_text(json.dumps(external), encoding='utf-8')
    _edit(session, [], 'first')
    _no_prompt(window, monkeypatch)
    assert window.save_file() is True
    current = load_coco_dataset(target)
    assert current['images'][1]['width'] == 123
    current['images'][0]['width'] = 42
    target.write_text(json.dumps(current), encoding='utf-8')
    original = target.read_bytes()
    _edit(session, [], 'second')
    calls = _confirm(monkeypatch, window)
    canvas = tuple(window.canvas.shapes)
    monkeypatch.setattr(LabelFile, 'save_coco_format', lambda *args, **kwargs: pytest.fail('Writer dispatched'))
    assert window.save_file() is False and not calls
    assert target.read_bytes() == original and window.dirty
    assert tuple(window.canvas.shapes) == canvas and _canvas_labels(window) == ['second']
    assert 'Export COCO…' in session.errors[-1][1] and 'reload the image and discard edits' in session.errors[-1][1]

    _open_picker(monkeypatch, target)
    assert window.open_annotation_dialog() is True
    assert window._annotation_provenance.kind == 'FOREIGN' and window._annotation_provenance.entry.id == 7
    _edit(session, [], 'second')

    def confirm(path, reason):
        calls.append((path, reason))
        current['images'][1]['width'] = 6789
        target.write_text(json.dumps(current), encoding='utf-8')
        return True

    monkeypatch.setattr(window, '_confirm_overwrite', confirm)
    assert window.save_file() is False
    assert calls == [(str(target), '')]
    assert load_coco_dataset(target) == current
    assert 'changed while saving' in session.errors[-1][1] and _canvas_labels(window) == ['second']


def test_coco_null_id_scratch_allocation_reports_error_before_writer(dataset, open_session, monkeypatch):
    root, output = dataset
    _make_images(root, 'frame.png')
    session = open_session(root, output, format_=FORMAT_COCO)
    window = session.window
    target = output / 'annotations.json'
    original = _coco(target, [(None, 'other.png'), (1, 'also-other.png')])
    _edit(session, [], 'pending')
    _no_prompt(window, monkeypatch)
    monkeypatch.setattr(LabelFile, 'save_coco_format', lambda *args: pytest.fail('Writer dispatched'))
    assert window.save_file() is False
    assert target.read_bytes() == original and window.dirty and _canvas_labels(window) == ['pending']
    assert session.errors[0][0] == 'Error saving label data' and 'NoneType' in session.errors[0][1]


@pytest.mark.parametrize('alias_kind', ['relative', 'symlink', 'case'])
def test_source_authority_through_path_aliases(dataset, open_session, monkeypatch, alias_kind):
    root, output = dataset
    [frame] = _make_images(root, 'frame.png')
    target = _sidecars(output, frame, {'.xml': 1})['.xml']
    original = target.read_bytes()
    session = open_session(root, output)
    window = session.window
    monkeypatch.chdir(output)
    if alias_kind == 'relative':
        alias = './frame.xml'
    elif alias_kind == 'symlink':
        alias = output / 'linked.xml'
        _link(alias, target.name)
    else:
        alias = output / 'FRAME.XML'
        if os.path.normcase('FRAME.XML') == 'FRAME.XML':
            if alias.exists():
                pytest.skip('case-insensitive filesystem with case-preserving normcase')
            alias.write_bytes(VOC)
    _edit(session, [], 'pending')
    _save_picker(monkeypatch, window, alias)
    calls = _confirm(monkeypatch, window)
    same_key = _key(alias) == _key(target)
    assert same_key is (alias_kind != 'case' or os.path.normcase('FRAME.XML') != 'FRAME.XML')
    assert window.save_file_as() is same_key
    assert calls == ([] if same_key else [(str(alias), '')])
    if same_key:
        assert b'<name>pending</name>' in Path(alias).read_bytes()
        assert not window.dirty
    else:
        assert alias.read_bytes() == VOC and window.dirty
    if alias_kind == 'symlink' or not same_key:
        assert target.read_bytes() == original


def test_mirrored_same_stem_pair_keeps_sidecar_keys_and_coco_entry_ids_distinct(dataset, open_session, monkeypatch):
    root, output = dataset
    train, val = _make_images(root, 'train/frame.png', 'val/frame.png')
    train_target = _sidecars(output, train, {'.xml': 1}, stem='train/frame')['.xml']
    val_target = _sidecars(output, val, {'.xml': 1}, stem='val/frame')['.xml']
    session = open_session(root, output)
    window = session.window
    first = window._annotation_provenance
    _select(window, val)
    second = window._annotation_provenance
    assert (first.key, second.key) == (_key(train_target), _key(val_target))
    assert first.key != second.key and first.image_key != second.image_key
    calls = _confirm(monkeypatch, window)
    _edit(session, [], 'val only')
    _save_picker(monkeypatch, window, train_target)
    train_original = train_target.read_bytes()
    assert window.save_file_as() is False and calls == [(str(train_target), '')]
    assert window.save_file() is True and b'<name>val only</name>' in val_target.read_bytes()
    assert train_target.read_bytes() == train_original
    dataset_path = output / 'annotations.json'
    for image in (train, val):
        _select(window, image, FORMAT_COCO)
        _edit(session, [], image.parent.name)
        assert window.save_file() is True
    rows = load_coco_dataset(dataset_path)['images']
    assert [(row['id'], row['file_name']) for row in rows] == [
        (1, dataset_relative_name(train, dataset_path)), (2, dataset_relative_name(val, dataset_path))]
    train_target.write_bytes(BROKEN)
    _select(window, train)
    assert window._unreadable_annotations == {_key(train_target)}
    _select(window, val)
    assert not window._unreadable_annotations and window._annotation_provenance.key == _key(val_target)


@pytest.mark.parametrize('primary', [False, True], ids=['flat-voc-ownership', 'primary-move'])
def test_classify_uses_move_ownership_independent_of_loaded_sidecar(dataset, open_session, primary):
    root, output = dataset
    [frame] = _make_images(root, 'train/frame.png')
    flat_voc = output / 'frame.xml'
    _voc_file(flat_voc, frame, 'flat voc', str(frame))
    _time(flat_voc, 1)
    flat_yolo = _sidecars(output, frame, {'.txt': 3})['.txt']
    chosen = _sidecars(output, frame, {'.json': 2}, stem='train/frame')['.json'] if primary else flat_voc
    original = chosen.read_bytes()
    session = open_session(root, output)
    window = session.window
    _select(window, frame)
    assert _canvas_labels(window) == (['.json'] if primary else ['.txt'])
    window.classify_current_image('good')
    dest = root.with_name(root.name + '_good')
    assert (dest / frame.name).is_file() and not frame.exists()
    assert (dest / ('frame' + chosen.suffix)).read_bytes() == original and not chosen.exists()
    assert flat_yolo.exists() and not (dest / 'frame.txt').exists()
    assert flat_voc.exists() is primary
    assert f'label left at {flat_yolo}' in window.statusBar().currentMessage()
    window.undo_classify()
    assert frame.exists() and chosen.read_bytes() == original and flat_yolo.is_file()


@pytest.mark.parametrize('mode', ['active-coco', 'inactive-coco', 'different-coco-target'])
def test_classify_coco_exclusion_uses_active_target_only(dataset, open_session, mode):
    root, output = dataset
    [frame] = _make_images(root, 'train/frame.png')
    same_stem = output / 'train/frame.json'
    same_stem.parent.mkdir()
    original = _coco(same_stem, [(1, dataset_relative_name(frame, same_stem))])
    flat = output / 'frame.xml'
    _voc_file(flat, frame, 'flat voc', str(frame))
    session = open_session(root, output)
    window = session.window
    _select(window, frame)
    assert window.coco_dataset_path == str(same_stem)
    if mode == 'inactive-coco':
        window.set_format(FORMAT_PASCALVOC)
    elif mode == 'different-coco-target':
        window.coco_dataset_path = str(output / 'different.json')
    window.classify_current_image('good')
    dest = root.with_name(root.name + '_good')
    assert flat.exists() and not (dest / 'frame.xml').exists()
    result = same_stem if mode == 'active-coco' else dest / 'frame.json'
    assert result.read_bytes() == original
    assert same_stem.exists() is (mode == 'active-coco')


def test_warm_lookup_probes_each_primary_slot_and_reuses_winning_parse(dataset, open_session, monkeypatch):
    root, output = dataset
    [frame] = _make_images(root, 'train/frame.png')
    paths = _sidecars(output, frame, {'.xml': 1, '.txt': 3, '.json': 2}, stem='train/frame')
    session = open_session(root, output)
    window = session.window
    scan = window._annotation_scan()
    stat = os.stat
    reader = window._read_annotation
    probes, reads = [], []
    slots = set(map(str, paths.values()))
    legacy = {str(output / ('frame' + suffix)) for suffix in paths}

    def count_stat(path, *args, **kwargs):
        if path in slots | legacy:
            probes.append(path)
        return stat(path, *args, **kwargs)

    def count_read(path, *args, **kwargs):
        reads.append(path)
        return reader(path, *args, **kwargs)

    monkeypatch.setattr(window, '_read_annotation', count_read)
    with monkeypatch.context() as patch:
        patch.setattr(os, 'stat', count_stat)
        assert window.show_bounding_box_from_annotation_file(str(frame))
    assert reads == [str(paths[suffix]) for suffix in FORMATS]
    assert probes == reads + [str(paths['.txt'])]
    assert _canvas_labels(window) == ['.txt']
    _no_prompt(window, monkeypatch)
    for _ in range(2):
        _edit(session, ['.txt'], '.txt')
        assert window.save_file() is True
        assert window._annotation_scan() is scan
    assert reads == [str(paths[suffix]) for suffix in FORMATS]


def test_coco_existing_dataset_save_reuses_guard_cache_and_refreshes_baseline(dataset, open_session, monkeypatch):
    root, output = dataset
    [frame] = _make_images(root, 'frame.png')
    target = output / 'annotations.json'
    _coco(target, [(1, dataset_relative_name(frame, target))])
    session = open_session(root, output)
    window = session.window
    window.set_format(FORMAT_COCO)
    baseline = window._annotation_provenance
    calls = []
    scratch = COCOWriter.sync_image

    def count_load(path):
        calls.append(('inspect', str(path)))
        return load_coco_dataset(path)

    def count_sync(writer, data, path):
        calls.append(('sync', str(path)))
        return scratch(writer, data, path)

    monkeypatch.setattr(labelimg, 'load_coco_dataset', count_load)
    monkeypatch.setattr(COCOWriter, 'sync_image', count_sync)
    _no_prompt(window, monkeypatch)
    for _ in range(2):
        calls.clear()
        _edit(session, [], 'pending')
        assert window.save_file() is True
        assert calls == [(action, str(target)) for action in ('sync', 'sync', 'inspect')]
        assert window._annotation_provenance.entry.id == baseline.entry.id == 1
        assert window._annotation_provenance.version != baseline.version
        baseline = window._annotation_provenance
