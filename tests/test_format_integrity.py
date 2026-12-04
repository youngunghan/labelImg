import json
import os
import re

import pytest
from PyQt5.QtWidgets import QFileDialog

from libs import atomic_io
from libs.coco_io import COCOParseError, COCOReader, COCOWriter, load_coco_dataset
from libs.constants import FORMAT_COCO, FORMAT_CREATEML, FORMAT_PASCALVOC, FORMAT_YOLO
from libs.create_ml_io import CreateMLReader, CreateMLWriter
from test_save_integrity import _canvas_labels, _edit, _make_images, open_session, qt_app


OBJECT = (b'<object><name>existing</name><bndbox><xmin>2</xmin><ymin>3</ymin>'
          b'<xmax>11</xmax><ymax>12</ymax></bndbox></object>')
VOC = b'<annotation><filename>frame.png</filename>' + OBJECT + b'</annotation>'
BROKEN = b'<annotation>'
BOX = {'label': 'existing', 'coordinates': {'x': 7, 'y': 8, 'width': 6, 'height': 8}}


def _create_ml(*boxes):
    return json.dumps([{'image': 'frame.png', 'annotations': boxes}]).encode()


@pytest.fixture
def folders(tmp_path):
    images = tmp_path / 'photos'
    labels = tmp_path / 'labels'
    labels.mkdir()
    return images, labels


def _open(open_session, folders, *names):
    images = _make_images(folders[0], *(names or ('frame.png',)))
    session = open_session()
    session.window._cli_save_dir = str(folders[1])
    session.window.open_dir_dialog(dir_path=str(folders[0]), silent=True)
    return session, images


def _assert_load_error(session, target):
    window = session.window
    assert not window.canvas.shapes
    assert window.label_list.count() == 0
    assert len(session.errors) == 1
    assert 'Error opening' in session.errors[0][0]
    assert str(target) in session.errors[0][1]
    assert str(target) in window.statusBar().currentMessage()


def _assert_refused(session, target, original, save, *, selected_name=None):
    session.errors.clear()
    assert save() is False
    assert target.read_bytes() == original
    assert len(session.errors) == 1
    title, message = session.errors[0]
    assert title == 'Error saving label data'
    assert (selected_name or target.name) in message
    assert 'Fix' in message and 'move it aside' in message
    assert 'format' not in message.lower()


def test_voc_control_character_preserves_existing_file(open_session, folders):
    target = folders[1] / 'frame.xml'
    target.write_bytes(VOC)
    session, _ = _open(open_session, folders)
    _edit(session, ['broken'], 'bad\x01label')

    assert session.window.save_file() is False

    assert target.read_bytes() == VOC
    assert session.window.dirty and _canvas_labels(session.window) == ['bad\x01label']
    assert len(session.errors) == 1
    assert 'Error saving label data' == session.errors[0][0]
    assert str(target) in session.errors[0][1]


@pytest.mark.parametrize('name, original, format_', [
    ('frame.xml', VOC, FORMAT_PASCALVOC),
    ('frame.json', b'[]', FORMAT_CREATEML),
    ('annotations.json', b'{"images":[]}', FORMAT_COCO),
])
def test_gui_replace_failure_preserves_original(open_session, folders, monkeypatch, name, original, format_):
    target = folders[1] / name
    target.write_bytes(original)
    session, _ = _open(open_session, folders)
    session.window.set_format(format_)
    _edit(session, ['pending'], 'pending')

    def fail(source, destination):
        raise PermissionError('injected replace failure')

    monkeypatch.setattr(atomic_io.os, 'replace', fail)

    assert session.window.save_file() is False
    assert session.window.dirty and _canvas_labels(session.window) == ['pending']
    assert target.read_bytes() == original
    assert len(session.errors) == 1 and 'injected replace failure' in session.errors[0][1]
    assert list(folders[1].iterdir()) == [target]


def test_save_as_replaces_selected_symlink(open_session, folders, monkeypatch):
    target = folders[1] / 'original.xml'
    target.write_bytes(VOC)
    link = target.with_name('selected.xml')
    try:
        link.symlink_to(target.name)
    except (OSError, NotImplementedError):
        pytest.skip('symlinks unavailable')
    session, _ = _open(open_session, folders)
    _edit(session, ['pending'], 'pending')
    monkeypatch.setattr(session.window, 'save_file_dialog', lambda: str(link))

    assert session.window.save_file_as() is True
    assert target.read_bytes() == VOC
    assert not link.is_symlink() and b'<name>pending</name>' in link.read_bytes()


@pytest.mark.parametrize('original', [
    BROKEN,
    b'<annotation>' + OBJECT + OBJECT.replace(b'<xmin>2</xmin>', b'<xmin>bad</xmin>') + b'</annotation>',
    b'<annotation>' + OBJECT + OBJECT.replace(b'<name>existing</name>', b'') + b'</annotation>',
    b'<annotation>' + OBJECT + b'<object><name>boxless</name></object></annotation>',
    b'<labels>' + OBJECT + b'</labels>',
], ids=['syntax', 'later-coordinates', 'later-name', 'later-box', 'root'])
def test_malformed_voc_load_and_refusal(open_session, folders, original):
    target = folders[1] / 'frame.xml'
    target.write_bytes(original)
    session, _ = _open(open_session, folders)

    _assert_load_error(session, target)
    _edit(session, ['pending'], 'pending')
    _assert_refused(session, target, original, session.window.save_file)
    assert session.window.dirty
    session.window.set_format(FORMAT_CREATEML)
    assert session.window.save_file() is True
    assert target.read_bytes() == original
    assert (target.parent / 'frame.json').is_file()


@pytest.mark.parametrize('filename', [b'', b'<filename/>'])
def test_voc_loads_without_filename(open_session, folders, filename):
    (folders[1] / 'frame.xml').write_bytes(b'<annotation>' + filename + OBJECT + b'</annotation>')
    session, _ = _open(open_session, folders)

    assert _canvas_labels(session.window) == ['existing']
    assert session.errors == []


BAD_CREATE_ML = [
    b'{}', b'[{}]', b'[false]', b'[{"image": 3, "annotations": []}]',
    b'[{"image": "frame.png", "annotations": {}}]', b'[{',
    _create_ml(BOX, {'coordinates': BOX['coordinates']}),
    _create_ml(BOX, dict(BOX, coordinates={'x': 'bad', 'y': 8, 'width': 6, 'height': 8})),
]


@pytest.mark.parametrize('original', BAD_CREATE_ML)
def test_malformed_createml_load_and_refusal(open_session, folders, original):
    target = folders[1] / 'frame.json'
    target.write_bytes(original)
    session, _ = _open(open_session, folders)

    _assert_load_error(session, target)
    _assert_refused(session, target, original, session.window.save_file)


@pytest.mark.parametrize('original', BAD_CREATE_ML)
def test_createml_merge_rejects_invalid_existing_file(tmp_path, original):
    target = tmp_path / 'frame.json'
    target.write_bytes(original)
    writer = CreateMLWriter('photos', 'frame.png', (16, 16, 3), [], target)

    with pytest.raises(ValueError, match=re.escape(str(target))):
        writer.write()
    assert target.read_bytes() == original


@pytest.mark.parametrize('data, field', [
    ({'images': None}, 'images'),
    ({'annotations': {}}, 'annotations'),
    ({'categories': 'person'}, 'categories'),
    ({'annotations': [{'bbox': [2, 'bad', 6, 8]}]}, 'bbox'),
    ({'annotations': [{'bbox': None}]}, 'bbox'),
])
def test_malformed_coco_is_rejected_by_loader_writer_and_window(open_session, folders, data, field):
    target = folders[1] / 'annotations.json'
    original = json.dumps(data).encode()
    target.write_bytes(original)
    session, (image,) = _open(open_session, folders)

    with pytest.raises(COCOParseError, match=field):
        load_coco_dataset(target)
    with pytest.raises(COCOParseError, match=field):
        COCOReader(target, image)
    with pytest.raises(COCOParseError, match=field):
        COCOWriter('photos', image.name, (16, 16, 3)).save(target_file=target)
    _assert_load_error(session, target)
    _assert_refused(session, target, original, session.window.save_file)


def test_coco_missing_sections_default_to_empty_lists(tmp_path):
    target = tmp_path / 'annotations.json'
    target.write_bytes(b'{"annotations":[{"image_id":2}]}')

    assert load_coco_dataset(target) == {
        'annotations': [{'image_id': 2}], 'images': [], 'categories': [],
    }


def test_coco_repair_requires_image_reload(open_session, folders):
    target = folders[1] / 'annotations.json'
    target.write_bytes(b'{broken')
    session, (image,) = _open(open_session, folders)
    _assert_load_error(session, target)

    repaired = b'{"images":[]}'
    target.write_bytes(repaired)
    _assert_refused(session, target, repaired, session.window.save_file)
    assert session.window.load_file(str(image))
    assert not session.window._unreadable_annotations
    assert session.window.save_file() is True
    assert load_coco_dataset(target)['images'][0]['file_name'].endswith('frame.png')


@pytest.mark.parametrize('alias_type', ['relative', 'dot', 'symlink', 'case'])
def test_save_as_refuses_alias_of_unreadable_annotation(open_session, folders, monkeypatch, alias_type):
    target = folders[1] / 'frame.xml'
    target.write_bytes(BROKEN)
    session, _ = _open(open_session, folders)
    monkeypatch.chdir(target.parent)
    if alias_type == 'relative':
        alias = 'frame.xml'
    elif alias_type == 'dot':
        alias = str(target.parent) + '/./frame.xml'
    elif alias_type == 'case':
        if os.path.normcase('FRAME.XML') == 'FRAME.XML':
            pytest.skip('normcase preserves case on this platform')
        alias = str(target.with_name('FRAME.XML'))
    else:
        link = target.with_name('alias.xml')
        try:
            link.symlink_to(target.name)
        except (OSError, NotImplementedError):
            pytest.skip('symlinks unavailable')
        alias = str(link)
    monkeypatch.setattr(session.window, 'save_file_dialog', lambda: alias)

    _assert_refused(session, target, BROKEN, session.window.save_file_as,
                    selected_name=os.path.basename(alias))
    assert len(session.window._unreadable_annotations) == 1


def test_mirrored_sidecars_with_same_stem_are_independent(open_session, folders):
    train = folders[1] / 'train/0001.xml'
    train.parent.mkdir()
    train.write_bytes(BROKEN)
    session, images = _open(open_session, folders, 'train/0001.png', 'val/0001.png')
    _assert_load_error(session, train)

    val = folders[1] / 'val/0001.xml'
    val.parent.mkdir()
    assert session.window._save_file(str(val)) is True
    session.window.open_next_image()
    assert session.window.file_path == str(images[1])
    assert not session.window._unreadable_annotations
    assert session.window.save_file() is True
    assert val.is_file() and train.read_bytes() == BROKEN


def test_same_stem_images_share_one_unreadable_sidecar_key(open_session, folders):
    target = folders[1] / 'frame.xml'
    target.write_bytes(BROKEN)
    session, images = _open(open_session, folders, 'frame.jpg', 'frame.png')
    _assert_load_error(session, target)
    keys = set(session.window._unreadable_annotations)

    session.errors.clear()
    session.window.open_next_image()

    assert session.window.file_path == str(images[1])
    assert len(keys) == 1
    assert session.window._unreadable_annotations == keys
    _assert_load_error(session, target)
    _assert_refused(session, target, BROKEN, session.window.save_file)


@pytest.mark.parametrize('previous_broken, current_broken', [(False, True), (True, False), (True, True)])
def test_copy_previous_checks_source_and_destination(open_session, folders, previous_broken, current_broken):
    previous = folders[1] / 'a.json'
    # The different source format exposes any premature format switch.
    if previous_broken:
        previous.write_bytes(b'[{}]')
    else:
        previous = previous.with_suffix('.xml')
        previous.write_bytes(VOC)
    current = folders[1] / 'b.xml'
    original = BROKEN if current_broken else VOC
    current.write_bytes(original)
    session, _ = _open(open_session, folders, 'a.png', 'b.png')
    window = session.window
    window.open_next_image()
    session.errors.clear()
    _edit(session, ['pending'], 'pending')
    before = (window.canvas.shapes, window.label_file_format, window.coco_dataset_path,
              set(window._unreadable_annotations), window.dirty)

    assert window.copy_previous_bounding_boxes() is False

    assert current.read_bytes() == original
    assert window.dirty
    assert len(session.errors) == 1
    if previous_broken:
        assert (window.canvas.shapes, window.label_file_format, window.coco_dataset_path,
                window._unreadable_annotations, window.dirty) == before
        assert str(previous) in session.errors[0][1]
    else:
        assert _canvas_labels(window) == ['existing']
        assert 'Fix' in session.errors[0][1]
    assert not (current.parent / 'b.json').exists()


def test_failed_import_coco_leaves_active_annotation_unchanged(open_session, folders, monkeypatch):
    broken_voc = folders[1] / 'frame.xml'
    broken_voc.write_bytes(BROKEN)
    session, _ = _open(open_session, folders)
    window = session.window
    _edit(session, ['pending'], 'pending')
    window.coco_dataset_path = str(folders[1] / 'prior.json')
    previous = (window.canvas.shapes, window.label_file_format, window.coco_dataset_path,
                set(window._unreadable_annotations), window.dirty)
    dataset = folders[1] / 'malformed.json'
    dataset.write_bytes(b'{"images":null}')
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *args: (str(dataset), ''))
    session.errors.clear()

    assert window.import_coco_dialog() is False

    assert (window.canvas.shapes, window.label_file_format, window.coco_dataset_path,
            window._unreadable_annotations, window.dirty) == previous
    assert len(session.errors) == 1 and str(dataset) in session.errors[0][1]
    assert str(dataset) in window.statusBar().currentMessage()


@pytest.mark.parametrize('direction, index', [('next', 0), ('prev', 1)])
def test_autosave_refusal_is_status_only(open_session, folders, direction, index):
    target = folders[1] / 'frame.xml'
    target.write_bytes(BROKEN)
    other = 'z.png' if index == 0 else 'a.png'
    session, images = _open(open_session, folders, 'frame.png', other)
    window = session.window
    if index:
        window.open_next_image()
    _assert_load_error(session, target)
    _edit(session, ['pending'], 'pending')
    window.auto_saving.setChecked(True)
    session.errors.clear()

    assert getattr(window, 'open_%s_image' % direction)() is False

    assert session.errors == []
    assert str(target) in window.statusBar().currentMessage()
    assert 'move it aside' in window.statusBar().currentMessage()
    assert window.file_path == str(images[0]) and window.dirty
    assert target.read_bytes() == BROKEN


def test_createml_shapes_are_not_difficult(tmp_path):
    target = tmp_path / 'frame.json'
    target.write_bytes(_create_ml(dict(BOX, difficult=True), BOX))

    assert [shape[4] for shape in CreateMLReader(target, 'frame.png').get_shapes()] == [False, False]


@pytest.mark.parametrize('entry', ['open', 'change-dir', 'yolo'])
def test_current_annotation_reload_paths_record_failures(open_session, folders, monkeypatch, entry):
    session, (image,) = _open(open_session, folders)
    window = session.window
    _edit(session, ['pending'], 'pending')
    other = folders[1] / 'other'
    other.mkdir()
    target = other / image.with_suffix('.xml').name
    if entry == 'yolo':
        target = target.with_suffix('.txt')
        window.set_format(FORMAT_YOLO)
    original = b'0 0.5 0.5 0.2 0.2\n' if entry == 'yolo' else BROKEN
    target.write_bytes(original)

    if entry == 'change-dir':
        monkeypatch.setattr(QFileDialog, 'getExistingDirectory', lambda *args: str(other))
        assert window.change_save_dir_dialog()
    else:
        monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *args: (str(target), ''))
        assert window.open_annotation_dialog() is False

    _assert_load_error(session, target)
    _assert_refused(session, target, original, lambda: window._save_file(str(target)))


def test_verify_and_export_refuse_unreadable_coco_target(open_session, folders, monkeypatch):
    target = folders[1] / 'annotations.json'
    target.write_bytes(b'{"images":null}')
    session, _ = _open(open_session, folders)
    window = session.window
    _assert_load_error(session, target)
    original = b'{"images":[]}'
    target.write_bytes(original)
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *args: (str(target.with_suffix('')), ''))

    _assert_refused(session, target, original, window.verify_image)
    assert not window.canvas.verified
    _assert_refused(session, target, original, window.export_coco_dialog)
