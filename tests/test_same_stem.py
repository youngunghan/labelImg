import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PyQt5.QtWidgets import QFileDialog, QMessageBox

from libs.constants import FORMAT_CREATEML, FORMAT_YOLO
from test_save_integrity import (
    OLD_ANNOTATION, _canvas_labels, _edit, _legacy_file, _make_images, _select, _voc_file,
    dataset, open_session, qt_app,
)


@pytest.fixture
def dialogs(monkeypatch):
    def record(window, *, patch_move=True):
        state = SimpleNamespace(overwrites=[], moves=[], edits=[], overwrite=False, move=False,
                                edit=QMessageBox.No)

        def overwrite(path, reason):
            state.overwrites.append((Path(path), reason))
            return state.overwrite

        def move(path, reason):
            state.moves.append((Path(path), reason))
            return state.move

        def unsaved():
            state.edits.append(window.file_path)
            return state.edit

        # raising=False lets the same observations run against the pre-unit code.
        if patch_move:
            monkeypatch.setattr(window, '_confirm_shared_sidecar_move', move, raising=False)
        monkeypatch.setattr(window, '_confirm_overwrite', overwrite)
        monkeypatch.setattr(window, 'discard_changes_dialog', unsaved)
        return state

    return record


def _classify(window, shortcut):
    action = next(action for action in window.classify_actions if action.shortcut().toString().lower() == shortcut)
    action.trigger()


def _snapshot(*roots):
    return {path: path.read_bytes() for root in roots for path in root.rglob('*') if path.is_file()}


def _create_ml_entries(path, *images):
    path.parent.mkdir(parents=True, exist_ok=True)
    entries = []
    for image in images:
        _legacy_file(path, image, label=image.suffix[1:])
        entries.extend(json.loads(path.read_bytes()))
    path.write_text(json.dumps(entries), encoding='utf-8')
    return entries


@pytest.mark.parametrize('owner_index', [0, 1], ids=['jpg-owns', 'png-owns'])
def test_shared_voc_load_save_and_classify_respect_owner(dataset, open_session, dialogs, owner_index):
    root, output = dataset
    images = _make_images(root, 'a.jpg', 'a.png')
    owner, other = images[owner_index], images[1 - owner_index]
    sidecar = output / 'a.xml'
    _voc_file(sidecar, owner, 'owned', str(owner))
    original = _snapshot(root, output)
    session = open_session(root, output)
    window = session.window
    answers = dialogs(window)

    _select(window, owner)
    assert _canvas_labels(window) == ['owned']
    _select(window, other)
    assert _canvas_labels(window) == []
    _edit(session, [], 'foreign edit')
    assert window.save_file() is False
    assert window.dirty and session.errors and str(owner) in session.errors[-1][1]
    assert not answers.overwrites and _snapshot(root, output) == original

    dest = root.with_name(root.name + '_bad')
    _classify(window, 'b')
    assert (dest / other.name).read_bytes() == original[other] and not other.exists()
    assert sidecar.is_file() and sidecar.read_bytes() == original[sidecar] and not (dest / sidecar.name).exists()
    assert owner.read_bytes() == original[owner] and not answers.moves
    window.actions.undoSort.trigger()
    assert _snapshot(root, output) == original and not _snapshot(dest)

    _select(window, owner)
    _classify(window, 'g')
    good = root.with_name(root.name + '_good')
    assert (good / sidecar.name).read_bytes() == original[sidecar] and not sidecar.exists()
    assert (good / owner.name).read_bytes() == original[owner] and other.read_bytes() == original[other]


@pytest.mark.parametrize('stored_path', [None, 'relative', 'missing'], ids=['no-path', 'relative-path', 'stale-path'])
def test_shared_voc_uses_filename_when_path_cannot_identify_owner(dataset, open_session, dialogs, stored_path):
    root, output = dataset
    other, owner = _make_images(root, 'a.jpg', 'a.png')
    original_path = {'relative': 'other/a.jpg', 'missing': str(root / 'other/a.jpg')}.get(stored_path)
    sidecar = output / 'a.xml'
    _voc_file(sidecar, owner, 'owned', original_path)
    before = _snapshot(root, output)
    session = open_session(root, output)
    window = session.window
    dialogs(window)

    assert window.file_path == str(other) and _canvas_labels(window) == []
    _select(window, owner)
    assert _canvas_labels(window) == ['owned']
    assert _snapshot(root, output) == before


def test_shared_voc_absolute_path_overrides_identical_train_val_filename(dataset, open_session, dialogs):
    root, output = dataset
    train, _, val = _make_images(root, 'train/a.png', 'train/a.jpg', 'val/a.png')
    train_xml, val_xml = output / 'train/a.xml', output / 'val/a.xml'
    _voc_file(train_xml, val, 'belongs to val', str(val))
    _voc_file(val_xml, val, 'val annotation', str(val))
    originals = _snapshot(root, output)
    session = open_session(root, output)
    window = session.window
    answers = dialogs(window)

    _select(window, train)
    assert _canvas_labels(window) == []
    _edit(session, [], 'wrong image')
    assert window.save_file() is False and session.errors and str(val) in session.errors[-1][1]
    assert not answers.overwrites and _snapshot(root, output) == originals
    window.set_clean()
    _select(window, val)
    assert _canvas_labels(window) == ['val annotation']


def test_shared_voc_scan_resolves_same_target_and_requires_unique_filename(dataset, open_session, dialogs):
    root, output = dataset
    train, val = _make_images(root, 'train/a.png', 'val/a.png')
    sidecar = output / 'train/a.xml'
    _voc_file(sidecar, train, 'ambiguous')
    try:
        (output / 'val').symlink_to(sidecar.parent, target_is_directory=True)
    except OSError as error:
        pytest.skip('Cannot make directory symlinks: %s' % error)
    original = sidecar.read_bytes()
    session = open_session(root, output)
    window = session.window
    answers = dialogs(window)

    for image in (train, val):
        _select(window, image)
        assert _canvas_labels(window) == []
        assert 'unknown' in window.statusBar().currentMessage()
    _edit(session, [], 'proposed')
    assert window.save_file() is False
    assert [path.name for path, _ in answers.overwrites] == [sidecar.name]
    assert sidecar.read_bytes() == original

    _voc_file(sidecar, train, 'owned by train', str(train))
    current = sidecar.read_bytes()
    _select(window, train)
    assert _canvas_labels(window) == ['owned by train']
    _select(window, val)
    assert _canvas_labels(window) == [] and sidecar.read_bytes() == current


@pytest.mark.parametrize('operation', ['save', 'move'])
def test_unknown_voc_requires_confirmation_even_after_explicit_open(
        dataset, open_session, dialogs, monkeypatch, operation):
    root, output = dataset
    image, other = _make_images(root, 'a.jpg', 'a.png')
    sidecar = output / 'a.xml'
    _voc_file(sidecar, image.with_suffix('.jpeg'), 'unknown')
    before = _snapshot(root, output)
    session = open_session(root, output)
    window = session.window
    answers = dialogs(window, patch_move=operation != 'move')
    dest = root.with_name(root.name + '_bad')
    assert _canvas_labels(window) == []

    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *args: (str(sidecar), ''))
    assert window.open_annotation_dialog() is True
    assert _canvas_labels(window) == ['unknown']
    if operation == 'save':
        _edit(session, [], 'confirmed')
        assert window.save_file() is False
        assert answers.overwrites and answers.overwrites[0][0] == sidecar and 'unknown' in answers.overwrites[0][1]
        assert _snapshot(root, output) == before and window.dirty
        answers.overwrite = True
        assert window.save_file() is True
        assert b'<name>confirmed</name>' in sidecar.read_bytes()
        assert image.read_bytes() == before[image]
    else:
        shown = []

        def move_dialog(dialog):
            shown.append((dialog.windowTitle(), dialog.text(), dialog.defaultButton().text()))
            return QMessageBox.Yes if answers.move else QMessageBox.No

        monkeypatch.setattr(QMessageBox, 'exec_', move_dialog)
        _classify(window, 'b')
        assert shown and shown[0][0] == 'Move shared annotation?'
        assert str(sidecar) in shown[0][1] and 'unknown' in shown[0][1] and shown[0][2].replace('&', '') == 'No'
        assert _snapshot(root, output) == before and not dest.exists() and not window.classify_history
        answers.move = True
        _classify(window, 'b')
        assert (dest / sidecar.name).read_bytes() == before[sidecar] and not sidecar.exists()
        assert (dest / image.name).read_bytes() == before[image] and not image.exists()
    assert other.read_bytes() == before[other]


def test_new_same_stem_image_revokes_automatic_save_for_unknown_voc(dataset, open_session, dialogs):
    root, output = dataset
    [image] = _make_images(root, 'a.jpg')
    sidecar = output / 'a.xml'
    _voc_file(sidecar, image.with_suffix('.jpeg'), 'loaded before sharing')
    session = open_session(root, output)
    window = session.window
    answers = dialogs(window)
    assert _canvas_labels(window) == ['loaded before sharing']
    _make_images(root, 'a.png')
    before = _snapshot(root, output)
    _edit(session, [], 'pending')

    assert window.save_file() is False and answers.overwrites and window.dirty
    assert _snapshot(root, output) == before


def test_save_as_foreign_voc_asks_after_explicit_open(dataset, open_session, dialogs, monkeypatch):
    root, output = dataset
    image, owner = _make_images(root, 'a.jpg', 'a.png')
    sidecar = output / 'a.xml'
    _voc_file(sidecar, owner, 'other image', str(owner))
    before = _snapshot(root, output)
    session = open_session(root, output)
    window = session.window
    answers = dialogs(window)
    assert window.file_path == str(image)
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *args: (str(sidecar), ''))
    monkeypatch.setattr(window, 'save_file_dialog', lambda **kwargs: str(sidecar.with_suffix('')))

    assert window.open_annotation_dialog() is True and _canvas_labels(window) == ['other image']
    _edit(session, [], 'explicit replacement')
    assert window.save_file_as() is False
    assert answers.overwrites and answers.overwrites[0][0] == sidecar and str(owner) in answers.overwrites[0][1]
    assert _snapshot(root, output) == before and window.dirty

    answers.overwrite = True
    assert window.save_file_as() is True
    assert b'<name>explicit replacement</name>' in sidecar.read_bytes()
    assert image.read_bytes() == before[image] and owner.read_bytes() == before[owner]


@pytest.mark.parametrize('entry', ['open-file', 'cli'])
def test_shared_yolo_overwrite_prompts_without_a_directory_scan(
        tmp_path, open_session, dialogs, monkeypatch, qt_app, entry):
    root = tmp_path / 'photos'
    image, _ = _make_images(root, 'a.jpg', 'a.png')
    sidecar, dictionary = root / 'a.txt', root / 'classes.txt'
    sidecar.write_bytes(OLD_ANNOTATION)
    dictionary.write_bytes(b'car\n')
    before = _snapshot(root)
    if entry == 'cli':
        session = open_session(image, root, cli=True, format_=FORMAT_YOLO)
        qt_app.processEvents()
    else:
        session = open_session(save_dir=root, format_=FORMAT_YOLO)
        monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *args: (str(image), ''))
        session.window.open_file()
    window = session.window
    answers = dialogs(window)
    assert window.file_path == str(image) and not window.m_img_list and _canvas_labels(window) == ['car']
    _edit(session, ['car'], 'bike')

    assert window.save_file(autosave=True) is False
    assert not answers.overwrites and _snapshot(root) == before
    assert window.save_file() is False
    assert answers.overwrites and answers.overwrites[0][0] == sidecar and 'Multiple images' in answers.overwrites[0][1]
    assert _snapshot(root) == before and window.dirty

    answers.overwrite = True
    assert window.save_file() is True
    assert sidecar.read_bytes().startswith(b'1 ') and dictionary.read_bytes() == b'car\nbike\n'


def test_classify_rechecks_shared_yolo_created_by_yes_save(dataset, open_session, dialogs):
    root, output = dataset
    image, other = _make_images(root, 'a.jpg', 'a.png')
    before = _snapshot(root)
    sidecar, dictionary = output / 'a.txt', output / 'classes.txt'
    session = open_session(root, output, format_=FORMAT_YOLO)
    window = session.window
    answers = dialogs(window)
    answers.edit = QMessageBox.Yes
    _edit(session, [], 'car')

    _classify(window, 'g')
    dest = root.with_name(root.name + '_good')
    assert answers.edits == [str(image)] and answers.moves == [(sidecar, 'Multiple images share this annotation filename.')]
    assert _snapshot(root) == before and not dest.exists() and not window.classify_history
    assert sidecar.read_bytes() == OLD_ANNOTATION and dictionary.read_bytes() == b'car\n'
    saved = _snapshot(output)

    answers.move = True
    _classify(window, 'g')
    assert not image.exists() and not sidecar.exists() and other.read_bytes() == before[other]
    assert _snapshot(dest) == {dest / image.name: before[image], dest / sidecar.name: saved[sidecar],
                               dest / dictionary.name: saved[dictionary]}
    window.actions.undoSort.trigger()
    assert _snapshot(root) == before and _snapshot(output) == saved and not _snapshot(dest)


@pytest.mark.parametrize('tier', ['primary', 'legacy-flat'])
def test_createml_veto_precedes_discard_and_keeps_prior_undo(dataset, open_session, dialogs, tier):
    root, output = dataset
    first, other, previous = _make_images(root, 'train/a.jpg', 'train/a.png', 'z.png')
    sidecar = output / ('train/a.json' if tier == 'primary' else 'a.json')
    _create_ml_entries(sidecar, first, other)
    session = open_session(root, output)
    window = session.window
    answers = dialogs(window)
    _select(window, previous)
    _classify(window, 'g')
    [prior_move] = window.classify_history
    good, bad = (root.with_name(root.name + suffix) for suffix in ('_good', '_bad'))
    _select(window, first)
    _edit(session, [], 'keep edit')
    files = _snapshot(root, output, good)

    _classify(window, 'b')
    assert session.errors and str(sidecar) in session.errors[-1][1] and other.name in session.errors[-1][1]
    assert not answers.edits and window.dirty and _canvas_labels(window) == ['keep edit']
    assert _snapshot(root, output, good) == files and not bad.exists()
    assert len(window.classify_history) == 1 and window.classify_history[0] is prior_move

    window.actions.undoSort.trigger()
    assert _snapshot(root, output, good) == files and not bad.exists()
    assert len(window.classify_history) == 1 and window.classify_history[0] is prior_move
    assert not answers.edits and window.dirty and _canvas_labels(window) == ['keep edit']


def test_classify_rechecks_createml_after_yes_save(dataset, open_session, dialogs, monkeypatch):
    root, output = dataset
    image, other = _make_images(root, 'a.jpg', 'a.png')
    sidecar = output / 'a.json'
    session = open_session(root, output, format_=FORMAT_CREATEML)
    window = session.window
    answers = dialogs(window)
    answers.overwrite = True
    _edit(session, [], 'saved edit')
    images = _snapshot(root)
    saved = []
    save_file = window.save_file

    def add_sidecar_during_prompt():
        answers.edits.append(window.file_path)
        _create_ml_entries(sidecar, other)
        return QMessageBox.Yes

    def observe_save():
        result = save_file()
        saved.append(sidecar.read_bytes())
        return result

    monkeypatch.setattr(window, 'discard_changes_dialog', add_sidecar_during_prompt)
    monkeypatch.setattr(window, 'save_file', observe_save)
    _classify(window, 'b')

    assert session.errors and str(sidecar) in session.errors[-1][1] and other.name in session.errors[-1][1]
    assert answers.edits == [str(image)] and not window.dirty and _canvas_labels(window) == ['saved edit']
    assert sidecar.read_bytes() == saved[0] and _snapshot(root) == images
    assert not root.with_name(root.name + '_bad').exists() and not window.classify_history
    assert {entry['image'] for entry in json.loads(saved[0])} == {image.name, other.name}


@pytest.mark.parametrize('changed', ['foreign-voc', 'mixed-createml'])
def test_classify_rechecks_sidecars_changed_during_move_confirmation(dataset, open_session, dialogs, monkeypatch, changed):
    root, output = dataset
    image, other = _make_images(root, 'a.jpg', 'a.png')
    yolo = output / 'a.txt'
    yolo.write_bytes(OLD_ANNOTATION)
    (output / 'classes.txt').write_bytes(b'car\n')
    xml, create_ml = output / 'a.xml', output / 'a.json'
    _voc_file(xml, image, 'initial', str(image))
    session = open_session(root, output)
    window = session.window
    answers = dialogs(window)
    snapshots = []

    def replace_sidecar(path, reason):
        answers.moves.append((Path(path), reason))
        if changed == 'foreign-voc':
            _voc_file(xml, other, 'other owns it now', str(other))
        else:
            _create_ml_entries(create_ml, image, other)
        snapshots.append(_snapshot(root, output))
        return True

    monkeypatch.setattr(window, '_confirm_shared_sidecar_move', replace_sidecar)
    _classify(window, 'g')

    assert [path for path, _ in answers.moves] == [yolo]
    assert _snapshot(root, output) == snapshots[0]
    assert not root.with_name(root.name + '_good').exists() and not window.classify_history
    assert session.errors and ('changed during confirmation' in session.errors[-1][1]
                               if changed == 'foreign-voc' else other.name in session.errors[-1][1])


def test_createml_save_preserves_other_image_entry(dataset, open_session, dialogs):
    root, output = dataset
    image, other = _make_images(root, 'a.jpg', 'a.png')
    sidecar = output / 'a.json'
    original = _create_ml_entries(sidecar, image, other)
    session = open_session(root, output, format_=FORMAT_CREATEML)
    window = session.window
    answers = dialogs(window)
    assert window.file_path == str(image) and _canvas_labels(window) == ['jpg']
    _edit(session, [], 'edited jpg')

    assert window.save_file() is True and not answers.overwrites
    entries = json.loads(sidecar.read_bytes())
    assert len(entries) == 2
    current, retained = entries
    assert current['image'] == image.name and current['annotations'][0]['label'] == 'edited jpg'
    assert retained == original[1]
    _select(window, other)
    assert _canvas_labels(window) == ['png']
