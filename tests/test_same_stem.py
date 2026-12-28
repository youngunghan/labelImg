from contextlib import nullcontext
from dataclasses import dataclass
import json
import ntpath
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from PyQt5.QtWidgets import QFileDialog, QMessageBox

import labelImg as labelimg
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


def _simulate_case_alias(monkeypatch, original, alias):
    if alias.exists():
        assert original.samefile(alias)
        return
    # Expose both spellings without letting realpath collapse them on POSIX.
    alias.write_bytes(original.read_bytes())
    stat = os.stat

    def case_alias(path, *args, **kwargs):
        # Match only the alias created in this test's temporary directory.
        return stat(original if path == str(alias) or path == alias else path, *args, **kwargs)

    monkeypatch.setattr(os, 'stat', case_alias)


@dataclass(frozen=True)
class _ZeroFileIds:
    _info: os.stat_result
    st_ino = 0
    st_dev = 0

    def __getattr__(self, name):
        return getattr(self._info, name)

    def __getitem__(self, index):
        return (self._info[:1] + (0, 0) + self._info[3:])[index]

    def __iter__(self):
        return iter(self[:])

    def __len__(self):
        return len(self._info)


def _simulate_zero_file_ids(monkeypatch, root):
    stat = os.stat
    root = Path(os.path.abspath(root))
    resolved_root = Path(os.path.realpath(root))

    def zero_file_ids(path, *args, **kwargs):
        info = stat(path, *args, **kwargs)
        if kwargs.get('dir_fd') is not None or not isinstance(path, (str, bytes, os.PathLike)):
            return info
        path = os.fsdecode(path)
        # Exclude both paths outside the test directory and symlinks that leave it.
        if (root in Path(os.path.abspath(path)).parents
                and resolved_root in Path(os.path.realpath(path)).parents):
            return _ZeroFileIds(info)
        return info

    monkeypatch.setattr(os, 'stat', zero_file_ids)


def test_simulate_zero_file_ids(tmp_path, monkeypatch):
    first, second = tmp_path / 'first', tmp_path / 'second'
    first.write_bytes(b'one')
    second.write_bytes(b'two')
    real = os.stat(first)

    with monkeypatch.context() as patch:
        _simulate_zero_file_ids(patch, tmp_path)
        a, b = os.stat(first), os.stat(second)
        assert a.st_ino == 0 and a.st_dev == 0
        assert a.st_size == real.st_size and a.st_mode == real.st_mode
        assert os.path.samestat(a, b) is True
        assert isinstance(os.stat(tmp_path.parent), os.stat_result)


@pytest.mark.parametrize('file_ids', ['valid-ids', 'zero-ids'])
@pytest.mark.parametrize('peer_location', ['same-directory', 'scanned-legacy'])
def test_voc_case_alias_refuses_foreign_save(
        dataset, open_session, dialogs, monkeypatch, tmp_path, peer_location, file_ids):
    root, output = dataset
    if peer_location == 'same-directory':
        owner, other = _make_images(root, 'B.jpg', 'b.png')
        session = open_session(save_dir=output)
    else:
        owner, other = _make_images(root, 'train/B.jpg', 'b.png')
        session = open_session(root, output)
    window = session.window
    answers = dialogs(window)
    _select(window, owner)
    _edit(session, [], 'first save')
    assert window.save_file() is True and not answers.overwrites
    published = output / ('B.xml' if peer_location == 'same-directory' else 'train/B.xml')
    original = output / 'B.xml'
    if published != original:
        # The scanned trainer's flat legacy slot can be the root image's primary slot.
        published.replace(original)
    alias = output / 'b.xml'
    with monkeypatch.context() as patch:
        _simulate_case_alias(patch, original, alias)
        if file_ids == 'zero-ids':
            _simulate_zero_file_ids(patch, tmp_path)
            # Model a volume that accepts both spellings without canonicalizing them.
            annotation_key = labelimg._annotation_key
            spellings = {str(original), str(alias)}
            patch.setattr(labelimg, '_annotation_key',
                          lambda path: path if path in spellings else annotation_key(path))
        before = _snapshot(root, output)

        _select(window, other)
        assert _canvas_labels(window) == [] and owner.name in window.statusBar().currentMessage()
        _edit(session, [], 'refused edit')
        assert window.save_file() is False
        assert session.errors and owner.name in session.errors[-1][1] and not answers.overwrites
        assert window.dirty and _snapshot(root, output) == before
        patch.setattr(window, 'save_file_dialog', lambda **kwargs: str(alias.with_suffix('')))
        assert window.save_file_as() is False
        assert len(answers.overwrites) == 1 and owner.name in answers.overwrites[0][1]
        assert _snapshot(root, output) == before


@pytest.mark.skipif(os.name == 'nt', reason='Requires a case-sensitive POSIX directory')
def test_voc_case_variants_stay_independent_on_case_sensitive_volume(dataset, open_session, dialogs):
    root, output = dataset
    images = _make_images(root, 'B.jpg', 'b.png')
    sidecars = [output / image.with_suffix('.xml').name for image in images]
    _voc_file(sidecars[0], images[0].with_suffix('.jpeg'), 'uppercase')
    if sidecars[1].exists():
        pytest.skip('The temporary directory is case-insensitive')
    _voc_file(sidecars[1], images[1].with_suffix('.jpeg'), 'lowercase')
    session = open_session(root, output)
    window = session.window
    answers = dialogs(window)
    for image, label in zip(images, ('uppercase', 'lowercase')):
        _select(window, image)
        assert _canvas_labels(window) == [label]
    untouched = sidecars[0].read_bytes()
    _edit(session, [], 'lowercase edit')
    assert window.save_file() is True and not answers.overwrites
    assert sidecars[0].read_bytes() == untouched and b'<name>lowercase edit</name>' in sidecars[1].read_bytes()


def test_zero_file_ids_do_not_grant_voc_ownership(dataset, open_session, dialogs, monkeypatch, tmp_path):
    root, output = dataset
    owner, other = _make_images(root, 'a.jpg', 'a.png')
    sidecar = output / 'a.xml'
    _voc_file(sidecar, owner, 'jpg label', str(owner))
    before = _snapshot(root, output)
    with monkeypatch.context() as patch:
        _simulate_zero_file_ids(patch, tmp_path)
        session = open_session(root, output)
        window = session.window
        answers = dialogs(window)

        _select(window, other)
        assert _canvas_labels(window) == [] and str(owner) in window.statusBar().currentMessage()
        _edit(session, [], 'foreign edit')
        assert window.save_file() is False
        assert session.errors and str(owner) in session.errors[-1][1] and not answers.overwrites
        assert _snapshot(root, output) == before

        _select(window, owner)
        assert _canvas_labels(window) == ['jpg label']
        _edit(session, [], 'owner edit')
        assert window.save_file() is True and not answers.overwrites
        assert b'<name>owner edit</name>' in sidecar.read_bytes()
        assert _snapshot(root) == {owner: before[owner], other: before[other]}


def test_equal_file_path_keys_bypass_stat(dataset, monkeypatch):
    root, _ = dataset
    path = str(root / 'a.jpg')
    alias = str(root / 'nested' / '..' / 'a.jpg')

    def unavailable(*args, **kwargs):
        raise PermissionError('File ID unavailable')

    with monkeypatch.context() as patch:
        patch.setattr(os, 'stat', unavailable)
        same = labelimg._same_existing_file(path, alias)
    assert same is True


def test_zero_volume_id_is_unknown_on_windows(monkeypatch):
    info = SimpleNamespace(st_ino=123, st_dev=0)
    windows_os = SimpleNamespace(**{**vars(os), 'name': 'nt', 'stat': lambda path: info})
    monkeypatch.setattr(labelimg, 'os', windows_os)
    assert not labelimg._same_existing_file('left.jpg', 'right.jpg')


def test_shared_voc_path_alias_is_owned(dataset, open_session, dialogs):
    root, output = dataset
    image, other = _make_images(root, 'a.jpg', 'a.png')
    alias = root.with_name('alias')
    try:
        alias.symlink_to(root, target_is_directory=True)
    except OSError as error:
        pytest.skip('Cannot make directory symlinks: %s' % error)
    sidecar = output / 'a.xml'
    _voc_file(sidecar, image, 'owned through alias', str(alias / image.name))
    before = _snapshot(root, output)
    session = open_session(root, output)
    window = session.window
    answers = dialogs(window)

    _select(window, other)
    assert _canvas_labels(window) == [] and _snapshot(root, output) == before
    _select(window, image)
    assert _canvas_labels(window) == ['owned through alias']
    _edit(session, [], 'updated through alias')
    assert window.save_file() is True and not answers.overwrites and not session.errors
    assert b'<name>updated through alias</name>' in sidecar.read_bytes()
    assert _snapshot(root) == {image: before[image], other: before[other]}


def test_directory_named_like_image_is_not_a_sharer(dataset, open_session, dialogs):
    root, output = dataset
    [image] = _make_images(root, 'a.jpg')
    (root / 'a.png').mkdir()
    sidecar = output / 'a.xml'
    _voc_file(sidecar, image.with_suffix('.jpeg'), 'unshared')
    session = open_session(root, output)
    window = session.window
    answers = dialogs(window)
    assert _canvas_labels(window) == ['unshared']
    _edit(session, [], 'updated')
    assert window.save_file() is True and not answers.overwrites
    assert b'<name>updated</name>' in sidecar.read_bytes()


def test_sidecar_scan_skips_unreadable_entry_and_finds_real_peer(dataset, open_session, dialogs, monkeypatch):
    root, output = dataset
    owner, other = _make_images(root, 'a.jpg', 'a.png')
    _voc_file(output / 'a.xml', owner, 'jpg label', str(owner))
    session = open_session(save_dir=output)
    window = session.window
    dialogs(window)
    scandir = os.scandir

    def is_file():
        raise PermissionError('Cannot inspect this entry')

    def entries_with_error(path):
        if path != str(root):
            return scandir(path)
        with scandir(path) as entries:
            return nullcontext([SimpleNamespace(name='a.jpeg', is_file=is_file), *entries])

    monkeypatch.setattr(os, 'scandir', entries_with_error)
    _select(window, other)
    assert not window.m_img_list and _canvas_labels(window) == []
    assert 'it belongs to "%s"' % owner in window.statusBar().currentMessage()


def test_existing_nonimage_path_falls_back_to_voc_filename(dataset, open_session, dialogs):
    root, output = dataset
    image, _ = _make_images(root, 'a.jpg', 'a.png')
    nonimage = root / 'notes.txt'
    nonimage.write_bytes(b'notes')
    _voc_file(output / 'a.xml', image, 'owned by filename', str(nonimage))
    before = _snapshot(root, output)
    session = open_session(root, output)
    dialogs(session.window)
    assert _canvas_labels(session.window) == ['owned by filename']
    assert _snapshot(root, output) == before


def test_uppercase_image_extension_shares_sidecar(dataset, open_session, dialogs):
    root, output = dataset
    image, other = _make_images(root, 'a.png', 'a.JPG')
    sidecar = output / 'a.xml'
    _voc_file(sidecar, other, 'other owns it', str(other))
    before = _snapshot(root, output)
    session = open_session(save_dir=output)
    window = session.window
    dialogs(window)
    _select(window, image)
    assert _canvas_labels(window) == []
    _edit(session, [], 'refused edit')
    assert window.save_file() is False and session.errors and window.dirty
    assert _snapshot(root, output) == before


def test_windows_voc_filename_matches_case_insensitively(dataset, open_session, dialogs, monkeypatch):
    root, output = dataset
    _, image = _make_images(root, 'a.jpg', 'a.png')
    _voc_file(output / 'a.xml', image.with_name('A.PNG'), 'owned by filename')
    if os.name != 'nt':
        normcase = os.path.normcase
        monkeypatch.setattr(os.path, 'normcase',
                            lambda path: ntpath.normcase(path) if path == 'A.PNG' else normcase(path))
    before = _snapshot(root, output)
    session = open_session(root, output)
    dialogs(session.window)
    _select(session.window, image)
    assert _canvas_labels(session.window) == ['owned by filename']
    assert _snapshot(root, output) == before


def test_windows_drive_relative_to_current_drive_falls_back_to_voc_filename(
        dataset, open_session, dialogs, monkeypatch):
    root, output = dataset
    image, other = _make_images(root, 'a.jpg', 'a.png')
    recorded = r'\photos\a.png'
    _voc_file(output / 'a.xml', image, 'owned by filename', recorded)
    if os.name != 'nt':
        monkeypatch.setattr(labelimg, 'os', SimpleNamespace(**{**vars(os), 'name': 'nt'}))
    # Model a rooted path that an older Windows isabs considers absolute and
    # that happens to exist on the current drive.
    isabs, isfile = os.path.isabs, os.path.isfile
    monkeypatch.setattr(os.path, 'isabs', lambda path: path == recorded or isabs(path))
    monkeypatch.setattr(os.path, 'isfile', lambda path: isfile(other if path == recorded else path))
    before = _snapshot(root, output)
    session = open_session(root, output)
    dialogs(session.window)
    assert _canvas_labels(session.window) == ['owned by filename']
    assert _snapshot(root, output) == before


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
    train, val = _make_images(root, 'Train/a.png', 'Val/a.png')
    sidecar = output / 'Train/a.xml'
    _voc_file(sidecar, train, 'ambiguous')
    try:
        (output / 'Val').symlink_to(sidecar.parent, target_is_directory=True)
    except OSError as error:
        pytest.skip('Cannot make directory symlinks: %s' % error)
    original = sidecar.read_bytes()
    session = open_session(root, output)
    window = session.window
    answers = dialogs(window)

    for image in (train, val):
        _select(window, image)
        assert _canvas_labels(window) == []
        other = val if image == train else train
        assert 'unknown' in window.statusBar().currentMessage() and str(other) in window.statusBar().currentMessage()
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


def test_root_primary_shares_legacy_slot_and_requires_unique_filename(dataset, open_session, dialogs):
    root, output = dataset
    image, other = _make_images(root, 'a.png', 'Train/a.png')
    sidecar = output / 'a.xml'
    _voc_file(sidecar, image, 'ambiguous')
    before = _snapshot(root, output)
    session = open_session(root, output)
    window = session.window
    answers = dialogs(window)
    _select(window, image)
    assert _canvas_labels(window) == []
    assert str(other) in window.statusBar().currentMessage()
    _edit(session, [], 'unconfirmed')
    assert window.save_file() is False and len(answers.overwrites) == 1
    assert _snapshot(root, output) == before


@pytest.mark.parametrize('source', ['directory', 'scan', 'both'])
def test_shared_voc_notices_keep_path_spelling_with_lowercase_keys(
        dataset, open_session, monkeypatch, source):
    root, output = dataset
    root = root.with_name('Photos')
    image, other = _make_images(root, 'a.jpg', 'Val/a.png' if source == 'scan' else 'a.png')
    sidecar = output / 'a.xml'
    _voc_file(sidecar, image.with_suffix('.jpeg'), 'ambiguous')
    if os.name != 'nt':
        path_key = labelimg._path_key
        monkeypatch.setattr(labelimg, '_path_key', lambda path: path_key(path).lower())
    window = open_session(root if source != 'directory' else None, output).window
    if source == 'both':
        # The directory entry and the scan list can spell the same path differently.
        window.m_img_list = [str(image), str(other).lower()]

    _select(window, image)
    assert _canvas_labels(window) == []
    assert window.statusBar().currentMessage().endswith(
        'its image owner is unknown. Other images sharing it: "%s".' % other)

    _voc_file(sidecar, other, 'owned by filename')
    _select(window, image)
    assert _canvas_labels(window) == []
    assert 'it belongs to "%s"' % other in window.statusBar().currentMessage()


def test_save_as_legacy_flat_voc_keeps_strict_path_rule(dataset, open_session, dialogs, monkeypatch):
    root, output = dataset
    other, image = _make_images(root, 'a.jpg', 'train/a.png')
    sidecar = output / 'a.xml'
    _voc_file(sidecar, other, 'flat', str(root / 'missing' / other.name))
    before = _snapshot(root, output)
    session = open_session(root, output)
    window = session.window
    answers = dialogs(window)
    _select(window, image)
    assert _canvas_labels(window) == [] and 'another image path' in window.statusBar().currentMessage()
    monkeypatch.setattr(window, 'save_file_dialog', lambda **kwargs: str(sidecar.with_suffix('')))
    _edit(session, [], 'save as')
    assert window.save_file_as() is False
    assert answers.overwrites == [(sidecar, '')]
    assert window.dirty and _snapshot(root, output) == before


@pytest.mark.parametrize('operation', ['save', 'move'])
def test_unknown_voc_requires_confirmation_even_after_explicit_open(
        dataset, open_session, dialogs, monkeypatch, operation):
    root, output = dataset
    root = root.with_name('Photos')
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
        assert '"%s"' % other in answers.overwrites[0][1]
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
        assert '"%s"' % other in shown[0][1]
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
    root = tmp_path / 'Photos'
    image, other = _make_images(root, 'a.jpg', 'a.png')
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
    assert '"%s"' % other in answers.overwrites[0][1]
    assert _snapshot(root) == before and window.dirty

    answers.overwrite = True
    assert window.save_file() is True
    assert sidecar.read_bytes().startswith(b'1 ') and dictionary.read_bytes() == b'car\nbike\n'


def test_save_as_prompts_for_shared_case_variant_legacy_yolo(dataset, open_session, dialogs, monkeypatch):
    root, output = dataset
    [image] = _make_images(root, 'train/B.jpg')
    sidecar, alias = output / 'B.txt', output / 'b.txt'
    sidecar.write_bytes(OLD_ANNOTATION)
    (output / 'classes.txt').write_bytes(b'car\n')
    with monkeypatch.context() as patch:
        _simulate_case_alias(patch, sidecar, alias)
        annotation_key = labelimg._annotation_key
        patch.setattr(labelimg, '_annotation_key',
                      lambda path: annotation_key(str(sidecar) if path == str(alias) else path))
        session = open_session(root, output, format_=FORMAT_YOLO)
        window = session.window
        answers = dialogs(window)
        assert window.file_path == str(image) and _canvas_labels(window) == ['car']
        [peer] = _make_images(root, 'train/b.png')
        before = _snapshot(root, output)
        patch.setattr(window, 'save_file_dialog', lambda **kwargs: str(alias.with_suffix('')))
        _edit(session, ['car'], 'bike')

        assert window.save_file_as() is False
        assert len(answers.overwrites) == 1
        path, reason = answers.overwrites[0]
        assert path == alias and 'Multiple images share' in reason and str(peer) in reason
        assert window.dirty and _snapshot(root, output) == before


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
    assert answers.edits == [str(image)] and [path for path, _ in answers.moves] == [sidecar]
    assert 'Multiple images share this annotation filename.' in answers.moves[0][1] and other.name in answers.moves[0][1]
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
    root = root.with_name('Photos')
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
    assert session.errors
    if changed == 'foreign-voc':
        assert 'changed during confirmation' in session.errors[-1][1]
        assert '"%s"' % other in session.errors[-1][1]
    assert other.name in session.errors[-1][1]


def test_classify_rechecks_new_sharer_during_move_confirmation(dataset, open_session, dialogs, monkeypatch):
    root, output = dataset
    image, other = _make_images(root, 'a.jpg', 'a.png')
    sidecar = output / 'a.txt'
    sidecar.write_bytes(OLD_ANNOTATION)
    (output / 'classes.txt').write_bytes(b'car\n')
    session = open_session(root, output, format_=FORMAT_YOLO)
    window = session.window
    answers = dialogs(window)
    new_peer = root / 'a.bmp'
    before = _snapshot(root, output)

    def confirm_move(path, reason):
        answers.moves.append((Path(path), reason))
        _make_images(root, new_peer.name)
        before[new_peer] = new_peer.read_bytes()
        return True

    monkeypatch.setattr(window, '_confirm_shared_sidecar_move', confirm_move)
    _classify(window, 'g')

    assert len(answers.moves) == 1
    path, reason = answers.moves[0]
    assert path == sidecar and str(other) in reason and str(new_peer) not in reason
    assert session.errors and 'changed during confirmation' in session.errors[-1][1]
    assert str(new_peer) in session.errors[-1][1]
    assert window.file_path == str(image) and not window.classify_history
    assert _snapshot(root, output) == before and not root.with_name(root.name + '_good').exists()


@pytest.mark.parametrize('content', [
    pytest.param(b'{not json', id='syntax'),
    pytest.param(b'[{"annotations": []}]', id='missing-image'),
    pytest.param(b'{}', id='not-a-list'),
    pytest.param(b'[{"image": "a.jpg", "annotations": [null]}]', id='invalid-annotation'),
    pytest.param(b'[{"image": "", "annotations": []}]', id='empty-image'),
    pytest.param(b'[]', id='empty-list'),
])
def test_unreadable_shared_createml_confirms_before_move(dataset, open_session, dialogs, monkeypatch, content):
    root, output = dataset
    image, other = _make_images(root, 'a.jpg', 'a.png')
    sidecar = output / 'a.json'
    sidecar.write_bytes(content)
    before = _snapshot(root, output)
    session = open_session(root, output, format_=FORMAT_CREATEML)
    window = session.window
    dialogs(window, patch_move=False)
    shown = []

    def move_dialog(dialog):
        shown.append((dialog.windowTitle(), dialog.text(), dialog.defaultButton().text()))
        return QMessageBox.No if len(shown) == 1 else QMessageBox.Yes

    monkeypatch.setattr(QMessageBox, 'exec_', move_dialog)
    destination = root.with_name(root.name + '_good')
    _classify(window, 'g')
    assert len(shown) == 1
    [(title, message, default)] = shown
    assert title == 'Move shared annotation?' and default.replace('&', '') == 'No'
    assert str(sidecar) in message and other.name in message and 'unknown image owner' in message
    assert _snapshot(root, output) == before and not destination.exists() and not window.classify_history

    _classify(window, 'g')
    assert len(shown) == 2
    assert _snapshot(root, output) == {other: before[other]}
    assert _snapshot(destination) == {destination / image.name: before[image], destination / sidecar.name: content}


@pytest.mark.parametrize('content', [pytest.param(b'{not json', id='syntax'), pytest.param(b'[]', id='empty-list')])
def test_unreadable_unshared_createml_moves_without_confirmation(dataset, open_session, dialogs, content):
    root, output = dataset
    [image] = _make_images(root, 'a.jpg')
    sidecar = output / 'a.json'
    sidecar.write_bytes(content)
    before = _snapshot(root, output)
    session = open_session(root, output, format_=FORMAT_CREATEML)
    answers = dialogs(session.window)
    _classify(session.window, 'g')
    destination = root.with_name(root.name + '_good')
    assert not answers.moves and not _snapshot(root, output)
    assert _snapshot(destination) == {destination / image.name: before[image], destination / sidecar.name: before[sidecar]}


def test_classify_asks_before_moving_permission_denied_createml(dataset, open_session, dialogs, monkeypatch):
    root, output = dataset
    image, other = _make_images(root, 'a.jpg', 'a.png')
    sidecar = output / 'a.json'
    _legacy_file(sidecar, image, label='car')
    session = open_session(root, output, format_=FORMAT_CREATEML)
    window = session.window
    answers = dialogs(window)
    before = _snapshot(root, output)
    load_annotations = labelimg.load_create_ml_annotations

    def permission_denied(path):
        if Path(path) == sidecar:
            raise PermissionError('Cannot open this annotation')
        return load_annotations(path)

    monkeypatch.setattr(labelimg, 'load_create_ml_annotations', permission_denied)
    _classify(window, 'g')

    assert len(answers.moves) == 1
    path, reason = answers.moves[0]
    assert path == sidecar and 'unknown image owner' in reason and str(other) in reason
    assert window.file_path == str(image) and not window.classify_history
    assert _snapshot(root, output) == before and not root.with_name(root.name + '_good').exists()


def test_unreadable_createml_still_vetoes_move_with_known_other_entry(dataset, open_session, dialogs):
    root, output = dataset
    image, other = _make_images(root, 'a.jpg', 'a.png')
    sidecar = output / 'a.json'
    sidecar.write_text(json.dumps([{'image': other.name, 'annotations': [None]}]), encoding='utf-8')
    before = _snapshot(root, output)
    session = open_session(root, output, format_=FORMAT_CREATEML)
    window = session.window
    answers = dialogs(window)
    _edit(session, [], 'keep edit')
    _classify(window, 'g')
    assert session.errors and str(sidecar) in session.errors[-1][1] and other.name in session.errors[-1][1]
    assert window.file_path == str(image) and window.dirty and _canvas_labels(window) == ['keep edit']
    assert not answers.edits and not answers.moves and not window.classify_history
    assert _snapshot(root, output) == before and not root.with_name(root.name + '_good').exists()


@pytest.mark.parametrize('refusal', ['declined', 'changed', 'move-failed'])
def test_refused_classify_blocks_undo_until_another_image_loads(
        dataset, open_session, dialogs, monkeypatch, refusal):
    root, output = dataset
    image, other, previous = _make_images(root, 'a.jpg', 'a.png', 'z.png')
    sidecar = output / 'a.xml'
    if refusal == 'move-failed':
        _voc_file(sidecar, image, 'owned', str(image))
    else:
        _voc_file(sidecar, image.with_suffix('.jpeg'), 'unknown')
    session = open_session(root, output)
    window = session.window
    answers = dialogs(window)
    _select(window, previous)
    _classify(window, 'g')
    [prior_move] = window.classify_history
    good, bad = (root.with_name(root.name + suffix) for suffix in ('_good', '_bad'))
    _select(window, image)
    if refusal != 'move-failed':
        _edit(session, [], 'discarded edit')
    before = _snapshot(root, output, good)
    if refusal == 'changed':
        def confirm_and_transfer(path, reason):
            answers.moves.append((Path(path), reason))
            _voc_file(sidecar, other, 'now owned', str(other))
            before[sidecar] = sidecar.read_bytes()
            return True

        monkeypatch.setattr(window, '_confirm_shared_sidecar_move', confirm_and_transfer)
    elif refusal == 'move-failed':
        move = labelimg._move_file_exclusive

        def fail_image_move(source, destination, expected_fp=None):
            if source == str(image):
                raise OSError('simulated move failure')
            return move(source, destination, expected_fp=expected_fp)

        monkeypatch.setattr(labelimg, '_move_file_exclusive', fail_image_move)
    _classify(window, 'b')
    if refusal == 'move-failed':
        assert not answers.edits and not answers.moves and 'Move failed' in window.statusBar().currentMessage()
        assert _canvas_labels(window) == ['owned']
    else:
        assert answers.edits == [str(image)] and [path for path, _ in answers.moves] == [sidecar]
        assert _canvas_labels(window) == []
    assert window.file_path == str(image) and not window.dirty
    assert window.classify_history == [prior_move] and not bad.exists()
    assert _snapshot(root, output, good) == before

    window.actions.undoSort.trigger()
    assert window.classify_history == [prior_move] and _snapshot(root, output, good) == before
    _select(window, other)
    _select(window, image)
    window.actions.undoSort.trigger()
    restored = before.pop(good / previous.name)
    assert not window.classify_history and _snapshot(root, output, good) == {**before, previous: restored}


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
