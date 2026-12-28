"""Tests for Milestone 2: #6 edge clamp and #8-#12 Triage UX + WAL persistence."""

import hashlib
import os
import pickle
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest
from PyQt5.QtGui import QImage
from PyQt5.QtWidgets import QApplication, QMessageBox

dir_name = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, os.path.join(dir_name, '..'))

APP = QApplication.instance() or QApplication([])

import labelImg as limg
from libs.constants import (
    FORMAT_COCO,
    FORMAT_PASCALVOC,
    FORMAT_YOLO,
    SETTING_AUTO_SAVE,
    SETTING_CLASSIFY_HISTORY,
)
from libs.labelFile import LabelFile
from test_save_integrity import _answer_prompt, _canvas_labels, _edit, _make_images, _select, _voc_file, open_session, qt_app


def _fp(path: Path):
    data = path.read_bytes()
    return {'size': len(data), 'sha256': hashlib.sha256(data).hexdigest()}


def _open_with_settings(tmp_path, folder, monkeypatch):
    monkeypatch.setattr('os.path.expanduser', lambda _p: str(tmp_path))
    _app, win = limg.get_main_app([sys.argv[0], str(folder)])
    return win


def _select_rows(win, paths):
    win.file_list_widget.clearSelection()
    for p in paths:
        row = win.m_img_list.index(str(p))
        win.file_list_widget.item(row).setSelected(True)


# ---------------------------------------------------------------------------
# #6 Edge clamp removal (0-based coordinates preserved; sub-1px still refused)
# ---------------------------------------------------------------------------

def test_edge_clamp_preserves_zero_and_refuses_subpixel():
    assert LabelFile.convert_points_to_bnd_box([(0, 0), (50, 0), (50, 50), (0, 50)]) == (0, 0, 50, 50)
    assert LabelFile.convert_points_to_bnd_box([(-3, -2), (50, -2), (50, 50), (-3, 50)]) == (0, 0, 50, 50)
    assert LabelFile.convert_points_to_bnd_box([(30, 0), (70, 0), (70, 1), (30, 1)]) == (30, 0, 70, 1)
    assert LabelFile.convert_points_to_bnd_box([(30, 0), (70, 0), (70, 0.5), (30, 0.5)]) == (30, 0, 70, 0)


def test_voc_truncated_marks_zero_edge(tmp_path):
    from libs.pascal_voc_io import PascalVocWriter
    out = tmp_path / 'a.xml'
    writer = PascalVocWriter('photos', 'a.png', (100, 100, 3), local_img_path=str(tmp_path / 'a.png'))
    writer.add_bnd_box(0, 10, 50, 60, 'edge', False)
    writer.add_bnd_box(10, 10, 50, 60, 'inner', False)
    writer.save(target_file=str(out))
    text = out.read_text(encoding='utf-8')
    assert text.count('<truncated>1</truncated>') == 1
    assert text.count('<truncated>0</truncated>') == 1


# ---------------------------------------------------------------------------
# #8 Incremental list updates (zero scan_all_images on classify / undo / delete)
# ---------------------------------------------------------------------------

def test_incremental_updates_do_not_rescan_directory(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    a, b, c = _make_images(root, 'a.png', 'b.png', 'c.png')
    session = open_session(root, root)
    win = session.window
    _select(win, b)

    monkeypatch.setattr(win, 'scan_all_images', lambda *_a, **_k: (_ for _ in ()).throw(AssertionError('rescan!')))
    win.classify_current_image('good')
    assert win.m_img_list == [str(a), str(c)]
    assert win.file_path == str(c)

    win.undo_classify()
    assert win.m_img_list == [str(a), str(b), str(c)]
    assert win.file_path == str(b)

    monkeypatch.setattr(QMessageBox, 'question', lambda *_a, **_k: QMessageBox.Yes)
    win.delete_image()
    assert win.m_img_list == [str(a), str(c)]
    assert not b.exists()


# ---------------------------------------------------------------------------
# #9 Multi-select batch classify + overlapping sidecar + rollback / halt
# ---------------------------------------------------------------------------

def test_batch_classify_excludes_dirty_active_image_without_prompt(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    a, b, c = _make_images(root, 'a.png', 'b.png', 'c.png')
    _voc_file(a.with_suffix('.xml'), a, 'keep')
    session = open_session(root, root)
    win = session.window
    _select(win, a)
    _edit(session, ['keep'], 'unsaved_edit')

    prompts = []
    _answer_prompt(monkeypatch, prompts, QMessageBox.Cancel)
    _select_rows(win, [b, c])
    win.classify_current_image('good')

    assert prompts == []
    assert win.file_path == str(a) and win.dirty and _canvas_labels(win) == ['unsaved_edit']
    assert win.m_img_list == [str(a)]
    assert (root.with_name('photos_good') / 'b.png').is_file()
    assert (root.with_name('photos_good') / 'c.png').is_file()
    assert len(win.classify_history) == 1

    # Batch undo restores both in one Ctrl+Z and keeps dirty excluded active image untouched without prompting.
    undo_prompts = []
    _answer_prompt(monkeypatch, undo_prompts, QMessageBox.Yes)
    win.undo_classify()
    assert undo_prompts == []
    assert win.file_path == str(a) and win.dirty and _canvas_labels(win) == ['unsaved_edit']
    assert b.is_file() and c.is_file()
    assert not win.classify_history


def test_batch_classify_collision_renaming_and_single_undo(tmp_path, open_session):
    root = tmp_path / 'photos'
    a, b = _make_images(root, 'sub1/frame.png', 'sub2/frame.png')
    session = open_session(root, root)
    win = session.window
    _select_rows(win, [a, b])
    win.classify_current_image('good')

    dest = root.with_name('photos_good')
    assert sorted(p.name for p in dest.iterdir() if p.is_file()) == ['frame.png', 'frame_1.png']
    assert len(win.classify_history) == 1

    win.undo_classify()
    assert a.is_file() and b.is_file()
    assert not any(p.is_file() for p in dest.iterdir())
    assert not win.classify_history


def test_batch_classify_refuses_incompatible_yolo_dicts(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    a, b = _make_images(root, 's1/a.png', 's2/b.png')
    (root / 's1' / 'classes.txt').write_bytes(b'cat\n')
    (root / 's1' / 'a.txt').write_bytes(b'0 0.5 0.5 0.4 0.4\n')
    (root / 's2' / 'classes.txt').write_bytes(b'dog\n')
    (root / 's2' / 'b.txt').write_bytes(b'0 0.5 0.5 0.4 0.4\n')
    session = open_session(root, root)
    win = session.window
    monkeypatch.setattr(win, '_confirm_shared_sidecar_move', lambda *_a: True)
    _select_rows(win, [a, b])
    win.classify_current_image('good')

    assert a.is_file() and b.is_file()
    assert not root.with_name('photos_good').exists()
    assert session.errors and 'Incompatible YOLO class dictionaries' in session.errors[0][1]


def test_batch_classify_rejects_overlapping_sidecar_claim(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    a, b = _make_images(root, 'a.png', 'b.png')
    shared = root / 'shared.xml'
    _voc_file(shared, a, 'car')
    session = open_session(root, root)
    win = session.window

    fake_sc = limg._ClassifySidecars([(str(shared), '.xml')], [], {}, None, None)
    monkeypatch.setattr(win, '_classify_sidecars', lambda _p: fake_sc)
    _select_rows(win, [a, b])
    win.classify_current_image('good')

    assert a.is_file() and b.is_file() and shared.is_file()
    assert session.errors and 'Shared annotation/file conflict' in session.errors[0][1]


def test_batch_classify_halt_precedence_during_rollback(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    a, b = _make_images(root, 'a.png', 'b.png')
    session = open_session(root, root)
    win = session.window
    real_move = limg._move_file_exclusive
    dest_a = root.with_name('photos_good') / 'a.png'

    def move_halt_on_rollback(src, dst, expected_fp=None):
        if Path(src) == b:
            raise OSError('disk full on b')
        if Path(src) == dest_a:
            raise limg._MoveHaltError('cleanup failed during rollback')
        return real_move(src, dst, expected_fp=expected_fp)

    monkeypatch.setattr(limg, '_move_file_exclusive', move_halt_on_rollback)
    _select_rows(win, [a, b])
    win.classify_current_image('good')

    assert len(win.classify_history) == 1
    assert win.classify_history[0].state == 'in_progress'
    assert session.errors and 'halted during rollback' in session.errors[0][0].lower()


def test_classify_rollback_preserves_occupied_src_as_recoverable(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    a, b = _make_images(root, 'a.png', 'b.png')
    a_bytes = a.read_bytes()
    session = open_session(root, root)
    win = session.window
    real_move = limg._move_file_exclusive

    def occupy_a_then_fail_b(src, dst, expected_fp=None):
        if Path(src) == b:
            a.write_bytes(b'new-occupant')
            raise OSError('disk full on b')
        return real_move(src, dst, expected_fp=expected_fp)

    monkeypatch.setattr(limg, '_move_file_exclusive', occupy_a_then_fail_b)
    _select_rows(win, [a, b])
    win.classify_current_image('good')

    dest_a = root.with_name('photos_good') / 'a.png'
    assert dest_a.read_bytes() == a_bytes
    assert a.read_bytes() == b'new-occupant'
    assert len(win.classify_history) == 1
    assert win.classify_history[0].state == 'in_progress' and win.classify_history[0].partial_recovery is True
    assert win.classify_history[0].unresolved
    assert any(dst == str(dest_a) for dst, _src in win.classify_history[0])


# ---------------------------------------------------------------------------
# #10 Auto-save on classify
# ---------------------------------------------------------------------------

def test_autosave_on_classify_saves_before_move(tmp_path, open_session):
    root = tmp_path / 'photos'
    a, b = _make_images(root, 'a.png', 'b.png')
    session = open_session(root, root)
    win = session.window
    win.auto_saving.setChecked(True)
    _select(win, a, FORMAT_PASCALVOC)
    _edit(session, [], 'autosaved')
    assert win.dirty

    win.classify_current_image('good')

    moved_xml = root.with_name('photos_good') / 'a.xml'
    assert moved_xml.is_file() and 'autosaved' in moved_xml.read_text(encoding='utf-8')
    assert not a.exists() and win.file_path == str(b)


# ---------------------------------------------------------------------------
# #11 Status-bar triage stats
# ---------------------------------------------------------------------------

def test_triage_stats_label_tracks_remaining_counts_and_undo(tmp_path, open_session):
    root = tmp_path / 'photos'
    a, b, c = _make_images(root, 'a.png', 'b.png', 'c.png')
    win = open_session(root, root).window
    assert '3' in win.triage_stats_label.text()
    assert 'Undo: 0' in win.triage_stats_label.text()

    win.classify_current_image('good')
    text = win.triage_stats_label.text()
    assert 'Remaining: 2' in text and 'good: 1' in text and 'Undo: 1' in text

    win.undo_classify()
    text = win.triage_stats_label.text()
    assert 'Remaining: 3' in text and 'good: 0' in text and 'Undo: 0' in text


# ---------------------------------------------------------------------------
# #12 WAL persistence, isolation, non-destructive startup reconciliation
# ---------------------------------------------------------------------------

def test_move_file_exclusive_refuses_overwrite_and_cleans_only_owned(tmp_path):
    src = tmp_path / 'src.bin'
    dst = tmp_path / 'dst.bin'
    src.write_bytes(b'hello')
    dst.write_bytes(b'existing')
    with pytest.raises(FileExistsError):
        limg._move_file_exclusive(str(src), str(dst))
    assert src.read_bytes() == b'hello' and dst.read_bytes() == b'existing'


def test_persisted_classify_history_survives_restart_and_verifies_content(tmp_path, monkeypatch):
    root = tmp_path / 'photos'
    a, b = _make_images(root, 'a.png', 'b.png')
    a_bytes = a.read_bytes()
    win1 = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        win1.classify_current_image('good')
        assert not a.exists()
        assert (root.with_name('photos_good') / 'a.png').is_file()
        # Simulate abrupt restart (close without flushing settings).
    finally:
        win1._settings_reset_in_progress = True
        win1.close()

    # Restart and undo cleanly.
    win2 = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        assert len(win2.classify_history) == 1
        win2.undo_classify()
        assert a.read_bytes() == a_bytes
        assert not win2.classify_history
    finally:
        win2.dirty = False
        win2.close()


def test_persisted_undo_refuses_tampered_destination_content(tmp_path, monkeypatch):
    root = tmp_path / 'photos'
    a, b = _make_images(root, 'a.png', 'b.png')
    win1 = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        win1.classify_current_image('good')
    finally:
        win1._settings_reset_in_progress = True
        win1.close()

    dest_a = root.with_name('photos_good') / 'a.png'
    dest_a.write_bytes(b'tampered-bytes')

    win2 = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        errors = []
        monkeypatch.setattr(win2, 'error_message', lambda t, m: errors.append((t, m)))
        win2.undo_classify()
        assert errors and 'fingerprint' in errors[0][1].lower()
        assert not a.exists() and dest_a.read_bytes() == b'tampered-bytes'
        assert len(win2.classify_history) == 1
    finally:
        win2.dirty = False
        win2.close()


@pytest.mark.parametrize('case', ['double-copy', 'mismatched', 'both-absent', 'undoing-unattempted'])
def test_startup_reconciliation_is_non_destructive(tmp_path, monkeypatch, case):
    root = tmp_path / 'photos'
    dest = root.with_name('photos_good')
    (src,) = _make_images(root, 'a.png')
    payload = src.read_bytes()
    src.unlink()
    dest.mkdir()
    dst = dest / 'a.png'
    fp = {'size': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}
    dict_path = dest / 'classes.txt'
    dict_data = b'car\n'
    dict_path.write_bytes(dict_data)
    dict_meta = {
        'path': str(dict_path),
        'sha256': hashlib.sha256(dict_data).hexdigest(),
        'size': len(dict_data),
        'dict_owned': True,
    }
    state = 'undoing' if case == 'undoing-unattempted' else 'in_progress'
    if case == 'double-copy':
        src.write_bytes(payload)
        dst.write_bytes(payload)
    elif case == 'mismatched':
        src.write_bytes(payload)
        dst.write_bytes(b'partial')
    elif case == 'undoing-unattempted':
        src.write_bytes(payload)
    # both-absent leaves both missing.

    settings_file = tmp_path / '.labelImgSettings.pkl'
    settings_file.write_bytes(pickle.dumps({
        SETTING_CLASSIFY_HISTORY: [{
            'state': state,
            'moves': [[str(dst), str(src)]],
            'target': 'good',
            'source_dir': str(root),
            'dest_dir': str(dest),
            'src_roots': {str(src): str(root)},
            'image_count': 1,
            'image_destinations': [str(dst)],
            'fingerprints': {str(dst): fp},
            'undo_attempted': [],
            'unresolved': [],
            'copied_dictionary': dict_meta,
        }],
    }))

    win = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        assert len(win.classify_history) == 1
        assert win.classify_history[0].unresolved
        # Never auto-deleted any file or dictionary!
        assert dict_path.read_bytes() == dict_data
        if case == 'double-copy':
            assert src.read_bytes() == payload and dst.read_bytes() == payload
        elif case == 'mismatched':
            assert src.read_bytes() == payload and dst.read_bytes() == b'partial'
        elif case == 'undoing-unattempted':
            assert src.read_bytes() == payload
    finally:
        win.dirty = False
        win.close()


def test_wal_first_dict_owned_false_never_deleted_and_isolation_on_rejected_close(tmp_path, monkeypatch):
    root = tmp_path / 'photos'
    dest = root.with_name('photos_good')
    a, b = _make_images(root, 'a.png', 'b.png')
    dest.mkdir()
    dict_path = dest / 'classes.txt'
    dict_data = b'car\n'
    dict_path.write_bytes(dict_data)
    settings_file = tmp_path / '.labelImgSettings.pkl'
    settings_file.write_bytes(pickle.dumps({
        SETTING_AUTO_SAVE: False,
        SETTING_CLASSIFY_HISTORY: [{
            'state': 'in_progress',
            'moves': [[str(dest / 'a.png'), str(a)]],
            'target': 'good',
            'source_dir': str(root),
            'dest_dir': str(dest),
            'src_roots': {str(a): str(root)},
            'image_count': 1,
            'image_destinations': [str(dest / 'a.png')],
            'fingerprints': {str(dest / 'a.png'): _fp(a)},
            'undo_attempted': [],
            'unresolved': [],
            'copied_dictionary': {
                'path': str(dict_path),
                'sha256': hashlib.sha256(dict_data).hexdigest(),
                'size': len(dict_data),
                'dict_owned': False,
            },
        }],
    }))

    win = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        # Unmoved entry pruned cleanly, dict_owned=False so classes.txt MUST survive!
        assert not win.classify_history
        assert dict_path.read_bytes() == dict_data

        # Unrelated in-memory edit must NOT leak via _persist_classify_history or rejected closeEvent.
        win.auto_saving.setChecked(True)
        win.settings.data[SETTING_AUTO_SAVE] = True
        win.classify_current_image('good')
        persisted = pickle.loads(settings_file.read_bytes())
        assert persisted[SETTING_AUTO_SAVE] is False
        assert len(persisted[SETTING_CLASSIFY_HISTORY]) == 1

        # Reject close: unrelated setting still must NOT be written.
        win.dirty = True
        monkeypatch.setattr(win, 'may_continue', lambda: False)
        win.close()
        persisted_after = pickle.loads(settings_file.read_bytes())
        assert persisted_after[SETTING_AUTO_SAVE] is False
    finally:
        win._settings_reset_in_progress = True
        win.close()


def test_from_record_rejects_malformed_and_dict_escape():
    assert limg._ClassifyMoves.from_record(None) is None
    assert limg._ClassifyMoves.from_record({'state': 'bogus'}) is None
    base = os.path.abspath(os.sep + 'tmp_src')
    dest = os.path.abspath(os.sep + 'tmp_dst')
    bad_dict = {
        'state': 'committed',
        'moves': [[os.path.join(dest, 'a.png'), os.path.join(base, 'a.png')]],
        'target': 'good',
        'source_dir': base,
        'dest_dir': dest,
        'image_count': 1,
        'image_destinations': [os.path.join(dest, 'a.png')],
        'fingerprints': {os.path.join(dest, 'a.png'): {'size': 1, 'sha256': 'a' * 64}},
        'undo_attempted': [],
        'unresolved': [],
        'copied_dictionary': {
            'path': os.path.join(base, 'classes.txt'),  # wrong dir!
            'size': 4,
            'sha256': 'b' * 64,
            'dict_owned': True,
        },
    }
    assert limg._ClassifyMoves.from_record(bad_dict) is None


def test_failed_wal_checkpoint_leaves_prior_wal_intact(tmp_path, monkeypatch):
    root = tmp_path / 'photos'
    a, b = _make_images(root, 'a.png', 'b.png')
    win = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        win.classify_current_image('good')
        settings_file = tmp_path / '.labelImgSettings.pkl'
        before = settings_file.read_bytes()
        monkeypatch.setattr(win.settings, 'save', lambda **_k: (_ for _ in ()).throw(OSError('disk full')))
        errors = []
        monkeypatch.setattr(win, 'error_message', lambda t, m: errors.append((t, m)))
        win.classify_current_image('good')
        assert settings_file.read_bytes() == before
        assert b.is_file()
        assert errors and 'journal' in errors[0][1].lower()
    finally:
        win._settings_reset_in_progress = True
        win.close()


# ---------------------------------------------------------------------------
# Regression tests for Codex L3 review findings (#1, #2, #4, #5, #6)
# ---------------------------------------------------------------------------

def test_startup_recovery_keeps_owned_dict_when_all_pairs_reverted(tmp_path, monkeypatch):
    root = tmp_path / 'photos'
    dest = root.with_name('photos_good')
    (src,) = _make_images(root, 'a.png')
    fp = _fp(src)
    dest.mkdir()
    dst = dest / 'a.png'
    dict_path = dest / 'classes.txt'
    dict_data = b'car\n'
    dict_path.write_bytes(dict_data)

    settings_file = tmp_path / '.labelImgSettings.pkl'
    settings_file.write_bytes(pickle.dumps({
        SETTING_CLASSIFY_HISTORY: [{
            'state': 'in_progress',
            'moves': [[str(dst), str(src)]],
            'target': 'good',
            'source_dir': str(root),
            'dest_dir': str(dest),
            'src_roots': {str(src): str(root)},
            'image_count': 1,
            'image_destinations': [str(dst)],
            'fingerprints': {str(dst): fp},
            'undo_attempted': [],
            'unresolved': [],
            'copied_dictionary': {
                'path': str(dict_path),
                'sha256': hashlib.sha256(dict_data).hexdigest(),
                'size': len(dict_data),
                'dict_owned': True,
            },
        }],
    }))

    win = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        assert len(win.classify_history) == 1
        entry = win.classify_history[0]
        assert entry.state == 'in_progress'
        assert list(entry) == []
        assert entry.copied_dictionary is not None
        assert entry.copied_dictionary['dict_owned'] is True
        assert dict_path.read_bytes() == dict_data
        assert any(
            'Kept copied dictionary' in n and 'startup recovery' in n
            for n in win._classify_startup_notices
        )
        # Blocked while owned dictionary still exists on disk.
        errors = []
        monkeypatch.setattr(win, 'error_message', lambda t, m: errors.append((t, m)))
        win.undo_classify()
        assert errors and 'Undo blocked' in errors[-1][0]
        assert len(win.classify_history) == 1

        # Once user removes the dictionary, Ctrl+Z clears the recovery entry cleanly.
        dict_path.unlink()
        win.undo_classify()
        assert not win.classify_history
    finally:
        win.dirty = False
        win.close()


def test_undo_with_only_sidecar_pair_does_not_insert_sidecar_into_image_list(tmp_path, open_session):
    root = tmp_path / 'photos'
    a, b = _make_images(root, 'a.png', 'b.png')
    xml = a.with_suffix('.xml')
    _voc_file(xml, a, 'car')
    session = open_session(root, root)
    win = session.window
    _select(win, a)
    win.classify_current_image('good')

    dest_xml = root.with_name('photos_good') / 'a.xml'
    dest_png = root.with_name('photos_good') / 'a.png'
    assert dest_xml.is_file() and dest_png.is_file()

    # Simulate history where only the sidecar pair remains to be undone.
    moves = win.classify_history[-1]
    moves[:] = [(str(dest_xml), str(xml))]
    win._persist_classify_history(win.classify_history)

    win.undo_classify()
    assert xml.is_file()
    assert str(xml) not in win.m_img_list
    assert win.file_path != str(xml)
    assert win.file_path == str(b)
    assert 'label file(s)' in win.statusBar().currentMessage()


@pytest.mark.parametrize('fmt', [FORMAT_PASCALVOC, FORMAT_YOLO, FORMAT_COCO])
def test_subpixel_box_crossing_int_boundary_rejected_all_formats(tmp_path, open_session, fmt):
    from libs.shape import Shape
    from PyQt5.QtCore import QPointF

    root = tmp_path / 'photos'
    (a,) = _make_images(root, 'a.png')
    session = open_session(root, root)
    win = session.window
    _select(win, a, fmt)

    shape = Shape(label='thin')
    for x, y in [(0.8, 10.0), (1.2, 10.0), (1.2, 20.0), (0.8, 20.0)]:
        shape.add_point(QPointF(x, y))
    shape.close()
    win.add_label(shape)
    win.canvas.load_shapes([shape])
    win.set_dirty()

    target = str(tmp_path / ('out.json' if fmt == FORMAT_COCO else ('out.txt' if fmt == FORMAT_YOLO else 'out.xml')))
    assert win.save_labels(target) is False
    assert session.errors and 'smaller than one pixel' in session.errors[-1][1]


@pytest.mark.parametrize('order', ['unverified-first', 'verified-first'])
def test_batch_classify_refuses_mixing_unverified_and_verified_yolo_labels(
    tmp_path, open_session, monkeypatch, order
):
    root = tmp_path / 'photos'
    a, b = _make_images(root, 's1/a.png', 's2/b.png')
    (root / 's1' / 'classes.txt').write_bytes(b'cat\n')
    (root / 's1' / 'a.txt').write_bytes(b'0 0.5 0.5 0.4 0.4\n')
    # s2/b.txt has no s2/classes.txt -> unverified non-empty YOLO label.
    (root / 's2' / 'b.txt').write_bytes(b'0 0.5 0.5 0.4 0.4\n')

    session = open_session(root, root)
    win = session.window
    monkeypatch.setattr(win, '_confirm_shared_sidecar_move', lambda *_a: True)
    selection = [b, a] if order == 'unverified-first' else [a, b]
    _select_rows(win, selection)
    win.classify_current_image('good')

    assert a.is_file() and b.is_file()
    assert not root.with_name('photos_good').exists()
    assert session.errors and 'Cannot mix unverified YOLO label(s)' in session.errors[-1][1]


def test_dict_write_error_with_failed_cleanup_retains_wal_ownership(tmp_path, monkeypatch):
    import builtins

    root = tmp_path / 'photos'
    (a,) = _make_images(root, 'a.png')
    (root / 'classes.txt').write_bytes(b'cat\n')
    (root / 'a.txt').write_bytes(b'0 0.5 0.5 0.4 0.4\n')

    win = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        dest_dict = root.with_name('photos_good') / 'classes.txt'
        real_open = builtins.open
        real_remove = os.remove
        errors = []
        monkeypatch.setattr(win, 'error_message', lambda t, m: errors.append((t, m)))

        class _FailingDictWriter:
            def __init__(self, real_fh):
                self._fh = real_fh

            def fileno(self):
                return self._fh.fileno()

            def write(self, _data):
                raise OSError('disk full during dict write')

            def flush(self):
                return self._fh.flush()

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return self._fh.__exit__(exc_type, exc, tb)

        def patched_open(path, mode='r', *args, **kwargs):
            if mode == 'xb' and os.path.normcase(os.path.abspath(str(path))) == os.path.normcase(os.path.abspath(str(dest_dict))):
                return _FailingDictWriter(real_open(path, mode, *args, **kwargs))
            return real_open(path, mode, *args, **kwargs)

        def patched_remove(path, *args, **kwargs):
            if os.path.normcase(os.path.abspath(str(path))) == os.path.normcase(os.path.abspath(str(dest_dict))):
                raise PermissionError('locked partial dict')
            return real_remove(path, *args, **kwargs)

        monkeypatch.setattr(builtins, 'open', patched_open)
        monkeypatch.setattr(os, 'remove', patched_remove)

        win.classify_current_image('good')

        assert a.is_file()
        assert len(win.classify_history) == 1
        entry = win.classify_history[0]
        assert entry.state == 'in_progress'
        assert entry.copied_dictionary is not None
        assert entry.copied_dictionary['dict_owned'] is True
        persisted = pickle.loads((tmp_path / '.labelImgSettings.pkl').read_bytes())
        assert persisted[SETTING_CLASSIFY_HISTORY][0]['copied_dictionary']['dict_owned'] is True
        assert errors and 'Classify halted' in errors[-1][0]
    finally:
        win._settings_reset_in_progress = True
        win.close()


# ---------------------------------------------------------------------------
# Regression tests for Codex L3 review round 2 (findings #1-#5)
# ---------------------------------------------------------------------------

def test_batch_classify_preserves_dirty_active_image_opened_outside_list(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    other_dir = tmp_path / 'external'
    a, b = _make_images(root, 'a.png', 'b.png')
    (ext_img,) = _make_images(other_dir, 'ext.png')
    _voc_file(ext_img.with_suffix('.xml'), ext_img, 'keep')

    session = open_session(root, root)
    win = session.window
    assert win.load_file(str(ext_img))
    _edit(session, ['keep'], 'unsaved_ext')

    # Simulate external active image outside the open directory's m_img_list.
    win.last_open_dir = str(root)
    win.default_save_dir = str(root)
    win.m_img_list = [str(a), str(b)]
    win.img_count = 2
    win.file_list_widget.clear()
    for p in win.m_img_list:
        win.file_list_widget.addItem(p)
    assert str(ext_img) not in win.m_img_list

    prompts = []
    _answer_prompt(monkeypatch, prompts, QMessageBox.Cancel)
    _select_rows(win, [a, b])
    win.classify_current_image('good')

    assert prompts == []
    assert win.file_path == str(ext_img)
    assert win.dirty
    assert _canvas_labels(win) == ['unsaved_ext']
    assert (root.with_name('photos_good') / 'a.png').is_file()
    assert (root.with_name('photos_good') / 'b.png').is_file()
    assert win.m_img_list == []


def test_partial_undo_retry_reloads_canvas_with_restored_sidecar(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    a, b = _make_images(root, 'a.png', 'b.png')
    xml = a.with_suffix('.xml')
    _voc_file(xml, a, 'car')

    session = open_session(root, root)
    win = session.window
    _select(win, a, FORMAT_PASCALVOC)
    win.classify_current_image('good')
    assert not a.exists() and not xml.exists()

    dest_xml = root.with_name('photos_good') / 'a.xml'
    real_move = limg._move_file_exclusive
    fail_once = {'active': True}

    def fail_xml_once(src, dst, expected_fp=None):
        if fail_once['active'] and Path(src) == dest_xml:
            fail_once['active'] = False
            raise OSError('temporary lock on xml')
        return real_move(src, dst, expected_fp=expected_fp)

    monkeypatch.setattr(limg, '_move_file_exclusive', fail_xml_once)
    win.undo_classify()
    assert a.is_file() and not xml.exists()
    assert str(a) in win.m_img_list
    assert win.file_path == str(a)
    assert _canvas_labels(win) == []

    # Retry undo: image is already listed, XML sidecar is now restored and canvas must reload.
    win.undo_classify()
    assert xml.is_file()
    assert win.file_path == str(a)
    assert _canvas_labels(win) == ['car']
    assert not win.classify_history


def test_undo_failed_initial_wal_checkpoint_preserves_in_progress_state(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    (a,) = _make_images(root, 'a.png')
    session = open_session(root, root)
    win = session.window
    win.classify_current_image('good')
    entry = win.classify_history[0]
    entry.state = 'in_progress'

    monkeypatch.setattr(win, '_persist_classify_history', lambda *_a, **_k: (_ for _ in ()).throw(OSError('disk full')))
    win.undo_classify()
    assert entry.state == 'in_progress'
    assert session.errors and 'undo journal' in session.errors[-1][1].lower()


def test_from_record_rejects_invalid_image_destinations():
    base = os.path.abspath(os.sep + 'tmp_src')
    dest = os.path.abspath(os.sep + 'tmp_dst')
    img_dst = os.path.join(dest, 'a.png')
    xml_dst = os.path.join(dest, 'a.xml')
    rec_base = {
        'state': 'committed',
        'moves': [[img_dst, os.path.join(base, 'a.png')], [xml_dst, os.path.join(base, 'a.xml')]],
        'target': 'good',
        'source_dir': base,
        'dest_dir': dest,
        'image_count': 1,
        'fingerprints': {
            img_dst: {'size': 1, 'sha256': 'a' * 64},
            xml_dst: {'size': 2, 'sha256': 'b' * 64},
        },
        'undo_attempted': [],
        'unresolved': [],
        'copied_dictionary': None,
    }
    assert limg._ClassifyMoves.from_record({**rec_base, 'image_destinations': [xml_dst]}) is None
    assert limg._ClassifyMoves.from_record({**rec_base, 'image_destinations': [os.path.join(dest, 'ghost.png')]}) is None
    assert limg._ClassifyMoves.from_record({**rec_base, 'image_destinations': [img_dst, img_dst]}) is None
    assert limg._ClassifyMoves.from_record({
        **rec_base,
        'moves': [[img_dst, os.path.join(base, 'a.xml')], [xml_dst, os.path.join(base, 'a.xml.bak')]],
        'image_destinations': [img_dst],
    }) is None
    assert limg._ClassifyMoves.from_record({
        **rec_base,
        'moves': [[img_dst, os.path.join(base, 'a.jpg')], [xml_dst, os.path.join(base, 'a.xml')]],
        'image_destinations': [img_dst],
    }) is None
    assert limg._ClassifyMoves.from_record({**rec_base, 'image_destinations': [], 'image_count': 1}) is None
    assert limg._ClassifyMoves.from_record({**rec_base, 'image_destinations': [img_dst], 'image_count': 2}) is None
    assert limg._ClassifyMoves.from_record({
        **rec_base,
        'moves': [[img_dst, os.path.join(base, 'a.xml')]],
        'image_destinations': [],
        'image_count': 0,
    }) is None
    assert limg._ClassifyMoves.from_record({
        **rec_base,
        'image_destinations': [img_dst],
        'undo_attempted': ['a.png'],
    }) is None
    assert limg._ClassifyMoves.from_record({
        **rec_base,
        'image_destinations': [img_dst],
        'undo_attempted': [os.path.join(dest, 'unknown.png')],
    }) is None
    assert limg._ClassifyMoves.from_record({**rec_base, 'image_destinations': [img_dst]}) is not None


def test_batch_classify_exclusive_create_collision_rolls_back_cleanly(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    first, a, b = _make_images(root, 'first.png', 'a.png', 'b.png')
    a_bytes = a.read_bytes()
    b_bytes = b.read_bytes()
    session = open_session(root, root)
    win = session.window

    # Earlier successful classification that must remain undoable.
    _select(win, first)
    win.classify_current_image('good')
    assert len(win.classify_history) == 1

    dest_b = root.with_name('photos_good') / 'b.png'
    real_move = limg._move_file_exclusive

    def inject_competing_dest(src, dst, expected_fp=None):
        if Path(src) == b:
            dest_b.write_bytes(b'competing-file')
            return real_move(src, dst, expected_fp=expected_fp)
        return real_move(src, dst, expected_fp=expected_fp)

    monkeypatch.setattr(limg, '_move_file_exclusive', inject_competing_dest)
    _select_rows(win, [a, b])
    win.classify_current_image('good')

    # Pair 1 rolled back cleanly, competing dest_b untouched, NO unresolved entry added.
    assert a.read_bytes() == a_bytes
    assert b.read_bytes() == b_bytes
    assert dest_b.read_bytes() == b'competing-file'
    assert not (root.with_name('photos_good') / 'a.png').exists()
    assert len(win.classify_history) == 1
    assert not win.classify_history[0].unresolved

    # Earlier classification remains cleanly undoable once moving off the refused image.
    monkeypatch.setattr(limg, '_move_file_exclusive', real_move)
    _select(win, a)
    win.undo_classify()
    assert first.is_file()
    assert not win.classify_history


# ---------------------------------------------------------------------------
# Regression tests for Codex L3 review round 3 (findings #1-#3)
# ---------------------------------------------------------------------------

def test_occupied_original_unresolved_clears_on_undo_and_restart(tmp_path, monkeypatch):
    root = tmp_path / 'photos'
    a, b = _make_images(root, 'a.png', 'b.png')
    a_bytes = a.read_bytes()
    a_fp = _fp(a)
    dest = root.with_name('photos_good')

    win1 = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        errors = []
        monkeypatch.setattr(win1, 'error_message', lambda t, m: errors.append((t, m)))
        real_move = limg._move_file_exclusive

        def occupy_a_then_fail_b(src, dst, expected_fp=None):
            if Path(src) == b:
                a.write_bytes(b'new-occupant')
                raise OSError('disk full on b')
            return real_move(src, dst, expected_fp=expected_fp)

        monkeypatch.setattr(limg, '_move_file_exclusive', occupy_a_then_fail_b)
        _select_rows(win1, [a, b])
        win1.classify_current_image('good')
        monkeypatch.setattr(limg, '_move_file_exclusive', real_move)

        assert len(win1.classify_history) == 1
        assert win1.classify_history[0].unresolved

        # Still blocked while occupant exists.
        win1.load_file(str(b))
        win1.undo_classify()
        assert errors and 'Undo blocked' in errors[-1][0]
        assert a.read_bytes() == b'new-occupant'

        # Once user removes occupant, Ctrl+Z recovers a.png and clears unresolved.
        a.unlink()
        win1.undo_classify()
        assert a.read_bytes() == a_bytes
        assert not win1.classify_history
    finally:
        win1._settings_reset_in_progress = True
        win1.close()

    # Restart path: persisted committed entry with occupied-original reason clears on load once src is gone.
    dest.mkdir(exist_ok=True)
    dst_a = dest / 'a.png'
    dst_a.write_bytes(a_bytes)
    a.unlink()
    settings_file = tmp_path / '.labelImgSettings.pkl'
    settings_file.write_bytes(pickle.dumps({
        SETTING_CLASSIFY_HISTORY: [{
            'state': 'committed',
            'moves': [[str(dst_a), str(a)]],
            'target': 'good',
            'source_dir': str(root),
            'dest_dir': str(dest),
            'src_roots': {str(a): str(root)},
            'image_count': 1,
            'image_destinations': [str(dst_a)],
            'fingerprints': {str(dst_a): a_fp},
            'undo_attempted': [],
            'unresolved': [{
                'dest': str(dst_a),
                'src': str(a),
                'reason': 'original path occupied while verified destination survives',
            }],
            'copied_dictionary': None,
        }],
    }))

    win2 = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        assert len(win2.classify_history) == 1
        assert not win2.classify_history[0].unresolved
        win2.undo_classify()
        assert a.read_bytes() == a_bytes
        assert not win2.classify_history
    finally:
        win2.dirty = False
        win2.close()


def test_undo_discard_keeps_dirty_when_wal_checkpoint_fails(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    a, b = _make_images(root, 'a.png', 'b.png')
    _voc_file(b.with_suffix('.xml'), b, 'keep')
    session = open_session(root, root)
    win = session.window
    _select(win, a)
    win.classify_current_image('good')
    assert win.file_path == str(b)
    _edit(session, ['keep'], 'unsaved_edit')
    assert win.dirty

    # User chooses Discard (No) in may_continue(), then WAL checkpoint fails.
    monkeypatch.setattr(QMessageBox, 'warning', lambda *_a, **_k: QMessageBox.No)
    monkeypatch.setattr(win, '_persist_classify_history', lambda *_a, **_k: (_ for _ in ()).throw(OSError('disk full')))
    win.undo_classify()

    assert win.dirty is True
    assert _canvas_labels(win) == ['unsaved_edit']
    assert session.errors and 'undo journal' in session.errors[-1][1].lower()


# ---------------------------------------------------------------------------
# Regression tests for Codex L3 review round 4 (findings #1-#2)
# ---------------------------------------------------------------------------

def test_eviction_blocker_records_actual_failing_pair_and_recovers(tmp_path, open_session):
    root = tmp_path / 'photos'
    dest = root.with_name('photos_good')
    a, b = _make_images(root, 'a.png', 'b.png')
    a_bytes = a.read_bytes()
    b_bytes = b.read_bytes()
    a_fp = _fp(a)
    b_fp = _fp(b)
    dest.mkdir()
    dst_a = dest / 'a.png'
    dst_b = dest / 'b.png'
    dst_a.write_bytes(a_bytes)
    dst_b.write_bytes(b_bytes)
    a.unlink()
    # Live conflict on pair b: both dst_b and b exist simultaneously.

    session = open_session(root, root)
    win = session.window
    entry = limg._ClassifyMoves(
        [(str(dst_a), str(a)), (str(dst_b), str(b))],
        state='committed',
        target='good',
        source_dir=str(root),
        dest_dir=str(dest),
        src_roots={str(a): str(root), str(b): str(root)},
        image_count=2,
        image_destinations=[str(dst_a), str(dst_b)],
        fingerprints={str(dst_a): a_fp, str(dst_b): b_fp},
    )
    cap = limg.MAX_PERSISTED_CLASSIFY_HISTORY
    padding = [
        limg._ClassifyMoves(
            [(str(dest / ('pad_%d.png' % i)), str(root / ('pad_%d.png' % i)))],
            state='in_progress',
            target='good',
            source_dir=str(root),
            dest_dir=str(dest),
            image_count=0,
            image_destinations=[],
        )
        for i in range(cap)
    ]
    trimmed, blocked = win._enforce_classify_history_limit([entry, *padding], incoming_protected=True)
    assert blocked is not None
    assert entry in trimmed
    assert len(entry.unresolved) == 1
    assert entry.unresolved[0]['dest'] == str(dst_b)
    assert entry.unresolved[0]['src'] == str(b)
    assert entry.unresolved[0]['reason'] == 'live validation failed before eviction'

    # Resolve duplicate source b -> re-check clears blocker and allows eviction.
    b.unlink()
    trimmed2, blocked2 = win._enforce_classify_history_limit([entry, *padding], incoming_protected=True)
    assert blocked2 is None
    assert entry not in trimmed2
    assert not entry.unresolved


def test_startup_reconciliation_deduplicates_and_clears_stale_collision(tmp_path, monkeypatch):
    root = tmp_path / 'photos'
    dest = root.with_name('photos_good')
    (src,) = _make_images(root, 'a.png')
    payload = src.read_bytes()
    fp = _fp(src)
    dest.mkdir()
    dst = dest / 'a.png'
    dst.write_bytes(payload)

    settings_file = tmp_path / '.labelImgSettings.pkl'
    settings_file.write_bytes(pickle.dumps({
        SETTING_CLASSIFY_HISTORY: [{
            'state': 'in_progress',
            'moves': [[str(dst), str(src)]],
            'target': 'good',
            'source_dir': str(root),
            'dest_dir': str(dest),
            'src_roots': {str(src): str(root)},
            'image_count': 1,
            'image_destinations': [str(dst)],
            'fingerprints': {str(dst): fp},
            'undo_attempted': [],
            'unresolved': [],
            'copied_dictionary': None,
        }],
    }))

    # Restart #1: creates exactly 1 unresolved collision item.
    win1 = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        assert len(win1.classify_history) == 1
        assert len(win1.classify_history[0].unresolved) == 1
    finally:
        win1._settings_reset_in_progress = True
        win1.close()

    # Restart #2: must NOT duplicate the unresolved item.
    win2 = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        assert len(win2.classify_history) == 1
        assert len(win2.classify_history[0].unresolved) == 1
    finally:
        win2._settings_reset_in_progress = True
        win2.close()

    # User removes destination copy keeping verified source -> Restart #3 clears cleanly.
    dst.unlink()
    win3 = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        assert not win3.classify_history
        assert src.read_bytes() == payload
    finally:
        win3.dirty = False
        win3.close()


# ---------------------------------------------------------------------------
# Regression tests for Codex L3 review round 5 (findings #1-#3)
# ---------------------------------------------------------------------------

def test_partial_dest_with_verified_src_clears_on_undo_and_restart(tmp_path, monkeypatch):
    root = tmp_path / 'photos'
    dest = root.with_name('photos_good')
    (src,) = _make_images(root, 'a.png')
    payload = src.read_bytes()
    fp = _fp(src)
    dest.mkdir()
    dst = dest / 'a.png'
    dst.write_bytes(b'partial')

    settings_file = tmp_path / '.labelImgSettings.pkl'
    settings_file.write_bytes(pickle.dumps({
        SETTING_CLASSIFY_HISTORY: [{
            'state': 'in_progress',
            'moves': [[str(dst), str(src)]],
            'target': 'good',
            'source_dir': str(root),
            'dest_dir': str(dest),
            'src_roots': {str(src): str(root)},
            'image_count': 1,
            'image_destinations': [str(dst)],
            'fingerprints': {str(dst): fp},
            'undo_attempted': [],
            'unresolved': [],
            'copied_dictionary': None,
        }],
    }))

    win1 = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        assert len(win1.classify_history) == 1
        assert len(win1.classify_history[0]) == 1
        assert len(win1.classify_history[0].unresolved) == 1
        # Delete partial dst -> immediate Ctrl+Z clears entry without restart.
        dst.unlink()
        win1.undo_classify()
        assert not win1.classify_history
        assert src.read_bytes() == payload
    finally:
        win1._settings_reset_in_progress = True
        win1.close()


def test_persisted_dict_identity_protects_replaced_classes_txt(tmp_path, monkeypatch):
    root = tmp_path / 'photos'
    (a,) = _make_images(root, 'a.png')
    dict_bytes = b'cat\n'
    (root / 'classes.txt').write_bytes(dict_bytes)
    (root / 'a.txt').write_bytes(b'0 0.5 0.5 0.4 0.4\n')

    win1 = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        win1.classify_current_image('good')
        dest_dict = root.with_name('photos_good') / 'classes.txt'
        assert dest_dict.is_file()
        assert win1.classify_history[0].copied_dictionary.get('_identity')
    finally:
        win1._settings_reset_in_progress = True
        win1.close()

    # Replace classes.txt with identical bytes via new inode (os.replace from sibling).
    repl = dest_dict.with_name('classes.replacement')
    repl.write_bytes(dict_bytes)
    os.replace(repl, dest_dict)

    win2 = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        win2.undo_classify()
        assert a.is_file()
        assert dest_dict.read_bytes() == dict_bytes
    finally:
        win2.dirty = False
        win2.close()


def test_partial_batch_halt_reloads_discarded_still_present_active_image(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    a, b = _make_images(root, 'a.png', 'b.png')
    _voc_file(b.with_suffix('.xml'), b, 'keep')
    session = open_session(root, root)
    win = session.window
    _select(win, b, FORMAT_PASCALVOC)
    _edit(session, ['keep'], 'unsaved_discard')

    _answer_prompt(monkeypatch, [], QMessageBox.No)  # Discard unsaved edits on b.png.
    real_move = limg._move_file_exclusive

    def halt_on_b(src, dst, expected_fp=None):
        if Path(src) == b:
            raise limg._MoveHaltError('halt on b')
        return real_move(src, dst, expected_fp=expected_fp)

    monkeypatch.setattr(limg, '_move_file_exclusive', halt_on_b)
    _select_rows(win, [a, b])
    win.classify_current_image('good')

    assert str(a) not in win.m_img_list
    assert win.file_path == str(b)
    assert not win.dirty
    assert _canvas_labels(win) == ['keep']


# ---------------------------------------------------------------------------
# Regression tests for Codex L3 review round 6 (findings #1-#3)
# ---------------------------------------------------------------------------

def test_batch_classify_refuses_dict_install_when_dest_has_orphan_yolo_label(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    dest = root.with_name('photos_good')
    dest.mkdir()
    (dest / 'orphan.txt').write_bytes(b'0 0.5 0.5 0.2 0.2\n')
    (a,) = _make_images(root, 'a.png')
    (root / 'classes.txt').write_bytes(b'cat\n')
    (root / 'a.txt').write_bytes(b'0 0.5 0.5 0.4 0.4\n')
    session = open_session(root, root)
    win = session.window
    monkeypatch.setattr(win, '_confirm_shared_sidecar_move', lambda *_a: True)
    _select(win, a)
    win.classify_current_image('good')
    assert a.is_file()
    assert not (dest / 'classes.txt').exists()
    assert session.errors and 'may already use class indices' in session.errors[-1][1]


def test_live_in_progress_undo_without_restart(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    a, b = _make_images(root, 'a.png', 'b.png')
    session = open_session(root, root)
    win = session.window
    real_move = limg._move_file_exclusive

    def halt_on_b(src, dst, expected_fp=None):
        if Path(src) == b:
            raise limg._MoveHaltError('halt on b')
        return real_move(src, dst, expected_fp=expected_fp)

    monkeypatch.setattr(limg, '_move_file_exclusive', halt_on_b)
    _select_rows(win, [a, b])
    win.classify_current_image('good')
    monkeypatch.setattr(limg, '_move_file_exclusive', real_move)
    assert win.classify_history[0].state == 'in_progress'

    win.load_file(str(b))
    win.undo_classify()
    assert a.is_file() and b.is_file()
    assert not win.classify_history


def test_undo_failed_per_pair_checkpoint_discards_undo_attempted(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    (a,) = _make_images(root, 'a.png')
    session = open_session(root, root)
    win = session.window
    win.classify_current_image('good')
    moves = win.classify_history[0]
    dst_a = moves[0][0]
    calls = {'n': 0}

    def fail_second(_hist=None):
        calls['n'] += 1
        if calls['n'] >= 2:
            raise OSError('disk full')

    monkeypatch.setattr(win, '_persist_classify_history', fail_second)
    win.undo_classify()
    assert dst_a not in moves.undo_attempted


# ---------------------------------------------------------------------------
# Regression tests for Codex L3 review round 7 (findings #1-#2)
# ---------------------------------------------------------------------------

def test_failed_rollback_partial_dest_clears_after_removal(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    a, b = _make_images(root, 'a.png', 'b.png')
    a_bytes = a.read_bytes()
    session = open_session(root, root)
    win = session.window
    dest_a = root.with_name('photos_good') / 'a.png'
    real_move = limg._move_file_exclusive

    def partial_a_then_fail_b(src, dst, expected_fp=None):
        if Path(src) == b:
            a.write_bytes(a_bytes)
            dest_a.write_bytes(b'partial')
            raise OSError('disk full on b')
        return real_move(src, dst, expected_fp=expected_fp)

    monkeypatch.setattr(limg, '_move_file_exclusive', partial_a_then_fail_b)
    _select_rows(win, [a, b])
    win.classify_current_image('good')
    monkeypatch.setattr(limg, '_move_file_exclusive', real_move)
    assert win.classify_history[0].state == 'in_progress'
    assert any(dst == str(dest_a) for dst, _src in win.classify_history[0])

    # Remove partial destination -> immediate Ctrl+Z clears entry cleanly.
    dest_a.unlink()
    win.load_file(str(b))
    win.undo_classify()
    assert not win.classify_history
    assert a.read_bytes() == a_bytes
    assert str(a) in win.m_img_list
    assert 'Remaining: 2' in win.triage_stats_label.text()


def test_move_file_exclusive_refuses_to_delete_replaced_dest(tmp_path, monkeypatch):
    src = tmp_path / 'src.bin'
    dst = tmp_path / 'dst.bin'
    repl = tmp_path / 'repl.bin'
    src.write_bytes(b'orig')
    repl.write_bytes(b'competing')
    real_unlink = os.unlink

    def replace_then_fail_unlink(path):
        if os.path.normcase(os.path.abspath(str(path))) == os.path.normcase(os.path.abspath(str(src))):
            os.replace(repl, dst)
            raise OSError('unlink failed')
        return real_unlink(path)

    monkeypatch.setattr(os, 'unlink', replace_then_fail_unlink)
    with pytest.raises(limg._MoveHaltError):
        limg._move_file_exclusive(str(src), str(dst))
    assert dst.read_bytes() == b'competing'
    assert src.read_bytes() == b'orig'


# ---------------------------------------------------------------------------
# Regression tests for Codex L3 review round 8 (findings #1-#3)
# ---------------------------------------------------------------------------

def test_missing_dest_restored_later_clears_unresolved_and_undoes(tmp_path, monkeypatch):
    root = tmp_path / 'photos'
    dest = root.with_name('photos_good')
    (src,) = _make_images(root, 'a.png')
    payload = src.read_bytes()
    fp = _fp(src)
    src.unlink()
    dest.mkdir()
    dst = dest / 'a.png'

    settings_file = tmp_path / '.labelImgSettings.pkl'
    settings_file.write_bytes(pickle.dumps({
        SETTING_CLASSIFY_HISTORY: [{
            'state': 'in_progress',
            'moves': [[str(dst), str(src)]],
            'target': 'good',
            'source_dir': str(root),
            'dest_dir': str(dest),
            'src_roots': {str(src): str(root)},
            'image_count': 1,
            'image_destinations': [str(dst)],
            'fingerprints': {str(dst): fp},
            'undo_attempted': [],
            'unresolved': [],
            'copied_dictionary': None,
        }],
    }))

    win = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        assert len(win.classify_history) == 1
        assert len(win.classify_history[0]) == 1
        assert win.classify_history[0].unresolved
        # Restore missing destination with verified bytes -> immediate undo succeeds.
        dst.write_bytes(payload)
        win.undo_classify()
        assert src.read_bytes() == payload
        assert not win.classify_history
    finally:
        win.dirty = False
        win.close()


def test_move_file_exclusive_halts_before_unlink_when_dest_replaced(tmp_path, monkeypatch):
    src = tmp_path / 'src.bin'
    dst = tmp_path / 'dst.bin'
    repl = tmp_path / 'repl.bin'
    src.write_bytes(b'orig')
    repl.write_bytes(b'competing')
    real_link = os.link

    def link_then_replace_dst(s, d):
        real_link(s, d)
        os.replace(repl, d)

    monkeypatch.setattr(os, 'link', link_then_replace_dst)
    with pytest.raises(limg._MoveHaltError):
        limg._move_file_exclusive(str(src), str(dst))
    assert src.read_bytes() == b'orig'
    assert dst.read_bytes() == b'competing'


def test_dict_write_file_exists_error_after_create_keeps_wal_ownership(tmp_path, monkeypatch):
    import builtins

    root = tmp_path / 'photos'
    (a,) = _make_images(root, 'a.png')
    (root / 'classes.txt').write_bytes(b'cat\n')
    (root / 'a.txt').write_bytes(b'0 0.5 0.5 0.4 0.4\n')

    win = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        dest_dict = root.with_name('photos_good') / 'classes.txt'
        real_open = builtins.open
        real_remove = os.remove
        monkeypatch.setattr(win, 'error_message', lambda *_a: None)

        class _FileExistsOnWrite:
            def __init__(self, real_fh):
                self._fh = real_fh

            def fileno(self):
                return self._fh.fileno()

            def write(self, _data):
                raise FileExistsError('post-create error')

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return self._fh.__exit__(exc_type, exc, tb)

        def patched_open(path, mode='r', *args, **kwargs):
            if mode == 'xb' and os.path.normcase(os.path.abspath(str(path))) == os.path.normcase(os.path.abspath(str(dest_dict))):
                return _FileExistsOnWrite(real_open(path, mode, *args, **kwargs))
            return real_open(path, mode, *args, **kwargs)

        def patched_remove(path, *args, **kwargs):
            if os.path.normcase(os.path.abspath(str(path))) == os.path.normcase(os.path.abspath(str(dest_dict))):
                raise PermissionError('locked')
            return real_remove(path, *args, **kwargs)

        monkeypatch.setattr(builtins, 'open', patched_open)
        monkeypatch.setattr(os, 'remove', patched_remove)
        win.classify_current_image('good')

        assert a.is_file()
        assert len(win.classify_history) == 1
        assert win.classify_history[0].state == 'in_progress'
        assert win.classify_history[0].copied_dictionary['dict_owned'] is True
    finally:
        win._settings_reset_in_progress = True
        win.close()




# ---------------------------------------------------------------------------
# Regression tests for Codex L3 review round 9 (findings #1-#3)
# ---------------------------------------------------------------------------

def test_failed_rollback_absent_src_missing_dst_recovers_when_restored(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    a, b = _make_images(root, 'a.png', 'b.png')
    a_bytes = a.read_bytes()
    session = open_session(root, root)
    win = session.window
    dest_a = root.with_name('photos_good') / 'a.png'
    real_move = limg._move_file_exclusive

    def disappear_a_then_fail_b(src, dst, expected_fp=None):
        if Path(src) == b:
            dest_a.unlink()
            raise OSError('disk full on b')
        return real_move(src, dst, expected_fp=expected_fp)

    monkeypatch.setattr(limg, '_move_file_exclusive', disappear_a_then_fail_b)
    _select_rows(win, [a, b])
    win.classify_current_image('good')
    monkeypatch.setattr(limg, '_move_file_exclusive', real_move)
    assert len(win.classify_history) == 1
    assert any(dst == str(dest_a) for dst, _src in win.classify_history[0])

    # Restore missing destination -> Ctrl+Z recovers a.png cleanly.
    dest_a.write_bytes(a_bytes)
    win.load_file(str(b))
    win.undo_classify()
    assert a.read_bytes() == a_bytes
    assert not win.classify_history


def test_dict_write_error_refuses_to_delete_replaced_dict(tmp_path, monkeypatch):
    import builtins

    root = tmp_path / 'photos'
    (a,) = _make_images(root, 'a.png')
    (root / 'classes.txt').write_bytes(b'cat\n')
    (root / 'a.txt').write_bytes(b'0 0.5 0.5 0.4 0.4\n')

    win = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        dest_dict = root.with_name('photos_good') / 'classes.txt'
        repl = root.with_name('photos_good') / 'classes.repl'
        real_open = builtins.open
        monkeypatch.setattr(win, 'error_message', lambda *_a: None)

        class _ReplaceOnWrite:
            def __init__(self, real_fh):
                self._fh = real_fh

            def fileno(self):
                return self._fh.fileno()

            def write(self, _data):
                repl.write_bytes(b'competing\n')
                self._fh.close()
                os.replace(repl, dest_dict)
                raise OSError('write failed after replace')

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                try:
                    return self._fh.__exit__(exc_type, exc, tb)
                except ValueError:
                    return False

        def patched_open(path, mode='r', *args, **kwargs):
            if mode == 'xb' and os.path.normcase(os.path.abspath(str(path))) == os.path.normcase(os.path.abspath(str(dest_dict))):
                return _ReplaceOnWrite(real_open(path, mode, *args, **kwargs))
            return real_open(path, mode, *args, **kwargs)

        monkeypatch.setattr(builtins, 'open', patched_open)
        win.classify_current_image('good')

        assert a.is_file()
        assert dest_dict.read_bytes() == b'competing\n'
        assert len(win.classify_history) == 1
        assert win.classify_history[0].state == 'in_progress'
        assert win.classify_history[0].copied_dictionary['dict_owned'] is True
    finally:
        win._settings_reset_in_progress = True
        win.close()




def test_move_file_exclusive_halts_before_unlink_when_src_replaced(tmp_path, monkeypatch):
    src = tmp_path / 'src.bin'
    dst = tmp_path / 'dst.bin'
    repl = tmp_path / 'repl.bin'
    src.write_bytes(b'orig')
    repl.write_bytes(b'new-src')
    real_link = os.link

    def link_then_replace_src(s, d):
        real_link(s, d)
        os.replace(repl, s)

    monkeypatch.setattr(os, 'link', link_then_replace_src)
    with pytest.raises(limg._MoveHaltError):
        limg._move_file_exclusive(str(src), str(dst))
    assert src.read_bytes() == b'new-src'
    assert dst.read_bytes() == b'orig'


# ---------------------------------------------------------------------------
# Regression tests for Codex L3 review round 10 (findings #1-#2)
# ---------------------------------------------------------------------------

def test_failed_rollback_both_missing_clears_when_src_restored(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    a, b = _make_images(root, 'a.png', 'b.png')
    a_bytes = a.read_bytes()
    session = open_session(root, root)
    win = session.window
    dest_a = root.with_name('photos_good') / 'a.png'
    real_move = limg._move_file_exclusive

    def drop_a_then_fail_b(src, dst, expected_fp=None):
        if Path(src) == b:
            dest_a.unlink()
            raise OSError('disk full on b')
        return real_move(src, dst, expected_fp=expected_fp)

    monkeypatch.setattr(limg, '_move_file_exclusive', drop_a_then_fail_b)
    _select_rows(win, [a, b])
    win.classify_current_image('good')
    monkeypatch.setattr(limg, '_move_file_exclusive', real_move)
    assert win.classify_history[0].state == 'in_progress'

    # Restore verified file at original path (src) -> Ctrl+Z clears entry cleanly.
    a.write_bytes(a_bytes)
    win.load_file(str(b))
    win.undo_classify()
    assert not win.classify_history
    assert a.read_bytes() == a_bytes
    assert str(a) in win.m_img_list
    assert 'Remaining: 2' in win.triage_stats_label.text()


def test_partial_undo_retry_keeps_other_active_image_open(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    a, b = _make_images(root, 'a.png', 'b.png')
    xml = a.with_suffix('.xml')
    _voc_file(xml, a, 'car')
    session = open_session(root, root)
    win = session.window
    _select(win, a, FORMAT_PASCALVOC)
    win.classify_current_image('good')

    dest_xml = root.with_name('photos_good') / 'a.xml'
    real_move = limg._move_file_exclusive
    fail_once = {'active': True}

    def fail_xml_once(src, dst, expected_fp=None):
        if fail_once['active'] and Path(src) == dest_xml:
            fail_once['active'] = False
            raise OSError('temporary lock on xml')
        return real_move(src, dst, expected_fp=expected_fp)

    monkeypatch.setattr(limg, '_move_file_exclusive', fail_xml_once)
    win.undo_classify()
    assert a.is_file() and not xml.exists()

    # Navigate to b.png before retrying undo for a.xml -> must stay on b.png.
    _select(win, b)
    win.undo_classify()
    assert xml.is_file()
    assert win.file_path == str(b)
    assert not win.classify_history


# ---------------------------------------------------------------------------
# Regression tests for Codex L3 review round 11 (findings #2-#3)
# ---------------------------------------------------------------------------

def test_move_file_exclusive_copy_detects_in_place_src_edit(tmp_path, monkeypatch):
    import errno as errno_mod
    src = tmp_path / 'src.bin'
    dst = tmp_path / 'dst.bin'
    src.write_bytes(b'orig')
    real_fsync = os.fsync

    def exdev_link(_s, _d):
        raise OSError(errno_mod.EXDEV, 'cross-device link')

    def mutate_src_on_fsync(fd):
        real_fsync(fd)
        src.write_bytes(b'newer-edit')

    monkeypatch.setattr(os, 'link', exdev_link)
    monkeypatch.setattr(os, 'fsync', mutate_src_on_fsync)
    with pytest.raises(limg._MoveHaltError):
        limg._move_file_exclusive(str(src), str(dst))
    assert src.read_bytes() == b'newer-edit'
    assert dst.read_bytes() == b'orig'


def test_clean_abort_at_history_cap_restores_evicted_entry(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    dest = root.with_name('photos_good')
    dest.mkdir()
    (a,) = _make_images(root, 'a.png')
    session = open_session(root, root)
    win = session.window
    cap = limg.MAX_PERSISTED_CLASSIFY_HISTORY
    entries = []
    for i in range(cap):
        s = root / ('p_%d.png' % i)
        d = dest / ('p_%d.png' % i)
        payload = ('payload-%d' % i).encode('ascii')
        d.write_bytes(payload)
        entries.append(limg._ClassifyMoves(
            [(str(d), str(s))],
            state='committed',
            target='good',
            source_dir=str(root),
            dest_dir=str(dest),
            src_roots={str(s): str(root)},
            image_count=1,
            image_destinations=[str(d)],
            fingerprints={str(d): {'size': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}},
        ))
    win.classify_history = list(entries)
    oldest = entries[0]

    monkeypatch.setattr(limg, '_move_file_exclusive', lambda *_a, **_k: (_ for _ in ()).throw(OSError('boom')))
    _select(win, a)
    win.classify_current_image('good')

    assert len(win.classify_history) == cap
    assert win.classify_history[0] is oldest
    assert a.is_file()


# ---------------------------------------------------------------------------
# Regression tests for Codex L3 review round 12 (findings #1-#2)
# ---------------------------------------------------------------------------

def test_undo_from_destination_folder_removes_moved_out_image(tmp_path, open_session):
    root = tmp_path / 'photos'
    dest = root.with_name('photos_good')
    (a,) = _make_images(root, 'a.png')
    session = open_session(root, root)
    win = session.window
    _select(win, a)
    win.classify_current_image('good')
    dest_a = dest / 'a.png'
    assert dest_a.is_file()

    # Open the classified destination folder and press Ctrl+Z.
    win.last_open_dir = str(dest)
    win.default_save_dir = str(dest)
    win.import_dir_images(str(dest), already_confirmed=True)
    assert win.m_img_list == [str(dest_a)]
    assert win.file_path == str(dest_a)

    win.undo_classify()
    assert a.is_file() and not dest_a.exists()
    assert str(dest_a) not in win.m_img_list
    assert win.file_path is None
    assert not win.classify_history


def test_batch_undo_same_stem_different_subdir_keeps_dirty_active_image(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    s1_frame, s2_frame, s2_other = _make_images(root, 's1/frame.png', 's2/frame.png', 's2/other.png')
    _voc_file(s1_frame.with_suffix('.xml'), s1_frame, 'keep')
    session = open_session(root, root)
    win = session.window
    _select(win, s1_frame)
    _edit(session, ['keep'], 'unsaved_s1')

    prompts = []
    _answer_prompt(monkeypatch, prompts, QMessageBox.Cancel)
    _select_rows(win, [s2_frame, s2_other])
    win.classify_current_image('good')
    assert prompts == []
    assert win.file_path == str(s1_frame) and win.dirty and _canvas_labels(win) == ['unsaved_s1']

    win.undo_classify()
    assert prompts == []
    assert win.file_path == str(s1_frame) and win.dirty and _canvas_labels(win) == ['unsaved_s1']
    assert s2_frame.is_file() and s2_other.is_file()
    assert not win.classify_history


# ---------------------------------------------------------------------------
# Regression tests for Codex L3 review round 13 (findings #1-#3)
# ---------------------------------------------------------------------------

def test_move_file_exclusive_hardlink_detects_replacement_before_lstat(tmp_path, monkeypatch):
    src = tmp_path / 'src.bin'
    dst = tmp_path / 'dst.bin'
    repl = tmp_path / 'repl.bin'
    orig_bytes = b'orig'
    src.write_bytes(orig_bytes)
    orig_fp = {'size': len(orig_bytes), 'sha256': hashlib.sha256(orig_bytes).hexdigest()}
    repl.write_bytes(b'replaced-before-link')
    real_link = os.link

    def swap_before_link(s, d):
        os.replace(repl, s)
        return real_link(s, d)

    monkeypatch.setattr(os, 'link', swap_before_link)
    with pytest.raises(limg._MoveHaltError):
        limg._move_file_exclusive(str(src), str(dst), expected_fp=orig_fp)
    assert src.read_bytes() == b'replaced-before-link'


def test_undo_failed_rollback_does_not_decrement_earlier_triage_count(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    first, a, b = _make_images(root, 'first.png', 'a.png', 'b.png')
    a_bytes = a.read_bytes()
    session = open_session(root, root)
    win = session.window
    _select(win, first)
    win.classify_current_image('good')
    assert 'good: 1' in win.triage_stats_label.text()

    real_move = limg._move_file_exclusive

    def occupy_a_then_fail_b(src, dst, expected_fp=None):
        if Path(src) == b:
            a.write_bytes(b'occupant')
            raise OSError('disk full on b')
        return real_move(src, dst, expected_fp=expected_fp)

    monkeypatch.setattr(limg, '_move_file_exclusive', occupy_a_then_fail_b)
    _select(win, a)
    _select_rows(win, [a, b])
    win.classify_current_image('good')
    monkeypatch.setattr(limg, '_move_file_exclusive', real_move)

    a.unlink()
    win.load_file(str(b))
    win.undo_classify()
    assert a.read_bytes() == a_bytes
    assert 'good: 1' in win.triage_stats_label.text()


def test_reconciled_batch_preserves_excluded_dirty_active_image_on_undo(tmp_path, monkeypatch):
    root = tmp_path / 'photos'
    dest = root.with_name('photos_good')
    a, b, c = _make_images(root, 'a.png', 'b.png', 'c.png')
    _voc_file(a.with_suffix('.xml'), a, 'keep')
    b_bytes = b.read_bytes()
    b_fp = _fp(b)
    c_fp = _fp(c)
    dest.mkdir()
    dst_b = dest / 'b.png'
    dst_c = dest / 'c.png'
    dst_b.write_bytes(b_bytes)
    b.unlink()
    # c.png was already restored before restart; b.png still remains.

    settings_file = tmp_path / '.labelImgSettings.pkl'
    settings_file.write_bytes(pickle.dumps({
        SETTING_CLASSIFY_HISTORY: [{
            'state': 'in_progress',
            'is_batch': True,
            'moves': [[str(dst_b), str(b)], [str(dst_c), str(c)]],
            'target': 'good',
            'source_dir': str(root),
            'dest_dir': str(dest),
            'src_roots': {str(b): str(root), str(c): str(root)},
            'image_count': 2,
            'image_destinations': [str(dst_b), str(dst_c)],
            'fingerprints': {str(dst_b): b_fp, str(dst_c): c_fp},
            'undo_attempted': [],
            'unresolved': [],
            'copied_dictionary': None,
        }],
    }))

    win = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        assert len(win.classify_history) == 1
        assert win.classify_history[0].is_batch is True
        assert win.classify_history[0].image_count == 1

        win.load_file(str(a))
        from libs.shape import Shape
        from PyQt5.QtCore import QPointF
        s = Shape(label='dirty_a')
        for x, y in ((4, 4), (12, 4), (12, 12), (4, 12)):
            s.add_point(QPointF(x, y))
        s.close()
        win.add_label(s)
        win.canvas.load_shapes([s])
        win.set_dirty()

        prompts = []
        _answer_prompt(monkeypatch, prompts, QMessageBox.Cancel)
        win.undo_classify()
        assert prompts == []
        assert win.file_path == str(a) and win.dirty
        assert _canvas_labels(win) == ['dirty_a']
        assert b.read_bytes() == b_bytes
        assert not win.classify_history
    finally:
        win._settings_reset_in_progress = True
        win.close()


# ---------------------------------------------------------------------------
# Regression tests for Codex L3 review round 15 (findings #1-#3)
# ---------------------------------------------------------------------------

def test_move_file_exclusive_preserves_dst_when_src_vanishes_on_unlink(tmp_path, monkeypatch):
    src = tmp_path / 'src.bin'
    dst = tmp_path / 'dst.bin'
    src.write_bytes(b'only-copy')
    real_unlink = os.unlink

    def vanish_src_before_unlink(path):
        if os.path.normcase(os.path.abspath(str(path))) == os.path.normcase(os.path.abspath(str(src))):
            real_unlink(path)
            raise FileNotFoundError('src vanished')
        return real_unlink(path)

    monkeypatch.setattr(os, 'unlink', vanish_src_before_unlink)
    with pytest.raises(limg._MoveHaltError):
        limg._move_file_exclusive(str(src), str(dst))
    assert dst.read_bytes() == b'only-copy'


def test_from_record_canonicalizes_case_and_undo_updates_list(tmp_path, monkeypatch):
    root = tmp_path / 'photos'
    dest = root.with_name('photos_good')
    (a,) = _make_images(root, 'a.png')
    a_bytes = a.read_bytes()
    a_fp = _fp(a)
    dest.mkdir()
    dst_a = dest / 'a.png'
    dst_a.write_bytes(a_bytes)
    a.unlink()

    base_rec = {
        'state': 'committed',
        'moves': [[str(dst_a), str(a)]],
        'target': 'good',
        'source_dir': str(root),
        'dest_dir': str(dest),
        'src_roots': {str(a): str(root)},
        'image_count': 1,
        'fingerprints': {str(dst_a): a_fp},
        'undo_attempted': [],
        'unresolved': [],
        'copied_dictionary': None,
    }
    dot_dst = os.path.join(str(dest), '.', 'a.png')
    entry = limg._ClassifyMoves.from_record({**base_rec, 'image_destinations': [dot_dst]})
    assert entry is not None
    assert entry.image_destinations == [str(dst_a)]

    alt_case_dst = str(dst_a).upper()
    case_entry = limg._ClassifyMoves.from_record({**base_rec, 'image_destinations': [alt_case_dst]})
    if os.path.normcase(alt_case_dst) == os.path.normcase(str(dst_a)):
        assert case_entry is not None
        assert case_entry.image_destinations == [str(dst_a)]
    else:
        assert case_entry is None

    win = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        win.classify_history = [entry]
        win.undo_classify()
        assert a.read_bytes() == a_bytes
        assert str(a) in win.m_img_list
        assert not win.classify_history
    finally:
        win._settings_reset_in_progress = True
        win.close()


def test_undoing_last_pair_with_owned_dict_transitions_to_in_progress(tmp_path, monkeypatch):
    root = tmp_path / 'photos'
    dest = root.with_name('photos_good')
    (a,) = _make_images(root, 'a.png')
    a_bytes = a.read_bytes()
    a_fp = _fp(a)
    dest.mkdir()
    dst_a = dest / 'a.png'
    dst_a.write_bytes(a_bytes)
    dict_path = dest / 'classes.txt'
    dict_data = b'cat\n'
    dict_path.write_bytes(dict_data)
    st = os.lstat(dict_path)

    settings_file = tmp_path / '.labelImgSettings.pkl'
    settings_file.write_bytes(pickle.dumps({
        SETTING_CLASSIFY_HISTORY: [{
            'state': 'undoing',
            'moves': [[str(dst_a), str(a)]],
            'target': 'good',
            'source_dir': str(root),
            'dest_dir': str(dest),
            'src_roots': {str(a): str(root)},
            'image_count': 1,
            'image_destinations': [str(dst_a)],
            'fingerprints': {str(dst_a): a_fp},
            'undo_attempted': [str(dst_a)],
            'unresolved': [{
                'dest': str(dst_a),
                'src': str(a),
                'reason': 'both source and destination exist (non-destructive retention)',
            }],
            'copied_dictionary': {
                'path': str(dict_path),
                'sha256': hashlib.sha256(dict_data).hexdigest(),
                'size': len(dict_data),
                'dict_owned': True,
                'identity': [int(st.st_dev), int(st.st_ino)],
            },
        }],
    }))

    win = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        errors = []
        monkeypatch.setattr(win, 'error_message', lambda t, m: errors.append((t, m)))
        dst_a.unlink()
        win.undo_classify()
        assert errors and 'Undo blocked' in errors[-1][0]
        assert str(a) in win.m_img_list
        assert len(win.classify_history) == 1
        assert win.classify_history[0].state == 'in_progress'
        persisted = pickle.loads(settings_file.read_bytes())
        assert limg._ClassifyMoves.from_record(persisted[SETTING_CLASSIFY_HISTORY][0]) is not None
    finally:
        win._settings_reset_in_progress = True
        win.close()


def test_clean_rollback_with_locked_owned_dict_retains_wal_ownership(tmp_path, monkeypatch):
    root = tmp_path / 'photos'
    (a,) = _make_images(root, 'a.png')
    (root / 'classes.txt').write_bytes(b'cat\n')
    (root / 'a.txt').write_bytes(b'0 0.5 0.5 0.4 0.4\n')

    win = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        dest_dict = root.with_name('photos_good') / 'classes.txt'
        real_remove = os.remove
        monkeypatch.setattr(limg, '_move_file_exclusive', lambda *_a, **_k: (_ for _ in ()).throw(OSError('boom')))

        def lock_dict_remove(path, *args, **kwargs):
            if os.path.normcase(os.path.abspath(str(path))) == os.path.normcase(os.path.abspath(str(dest_dict))):
                raise PermissionError('locked dict')
            return real_remove(path, *args, **kwargs)

        monkeypatch.setattr(os, 'remove', lock_dict_remove)
        win.classify_current_image('good')

        assert a.is_file()
        assert dest_dict.is_file()
        assert len(win.classify_history) == 1
        entry = win.classify_history[0]
        assert entry.state == 'in_progress'
        assert list(entry) == []
        assert entry.copied_dictionary['dict_owned'] is True
    finally:
        win._settings_reset_in_progress = True
        win.close()


# ---------------------------------------------------------------------------
# Regression tests for Codex L3 review round 17 (findings #1-#2)
# ---------------------------------------------------------------------------

def test_move_file_exclusive_copy_preserves_competing_dst_edit_after_fsync(tmp_path, monkeypatch):
    import errno as errno_mod
    src = tmp_path / 'src.bin'
    dst = tmp_path / 'dst.bin'
    src.write_bytes(b'orig')
    real_fsync = os.fsync

    def exdev_link(_s, _d):
        raise OSError(errno_mod.EXDEV, 'cross-device link')

    def edit_dst_on_fsync(fd):
        real_fsync(fd)
        dst.write_bytes(b'competing-dst')

    monkeypatch.setattr(os, 'link', exdev_link)
    monkeypatch.setattr(os, 'fsync', edit_dst_on_fsync)
    with pytest.raises(limg._MoveHaltError):
        limg._move_file_exclusive(str(src), str(dst))
    assert src.read_bytes() == b'orig'
    assert dst.read_bytes() == b'competing-dst'


def test_insert_images_deduplicates_normalized_paths(tmp_path, open_session):
    root = tmp_path / 'photos'
    (a,) = _make_images(root, 'a.png')
    win = open_session(root, root).window
    assert win.m_img_list == [str(a)]

    candidates = [os.path.join(str(root), '.', 'a.png')]
    if os.path.normcase('A') == os.path.normcase('a'):
        candidates.append(str(a).upper())
    win._insert_images_into_list(candidates, preserve_current=True)
    assert len(win.m_img_list) == 1
    assert win.file_list_widget.count() == 1


# ---------------------------------------------------------------------------
# Regression tests for Codex L3 review round 18 (findings #1-#2)
# ---------------------------------------------------------------------------

def test_move_file_exclusive_copy_cleanup_preserves_dst_edited_on_unlink_fail(tmp_path, monkeypatch):
    import errno as errno_mod
    src = tmp_path / 'src.bin'
    dst = tmp_path / 'dst.bin'
    src.write_bytes(b'orig')
    real_unlink = os.unlink

    def exdev_link(_s, _d):
        raise OSError(errno_mod.EXDEV, 'cross-device link')

    def edit_dst_then_fail_unlink(path):
        if os.path.normcase(os.path.abspath(str(path))) == os.path.normcase(os.path.abspath(str(src))):
            dst.write_bytes(b'competing-edit')
            raise OSError('unlink failed')
        return real_unlink(path)

    monkeypatch.setattr(os, 'link', exdev_link)
    monkeypatch.setattr(os, 'unlink', edit_dst_then_fail_unlink)
    with pytest.raises(limg._MoveHaltError):
        limg._move_file_exclusive(str(src), str(dst))
    assert src.read_bytes() == b'orig'
    assert dst.read_bytes() == b'competing-edit'


def test_undo_retains_owned_dict_entry_when_lstat_raises_permission_error(tmp_path, monkeypatch):
    root = tmp_path / 'photos'
    (a,) = _make_images(root, 'a.png')
    (root / 'classes.txt').write_bytes(b'cat\n')
    (root / 'a.txt').write_bytes(b'0 0.5 0.5 0.4 0.4\n')
    dest_dict = root.with_name('photos_good') / 'classes.txt'

    win = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        win.classify_current_image('good')
        assert dest_dict.is_file()
        real_lstat = os.lstat

        def deny_dict_lstat(path, *args, **kwargs):
            if os.path.normcase(os.path.abspath(str(path))) == os.path.normcase(os.path.abspath(str(dest_dict))):
                raise PermissionError('access denied')
            return real_lstat(path, *args, **kwargs)

        monkeypatch.setattr(os, 'lstat', deny_dict_lstat)
        win.undo_classify()
        assert a.is_file()
        assert len(win.classify_history) == 1
        assert win.classify_history[0].state == 'in_progress'
        assert win.classify_history[0].copied_dictionary['dict_owned'] is True
    finally:
        win._settings_reset_in_progress = True
        win.close()



# ---------------------------------------------------------------------------
# Regression tests for Codex L3 review round 19 (findings #1-#2)
# ---------------------------------------------------------------------------

def test_owned_dict_lstat_permission_error_survives_restart_and_undo(tmp_path, monkeypatch):
    root = tmp_path / 'photos'
    dest = root.with_name('photos_good')
    dest.mkdir()
    dict_path = dest / 'classes.txt'
    dict_data = b'cat\n'
    dict_path.write_bytes(dict_data)
    st = os.lstat(dict_path)
    settings_file = tmp_path / '.labelImgSettings.pkl'
    settings_file.write_bytes(pickle.dumps({
        SETTING_CLASSIFY_HISTORY: [{
            'state': 'in_progress',
            'moves': [],
            'target': 'good',
            'source_dir': str(root),
            'dest_dir': str(dest),
            'src_roots': {},
            'image_count': 0,
            'image_destinations': [],
            'fingerprints': {},
            'undo_attempted': [],
            'unresolved': [],
            'copied_dictionary': {
                'path': str(dict_path),
                'sha256': hashlib.sha256(dict_data).hexdigest(),
                'size': len(dict_data),
                'dict_owned': True,
                'identity': [int(st.st_dev), int(st.st_ino)],
            },
        }],
    }))
    root.mkdir(exist_ok=True)
    real_lstat = os.lstat

    def deny_dict_lstat(path, *args, **kwargs):
        if os.path.normcase(os.path.abspath(str(path))) == os.path.normcase(os.path.abspath(str(dict_path))):
            raise PermissionError('access denied')
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, 'lstat', deny_dict_lstat)
    win = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        errors = []
        monkeypatch.setattr(win, 'error_message', lambda t, m: errors.append((t, m)))
        assert len(win.classify_history) == 1
        assert win.classify_history[0].copied_dictionary['dict_owned'] is True
        win.undo_classify()
        assert errors and 'Undo blocked' in errors[-1][0]
        assert len(win.classify_history) == 1
        assert win.classify_history[0].copied_dictionary['dict_owned'] is True
    finally:
        win._settings_reset_in_progress = True
        win.close()


def test_reconciled_undo_from_destination_folder_removes_deleted_dest(tmp_path, monkeypatch):
    root = tmp_path / 'photos'
    dest = root.with_name('photos_good')
    (a,) = _make_images(root, 'a.png')
    a_bytes = a.read_bytes()
    a_fp = _fp(a)
    dest.mkdir()
    dst_a = dest / 'a.png'
    dst_a.write_bytes(a_bytes)

    settings_file = tmp_path / '.labelImgSettings.pkl'
    settings_file.write_bytes(pickle.dumps({
        SETTING_CLASSIFY_HISTORY: [{
            'state': 'undoing',
            'moves': [[str(dst_a), str(a)]],
            'target': 'good',
            'source_dir': str(root),
            'dest_dir': str(dest),
            'src_roots': {str(a): str(root)},
            'image_count': 1,
            'image_destinations': [str(dst_a)],
            'fingerprints': {str(dst_a): a_fp},
            'undo_attempted': [str(dst_a)],
            'unresolved': [{
                'dest': str(dst_a),
                'src': str(a),
                'reason': 'both source and destination exist (non-destructive retention)',
            }],
            'copied_dictionary': None,
        }],
    }))

    win = _open_with_settings(tmp_path, dest, monkeypatch)
    try:
        assert win.m_img_list == [str(dst_a)]
        dst_a.unlink()
        win.undo_classify()
        assert str(dst_a) not in win.m_img_list
        assert win.file_path is None
        assert not win.classify_history
    finally:
        win._settings_reset_in_progress = True
        win.close()


# ---------------------------------------------------------------------------
# Regression tests for Codex L3 review round 20 (findings #1-#3)
# ---------------------------------------------------------------------------

def test_reconciled_undo_prompts_before_removing_dirty_active_dest(tmp_path, monkeypatch):
    root = tmp_path / 'photos'
    dest = root.with_name('photos_good')
    (a,) = _make_images(root, 'a.png')
    a_bytes = a.read_bytes()
    a_fp = _fp(a)
    dest.mkdir()
    dst_a = dest / 'a.png'
    dst_a.write_bytes(a_bytes)
    _voc_file(dst_a.with_suffix('.xml'), dst_a, 'keep')

    settings_file = tmp_path / '.labelImgSettings.pkl'
    settings_file.write_bytes(pickle.dumps({
        SETTING_CLASSIFY_HISTORY: [{
            'state': 'undoing',
            'moves': [[str(dst_a), str(a)]],
            'target': 'good',
            'source_dir': str(root),
            'dest_dir': str(dest),
            'src_roots': {str(a): str(root)},
            'image_count': 1,
            'image_destinations': [str(dst_a)],
            'fingerprints': {str(dst_a): a_fp},
            'undo_attempted': [str(dst_a)],
            'unresolved': [{
                'dest': str(dst_a),
                'src': str(a),
                'reason': 'both source and destination exist (non-destructive retention)',
            }],
            'copied_dictionary': None,
        }],
    }))

    win = _open_with_settings(tmp_path, dest, monkeypatch)
    try:
        win.load_file(str(dst_a))
        from libs.shape import Shape
        from PyQt5.QtCore import QPointF
        s = Shape(label='dirty_dest')
        for x, y in ((4, 4), (12, 4), (12, 12), (4, 12)):
            s.add_point(QPointF(x, y))
        s.close()
        win.add_label(s)
        win.canvas.load_shapes([s])
        win.set_dirty()

        prompts = []
        _answer_prompt(monkeypatch, prompts, QMessageBox.Cancel)
        dst_a.unlink()
        win.undo_classify()
        assert prompts == ['prompt']
        assert win.file_path == str(dst_a) and win.dirty
        assert _canvas_labels(win) == ['dirty_dest']
        assert len(win.classify_history) == 1

        prompts2 = []
        _answer_prompt(monkeypatch, prompts2, QMessageBox.No)
        win.undo_classify()
        assert prompts2 == ['prompt']
        assert str(dst_a) not in win.m_img_list
        assert win.file_path is None
        assert not win.classify_history
    finally:
        win._settings_reset_in_progress = True
        win.close()


def test_eviction_blocks_when_src_lstat_raises_permission_error(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    dest = root.with_name('photos_good')
    dest.mkdir()
    (a,) = _make_images(root, 'a.png')
    a_bytes = a.read_bytes()
    a_fp = _fp(a)
    dst_a = dest / 'a.png'
    dst_a.write_bytes(a_bytes)
    a.unlink()

    win = open_session(root, root).window
    entry = limg._ClassifyMoves(
        [(str(dst_a), str(a))],
        state='committed',
        target='good',
        source_dir=str(root),
        dest_dir=str(dest),
        src_roots={str(a): str(root)},
        image_count=1,
        image_destinations=[str(dst_a)],
        fingerprints={str(dst_a): a_fp},
    )
    cap = limg.MAX_PERSISTED_CLASSIFY_HISTORY
    padding = [
        limg._ClassifyMoves(
            [(str(dest / ('p_%d.png' % i)), str(root / ('p_%d.png' % i)))],
            state='in_progress',
            target='good',
            source_dir=str(root),
            dest_dir=str(dest),
            image_count=0,
            image_destinations=[],
        )
        for i in range(cap)
    ]
    real_lstat = os.lstat

    def deny_src_lstat(path, *args, **kwargs):
        if os.path.normcase(os.path.abspath(str(path))) == os.path.normcase(os.path.abspath(str(a))):
            raise PermissionError('denied')
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, 'lstat', deny_src_lstat)
    trimmed, blocked = win._enforce_classify_history_limit([entry, *padding], incoming_protected=True)
    assert blocked is not None
    assert entry in trimmed


def test_undo_retains_owned_dict_when_read_raises_permission_error(tmp_path, monkeypatch):
    root = tmp_path / 'photos'
    (a,) = _make_images(root, 'a.png')
    (root / 'classes.txt').write_bytes(b'cat\n')
    (root / 'a.txt').write_bytes(b'0 0.5 0.5 0.4 0.4\n')
    dest_dict = root.with_name('photos_good') / 'classes.txt'

    win = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        win.classify_current_image('good')
        assert dest_dict.is_file()
        real_fp = limg._file_fingerprint

        def deny_dict_fp(path):
            if os.path.normcase(os.path.abspath(str(path))) == os.path.normcase(os.path.abspath(str(dest_dict))):
                raise PermissionError('read denied')
            return real_fp(path)

        monkeypatch.setattr(limg, '_file_fingerprint', deny_dict_fp)
        win.undo_classify()
        assert a.is_file()
        assert len(win.classify_history) == 1
        assert win.classify_history[0].state == 'in_progress'
        assert win.classify_history[0].undo_attempted == set()
        assert win.classify_history[0].copied_dictionary['dict_owned'] is True
    finally:
        win._settings_reset_in_progress = True
        win.close()

    # Reopen with normal filesystem access and confirm the dictionary-only WAL
    # entry parses cleanly through from_record and survives startup reconciliation.
    monkeypatch.setattr(limg, '_file_fingerprint', real_fp)
    win2 = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        assert len(win2.classify_history) == 1
        assert win2.classify_history[0].state == 'in_progress'
        assert win2.classify_history[0].copied_dictionary['dict_owned'] is True
        assert dest_dict.is_file()
    finally:
        win2._settings_reset_in_progress = True
        win2.close()


# ---------------------------------------------------------------------------
# Regression test for Codex L3 review round 21
# ---------------------------------------------------------------------------

def test_reconciled_batch_undo_from_dest_removes_cleared_and_restored_dests(tmp_path, monkeypatch):
    root = tmp_path / 'photos'
    dest = root.with_name('photos_good')
    a, b = _make_images(root, 'a.png', 'b.png')
    a_bytes = a.read_bytes()
    b_bytes = b.read_bytes()
    a_fp = _fp(a)
    b_fp = _fp(b)
    dest.mkdir()
    dst_a = dest / 'a.png'
    dst_b = dest / 'b.png'
    dst_a.write_bytes(a_bytes)
    dst_b.write_bytes(b_bytes)
    b.unlink()

    settings_file = tmp_path / '.labelImgSettings.pkl'
    settings_file.write_bytes(pickle.dumps({
        SETTING_CLASSIFY_HISTORY: [{
            'state': 'undoing',
            'is_batch': True,
            'moves': [[str(dst_a), str(a)], [str(dst_b), str(b)]],
            'target': 'good',
            'source_dir': str(root),
            'dest_dir': str(dest),
            'src_roots': {str(a): str(root), str(b): str(root)},
            'image_count': 2,
            'image_destinations': [str(dst_a), str(dst_b)],
            'fingerprints': {str(dst_a): a_fp, str(dst_b): b_fp},
            'undo_attempted': [str(dst_a)],
            'unresolved': [{
                'dest': str(dst_a),
                'src': str(a),
                'reason': 'both source and destination exist (non-destructive retention)',
            }],
            'copied_dictionary': None,
        }],
    }))

    win = _open_with_settings(tmp_path, dest, monkeypatch)
    try:
        assert sorted(win.m_img_list) == sorted([str(dst_a), str(dst_b)])
        dst_a.unlink()
        win.undo_classify()
        assert str(dst_a) not in win.m_img_list
        assert str(dst_b) not in win.m_img_list
        assert win.file_path is None
        assert b.read_bytes() == b_bytes
        assert not win.classify_history
    finally:
        win._settings_reset_in_progress = True
        win.close()


# ---------------------------------------------------------------------------
# Regression test for Codex L3 review round 24
# ---------------------------------------------------------------------------

def test_classify_aborts_when_dest_child_lstat_raises_permission_error(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    (a,) = _make_images(root, 'a.png')
    dest = root.with_name('photos_good')
    dest.mkdir()
    session = open_session(root, root)
    win = session.window

    dest_key = os.path.normcase(os.path.abspath(str(dest)))
    real_lstat = os.lstat
    child_lstat_paths = []

    def deny_dest_child_lstat(path, *args, **kwargs):
        norm_path = os.path.normcase(os.path.abspath(str(path)))
        if os.path.normcase(os.path.dirname(norm_path)) == dest_key:
            child_lstat_paths.append(os.path.basename(norm_path))
            raise PermissionError('child inspect denied')
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, 'lstat', deny_dest_child_lstat)
    win.classify_current_image('good')

    # classes.txt is checked once conservatively in _prepare_classify_dictionary;
    # _taken() must abort on the very first candidate (a.png) without retrying a_1.png.
    assert child_lstat_paths == ['classes.txt', 'a.png']
    assert a.is_file()
    assert not (dest / 'a.png').exists()
    assert not win.classify_history
    reported = ' '.join(msg for _title, msg in session.errors) + ' ' + win.statusBar().currentMessage()
    assert 'child inspect denied' in reported


# ---------------------------------------------------------------------------
# Regression test for Codex L3 review round 25
# ---------------------------------------------------------------------------

def test_partial_batch_undo_retry_preserves_dirty_already_restored_active_image(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    a, b = _make_images(root, 'a.png', 'b.png')
    _voc_file(a.with_suffix('.xml'), a, 'orig_a', provenance=str(a))
    _voc_file(b.with_suffix('.xml'), b, 'orig_b', provenance=str(b))
    dest = root.with_name('photos_good')

    session = open_session(root, root)
    win = session.window
    _select_rows(win, [a, b])
    win.classify_current_image('good')
    assert (dest / 'a.png').is_file() and (dest / 'b.png').is_file()

    real_move = limg._move_file_exclusive

    def fail_b(src, dst, *args, **kwargs):
        if os.path.basename(src).lower() == 'b.png':
            raise OSError('b locked')
        return real_move(src, dst, *args, **kwargs)

    monkeypatch.setattr(limg, '_move_file_exclusive', fail_b)
    win.undo_classify()
    assert session.errors
    assert a.is_file() and a.with_suffix('.xml').is_file()
    assert (dest / 'b.png').is_file()
    assert win.file_path == str(a)

    from libs.shape import Shape
    from PyQt5.QtCore import QPointF
    s = Shape(label='edited_a')
    for x, y in ((2, 2), (10, 2), (10, 10), (2, 10)):
        s.add_point(QPointF(x, y))
    s.close()
    win.add_label(s)
    win.canvas.load_shapes([*win.canvas.shapes, s])
    win.set_dirty()

    monkeypatch.setattr(limg, '_move_file_exclusive', real_move)
    prompts = []
    _answer_prompt(monkeypatch, prompts, QMessageBox.Cancel)
    win.undo_classify()

    assert prompts == []
    assert b.is_file() and b.with_suffix('.xml').is_file() and str(b) in win.m_img_list
    assert win.file_path == str(a) and win.dirty is True and 'edited_a' in _canvas_labels(win)
    assert not win.classify_history


# ---------------------------------------------------------------------------
# Regression tests for Codex L3 review round 26
# ---------------------------------------------------------------------------

def test_classify_halts_when_copied_dictionary_edited_during_creation(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    (a,) = _make_images(root, 'a.png')
    (root / 'a.txt').write_bytes(b'0 0.5 0.5 0.4 0.4\n')
    (root / 'classes.txt').write_bytes(b'cat\n')
    dest = root.with_name('photos_good')
    dest_dict = dest / 'classes.txt'

    session = open_session(root, root)
    win = session.window

    real_fsync = os.fsync
    mutated = False

    def mutate_after_fsync(fd):
        nonlocal mutated
        real_fsync(fd)
        if not mutated and dest_dict.is_file():
            d_st = os.lstat(dest_dict)
            f_st = os.fstat(fd)
            if (f_st.st_dev, f_st.st_ino) == (d_st.st_dev, d_st.st_ino):
                mutated = True
                with open(dest_dict, 'r+b') as fh:
                    fh.seek(0)
                    fh.write(b'dog\n')
                    fh.truncate()

    monkeypatch.setattr(os, 'fsync', mutate_after_fsync)
    win.classify_current_image('good')

    assert mutated
    assert a.is_file()
    assert (root / 'a.txt').is_file()
    assert not (dest / 'a.png').exists()
    assert dest_dict.read_bytes() == b'dog\n'
    assert not win.classify_history
    assert session.errors and 'content changed' in session.errors[-1][1].lower()


def test_classify_halts_when_copied_dictionary_replaced_during_creation(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    (a,) = _make_images(root, 'a.png')
    (root / 'a.txt').write_bytes(b'0 0.5 0.5 0.4 0.4\n')
    (root / 'classes.txt').write_bytes(b'cat\n')
    dest = root.with_name('photos_good')
    dest_dict = dest / 'classes.txt'
    dest.mkdir()
    other_dict = dest / 'classes.other'
    other_dict.write_bytes(b'cat\n')

    session = open_session(root, root)
    win = session.window

    real_lstat = os.lstat
    dict_key = os.path.normcase(os.path.abspath(str(dest_dict)))

    def fake_replaced_lstat(path, *args, **kwargs):
        if os.path.normcase(os.path.abspath(str(path))) == dict_key and dest_dict.is_file():
            return real_lstat(str(other_dict))
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, 'lstat', fake_replaced_lstat)
    win.classify_current_image('good')

    assert a.is_file()
    assert (root / 'a.txt').is_file()
    assert not (dest / 'a.png').exists()
    assert dest_dict.is_file()
    assert not win.classify_history
    assert session.errors and 'replaced' in session.errors[-1][1].lower()


def test_move_file_exclusive_halts_when_both_src_and_dst_vanish_during_failure_cleanup(tmp_path, monkeypatch):
    src = tmp_path / 'a.png'
    src.write_bytes(b'payload')
    dest = tmp_path / 'dest'
    dest.mkdir()
    dst = dest / 'a.png'

    real_unlink = os.unlink
    src_key = os.path.normcase(os.path.abspath(str(src)))

    def vanish_both_and_fail(path, *args, **kwargs):
        if os.path.normcase(os.path.abspath(str(path))) == src_key:
            real_unlink(str(dst))
            real_unlink(str(src))
            raise OSError('simulated unlink error after both vanished')
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, 'unlink', vanish_both_and_fail)
    with pytest.raises(limg._MoveHaltError):
        limg._move_file_exclusive(str(src), str(dst))


# ---------------------------------------------------------------------------
# Regression tests for Codex L3 review round 27
# ---------------------------------------------------------------------------

def test_partial_single_undo_retry_preserves_dirty_other_active_image(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    a, b = _make_images(root, 'a.png', 'b.png')
    xml = a.with_suffix('.xml')
    _voc_file(xml, a, 'car', provenance=str(a))
    session = open_session(root, root)
    win = session.window
    _select(win, a, FORMAT_PASCALVOC)
    win.classify_current_image('good')

    dest_xml = root.with_name('photos_good') / 'a.xml'
    real_move = limg._move_file_exclusive
    fail_once = {'active': True}

    def fail_xml_once(src, dst, expected_fp=None):
        if fail_once['active'] and Path(src) == dest_xml:
            fail_once['active'] = False
            raise OSError('temporary lock on xml')
        return real_move(src, dst, expected_fp=expected_fp)

    monkeypatch.setattr(limg, '_move_file_exclusive', fail_xml_once)
    win.undo_classify()
    assert a.is_file() and not xml.exists()

    _select(win, b)
    from libs.shape import Shape
    from PyQt5.QtCore import QPointF
    s = Shape(label='dirty_b')
    for x, y in ((2, 2), (10, 2), (10, 10), (2, 10)):
        s.add_point(QPointF(x, y))
    s.close()
    win.add_label(s)
    win.canvas.load_shapes([s])
    win.set_dirty()

    monkeypatch.setattr(limg, '_move_file_exclusive', real_move)
    prompts = []
    _answer_prompt(monkeypatch, prompts, QMessageBox.Cancel)
    win.undo_classify()

    assert prompts == []
    assert xml.is_file()
    assert win.file_path == str(b)
    assert win.dirty is True
    assert 'dirty_b' in _canvas_labels(win)
    assert not win.classify_history


def test_dict_fsync_error_refuses_to_delete_in_place_edited_dict(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    (a,) = _make_images(root, 'a.png')
    (root / 'a.txt').write_bytes(b'0 0.5 0.5 0.4 0.4\n')
    (root / 'classes.txt').write_bytes(b'cat\n')
    dest = root.with_name('photos_good')
    dest_dict = dest / 'classes.txt'

    session = open_session(root, root)
    win = session.window

    real_fsync = os.fsync

    def edit_and_fail_fsync(fd):
        if dest_dict.is_file():
            d_st = os.lstat(dest_dict)
            f_st = os.fstat(fd)
            if (f_st.st_dev, f_st.st_ino) == (d_st.st_dev, d_st.st_ino):
                with open(dest_dict, 'r+b') as fh:
                    fh.seek(0)
                    fh.write(b'competing\n')
                    fh.truncate()
                raise OSError('fsync failed')
        return real_fsync(fd)

    monkeypatch.setattr(os, 'fsync', edit_and_fail_fsync)
    win.classify_current_image('good')

    assert a.is_file()
    assert dest_dict.read_bytes() == b'competing\n'
    assert len(win.classify_history) == 1
    assert win.classify_history[0].state == 'in_progress'
    assert win.classify_history[0].copied_dictionary['dict_owned'] is True
    assert session.errors and 'content changed' in session.errors[-1][1].lower()


def test_batch_undo_retry_reloads_second_active_image_when_sidecar_and_first_image_restored(tmp_path, monkeypatch):
    root = tmp_path / 'photos'
    a, b = _make_images(root, 'a.png', 'b.png')
    a_xml = a.with_suffix('.xml')
    b_xml = b.with_suffix('.xml')
    _voc_file(a_xml, a, 'car', provenance=str(a))
    _voc_file(b_xml, b, 'bus', provenance=str(b))

    dest = root.with_name('photos_good')
    dest.mkdir()
    dst_a = dest / 'a.png'
    dst_a_xml = dest / 'a.xml'
    dst_b = dest / 'b.png'
    dst_b_xml = dest / 'b.xml'

    a_fp = _fp(a)
    a_xml_fp = _fp(a_xml)
    b_fp = _fp(b)
    b_xml_fp = _fp(b_xml)

    # Simulate partial batch undo where b.png was already restored in root,
    # while a.png, a.xml, and b.xml remain in dest.
    dst_a.write_bytes(a.read_bytes())
    a.unlink()
    dst_a_xml.write_bytes(a_xml.read_bytes())
    a_xml.unlink()
    dst_b_xml.write_bytes(b_xml.read_bytes())
    b_xml.unlink()

    settings_file = tmp_path / '.labelImgSettings.pkl'
    settings_file.write_bytes(pickle.dumps({
        SETTING_CLASSIFY_HISTORY: [{
            'state': 'undoing',
            'is_batch': True,
            'moves': [
                [str(dst_a), str(a)],
                [str(dst_a_xml), str(a_xml)],
                [str(dst_b), str(b)],
                [str(dst_b_xml), str(b_xml)],
            ],
            'target': 'good',
            'source_dir': str(root),
            'dest_dir': str(dest),
            'src_roots': {
                str(a): str(root),
                str(a_xml): str(root),
                str(b): str(root),
                str(b_xml): str(root),
            },
            'image_count': 2,
            'image_destinations': [str(dst_a), str(dst_b)],
            'fingerprints': {
                str(dst_a): a_fp,
                str(dst_a_xml): a_xml_fp,
                str(dst_b): b_fp,
                str(dst_b_xml): b_xml_fp,
            },
            'undo_attempted': [str(dst_b)],
            'unresolved': [],
            'copied_dictionary': None,
        }],
    }))

    win = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        assert win.file_path == str(b)
        assert _canvas_labels(win) == []
        win.undo_classify()
        assert a.is_file()
        assert a_xml.is_file()
        assert b_xml.is_file()
        assert str(a) in win.m_img_list
        assert win.file_path == str(b)
        assert _canvas_labels(win) == ['bus']
        assert not win.classify_history
    finally:
        win._settings_reset_in_progress = True
        win.close()


# ---------------------------------------------------------------------------
# Regression tests for Codex L3 review round 28
# ---------------------------------------------------------------------------

def test_classify_retains_owned_dict_when_post_write_lstat_raises_permission_error(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    (a,) = _make_images(root, 'a.png')
    (root / 'a.txt').write_bytes(b'0 0.5 0.5 0.4 0.4\n')
    (root / 'classes.txt').write_bytes(b'cat\n')
    dest = root.with_name('photos_good')
    dest_dict = dest / 'classes.txt'

    session = open_session(root, root)
    win = session.window

    real_lstat = os.lstat
    dict_key = os.path.normcase(os.path.abspath(str(dest_dict)))

    def deny_post_write_lstat(path, *args, **kwargs):
        if os.path.normcase(os.path.abspath(str(path))) == dict_key and dest_dict.is_file():
            raise PermissionError('transient lstat lock')
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, 'lstat', deny_post_write_lstat)
    win.classify_current_image('good')

    assert a.is_file()
    assert dest_dict.is_file()
    assert len(win.classify_history) == 1
    assert win.classify_history[0].state == 'in_progress'
    assert win.classify_history[0].copied_dictionary['dict_owned'] is True
    assert list(win.classify_history[0]) == []
    assert session.errors and 'classify halted' in session.errors[-1][0].lower()
    assert 'ownership' in session.errors[-1][1].lower()


def test_classify_retains_owned_dict_when_post_write_fingerprint_read_raises_permission_error(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    (a,) = _make_images(root, 'a.png')
    (root / 'a.txt').write_bytes(b'0 0.5 0.5 0.4 0.4\n')
    (root / 'classes.txt').write_bytes(b'cat\n')
    dest = root.with_name('photos_good')
    dest_dict = dest / 'classes.txt'

    session = open_session(root, root)
    win = session.window

    real_fp = limg._file_fingerprint
    dict_key = os.path.normcase(os.path.abspath(str(dest_dict)))

    def deny_dict_fp(path):
        if os.path.normcase(os.path.abspath(str(path))) == dict_key:
            raise PermissionError('transient read lock')
        return real_fp(path)

    monkeypatch.setattr(limg, '_file_fingerprint', deny_dict_fp)
    win.classify_current_image('good')

    assert a.is_file()
    assert dest_dict.is_file()
    assert len(win.classify_history) == 1
    assert win.classify_history[0].state == 'in_progress'
    assert win.classify_history[0].copied_dictionary['dict_owned'] is True
    assert list(win.classify_history[0]) == []


def test_reopen_dir_resets_prior_history_triage_counted_so_undo_does_not_subtract_new_session(tmp_path, open_session):
    root = tmp_path / 'photos'
    a, b, _c = _make_images(root, 'a.png', 'b.png', 'c.png')
    session = open_session(root, root)
    win = session.window

    _select(win, a)
    win.classify_current_image('good')
    assert win._triage_counts['good'] == 1
    assert win.classify_history[0]._triage_counted == 1

    win.import_dir_images(str(root))
    assert win._triage_counts == {}
    assert win.classify_history[0]._triage_counted == 0
    assert win.classify_history[0]._triage_epoch is None

    _select(win, b)
    win.classify_current_image('good')
    assert win._triage_counts['good'] == 1

    win.undo_classify()
    assert b.is_file()
    assert win._triage_counts.get('good', 0) == 0
    assert win.classify_history[0]._triage_counted == 0
    assert win.classify_history[0]._triage_epoch is None

    # Even if a new session counter is positive when undoing the pre-reopen entry,
    # the earlier session's move must not subtract from the new session's total.
    win._triage_counts['good'] = 1
    win.undo_classify()
    assert a.is_file()
    assert win._triage_counts['good'] == 1


# ---------------------------------------------------------------------------
# Regression tests for Codex L3 review round 29
# ---------------------------------------------------------------------------

def test_undo_in_progress_persist_failure_preserves_pairs_for_retry_list_sync(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    a, b, c = _make_images(root, 'a.png', 'b.png', 'c.png')
    a_bytes = a.read_bytes()
    a_fp = _fp(a)
    b_fp = _fp(b)
    dest = root.with_name('photos_good')
    dest.mkdir()
    dst_a = dest / 'a.png'
    dst_b = dest / 'b.png'
    dst_a.write_bytes(a_bytes)
    dst_b.write_bytes(b.read_bytes())
    a.unlink()
    b.unlink()

    session = open_session(root, root)
    win = session.window
    assert win.m_img_list == [str(c)]

    entry = limg._ClassifyMoves(
        [(str(dst_a), str(a)), (str(dst_b), str(b))],
        state='in_progress',
        target='good',
        source_dir=str(root),
        dest_dir=str(dest),
        src_roots={str(a): str(root), str(b): str(root)},
        image_count=2,
        image_destinations=[str(dst_a), str(dst_b)],
        fingerprints={str(dst_a): a_fp, str(dst_b): b_fp},
        is_batch=True,
    )
    win.classify_history.append(entry)

    # Manually restore a.png before retrying undo while dst_b remains in dest.
    a.write_bytes(a_bytes)
    dst_a.unlink()

    real_persist = win._persist_classify_history

    def fail_persist(_hist):
        raise OSError('transient journal failure')

    monkeypatch.setattr(win, '_persist_classify_history', fail_persist)
    win.undo_classify()

    assert session.errors
    assert win.classify_history[0].state == 'in_progress'
    assert len(win.classify_history[0]) == 2
    assert str(a) not in win.m_img_list

    monkeypatch.setattr(win, '_persist_classify_history', real_persist)
    win.undo_classify()

    assert a.is_file() and b.is_file()
    assert str(a) in win.m_img_list
    assert str(b) in win.m_img_list
    assert not win.classify_history


def test_dict_write_cleanup_and_post_persist_failure_retains_durable_ownership_on_restart(tmp_path, monkeypatch):
    import builtins

    root = tmp_path / 'photos'
    (a,) = _make_images(root, 'a.png')
    (root / 'classes.txt').write_bytes(b'cat\n')
    (root / 'a.txt').write_bytes(b'0 0.5 0.5 0.4 0.4\n')
    dest_dict = root.with_name('photos_good') / 'classes.txt'

    win = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        real_open = builtins.open
        real_remove = os.remove
        real_persist = win._persist_classify_history
        errors = []
        monkeypatch.setattr(win, 'error_message', lambda t, m: errors.append((t, m)))

        class _FailingWrite:
            def __init__(self, real_fh):
                self._fh = real_fh

            def fileno(self):
                return self._fh.fileno()

            def write(self, _data):
                raise OSError('disk full')

            def flush(self):
                return self._fh.flush()

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return self._fh.__exit__(exc_type, exc, tb)

        dict_key = os.path.normcase(os.path.abspath(str(dest_dict)))

        def patched_open(path, mode='r', *args, **kwargs):
            if mode == 'xb' and os.path.normcase(os.path.abspath(str(path))) == dict_key:
                return _FailingWrite(real_open(path, mode, *args, **kwargs))
            return real_open(path, mode, *args, **kwargs)

        def patched_remove(path, *args, **kwargs):
            if os.path.normcase(os.path.abspath(str(path))) == dict_key:
                raise PermissionError('locked')
            return real_remove(path, *args, **kwargs)

        persist_calls = {'n': 0}

        def fail_third_persist(hist):
            persist_calls['n'] += 1
            if persist_calls['n'] >= 3:
                raise OSError('journal write failed')
            return real_persist(hist)

        monkeypatch.setattr(builtins, 'open', patched_open)
        monkeypatch.setattr(os, 'remove', patched_remove)
        monkeypatch.setattr(win, '_persist_classify_history', fail_third_persist)

        win.classify_current_image('good')
        assert a.is_file()
        assert dest_dict.is_file()
        assert persist_calls['n'] >= 3
        assert errors
    finally:
        win._settings_reset_in_progress = True
        win.close()

    # Reopen with no patches: durable pre-write ownership must survive restart.
    monkeypatch.setattr(builtins, 'open', real_open)
    monkeypatch.setattr(os, 'remove', real_remove)
    win2 = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        assert len(win2.classify_history) == 1
        assert win2.classify_history[0].state == 'in_progress'
        assert win2.classify_history[0].copied_dictionary['dict_owned'] is True
        assert list(win2.classify_history[0]) == []
        assert dest_dict.is_file()
    finally:
        win2._settings_reset_in_progress = True
        win2.close()


# ---------------------------------------------------------------------------
# Regression tests for Codex L3 review round 30
# ---------------------------------------------------------------------------

def test_dict_create_checkpoint_remove_and_retry_persist_all_fail_retains_ownership_on_restart(tmp_path, monkeypatch):
    root = tmp_path / 'photos'
    (a,) = _make_images(root, 'a.png')
    (root / 'classes.txt').write_bytes(b'cat\n')
    (root / 'a.txt').write_bytes(b'0 0.5 0.5 0.4 0.4\n')
    dest_dict = root.with_name('photos_good') / 'classes.txt'

    win = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        real_remove = os.remove
        real_persist = win._persist_classify_history
        errors = []
        monkeypatch.setattr(win, 'error_message', lambda t, m: errors.append((t, m)))

        dict_key = os.path.normcase(os.path.abspath(str(dest_dict)))

        def patched_remove(path, *args, **kwargs):
            if os.path.normcase(os.path.abspath(str(path))) == dict_key:
                raise PermissionError('locked empty dict')
            return real_remove(path, *args, **kwargs)

        persist_calls = {'n': 0}

        def fail_after_initial(hist):
            persist_calls['n'] += 1
            if persist_calls['n'] >= 2:
                raise OSError('journal disk full')
            return real_persist(hist)

        monkeypatch.setattr(os, 'remove', patched_remove)
        monkeypatch.setattr(win, '_persist_classify_history', fail_after_initial)

        win.classify_current_image('good')
        assert a.is_file()
        assert dest_dict.is_file()
        assert dest_dict.read_bytes() == b''
        assert persist_calls['n'] >= 2
        assert errors
    finally:
        win._settings_reset_in_progress = True
        win.close()

    monkeypatch.setattr(os, 'remove', real_remove)
    win2 = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        assert len(win2.classify_history) == 1
        assert win2.classify_history[0].state == 'in_progress'
        assert win2.classify_history[0].copied_dictionary.get('dict_pending') is True
        assert win2.classify_history[0].copied_dictionary['dict_owned'] is False
        assert list(win2.classify_history[0]) == []
        assert dest_dict.is_file()
    finally:
        win2._settings_reset_in_progress = True
        win2.close()


def test_batch_yolo_dict_validation_uses_copy_snapshot_not_reread(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    a, b = _make_images(root, 's1/a.png', 's2/b.png')
    s1_dict = root / 's1' / 'classes.txt'
    s1_dict.write_bytes(b'cat\n')
    (root / 's1' / 'a.txt').write_bytes(b'0 0.5 0.5 0.4 0.4\n')
    (root / 's2' / 'classes.txt').write_bytes(b'dog\n')
    (root / 's2' / 'b.txt').write_bytes(b'0 0.5 0.5 0.4 0.4\n')

    real_classify_dict = limg._classify_yolo_dictionary

    def mutate_s1_after_read(label_path, dest_dir, image):
        res = real_classify_dict(label_path, dest_dir, image)
        if os.path.normcase(os.path.abspath(str(label_path))) == os.path.normcase(os.path.abspath(str(root / 's1' / 'a.txt'))):
            s1_dict.write_bytes(b'dog\n')
        return res

    monkeypatch.setattr(limg, '_classify_yolo_dictionary', mutate_s1_after_read)
    session = open_session(root, root)
    win = session.window
    monkeypatch.setattr(win, '_confirm_shared_sidecar_move', lambda *_a: True)
    _select_rows(win, [a, b])
    win.classify_current_image('good')

    assert a.is_file() and b.is_file()
    assert not root.with_name('photos_good').exists()
    assert session.errors and 'Incompatible YOLO class dictionaries' in session.errors[0][1]


# ---------------------------------------------------------------------------
# Regression tests for Codex L3 review round 31
# ---------------------------------------------------------------------------

def test_startup_drops_pending_dict_entry_when_competing_nonempty_dict_exists(tmp_path, monkeypatch):
    root = tmp_path / 'photos'
    dest = root.with_name('photos_good')
    (a,) = _make_images(root, 'a.png')
    dest.mkdir()
    dict_path = dest / 'classes.txt'
    dict_path.write_bytes(b'user_label\n')
    dict_data = b'cat\n'
    settings_file = tmp_path / '.labelImgSettings.pkl'
    settings_file.write_bytes(pickle.dumps({
        SETTING_CLASSIFY_HISTORY: [{
            'state': 'in_progress',
            'moves': [[str(dest / 'a.png'), str(a)]],
            'target': 'good',
            'source_dir': str(root),
            'dest_dir': str(dest),
            'src_roots': {str(a): str(root)},
            'image_count': 1,
            'image_destinations': [str(dest / 'a.png')],
            'fingerprints': {str(dest / 'a.png'): _fp(a)},
            'undo_attempted': [],
            'unresolved': [],
            'copied_dictionary': {
                'path': str(dict_path),
                'sha256': hashlib.sha256(dict_data).hexdigest(),
                'size': len(dict_data),
                'dict_owned': False,
                'dict_pending': True,
            },
        }],
    }))

    win = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        assert not win.classify_history
        assert dict_path.read_bytes() == b'user_label\n'
    finally:
        win._settings_reset_in_progress = True
        win.close()


def test_move_file_exclusive_halts_when_src_replaced_during_hashing(tmp_path, monkeypatch):
    src = tmp_path / 'src.bin'
    dst = tmp_path / 'dst.bin'
    repl = tmp_path / 'repl.bin'
    src.write_bytes(b'orig')
    repl.write_bytes(b'new-src')

    real_match = limg._matches_fingerprint
    src_key = os.path.normcase(os.path.abspath(str(src)))
    replaced = {'done': False}

    def replace_src_during_hash(path, fp):
        ok = real_match(path, fp)
        if not replaced['done'] and os.path.normcase(os.path.abspath(str(path))) == src_key:
            replaced['done'] = True
            os.replace(repl, src)
        return ok

    monkeypatch.setattr(limg, '_matches_fingerprint', replace_src_during_hash)
    with pytest.raises(limg._MoveHaltError):
        limg._move_file_exclusive(str(src), str(dst))
    assert replaced['done']
    assert src.read_bytes() == b'new-src'


def test_cleanup_classify_dictionary_refuses_delete_when_replaced_during_orphan_scan(tmp_path, monkeypatch):
    root = tmp_path / 'photos'
    dest = root.with_name('photos_good')
    root.mkdir()
    dest.mkdir()
    dict_path = dest / 'classes.txt'
    dict_data = b'cat\n'
    dict_path.write_bytes(dict_data)
    st = os.lstat(dict_path)
    repl = dest / 'classes.repl'
    repl.write_bytes(b'competing\n')

    moves = limg._ClassifyMoves(
        [],
        state='committed',
        target='good',
        source_dir=str(root),
        dest_dir=str(dest),
        copied_dictionary={
            'path': str(dict_path),
            'sha256': hashlib.sha256(dict_data).hexdigest(),
            'size': len(dict_data),
            'dict_owned': True,
            '_identity': (st.st_dev, st.st_ino),
        },
    )

    def replace_during_scan(_dir):
        os.replace(repl, dict_path)
        return None

    monkeypatch.setattr(limg, '_possible_yolo_orphan', replace_during_scan)
    _note, failed = limg._cleanup_classify_dictionary_detailed(moves, restored=True)
    assert failed is False
    assert dict_path.read_bytes() == b'competing\n'


# ---------------------------------------------------------------------------
# Regression tests for Codex L3 review round 32
# ---------------------------------------------------------------------------

def test_move_file_exclusive_cleanup_halts_when_dst_replaced_during_dst_hash(tmp_path, monkeypatch):
    import errno as errno_mod
    src = tmp_path / 'src.bin'
    dst = tmp_path / 'dst.bin'
    repl = tmp_path / 'repl.bin'
    src.write_bytes(b'orig')
    repl.write_bytes(b'competing')

    real_unlink = os.unlink
    real_match = limg._matches_fingerprint
    src_key = os.path.normcase(os.path.abspath(str(src)))
    dst_key = os.path.normcase(os.path.abspath(str(dst)))

    def exdev_link(_s, _d):
        raise OSError(errno_mod.EXDEV, 'cross-device link')

    def fail_src_unlink(path, *args, **kwargs):
        if os.path.normcase(os.path.abspath(str(path))) == src_key:
            raise OSError('unlink failed')
        return real_unlink(path, *args, **kwargs)

    state = {'dst_checks': 0}

    def replace_on_cleanup_dst_hash(path, fp):
        ok = real_match(path, fp)
        if os.path.normcase(os.path.abspath(str(path))) == dst_key:
            state['dst_checks'] += 1
            # Calls 1 and 2 happen before os.unlink(src); call 3 is inside failure cleanup.
            if state['dst_checks'] == 3:
                os.replace(repl, dst)
        return ok

    monkeypatch.setattr(os, 'link', exdev_link)
    monkeypatch.setattr(os, 'unlink', fail_src_unlink)
    monkeypatch.setattr(limg, '_matches_fingerprint', replace_on_cleanup_dst_hash)
    with pytest.raises(limg._MoveHaltError):
        limg._move_file_exclusive(str(src), str(dst))
    assert state['dst_checks'] >= 3
    assert dst.read_bytes() == b'competing'


def test_dict_cleanup_refuses_delete_when_replaced_after_fd_read(tmp_path, open_session, monkeypatch):
    import builtins

    root = tmp_path / 'photos'
    (a,) = _make_images(root, 'a.png')
    (root / 'classes.txt').write_bytes(b'cat\n')
    (root / 'a.txt').write_bytes(b'0 0.5 0.5 0.4 0.4\n')
    dest = root.with_name('photos_good')
    dest_dict = dest / 'classes.txt'
    repl = dest / 'classes.repl'

    session = open_session(root, root)
    win = session.window

    real_open = builtins.open
    real_os_open = os.open
    real_close = os.close
    dict_key = os.path.normcase(os.path.abspath(str(dest_dict)))
    inspected_fds = set()

    class _FailingWrite:
        def __init__(self, real_fh):
            self._fh = real_fh

        def fileno(self):
            return self._fh.fileno()

        def write(self, _data):
            raise OSError('disk full')

        def flush(self):
            return self._fh.flush()

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return self._fh.__exit__(exc_type, exc, tb)

    def patched_open(path, mode='r', *args, **kwargs):
        if mode == 'xb' and os.path.normcase(os.path.abspath(str(path))) == dict_key:
            return _FailingWrite(real_open(path, mode, *args, **kwargs))
        return real_open(path, mode, *args, **kwargs)

    def patched_os_open(path, flags, *args, **kwargs):
        fd = real_os_open(path, flags, *args, **kwargs)
        if os.path.normcase(os.path.abspath(str(path))) == dict_key:
            inspected_fds.add(fd)
        return fd

    def patched_close(fd):
        real_close(fd)
        if fd in inspected_fds:
            inspected_fds.discard(fd)
            repl.write_bytes(b'competing\n')
            os.replace(repl, dest_dict)

    monkeypatch.setattr(builtins, 'open', patched_open)
    monkeypatch.setattr(os, 'open', patched_os_open)
    monkeypatch.setattr(os, 'close', patched_close)
    win.classify_current_image('good')

    assert a.is_file()
    assert dest_dict.read_bytes() == b'competing\n'
    assert len(win.classify_history) == 1
    assert win.classify_history[0].state == 'in_progress'


def test_clean_rollback_persists_before_rmdir_and_reconciles_missing_dest_dir(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    a, b = _make_images(root, 'a.png', 'b.png')
    a_fp = _fp(a)
    dest = root.with_name('photos_good')

    session = open_session(root, root)
    win = session.window
    real_move = limg._move_file_exclusive
    real_persist = win._persist_classify_history
    real_rmdir = os.rmdir
    events = []
    dest_key = os.path.normcase(os.path.abspath(str(dest)))

    def fail_b(src, dst, expected_fp=None):
        if Path(src) == b:
            raise OSError('b locked')
        return real_move(src, dst, expected_fp=expected_fp)

    def record_persist(hist):
        events.append(('persist', len(hist)))
        return real_persist(hist)

    def record_rmdir(path, *args, **kwargs):
        if os.path.normcase(os.path.abspath(str(path))) == dest_key:
            events.append(('rmdir', str(path)))
        return real_rmdir(path, *args, **kwargs)

    monkeypatch.setattr(limg, '_move_file_exclusive', fail_b)
    monkeypatch.setattr(win, '_persist_classify_history', record_persist)
    monkeypatch.setattr(os, 'rmdir', record_rmdir)
    _select_rows(win, [a, b])
    win.classify_current_image('good')

    assert a.is_file() and b.is_file()
    assert not dest.exists()
    assert not win.classify_history
    rmdir_idx = next(i for i, e in enumerate(events) if e[0] == 'rmdir')
    assert events[rmdir_idx - 1] == ('persist', 0)

    # Also verify startup reconciliation drops an intact in_progress entry when dest_dir is absent.
    settings_file = tmp_path / '.labelImgSettings.pkl'
    settings_file.write_bytes(pickle.dumps({
        SETTING_CLASSIFY_HISTORY: [{
            'state': 'in_progress',
            'moves': [[str(dest / 'a.png'), str(a)]],
            'target': 'good',
            'source_dir': str(root),
            'dest_dir': str(dest),
            'src_roots': {str(a): str(root)},
            'image_count': 1,
            'image_destinations': [str(dest / 'a.png')],
            'fingerprints': {str(dest / 'a.png'): a_fp},
            'undo_attempted': [],
            'unresolved': [],
            'copied_dictionary': None,
        }],
    }))
    win2 = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        assert not win2.classify_history
        assert a.is_file()
    finally:
        win2._settings_reset_in_progress = True
        win2.close()


# ---------------------------------------------------------------------------
# Regression tests for Codex L3 review round 33
# ---------------------------------------------------------------------------

def test_dict_fstat_error_retains_pending_not_owned_when_cleanup_fails(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    (a,) = _make_images(root, 'a.png')
    (root / 'classes.txt').write_bytes(b'cat\n')
    (root / 'a.txt').write_bytes(b'0 0.5 0.5 0.4 0.4\n')
    dest_dict = root.with_name('photos_good') / 'classes.txt'
    session = open_session(root, root)
    win = session.window
    real_fstat, real_remove = os.fstat, os.remove
    dkey = os.path.normcase(os.path.abspath(str(dest_dict)))

    def fail_dict_fstat(fd):
        if dest_dict.is_file():
            dst_st = os.lstat(dest_dict)
            st = real_fstat(fd)
            if (st.st_dev, st.st_ino) == (dst_st.st_dev, dst_st.st_ino):
                raise OSError('fstat failed')
            return st
        return real_fstat(fd)

    def fail_dict_remove(path, *args, **kwargs):
        if os.path.normcase(os.path.abspath(str(path))) == dkey:
            raise PermissionError('locked')
        return real_remove(path, *args, **kwargs)

    monkeypatch.setattr(os, 'fstat', fail_dict_fstat)
    monkeypatch.setattr(os, 'remove', fail_dict_remove)
    win.classify_current_image('good')
    assert a.is_file() and len(win.classify_history) == 1
    entry = win.classify_history[0]
    assert entry.state == 'in_progress'
    assert entry.copied_dictionary['dict_owned'] is False
    assert entry.copied_dictionary.get('dict_pending') is True
    assert '_identity' not in entry.copied_dictionary


def test_move_file_exclusive_copy_halts_when_dst_edited_in_place_during_src_hash(tmp_path, monkeypatch):
    import errno as errno_mod
    src, dst = tmp_path / 'src.bin', tmp_path / 'dst.bin'
    src.write_bytes(b'orig')
    real_match = limg._matches_fingerprint
    src_key = os.path.normcase(os.path.abspath(str(src)))
    edited = {'done': False}

    def edit_dst_on_src_hash(path, fp):
        ok = real_match(path, fp)
        if not edited['done'] and dst.is_file() and os.path.normcase(os.path.abspath(str(path))) == src_key:
            edited['done'] = True
            with open(dst, 'r+b') as fh:
                fh.seek(0)
                fh.write(b'edit')
        return ok

    monkeypatch.setattr(os, 'link', lambda _s, _d: (_ for _ in ()).throw(OSError(errno_mod.EXDEV, 'exdev')))
    monkeypatch.setattr(limg, '_matches_fingerprint', edit_dst_on_src_hash)
    with pytest.raises(limg._MoveHaltError):
        limg._move_file_exclusive(str(src), str(dst))
    assert edited['done'] and src.read_bytes() == b'orig' and dst.read_bytes() == b'edit'


# ---------------------------------------------------------------------------
# Regression tests for Codex L3 review round 34
# ---------------------------------------------------------------------------

def test_batch_classify_prompts_for_dirty_active_image_with_differing_case_path(tmp_path, open_session, monkeypatch):
    if os.name != 'nt':
        monkeypatch.setattr(os.path, 'normcase', str.lower)
    root = tmp_path / 'photos'
    a, b = _make_images(root, 'a.png', 'b.png')
    session = open_session(root, root)
    win = session.window
    _select(win, a)
    from libs.shape import Shape
    from PyQt5.QtCore import QPointF
    s = Shape(label='dirty_a')
    for x, y in ((2, 2), (10, 2), (10, 10), (2, 10)):
        s.add_point(QPointF(x, y))
    s.close()
    win.add_label(s)
    win.canvas.load_shapes([s])
    win.set_dirty()
    win.file_path = str(a).upper() if str(a).upper() != str(a) else str(a).lower()
    _select_rows(win, [a, b])
    prompts = []
    _answer_prompt(monkeypatch, prompts, QMessageBox.Cancel)
    win.classify_current_image('good')
    assert prompts == ['prompt']
    assert a.is_file() and b.is_file() and win.dirty is True


def test_move_file_exclusive_cleanup_halts_when_src_vanishes_during_dst_hash(tmp_path, monkeypatch):
    import errno as errno_mod
    src, dst = tmp_path / 'src.bin', tmp_path / 'dst.bin'
    src.write_bytes(b'orig')
    real_unlink, real_match = os.unlink, limg._matches_fingerprint
    src_key = os.path.normcase(os.path.abspath(str(src)))
    dst_key = os.path.normcase(os.path.abspath(str(dst)))
    state = {'dst_checks': 0}

    def fail_src_unlink(path, *args, **kwargs):
        if os.path.normcase(os.path.abspath(str(path))) == src_key:
            raise OSError('unlink failed')
        return real_unlink(path, *args, **kwargs)

    def remove_src_on_cleanup_dst_hash(path, fp):
        ok = real_match(path, fp)
        if os.path.normcase(os.path.abspath(str(path))) == dst_key:
            state['dst_checks'] += 1
            if state['dst_checks'] == 3:
                real_unlink(str(src))
        return ok

    monkeypatch.setattr(os, 'link', lambda _s, _d: (_ for _ in ()).throw(OSError(errno_mod.EXDEV, 'exdev')))
    monkeypatch.setattr(os, 'unlink', fail_src_unlink)
    monkeypatch.setattr(limg, '_matches_fingerprint', remove_src_on_cleanup_dst_hash)
    with pytest.raises(limg._MoveHaltError):
        limg._move_file_exclusive(str(src), str(dst))
    assert state['dst_checks'] >= 3 and dst.read_bytes() == b'orig'


# ---------------------------------------------------------------------------
# Regression test for Codex L3 review round 35
# ---------------------------------------------------------------------------

def test_from_record_and_cleanup_reject_contradictory_dict_pending_and_owned(tmp_path):
    root = tmp_path / 'photos'
    dest = root.with_name('photos_good')
    root.mkdir()
    dest.mkdir()
    dict_path = dest / 'classes.txt'
    dict_data = b'cat\n'
    dict_path.write_bytes(dict_data)
    st = os.lstat(dict_path)
    fp = {'size': len(dict_data), 'sha256': hashlib.sha256(dict_data).hexdigest()}
    assert limg._ClassifyMoves.from_record({
        'state': 'in_progress',
        'moves': [],
        'target': 'good',
        'source_dir': str(root),
        'dest_dir': str(dest),
        'image_count': 0,
        'image_destinations': [],
        'fingerprints': {},
        'undo_attempted': [],
        'unresolved': [],
        'copied_dictionary': {
            'path': str(dict_path),
            **fp,
            'dict_owned': True,
            'dict_pending': True,
            'identity': [st.st_dev, st.st_ino],
        },
    }) is None

    moves = limg._ClassifyMoves(
        [],
        state='committed',
        target='good',
        source_dir=str(root),
        dest_dir=str(dest),
        copied_dictionary={
            'path': str(dict_path),
            **fp,
            'dict_owned': True,
            'dict_pending': True,
            '_identity': (st.st_dev, st.st_ino),
        },
    )
    _note, failed = limg._cleanup_classify_dictionary_detailed(moves, restored=True)
    assert failed is False and dict_path.read_bytes() == dict_data


# ---------------------------------------------------------------------------
# Regression test for Codex L3 review round 36
# ---------------------------------------------------------------------------

def test_dict_write_failure_persists_dict_only_entry_so_label_edit_does_not_block_undo(tmp_path, open_session, monkeypatch):
    import builtins
    root = tmp_path / 'photos'
    (a,) = _make_images(root, 'a.png')
    label = root / 'a.txt'
    label.write_bytes(b'0 0.5 0.5 0.4 0.4\n')
    (root / 'classes.txt').write_bytes(b'cat\n')
    dest_dict = root.with_name('photos_good') / 'classes.txt'
    session = open_session(root, root)
    win = session.window
    real_open, real_remove = builtins.open, os.remove
    dkey = os.path.normcase(os.path.abspath(str(dest_dict)))

    class _FailWrite:
        def __init__(self, fh):
            self._fh = fh
        def fileno(self):
            return self._fh.fileno()
        def write(self, _d):
            raise OSError('disk full')
        def flush(self):
            return self._fh.flush()
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return self._fh.__exit__(*a)

    monkeypatch.setattr(builtins, 'open', lambda p, m='r', *a, **k: _FailWrite(real_open(p, m, *a, **k))
                        if m == 'xb' and os.path.normcase(os.path.abspath(str(p))) == dkey
                        else real_open(p, m, *a, **k))
    monkeypatch.setattr(os, 'remove', lambda p, *a, **k: (_ for _ in ()).throw(PermissionError('locked'))
                        if os.path.normcase(os.path.abspath(str(p))) == dkey
                        else real_remove(p, *a, **k))
    win.classify_current_image('good')
    assert a.is_file() and dest_dict.is_file()
    assert len(win.classify_history) == 1 and list(win.classify_history[0]) == []

    label.write_bytes(b'0 0.25 0.25 0.2 0.2\n')
    monkeypatch.setattr(os, 'remove', real_remove)
    dest_dict.unlink()
    win.undo_classify()
    assert not win.classify_history


# ---------------------------------------------------------------------------
# Regression tests for Codex L3 review round 37
# ---------------------------------------------------------------------------

def test_partial_batch_undo_decrements_triage_count_per_restored_image_without_double_count(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    a, b = _make_images(root, 'a.png', 'b.png')
    session = open_session(root, root)
    win = session.window
    _select_rows(win, [a, b])
    win.classify_current_image('good')
    assert win._triage_counts['good'] == 2
    real_move = limg._move_file_exclusive

    def fail_b(src, dst, expected_fp=None):
        if Path(src).name == 'b.png':
            raise OSError('b locked')
        return real_move(src, dst, expected_fp=expected_fp)

    monkeypatch.setattr(limg, '_move_file_exclusive', fail_b)
    win.undo_classify()
    assert a.is_file() and win._triage_counts['good'] == 1
    assert win.classify_history[0]._triage_counted == 1
    win.undo_classify()
    assert win._triage_counts['good'] == 1
    monkeypatch.setattr(limg, '_move_file_exclusive', real_move)
    win.undo_classify()
    assert b.is_file() and win._triage_counts['good'] == 0 and not win.classify_history


def test_partial_batch_undo_reloads_external_active_image_when_last_open_dir_is_dest(tmp_path, monkeypatch):
    root = tmp_path / 'photos'
    a, b = _make_images(root, 'a.png', 'b.png')
    a_xml, b_xml = a.with_suffix('.xml'), b.with_suffix('.xml')
    _voc_file(a_xml, a, 'car', provenance=str(a))
    _voc_file(b_xml, b, 'bus', provenance=str(b))
    dest = root.with_name('photos_good')
    dest.mkdir()
    dst_a, dst_a_xml = dest / 'a.png', dest / 'a.xml'
    dst_b, dst_b_xml = dest / 'b.png', dest / 'b.xml'
    a_fp, a_xml_fp, b_fp, b_xml_fp = _fp(a), _fp(a_xml), _fp(b), _fp(b_xml)
    dst_a_xml.write_bytes(a_xml.read_bytes())
    a_xml.unlink()
    dst_b.write_bytes(b.read_bytes())
    b.unlink()
    dst_b_xml.write_bytes(b_xml.read_bytes())
    b_xml.unlink()
    settings_file = tmp_path / '.labelImgSettings.pkl'
    settings_file.write_bytes(pickle.dumps({
        SETTING_CLASSIFY_HISTORY: [{
            'state': 'undoing',
            'is_batch': True,
            'moves': [
                [str(dst_a), str(a)],
                [str(dst_a_xml), str(a_xml)],
                [str(dst_b), str(b)],
                [str(dst_b_xml), str(b_xml)],
            ],
            'target': 'good',
            'source_dir': str(root),
            'dest_dir': str(dest),
            'src_roots': {str(a): str(root), str(a_xml): str(root), str(b): str(root), str(b_xml): str(root)},
            'image_count': 2,
            'image_destinations': [str(dst_a), str(dst_b)],
            'fingerprints': {
                str(dst_a): a_fp, str(dst_a_xml): a_xml_fp, str(dst_b): b_fp, str(dst_b_xml): b_xml_fp,
            },
            'undo_attempted': [str(dst_a)],
            'unresolved': [],
            'copied_dictionary': None,
        }],
    }))
    win = _open_with_settings(tmp_path, dest, monkeypatch)
    try:
        win.default_save_dir = None
        win.load_file(str(a))
        assert win.file_path == str(a) and _canvas_labels(win) == []
        win.undo_classify()
        assert a_xml.is_file() and b.is_file()
        assert win.file_path == str(a) and _canvas_labels(win) == ['car']
    finally:
        win._settings_reset_in_progress = True
        win.close()


# ---------------------------------------------------------------------------
# Regression test for Codex L3 review round 38
# ---------------------------------------------------------------------------

def test_halted_batch_does_not_block_undo_while_active_image_remains_in_place(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    a, b = _make_images(root, 'a.png', 'b.png')
    session = open_session(root, root)
    win = session.window
    _select(win, b)
    _select_rows(win, [a, b])
    real_move = limg._move_file_exclusive

    def halt_b(src, dst, expected_fp=None):
        if Path(src) == b:
            raise limg._MoveHaltError('b halted')
        return real_move(src, dst, expected_fp=expected_fp)

    monkeypatch.setattr(limg, '_move_file_exclusive', halt_b)
    win.classify_current_image('good')
    assert (root.with_name('photos_good') / 'a.png').is_file()
    assert b.is_file() and win.file_path == str(b)
    assert len(win.classify_history) == 1

    monkeypatch.setattr(limg, '_move_file_exclusive', real_move)
    win.undo_classify()
    assert a.is_file() and b.is_file() and not win.classify_history


# ---------------------------------------------------------------------------
# Regression test for Codex L3 review round 40
# ---------------------------------------------------------------------------

def test_batch_undo_reloads_external_active_image_even_when_other_image_inserted(tmp_path, monkeypatch):
    root = tmp_path / 'photos'
    ext = tmp_path / 'ext'
    (a,) = _make_images(root, 'a.png')
    (c,) = _make_images(ext, 'c.png')
    c_xml = c.with_suffix('.xml')
    _voc_file(c_xml, c, 'truck', provenance=str(c))
    dest = root.with_name('photos_good')
    dest.mkdir()
    dst_a, dst_c, dst_c_xml = dest / 'a.png', dest / 'c.png', dest / 'c.xml'
    a_fp, c_fp, c_xml_fp = _fp(a), _fp(c), _fp(c_xml)
    dst_a.write_bytes(a.read_bytes())
    a.unlink()
    dst_c_xml.write_bytes(c_xml.read_bytes())
    c_xml.unlink()
    settings_file = tmp_path / '.labelImgSettings.pkl'
    settings_file.write_bytes(pickle.dumps({
        SETTING_CLASSIFY_HISTORY: [{
            'state': 'undoing',
            'is_batch': True,
            'moves': [
                [str(dst_a), str(a)],
                [str(dst_c), str(c)],
                [str(dst_c_xml), str(c_xml)],
            ],
            'target': 'good',
            'source_dir': str(root),
            'dest_dir': str(dest),
            'src_roots': {str(a): str(root), str(c): str(ext), str(c_xml): str(ext)},
            'image_count': 2,
            'image_destinations': [str(dst_a), str(dst_c)],
            'fingerprints': {str(dst_a): a_fp, str(dst_c): c_fp, str(dst_c_xml): c_xml_fp},
            'undo_attempted': [str(dst_c)],
            'unresolved': [],
            'copied_dictionary': None,
        }],
    }))
    win = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        win.default_save_dir = None
        win.load_file(str(c))
        assert win.file_path == str(c) and _canvas_labels(win) == []
        win.undo_classify()
        assert a.is_file() and c_xml.is_file()
        assert win.file_path == str(c) and _canvas_labels(win) == ['truck']
    finally:
        win._settings_reset_in_progress = True
        win.close()


# ---------------------------------------------------------------------------
# Regression tests for Claude L3 second_review findings (reparse & eviction)
# ---------------------------------------------------------------------------

def test_eviction_allows_committed_entries_after_dest_deleted_or_edited(tmp_path, open_session):
    root = tmp_path / 'photos'
    dest = root.with_name('photos_good')
    (img201,) = _make_images(root, 'new_201.png')
    edited_dest = tmp_path / 'edited_good'
    edited_dest.mkdir()
    fp = {'size': 3, 'sha256': hashlib.sha256(b'old').hexdigest()}
    cap = limg.MAX_PERSISTED_CLASSIFY_HISTORY
    entries = []
    for i in range(cap):
        s = root / ('old_%d.png' % i)
        if i == 1:
            d = edited_dest / ('old_%d.png' % i)
            d.write_bytes(b'user-edited')
            d_dir = edited_dest
        else:
            d = dest / ('old_%d.png' % i)
            d_dir = dest
        unresolved = (
            [{'dest': str(d), 'src': str(s), 'reason': 'live validation failed before eviction'}]
            if i == 0 else []
        )
        entries.append(limg._ClassifyMoves(
            [(str(d), str(s))], state='committed', target='good',
            source_dir=str(root), dest_dir=str(d_dir), src_roots={str(s): str(root)},
            image_count=1, image_destinations=[str(d)], fingerprints={str(d): fp},
            unresolved=unresolved,
        ))
    win = open_session(root, root).window
    win.classify_history = list(entries)
    _select(win, img201)
    win.classify_current_image('good')
    assert len(win.classify_history) == cap
    assert (dest / 'new_201.png').is_file()
    assert not win._classify_refused_image


def test_classify_and_undo_allow_non_surrogate_reparse_and_reject_surrogate(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    dest = root.with_name('photos_good')
    (a, b) = _make_images(root, 'a.png', 'b.png')
    win = open_session(root, root).window
    real_lstat, real_fstat = os.lstat, os.fstat
    target_paths = {os.path.normcase(os.path.abspath(str(p))) for p in (root, dest, a, dest / 'a.png')}
    surrogate_key = os.path.normcase(os.path.abspath(str(b)))

    class _AttrStat:
        def __init__(self, inner, tag):
            self._inner = inner
            self.st_file_attributes = limg._FILE_ATTRIBUTE_REPARSE_POINT
            self.st_reparse_tag = tag

        def __getattr__(self, name):
            return getattr(self._inner, name)

    def fake_lstat(path, *args, **kwargs):
        st = real_lstat(path, *args, **kwargs)
        key = os.path.normcase(os.path.abspath(str(path)))
        if key == surrogate_key:
            return _AttrStat(st, 0xA0000003)
        if key in target_paths:
            return _AttrStat(st, 0x9000001A)
        return st

    def fake_fstat(fd):
        return _AttrStat(real_fstat(fd), 0)

    monkeypatch.setattr(os, 'lstat', fake_lstat)
    monkeypatch.setattr(os, 'fstat', fake_fstat)
    _select(win, a)
    win.classify_current_image('good')
    assert (dest / 'a.png').is_file()
    win.undo_classify()
    assert a.is_file() and not win.classify_history

    _select(win, b)
    win.classify_current_image('good')
    assert b.is_file() and not (dest / 'b.png').exists()
    assert not win.classify_history


def test_classify_and_undo_allow_symlinked_ancestor_but_reject_interior_link(tmp_path, open_session):
    real_parent = tmp_path / 'real_parent'
    root = real_parent / 'photos'
    _make_images(root, 'a.png')
    outside = tmp_path / 'outside'
    outside.mkdir()
    parent_link = tmp_path / 'parent_link'
    interior_link = root / 'sub'

    def _link_dir(link, target):
        try:
            link.symlink_to(target, target_is_directory=True)
            return True
        except (NotImplementedError, OSError):
            if os.name != 'nt':
                return False
            res = subprocess.run(['cmd.exe', '/d', '/c', 'mklink', '/J', str(link), str(target)], capture_output=True)
            return res.returncode == 0

    if not _link_dir(parent_link, real_parent):
        pytest.skip('Directory symlinks and junctions unavailable')
    alias_root = parent_link / 'photos'
    alias_a = alias_root / 'a.png'
    win = open_session(alias_root, alias_root).window
    _select(win, alias_a)
    win.classify_current_image('good')
    assert (parent_link / 'photos_good' / 'a.png').is_file()
    win.undo_classify()
    assert alias_a.is_file() and not win.classify_history

    if _link_dir(interior_link, outside):
        escaped = alias_root / 'sub' / 'x.png'
        escaped.write_bytes(b'x')
        assert limg._validate_dir_binding(str(escaped), str(alias_root)) is not None

    dest_link = parent_link / 'photos_good'
    if dest_link.exists():
        dest_link.rmdir()
    if _link_dir(dest_link, outside):
        before_outside = list(outside.iterdir())
        _select(win, alias_a)
        win.classify_current_image('good')
        assert alias_a.is_file() and list(outside.iterdir()) == before_outside and not win.classify_history
        assert limg._validate_dir_binding(str(dest_link / 'a.png'), str(dest_link), forbid_root_link=True) is not None


def test_undo_reloads_active_image_for_manually_restored_sidecar(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    (a,) = _make_images(root, 'a.png')
    a_xml = a.with_suffix('.xml')
    _voc_file(a_xml, a, 'truck', provenance=str(a))
    dest = root.with_name('photos_good')
    dst_xml = dest / 'a.xml'
    win = open_session(root, root).window
    win.default_save_dir = None
    _select(win, a)
    win.classify_current_image('good')
    real_move = limg._move_file_exclusive

    def fail_xml(src, dst, expected_fp=None):
        if os.path.normcase(os.path.abspath(src)) == os.path.normcase(os.path.abspath(str(dst_xml))):
            raise OSError('sidecar temporarily locked')
        return real_move(src, dst, expected_fp=expected_fp)

    monkeypatch.setattr(limg, '_move_file_exclusive', fail_xml)
    win.undo_classify()
    assert a.is_file() and not a_xml.exists() and dst_xml.is_file()
    assert _canvas_labels(win) == []

    # User moves sidecar back manually between undo attempts.
    a_xml.write_bytes(dst_xml.read_bytes())
    dst_xml.unlink()
    prompts = []
    win.set_dirty()
    monkeypatch.setattr(win, 'may_continue', lambda: (prompts.append('cancel'), False)[1])
    win.undo_classify()
    assert prompts == ['cancel'] and win.classify_history and win.dirty

    monkeypatch.setattr(win, 'may_continue', lambda: (prompts.append('discard'), True)[1])
    win.undo_classify()
    assert prompts == ['cancel', 'discard']
    assert not win.classify_history and _canvas_labels(win) == ['truck']


def test_reconciled_sidecar_conflict_clear_prompts_and_reloads_active_image(tmp_path, monkeypatch):
    root = tmp_path / 'photos'
    a, b = _make_images(root, 'a.png', 'b.png')
    a_xml = a.with_suffix('.xml')
    _voc_file(a_xml, a, 'truck', provenance=str(a))
    dest = root.with_name('photos_good')
    dest.mkdir()
    dst_a, dst_b, dst_xml = dest / 'a.png', dest / 'b.png', dest / 'a.xml'
    a_fp, b_fp, xml_fp = _fp(a), _fp(b), _fp(a_xml)
    dst_xml.write_bytes(a_xml.read_bytes())
    settings_file = tmp_path / '.labelImgSettings.pkl'
    settings_file.write_bytes(pickle.dumps({
        SETTING_CLASSIFY_HISTORY: [{
            'state': 'undoing',
            'moves': [[str(dst_a), str(a)], [str(dst_b), str(b)], [str(dst_xml), str(a_xml)]],
            'target': 'good',
            'source_dir': str(root),
            'dest_dir': str(dest),
            'src_roots': {str(a): str(root), str(b): str(root), str(a_xml): str(root)},
            'image_count': 2,
            'image_destinations': [str(dst_a), str(dst_b)],
            'fingerprints': {str(dst_a): a_fp, str(dst_b): b_fp, str(dst_xml): xml_fp},
            'undo_attempted': [str(dst_a), str(dst_b), str(dst_xml)],
            'unresolved': [],
            'copied_dictionary': None,
        }],
    }))
    win = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        win.default_save_dir = None
        assert len(win.classify_history) == 1 and win.classify_history[0].unresolved
        # Simulate restored b.png missing from list alongside active a.png's cleared XML conflict.
        win.classify_history[0].insert(0, (str(dst_b), str(b)))
        win.classify_history[0].image_destinations.append(str(dst_b))
        win.classify_history[0].fingerprints[str(dst_b)] = b_fp
        win.classify_history[0].undo_attempted.add(str(dst_b))
        win._remove_images_from_list([str(b)])
        assert str(b) not in win.m_img_list
        _select(win, a)
        win.load_file(str(a))
        win.canvas.load_shapes([])
        win.set_dirty()
        dst_xml.unlink()

        prompts = []
        monkeypatch.setattr(win, 'may_continue', lambda: (prompts.append('cancel'), False)[1])
        win.undo_classify()
        assert prompts == ['cancel'] and win.classify_history and win.dirty

        monkeypatch.setattr(win, 'may_continue', lambda: (prompts.append('discard'), True)[1])
        win.undo_classify()
        assert prompts == ['cancel', 'discard']
        assert str(b) in win.m_img_list and win.file_path == str(a)
        assert not win.classify_history and _canvas_labels(win) == ['truck']
    finally:
        win._settings_reset_in_progress = True
        win.close()


def test_partial_undo_restart_retains_undoing_protection_against_eviction(tmp_path, monkeypatch):
    root = tmp_path / 'photos'
    (a,) = _make_images(root, 'a.png')
    a_xml = a.with_suffix('.xml')
    _voc_file(a_xml, a, 'truck', provenance=str(a))
    dest = root.with_name('photos_good')
    dest.mkdir()
    dst_a, dst_xml = dest / 'a.png', dest / 'a.xml'
    a_fp, xml_fp = _fp(a), _fp(a_xml)
    dst_xml.write_bytes(a_xml.read_bytes())
    a_xml.unlink()
    settings_file = tmp_path / '.labelImgSettings.pkl'
    settings_file.write_bytes(pickle.dumps({
        SETTING_CLASSIFY_HISTORY: [{
            'state': 'undoing',
            'moves': [[str(dst_a), str(a)], [str(dst_xml), str(a_xml)]],
            'target': 'good',
            'source_dir': str(root),
            'dest_dir': str(dest),
            'src_roots': {str(a): str(root), str(a_xml): str(root)},
            'image_count': 1,
            'image_destinations': [str(dst_a)],
            'fingerprints': {str(dst_a): a_fp, str(dst_xml): xml_fp},
            'undo_attempted': [str(dst_a)],
            'unresolved': [],
            'copied_dictionary': None,
        }],
    }))
    win = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        entry = win.classify_history[0]
        assert entry.state == 'undoing' and entry.is_protected is True
        cap = limg.MAX_PERSISTED_CLASSIFY_HISTORY
        padding = [
            limg._ClassifyMoves(
                [(str(dest / ('c_%d.png' % i)), str(root / ('c_%d.png' % i)))],
                state='committed', target='good', source_dir=str(root), dest_dir=str(dest),
                image_count=1, image_destinations=[str(dest / ('c_%d.png' % i))],
                fingerprints={str(dest / ('c_%d.png' % i)): {'size': 1, 'sha256': '0' * 64}},
            )
            for i in range(cap)
        ]
        trimmed, _blocked = win._enforce_classify_history_limit([entry, *padding], incoming_protected=True)
        assert entry in trimmed
    finally:
        win._settings_reset_in_progress = True
        win.close()


def test_partial_in_progress_batch_retains_protection_across_two_restarts(tmp_path, monkeypatch):
    root = tmp_path / 'photos'
    a, b = _make_images(root, 'a.png', 'b.png')
    dest = root.with_name('photos_good')
    dest.mkdir()
    dst_a, dst_b = dest / 'a.png', dest / 'b.png'
    a_fp, b_fp = _fp(a), _fp(b)
    dst_a.write_bytes(a.read_bytes())  # Both a and dst_a exist on Restart 1 (conflict); b is source-only.
    settings_file = tmp_path / '.labelImgSettings.pkl'
    settings_file.write_bytes(pickle.dumps({
        SETTING_CLASSIFY_HISTORY: [{
            'state': 'in_progress',
            'is_batch': True,
            'moves': [[str(dst_a), str(a)], [str(dst_b), str(b)]],
            'target': 'good',
            'source_dir': str(root),
            'dest_dir': str(dest),
            'src_roots': {str(a): str(root), str(b): str(root)},
            'image_count': 2,
            'image_destinations': [str(dst_a), str(dst_b)],
            'fingerprints': {str(dst_a): a_fp, str(dst_b): b_fp},
            'undo_attempted': [],
            'unresolved': [],
            'copied_dictionary': None,
        }],
    }))
    win1 = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        assert win1.classify_history[0].state == 'in_progress'
        assert win1.classify_history[0].partial_recovery is True
        assert win1.classify_history[0].unresolved
    finally:
        win1._settings_reset_in_progress = True
        win1.close()

    a.unlink()  # Resolve conflict before Restart 2.
    win2 = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        entry = win2.classify_history[0]
        assert entry.state == 'in_progress' and entry.partial_recovery is True
        assert not entry.unresolved and entry.is_protected is True
        cap = limg.MAX_PERSISTED_CLASSIFY_HISTORY
        padding = [
            limg._ClassifyMoves(
                [(str(dest / ('p_%d.png' % i)), str(root / ('p_%d.png' % i)))],
                state='committed', target='good', source_dir=str(root), dest_dir=str(dest),
                image_count=1, image_destinations=[str(dest / ('p_%d.png' % i))],
                fingerprints={str(dest / ('p_%d.png' % i)): {'size': 1, 'sha256': '0' * 64}},
            )
            for i in range(cap)
        ]
        trimmed, _blocked = win2._enforce_classify_history_limit([entry, *padding], incoming_protected=True)
        assert entry in trimmed
    finally:
        win2._settings_reset_in_progress = True
        win2.close()


def test_batch_classify_matches_active_image_across_symlinked_ancestor_and_real_path(tmp_path, open_session, monkeypatch):
    real_parent = tmp_path / 'real_parent'
    root = real_parent / 'photos'
    real_a, _real_b = _make_images(root, 'a.png', 'b.png')
    parent_link = tmp_path / 'parent_link'
    try:
        parent_link.symlink_to(real_parent, target_is_directory=True)
    except (NotImplementedError, OSError):
        if os.name != 'nt':
            pytest.skip('Directory symlinks unavailable')
        res = subprocess.run(['cmd.exe', '/d', '/c', 'mklink', '/J', str(parent_link), str(real_parent)], capture_output=True)
        if res.returncode != 0:
            pytest.skip('Directory junctions unavailable')
    alias_root = parent_link / 'photos'
    win = open_session(alias_root, alias_root).window
    win.load_file(str(alias_root / 'a.png'))
    win.file_path = str(real_a)
    win.set_dirty()
    prompts = []
    monkeypatch.setattr(win, 'may_continue', lambda: (prompts.append('cancel'), False)[1])
    _select_rows(win, [alias_root / 'a.png', alias_root / 'b.png'])
    win.classify_current_image('good')
    assert prompts == ['cancel'] and real_a.is_file() and win.dirty

    monkeypatch.setattr(win, 'may_continue', lambda: (prompts.append('discard') if win.dirty else None, True)[1])
    _select_rows(win, [alias_root / 'a.png', alias_root / 'b.png'])
    win.classify_current_image('good')
    assert prompts == ['cancel', 'discard']
    assert not real_a.exists() and win.file_path != str(real_a)


def test_committed_rollback_conflict_clears_when_dest_restored_to_original(tmp_path, monkeypatch):
    root = tmp_path / 'photos'
    dest = root.with_name('photos_good')
    dest.mkdir()
    (a,) = _make_images(root, 'a.png')
    a_fp = _fp(a)
    dst_a = dest / 'a.png'
    settings_file = tmp_path / '.labelImgSettings.pkl'
    settings_file.write_bytes(pickle.dumps({
        SETTING_CLASSIFY_HISTORY: [{
            'state': 'committed',
            'moves': [[str(dst_a), str(a)]],
            'target': 'good',
            'source_dir': str(root),
            'dest_dir': str(dest),
            'src_roots': {str(a): str(root)},
            'image_count': 1,
            'image_destinations': [str(dst_a)],
            'fingerprints': {str(dst_a): a_fp},
            'undo_attempted': [],
            'unresolved': [{
                'dest': str(dst_a),
                'src': str(a),
                'reason': 'original path occupied while verified destination survives',
            }],
            'copied_dictionary': None,
        }],
    }))
    win = _open_with_settings(tmp_path, root, monkeypatch)
    try:
        assert win.classify_history == []
        entry = limg._ClassifyMoves(
            [(str(dst_a), str(a))], state='committed', target='good',
            source_dir=str(root), dest_dir=str(dest), src_roots={str(a): str(root)},
            image_count=1, image_destinations=[str(dst_a)], fingerprints={str(dst_a): a_fp},
            unresolved=[{
                'dest': str(dst_a), 'src': str(a),
                'reason': 'original path occupied while verified destination survives',
            }],
        )
        cap = limg.MAX_PERSISTED_CLASSIFY_HISTORY
        padding = [limg._ClassifyMoves([(str(dest / ('p_%d.png' % i)), str(root / ('p_%d.png' % i)))], state='in_progress', target='good', source_dir=str(root), dest_dir=str(dest), image_count=0, image_destinations=[]) for i in range(cap)]
        trimmed, blocked = win._enforce_classify_history_limit([entry, *padding], incoming_protected=True)
        assert blocked is None and entry not in trimmed
        entry2 = limg._ClassifyMoves(
            [(str(dst_a), str(a))], state='committed', target='good',
            source_dir=str(root), dest_dir=str(dest), src_roots={str(a): str(root)},
            image_count=1, image_destinations=[str(dst_a)], fingerprints={str(dst_a): a_fp},
            unresolved=[{
                'dest': str(dst_a), 'src': str(a),
                'reason': 'original path occupied while verified destination survives',
            }],
        )
        win.classify_history = [entry2]
        win.undo_classify()
        assert win.classify_history == []
        dest.rmdir()
        mk_ip = lambda: limg._ClassifyMoves([(str(dst_a), str(a))], state='in_progress', target='good', source_dir=str(root), dest_dir=str(dest), src_roots={str(a): str(root)}, image_count=1, image_destinations=[str(dst_a)], fingerprints={str(dst_a): a_fp}, unresolved=[{'dest': str(dst_a), 'src': str(a), 'reason': 'destination missing/unverified or partial file remains'}])
        assert limg._reconcile_classify_entry(mk_ip())[0] is False
        win.classify_history = [mk_ip()]
        win.undo_classify()
        assert win.classify_history == []
    finally:
        win._settings_reset_in_progress = True
        win.close()


def test_partial_rollback_dict_eviction_and_undo_alias_dest_sync(tmp_path, open_session, monkeypatch):
    real_parent = tmp_path / 'rp'
    root = real_parent / 'photos'
    dest = real_parent / 'photos_good'
    (a,) = _make_images(root, 'a.png')
    a_xml = a.with_suffix('.xml')
    _voc_file(a_xml, a, 'cat', provenance=str(a))
    a_fp = _fp(a)
    win = open_session(root, root).window
    real_move = limg._move_file_exclusive

    def split_fail(src, dst, expected_fp=None):
        if Path(src) == a_xml or Path(dst) == a:
            raise OSError('locked')
        return real_move(src, dst, expected_fp=expected_fp)

    monkeypatch.setattr(limg, '_move_file_exclusive', split_fail)
    _select(win, a)
    win.classify_current_image('good')
    rec = win.classify_history[0]
    assert rec.state == 'in_progress' and rec.partial_recovery is True
    monkeypatch.setattr(limg, '_move_file_exclusive', real_move)
    d_path = dest / 'classes.txt'
    d_path.write_bytes(b'cat\n')
    d_st = os.lstat(d_path)
    dst_a = dest / 'a.png'
    dict_entry = limg._ClassifyMoves(
        [(str(dst_a), str(a))], state='committed', target='good',
        source_dir=str(root), dest_dir=str(dest), src_roots={str(a): str(root)},
        image_count=1, image_destinations=[str(dst_a)], fingerprints={str(dst_a): a_fp},
        unresolved=[{'dest': str(dst_a), 'src': str(a), 'reason': 'original path occupied while verified destination survives'}],
        copied_dictionary={'path': str(d_path), 'size': 4, 'sha256': hashlib.sha256(b'cat\n').hexdigest(), 'dict_owned': True, '_identity': (d_st.st_dev, d_st.st_ino)},
    )
    a.write_bytes(dst_a.read_bytes())
    dst_a.unlink()
    cap = limg.MAX_PERSISTED_CLASSIFY_HISTORY
    pad = [limg._ClassifyMoves([(str(dest / ('x%d.png' % i)), str(root / ('x%d.png' % i)))], state='in_progress', target='good', source_dir=str(root), dest_dir=str(dest), image_count=0, image_destinations=[]) for i in range(cap)]
    trimmed, _ = win._enforce_classify_history_limit([dict_entry, *pad], incoming_protected=True)
    assert dict_entry in trimmed and dict_entry.state == 'in_progress' and not dict_entry.unresolved
    assert limg._ClassifyMoves.from_record(dict_entry.to_record()) is not None
    link = tmp_path / 'lk'
    try:
        link.symlink_to(real_parent, target_is_directory=True)
    except (NotImplementedError, OSError):
        if os.name != 'nt' or subprocess.run(['cmd.exe', '/d', '/c', 'mklink', '/J', str(link), str(real_parent)], capture_output=True).returncode != 0:
            pytest.skip('dir link unavailable')
    win.classify_history = []
    _select(win, a)
    win.classify_current_image('good')
    alias_dest = link / 'photos_good'
    win.open_dir_dialog(dir_path=str(alias_dest), silent=True)
    win.load_file(str(alias_dest / 'a.png'))
    win.undo_classify()
    assert str(alias_dest / 'a.png') not in win.m_img_list and win.file_path != str(alias_dest / 'a.png')
    win.open_dir_dialog(dir_path=str(link / 'photos'), silent=True)
    win._insert_images_into_list([str(a)])
    assert len(win.m_img_list) == 1
    (b,) = _make_images(root, 'b.png')
    win.open_dir_dialog(dir_path=str(root), silent=True)
    _select_rows(win, [a, b])
    win.classify_current_image('good')
    win.open_dir_dialog(dir_path=str(dest), silent=True)
    win._remove_images_from_list([str(dest / 'b.png')])
    win.file_path = str(dest / 'b.png')
    win.undo_classify()
    assert str(dest / 'a.png') not in win.m_img_list and win.file_path != str(dest / 'b.png')


def test_from_record_rejects_embedded_nul_paths(tmp_path):
    r, d = str(tmp_path / 'photos'), str(tmp_path / 'photos_good')
    base = {'state': 'in_progress', 'target': 'good', 'source_dir': r, 'dest_dir': d, 'src_roots': {}, 'image_count': 1, 'image_destinations': [str(tmp_path / 'photos_good' / 'a.png')], 'fingerprints': {str(tmp_path / 'photos_good' / 'a.png'): {'size': 1, 'sha256': '0' * 64}}, 'moves': [[str(tmp_path / 'photos_good' / 'a.png'), str(tmp_path / 'photos' / 'a.png')]], 'undo_attempted': [], 'unresolved': [], 'copied_dictionary': None}
    assert limg._ClassifyMoves.from_record({**base, 'source_dir': r + '\x00'}) is None
    assert limg._ClassifyMoves.from_record({**base, 'dest_dir': d + '\x00'}) is None
    assert limg._ClassifyMoves.from_record({**base, 'moves': [[str(tmp_path / 'photos_good' / 'a\x00.png'), str(tmp_path / 'photos' / 'a.png')]]}) is None


def test_partial_rollback_reloads_clean_active_image_when_sidecar_missing(tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    a, b = _make_images(root, 'a.png', 'b.png')
    a_xml = a.with_suffix('.xml')
    _voc_file(a_xml, a, 'cat', provenance=str(a))
    win = open_session(root, root).window
    win.default_save_dir = None
    _select(win, a)
    assert _canvas_labels(win) == ['cat'] and not win.dirty
    real_move = limg._move_file_exclusive
    monkeypatch.setattr(limg, '_move_file_exclusive', lambda s, d, expected_fp=None: (_ for _ in ()).throw(OSError('fail')) if Path(s) == b or Path(d) == a_xml else real_move(s, d, expected_fp=expected_fp))
    _select_rows(win, [a, b])
    win.classify_current_image('good')
    assert a.is_file() and not a_xml.exists() and win.file_path == str(a) and _canvas_labels(win) == []
