import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from html import unescape
from unittest import mock

import pytest

dir_name = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, os.path.join(dir_name, '..'))

from PySide6.QtWidgets import QApplication, QMessageBox

# QApplication is a process-wide singleton; create it once at import so every
# test module (and get_main_app, which reuses an existing instance) shares it.
APP = QApplication.instance() or QApplication([])

from PySide6.QtGui import QImage

from labelImg import get_main_app
from test_file_ops import _record_image_loads, record_file_op_dialogs
from test_save_integrity import (_answer_prompt, _canvas_labels, _edit, _make_images,
                                _select, _voc_file, open_session, qt_app)


def test_classify_loads_only_the_successor_in_sorted_order(
        tmp_path, open_session, monkeypatch, record_file_op_dialogs):
    root = tmp_path / 'photos'
    first, image, successor, other = _make_images(root, 'a.png', 'b.png', 'c.png', 'd.png')
    session = open_session(root, root)
    window = session.window
    _select(window, image)
    window.assist._uncertainty = {str(other): 0.9, str(image): 0.8, str(successor): 0.7}
    window.assist._invalidate_ranks()
    assert window.assist.sort_by_uncertainty()
    assert window.m_img_list == [str(other), str(image), str(successor), str(first)]
    dialogs = record_file_op_dialogs()
    loads = _record_image_loads(window, monkeypatch)

    window.classify_current_image('good')

    assert loads == [str(successor)]
    assert window.file_path == str(successor) and window.cur_img_idx == 1
    assert window.file_list_widget.currentRow() == 1
    assert window.m_img_list == [str(other), str(successor), str(first)]
    assert not dialogs and not session.errors


def test_undo_loads_and_selects_restored_nonzero_row(tmp_path, open_session, monkeypatch, record_file_op_dialogs):
    root = tmp_path / 'photos'
    first, image, successor = _make_images(root, 'a.png', 'b.png', 'c.png')
    session = open_session(root, root)
    window = session.window
    _select(window, image)
    dialogs = record_file_op_dialogs()
    window.classify_current_image('good')
    assert window.file_path == str(successor)
    loads = _record_image_loads(window, monkeypatch)

    window.undo_classify()

    assert loads == [str(image)]
    assert window.file_path == str(image) and window.cur_img_idx == 1
    assert window.file_list_widget.currentRow() == 1
    assert window.file_list_widget.currentItem().isSelected()
    assert window.m_img_list == [str(first), str(image), str(successor)]
    assert not dialogs and not session.errors


def test_import_and_uncertainty_reorder_use_navigation_helper(tmp_path, open_session):
    root = tmp_path / 'photos'
    first, second = _make_images(root, 'a.png', 'b.png')
    window = open_session(root, root).window
    with mock.patch.object(window, 'set_image_list_position', wraps=window.set_image_list_position) as position:
        window.import_dir_images(str(root))
        position.assert_has_calls([mock.call(0, images=[str(first), str(second)]), mock.call(0)])
        position.reset_mock()
        window.assist._uncertainty = {str(second): 0.9, str(first): 0.2}
        window.assist._invalidate_ranks()
        assert window.assist.sort_by_uncertainty()

    position.assert_called_once_with(1)
    assert window.file_path == str(first) == window.m_img_list[window.cur_img_idx]


@pytest.mark.parametrize('failed_move', ['image', 'label'])
def test_classify_failed_move_reloads_discarded_edits(
        tmp_path, open_session, monkeypatch, record_file_op_dialogs, failed_move):
    root = tmp_path / 'photos'
    image, _ = _make_images(root, 'a.png', 'b.png')
    label = image.with_suffix('.xml')
    _voc_file(label, image, 'original')
    session = open_session(root, root)
    window = session.window
    _edit(session, ['original'], 'pending')
    before = image.read_bytes(), label.read_bytes()
    dialogs = record_file_op_dialogs(warning=QMessageBox.No)
    loads = _record_image_loads(window, monkeypatch)
    failed_source = str(image if failed_move == 'image' else label)
    import labelImg as _limg
    real_move = _limg._move_file_exclusive

    def move(src, dst, expected_fp=None):
        if src == failed_source:
            raise OSError('injected move failure')
        return real_move(src, dst, expected_fp=expected_fp)

    monkeypatch.setattr(_limg, '_move_file_exclusive', move)
    window.classify_current_image('good')

    assert loads == [str(image)]
    assert window.file_path == str(image) and _canvas_labels(window) == ['original'] and not window.dirty
    assert (image.read_bytes(), label.read_bytes()) == before and not root.with_name('photos_good').exists()
    assert dialogs == ['warning'] and not window.classify_history
    if failed_move == 'image':
        message = window.statusBar().currentMessage()
        assert 'Move failed' in message and not session.errors
    else:
        [(title, message)] = session.errors
        assert title == 'Classify failed' and 'Reverted' in message
    assert 'Unsaved edits were discarded' in message


@pytest.mark.parametrize('destination', ['dot-dot', 'directory-alias', 'case-variant'])
def test_classify_refuses_destination_inside_open_tree(
        tmp_path, open_session, monkeypatch, record_file_op_dialogs, destination):
    root = tmp_path / 'photos'
    image, _ = _make_images(root, 'a.png', 'b.png')
    _voc_file(image.with_suffix('.xml'), image, 'original')
    inside = root / 'review'
    inside.mkdir()
    sibling = tmp_path / 'photos_good'
    if destination == 'directory-alias':
        try:
            sibling.symlink_to(inside, target_is_directory=True)
        except (NotImplementedError, OSError) as error:
            if os.name != 'nt':
                pytest.skip('Directory symlink unavailable: %s' % error)
            junction = subprocess.run(['cmd.exe', '/d', '/c', 'mklink', '/J', str(sibling), str(inside)],
                                      capture_output=True)
            if junction.returncode:
                pytest.skip('Directory symlink and junction unavailable')
        target = 'good'
        proposed = str(sibling)
    else:
        sibling.mkdir()
        if destination == 'case-variant':
            probe = tmp_path / 'caseProbe'
            probe.write_text('probe', encoding='utf-8')
            if not (tmp_path / 'CASEPROBE').exists():
                pytest.skip('Case-variant paths are distinct on this filesystem')
        spelling = 'PHOTOS' if destination == 'case-variant' else 'photos'
        target = os.path.join('good', '..', spelling, 'review')
        proposed = os.path.join(str(tmp_path), 'photos_' + target)
    session = open_session(root, root)
    dialogs = record_file_op_dialogs()
    before = {path: path.read_bytes() for path in root.rglob('*') if path.is_file()}

    session.window.classify_current_image(target)

    assert {path: path.read_bytes() for path in root.rglob('*') if path.is_file()} == before
    assert list(sibling.iterdir()) == [] and not session.window.classify_history
    assert session.window.file_path == str(image) and not dialogs
    [(title, message)] = session.errors
    assert title == 'Classify failed' and proposed in unescape(message) and 'inside' in message


def test_classify_discards_dirty_edits_without_writing_and_leaves_successor_clean(
        tmp_path, open_session, monkeypatch):
    root = tmp_path / 'photos'
    first, second = _make_images(root, 'a.png', 'b.png')
    first_label = first.with_suffix('.xml')
    _voc_file(first_label, first, 'original')
    original = first_label.read_bytes()
    session = open_session(root, root)
    window = session.window
    _edit(session, ['original'], 'pending')
    prompts = []
    _answer_prompt(monkeypatch, prompts, QMessageBox.No)

    window.classify_current_image('good')

    moved_image = root.with_name(root.name + '_good') / first.name
    moved_label = moved_image.with_suffix('.xml')
    assert moved_image.is_file() and moved_label.read_bytes() == original
    assert not first.exists() and not first_label.exists()
    assert window.file_path == str(second) and not window.dirty
    assert prompts == ['prompt']
    assert window.classify_history
    assert not session.errors


@pytest.mark.parametrize('failure_mode', ['missing-source', 'unreadable-image'])
def test_classify_discarded_edit_stays_clean_after_failed_move(
        tmp_path, open_session, monkeypatch, failure_mode):
    root = tmp_path / 'photos'
    first, _ = _make_images(root, 'a.png', 'b.png')
    first_label = first.with_suffix('.xml')
    _voc_file(first_label, first, 'original')
    original = first_label.read_bytes()
    session = open_session(root, root)
    window = session.window
    _edit(session, ['original'], 'pending')
    prompts = []
    _answer_prompt(monkeypatch, prompts, QMessageBox.No)

    import labelImg as _limg
    real_move = _limg._move_file_exclusive

    def delete_source_then_fail(source, destination, expected_fp=None):
        if source == str(first):
            if failure_mode == 'missing-source':
                os.remove(source)
            else:
                first.write_bytes(b'invalid image')
            raise OSError('injected move failure after deleting source')
        return real_move(source, destination, expected_fp=expected_fp)

    monkeypatch.setattr(_limg, '_move_file_exclusive', delete_source_then_fail)
    window.classify_current_image('good')

    assert prompts == ['prompt']
    assert window.dirty is False and window.file_path is None
    assert first_label.read_bytes() == original
    assert not list(root.with_name('photos_good').glob('*.xml'))


def test_directory_rescan_uses_clamped_index_when_preferred_path_is_absent(
        tmp_path, open_session):
    root = tmp_path / 'photos'
    first, second = _make_images(root, 'a.png', 'b.png')
    window = open_session(root, root).window

    window.import_dir_images(str(root), already_confirmed=True, index=1,
                              preferred_path=str(root / 'gone.png'))

    assert window.m_img_list == [str(first), str(second)]
    assert window.cur_img_idx == 1 and window.file_path == str(second)


def test_empty_directory_rescan_clamps_index_to_zero(tmp_path, open_session):
    root = tmp_path / 'photos'
    root.mkdir()
    window = open_session(root, root).window

    window.import_dir_images(str(root), already_confirmed=True, index=7)

    assert window.m_img_list == [] and window.cur_img_idx == 0


def test_classify_resolves_open_root_alias_before_inside_tree_check(tmp_path, open_session):
    real_root = tmp_path / 'photos-real'
    image, _ = _make_images(real_root, 'a.png', 'b.png')
    (real_root / 'review').mkdir()
    root_alias = tmp_path / 'photos'
    try:
        root_alias.symlink_to(real_root, target_is_directory=True)
    except (NotImplementedError, OSError) as error:
        pytest.skip('Directory symlink unavailable: %s' % error)
    destination_alias = tmp_path / 'photos_good'
    try:
        destination_alias.symlink_to(real_root / 'review', target_is_directory=True)
    except (NotImplementedError, OSError) as error:
        pytest.skip('Directory symlink unavailable: %s' % error)
    session = open_session(root_alias, root_alias)
    before = {path: path.read_bytes() for path in real_root.rglob('*') if path.is_file()}

    session.window.classify_current_image('good')

    assert {path: path.read_bytes() for path in real_root.rglob('*') if path.is_file()} == before
    assert session.window.file_path == str(root_alias / image.name)
    assert not session.window.classify_history
    assert session.errors and 'inside' in session.errors[0][1]


class TestClassifyWorkflow(unittest.TestCase):
    """End-to-end tests for the fork's g/b triage feature: atomic image+label
    moves, rollback on failure, and Ctrl+Z undo."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.join(self.tmp.name, 'photos')
        self.good_dir = self.dir + '_good'
        os.makedirs(self.dir)
        for stem in ('a', 'b', 'c'):
            img = QImage(16, 16, QImage.Format_RGB32)
            img.fill(0xffffffff)
            img.save(os.path.join(self.dir, stem + '.png'))
            with open(os.path.join(self.dir, stem + '.xml'), 'w') as f:
                f.write('<annotation></annotation>')
        self.win = None
        self.launch()

    def launch(self, classify_targets=None):
        """Open the directory the same way the CLI does (fork keeps the CLI
        dir ahead of any remembered lastOpenDir). expanduser is patched for
        the construction window so Settings() reads a fresh pickle from tmp —
        the developer's real ~/.labelImgSettings.pkl must steer neither
        construction (read) nor teardown (write)."""
        if self.win is not None:
            self.win.close()
        if classify_targets is not None:
            from libs.settings import Settings
            from libs.constants import SETTING_CLASSIFY_TARGETS
            seeded = Settings()
            seeded.path = os.path.join(self.tmp.name, '.labelImgSettings.pkl')
            seeded[SETTING_CLASSIFY_TARGETS] = classify_targets
            seeded.save()
        with mock.patch('os.path.expanduser', return_value=self.tmp.name):
            self.app, self.win = get_main_app([sys.argv[0], self.dir])
        self.win.settings.path = os.path.join(self.tmp.name, 'settings.pkl')
        # Error dialogs would block the test run — record them instead.
        self.errors = []
        self.win.error_message = lambda title, msg: self.errors.append((title, msg))

    def tearDown(self):
        self.win.close()
        self.tmp.cleanup()

    def path(self, base, name):
        return os.path.join(base, name)

    def test_startup_imports_cli_dir(self):
        self.assertEqual(3, len(self.win.m_img_list))
        self.assertEqual(self.path(self.dir, 'a.png'), self.win.file_path)

    def test_classify_moves_image_with_label_and_advances(self):
        self.win.classify_current_image('good')

        self.assertTrue(os.path.isfile(self.path(self.good_dir, 'a.png')))
        self.assertTrue(os.path.isfile(self.path(self.good_dir, 'a.xml')))
        self.assertFalse(os.path.exists(self.path(self.dir, 'a.png')))
        self.assertFalse(os.path.exists(self.path(self.dir, 'a.xml')))
        # advanced to the next image, list rescanned
        self.assertEqual(self.path(self.dir, 'b.png'), self.win.file_path)
        self.assertEqual(2, len(self.win.m_img_list))
        # one history entry holding both moves (image first)
        self.assertEqual(1, len(self.win.classify_history))
        self.assertEqual(2, len(self.win.classify_history[0]))
        self.assertEqual([], self.errors)

    def test_classify_leaves_the_shared_coco_dataset_in_place_and_says_so(self):
        # COCO is a DATASET-level format: the boxes live in one json shared by
        # every image, not in a sidecar named after this one. Two things must
        # hold. (1) The dataset must not be moved: with a target the user picked
        # as `a.json` (Export COCO...), the sidecar loop's `stem + ext` match
        # would otherwise drag the whole dataset — every other image's boxes —
        # into photos_good. (2) The user has to be told the boxes stayed behind,
        # rather than discovering it later.
        import json
        from libs.labelFile import LabelFileFormat

        dataset = self.path(self.dir, 'a.json')  # worst case: stem == image stem
        with open(dataset, 'w', encoding='utf-8') as f:
            json.dump({'images': [{'id': 1, 'file_name': 'a.png', 'width': 16, 'height': 16}],
                       'annotations': [], 'categories': []}, f)
        self.win.label_file_format = LabelFileFormat.COCO
        self.win.coco_dataset_path = dataset

        self.win.classify_current_image('good')

        self.assertTrue(os.path.isfile(dataset), 'the shared COCO dataset was moved away')
        self.assertFalse(os.path.exists(self.path(self.good_dir, 'a.json')))
        self.assertTrue(os.path.isfile(self.path(self.good_dir, 'a.png')))
        self.assertIn('COCO dataset entry left in place',
                      self.win.statusBar().currentMessage())
        self.assertEqual([], self.errors)

    def test_classify_renames_on_collision(self):
        os.makedirs(self.good_dir)
        with open(self.path(self.good_dir, 'a.png'), 'w') as f:
            f.write('occupied')

        self.win.classify_current_image('good')

        self.assertTrue(os.path.isfile(self.path(self.good_dir, 'a_1.png')))
        self.assertTrue(os.path.isfile(self.path(self.good_dir, 'a_1.xml')))
        # the pre-existing file is untouched
        with open(self.path(self.good_dir, 'a.png')) as f:
            self.assertEqual('occupied', f.read())
        self.assertEqual([], self.errors)

    def test_classify_rolls_back_atomically_when_label_move_fails(self):
        import labelImg as _limg
        real_move = _limg._move_file_exclusive

        def failing_move(src, dst, *args, **kwargs):
            # Fail only the outbound label move; rollback moves (back into
            # the source dir) must still succeed.
            if src.endswith('a.xml') and os.path.dirname(dst) == self.good_dir:
                raise OSError('disk full')
            return real_move(src, dst, *args, **kwargs)

        with mock.patch('labelImg._move_file_exclusive', side_effect=failing_move):
            self.win.classify_current_image('good')

        # image and label are both back (or never left) — no half-moved pair
        self.assertTrue(os.path.isfile(self.path(self.dir, 'a.png')))
        self.assertTrue(os.path.isfile(self.path(self.dir, 'a.xml')))
        # the freshly created, now-empty target dir was cleaned up
        self.assertFalse(os.path.exists(self.good_dir))
        # nothing recorded as undoable, user was told, current image unchanged
        self.assertEqual([], self.win.classify_history)
        self.assertEqual(1, len(self.errors))
        self.assertIn('Reverted', self.errors[0][1])
        self.assertEqual(self.path(self.dir, 'a.png'), self.win.file_path)

    def test_undo_classify_restores_pair(self):
        self.win.classify_current_image('good')
        self.assertEqual(self.path(self.dir, 'b.png'), self.win.file_path)

        self.win.undo_classify()

        self.assertTrue(os.path.isfile(self.path(self.dir, 'a.png')))
        self.assertTrue(os.path.isfile(self.path(self.dir, 'a.xml')))
        self.assertFalse(os.path.exists(self.path(self.good_dir, 'a.png')))
        self.assertEqual([], self.win.classify_history)
        # the restored image becomes current again
        self.assertEqual(self.path(self.dir, 'a.png'), self.win.file_path)
        self.assertEqual(3, len(self.win.m_img_list))

    def test_default_categories_are_good_and_bad(self):
        self.assertEqual([('g', 'good'), ('b', 'bad')], self.win.classify_targets)
        self.assertEqual(['g', 'b'],
                         [a.shortcut().toString().lower() for a in self.win.classify_actions])

    def test_custom_categories_from_settings(self):
        self.launch(classify_targets=[('r', 'review'), ('t', 'trash')])

        self.assertEqual([('r', 'review'), ('t', 'trash')], self.win.classify_targets)
        self.assertEqual(['r', 't'],
                         [a.shortcut().toString().lower() for a in self.win.classify_actions])
        # image is loaded, so the actions are enabled via onLoadActive
        self.assertTrue(all(a.isEnabled() for a in self.win.classify_actions))

        self.win.classify_current_image('review')
        self.assertTrue(os.path.isfile(self.path(self.dir + '_review', 'a.png')))
        self.assertTrue(os.path.isfile(self.path(self.dir + '_review', 'a.xml')))
        self.assertEqual([], self.errors)

    def test_non_ascii_and_percent_category_name_is_used_literally(self):
        category = '검수 % 완료'
        self.launch(classify_targets=[('p', category)])
        [action] = self.win.classify_actions
        self.assertEqual('Classify %s (p → _%s)' % (category.capitalize(), category), action.text())
        self.assertIn('p', action.shortcut().toString().lower())

        self.win.classify_current_image(category)

        destination = self.dir + '_' + category
        self.assertTrue(os.path.isfile(self.path(destination, 'a.png')))
        self.assertTrue(os.path.isfile(self.path(destination, 'a.xml')))
        self.assertEqual([], self.errors)

    def test_edit_categories_rebuilds_actions_live(self):
        with mock.patch('labelImg.QInputDialog.getMultiLineText',
                        return_value=('k keep\nx trash', True)):
            self.win.edit_classify_categories()

        self.assertEqual([('k', 'keep'), ('x', 'trash')], self.win.classify_targets)
        self.assertEqual(['k', 'x'],
                         [a.shortcut().toString().lower() for a in self.win.classify_actions])
        # rebuilt actions are live: in the File menu, enabled, and undoable set
        menu_actions = self.win.menus.file.actions()
        for act in self.win.classify_actions:
            self.assertIn(act, menu_actions)
            self.assertTrue(act.isEnabled())
            self.assertIn(act, self.win.actions.onLoadActive)
        # persisted for the next session
        from libs.constants import SETTING_CLASSIFY_TARGETS
        self.assertEqual([('k', 'keep'), ('x', 'trash')],
                         self.win.settings.get(SETTING_CLASSIFY_TARGETS))
        # the new category actually classifies
        self.win.classify_current_image('keep')
        self.assertTrue(os.path.isfile(self.path(self.dir + '_keep', 'a.png')))
        self.assertEqual([], self.errors)

    def test_edit_categories_rejects_duplicate_shortcut(self):
        with mock.patch('labelImg.QInputDialog.getMultiLineText',
                        return_value=('g good\ng again', True)):
            self.win.edit_classify_categories()
        self.assertEqual(1, len(self.errors))
        self.assertIn('Duplicate', self.errors[0][1])
        # unchanged on error
        self.assertEqual([('g', 'good'), ('b', 'bad')], self.win.classify_targets)

    def test_edit_categories_rejects_app_shortcut_collision(self):
        # 'd' is Next Image — an ambiguous Qt shortcut would silently disable
        # BOTH keys, so the dialog must refuse it.
        with mock.patch('labelImg.QInputDialog.getMultiLineText',
                        return_value=('d trash', True)):
            self.win.edit_classify_categories()
        self.assertEqual(1, len(self.errors))
        self.assertIn('already used', self.errors[0][1])
        self.assertEqual([('g', 'good'), ('b', 'bad')], self.win.classify_targets)

    def test_edit_categories_rejects_unparseable_key(self):
        # QKeySequence('gb') is Key_unknown -> a permanently dead hotkey.
        with mock.patch('labelImg.QInputDialog.getMultiLineText',
                        return_value=('gb keep', True)):
            self.win.edit_classify_categories()
        self.assertEqual(1, len(self.errors))
        self.assertIn('not a usable shortcut', self.errors[0][1])

    def test_edit_categories_rejects_bad_folder_characters(self):
        with mock.patch('labelImg.QInputDialog.getMultiLineText',
                        return_value=('k a/b', True)):
            self.win.edit_classify_categories()
        self.assertEqual(1, len(self.errors))
        self.assertIn('not allowed', self.errors[0][1])

    def test_malformed_settings_value_falls_back_to_defaults(self):
        # a corrupted pickle (string instead of pair list) must not crash
        # MainWindow.__init__ — it falls back to g/good + b/bad.
        self.launch(classify_targets='gb')
        self.assertEqual([('g', 'good'), ('b', 'bad')], self.win.classify_targets)


if __name__ == '__main__':
    unittest.main()
