"""D-G17: fork menu/action labels come from unique English bundle keys."""

import ast
from collections import Counter
from pathlib import Path

from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QLabel

import labelImg


ROOT = Path(__file__).resolve().parents[1]
PROPERTIES = ROOT / 'resources' / 'strings' / 'strings.properties'

# Fixed pre-migration English labels. Keep this list independent of the bundle
# so the UI check detects accidental wording, accelerator, or punctuation drift.
OLD_ACTION_TEXTS = (
    'Edit Default Classes',
    'Import COCO...',
    'Export COCO...',
    'Undo Classify',
    'Edit Classify Categories',
    'Classify Good (g → _good)',
    'Classify Bad (b → _bad)',
    'Model Settings...',
    'Auto-label Image',
    'Accept All Suggestions',
    'Reject All Suggestions',
    'Confidence Threshold',
    'Score Folder for Active Learning',
    'Sort by Uncertainty',
    'Restore Filesystem Order',
)

OLD_ACTION_TIPS = {
    'Edit Default Classes': 'Edit predefined class list (saved permanently)',
    'Import COCO...': 'Load boxes for this image from a COCO dataset json',
    'Export COCO...': 'Merge this image into a COCO dataset json',
    'Undo Classify': 'Undo the last classify move',
    'Edit Classify Categories': 'Edit the classify shortcut/folder pairs (saved permanently)',
    'Classify Good (g → _good)': 'Move current image + its label to "<folder>_good" and go to next',
    'Classify Bad (b → _bad)': 'Move current image + its label to "<folder>_bad" and go to next',
    'Model Settings...': 'Choose the AI backend and .onnx model file, and apply it live (no restart needed)',
    'Auto-label Image': 'Run the model on this image and show its boxes as suggestions',
    'Accept All Suggestions': 'Turn every suggestion on this image into a real box',
    'Reject All Suggestions': 'Discard every suggestion on this image',
    'Score Folder for Active Learning': 'Run the model on every image in this folder and rank them by uncertainty (triggering again cancels a run in progress)',
    'Sort by Uncertainty': 'Reorder the file list so the most uncertain (highest-value) images come first -- triage them with g/b in that order',
    'Restore Filesystem Order': 'Undo Sort by Uncertainty and put the file list back in scan order',
}


def _bundle_entries():
    entries = []
    for line in PROPERTIES.read_text(encoding='utf-8').splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        key, sep, value = line.partition('=')
        assert sep, 'invalid properties entry: %r' % line
        entries.append((key.strip(), value.strip().strip('"')))
    return entries


def _get_str_keys(path):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    return {
        node.args[0].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and ((isinstance(node.func, ast.Name) and node.func.id == 'get_str')
             or (isinstance(node.func, ast.Attribute) and node.func.attr == 'get_string'))
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    }


def test_all_literal_get_str_keys_exist_and_properties_keys_are_unique():
    entries = _bundle_entries()
    keys = [key for key, _ in entries]
    duplicates = sorted(key for key, count in Counter(keys).items() if count > 1)
    assert duplicates == []

    known = set(keys)
    for source in (ROOT / 'labelImg.py', ROOT / 'libs' / 'assist' / 'controller.py'):
        missing = sorted(_get_str_keys(source) - known)
        assert missing == [], '%s has missing get_str keys: %r' % (source.name, missing)


def test_fork_menu_action_texts_match_the_pre_migration_english(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setenv('LC_ALL', 'C')
    monkeypatch.setattr('os.path.expanduser', lambda _path: str(tmp_path))
    window = labelImg.MainWindow()
    try:
        visible_actions = window.findChildren(QAction)
        texts = [action.text() for action in visible_actions]
        for expected in OLD_ACTION_TEXTS:
            assert texts.count(expected) == 1, expected

        for action in visible_actions:
            if action.text() in OLD_ACTION_TIPS:
                expected_tip = OLD_ACTION_TIPS[action.text()]
                if action is window.assist.action_model_settings:
                    assert action.statusTip() == expected_tip
                    assert action.toolTip() == expected_tip
                elif action in window.assist._base_tips:
                    assert window.assist._base_tips[action] == expected_tip
                else:
                    assert action.statusTip() == expected_tip
                    assert action.toolTip() == expected_tip

        ai_menu = window.menus.ai
        assert ai_menu.title() == '&AI'
        confidence = next(action for action in ai_menu.actions()
                          if action.text() == 'Confidence Threshold')
        labels = confidence.defaultWidget().findChildren(QLabel)
        assert any(label.text() == 'Confidence' for label in labels)

        window.assist._batch_active = True
        window.assist._batch_scored = 2
        window.assist._batch_total = 5
        window.assist._update_batch_action_text()
        assert window.assist.action_score_folder.text() == 'Cancel Scoring (2/5)'
    finally:
        window.close()
