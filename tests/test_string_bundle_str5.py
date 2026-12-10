from collections import Counter
from pathlib import Path
import os

import pytest
from PyQt5.QtGui import QImage
from PyQt5.QtWidgets import QApplication

import resources
from libs.assist.controller import AssistController
from libs.shape import Shape
from libs.stringBundle import StringBundle
from labelImg import get_main_app


OLD_STRINGS = {
    'str5CopyHere': '&Copy here',
    'str5MoveHere': '&Move here',
    'str5CocoCrowdTooltip': 'Read-only COCO crowd annotation',
    'str5ChooseAnnotationTitle': 'Choose annotation for this image',
    'str5ChooseAnnotationUnsaved': 'Loading the selected file will replace your unsaved edits.',
    'str5LegacyMaskedByPrimary': 'legacy, masked by primary',
    'str5LoadSelected': 'Load selected',
    'str5UncertaintyScoresCleared': 'Uncertainty scores cleared.',
    'str5AiModelDisabled': 'AI model disabled.',
    'str5AiModelApplied': 'AI model applied: %s (%s)',
    'str5OpenImageBeforeModel': 'Open an image before running the model.',
    'str5NoImageDataForModel': 'No image data to run the model on.',
    'str5RunningModelOn': 'Running the model on %s...',
    'str5ModelFailed': 'Model failed: %s',
    'str5NoSuggestionsToAccept': 'No suggestions to accept.',
    'str5AcceptedSuggestions': 'Accepted %d suggestion(s).',
    'str5NoSuggestionsToReject': 'No suggestions to reject.',
    'str5RejectedSuggestions': 'Rejected %d suggestion(s).',
    'str5OpenDirectoryBeforeScoring': 'Open a directory with images before scoring.',
    'str5SuggestionsFound': '%d suggestion(s) at >=%s (%d found)',
    'str5SuggestionsSkippedBlankClass': ', %d skipped: blank class name',
    'str5ScoringCancelled': 'Uncertainty scoring cancelled (%d/%d image(s) scored).',
    'str5ScoringProgress': 'Scoring %d/%d...',
    'str5ScoredImagesSummary': 'Scored %d image(s) for uncertainty (%d failed).',
    'str5WaitBeforeSorting': 'Wait for uncertainty scoring to finish (or cancel it) before sorting.',
    'str5WaitBeforeRestore': 'Wait for uncertainty scoring to finish (or cancel it) before restoring order.',
    'str5ScoreFolderFirst': 'Score the folder first (AI > Score Folder for Active Learning).',
    'str5SortedImagesSummary': 'Sorted %d image(s) by uncertainty, most uncertain first (%d unscored at the end).',
    'str5NothingToRestore': 'Nothing to restore.',
    'str5RestoredFilesystemOrder': 'Restored filesystem order.',
    'str5UncertaintyScoreLabel': 'Uncertainty %.2f (%s)',
    'str5Unranked': 'unranked',
    'str5RankLabel': 'rank %d/%d',
    'str5UncertaintyScoreTooltip': 'Active-learning uncertainty score for the open image -- higher means the model is less sure, i.e. more worth reviewing.',
}

FORMATTED = {
    'str5RunningModelOn': ('/tmp/example.png',),
    'str5AiModelApplied': ('yolov8', '/tmp/model.onnx'),
    'str5ModelFailed': ('model unavailable',),
    'str5AcceptedSuggestions': (2,),
    'str5RejectedSuggestions': (3,),
    'str5SuggestionsFound': (4, '50%', 7),
    'str5SuggestionsSkippedBlankClass': (2,),
    'str5ScoringCancelled': (2, 5),
    'str5ScoringProgress': (1, 5),
    'str5ScoredImagesSummary': (4, 1),
    'str5SortedImagesSummary': (8, 3),
    'str5UncertaintyScoreLabel': (0.375, 'rank 2/9'),
    'str5RankLabel': (2, 9),
}


def _bundle():
    return StringBundle.get_bundle('en')


def test_new_keys_are_unique_and_preserve_old_values():
    lines = Path('resources/strings/strings.properties').read_text(encoding='utf-8').splitlines()
    keys = [line.split('=', 1)[0].strip() for line in lines if line and not line.lstrip().startswith('#') and '=' in line]
    duplicates = sorted(key for key, count in Counter(keys).items() if count > 1)
    assert not duplicates, f'duplicate keys: {duplicates}'
    for key, old in OLD_STRINGS.items():
        assert keys.count(key) == 1
        value = _bundle().get_string(key)
        assert value == old
        if key in FORMATTED:
            assert value % FORMATTED[key] == old % FORMATTED[key]


def test_main_window_context_menu_crowd_tooltip_and_controller_status(tmp_path, monkeypatch):
    qt_app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(os.path, 'expanduser', lambda _path: str(tmp_path))
    images = tmp_path / 'images'
    images.mkdir()
    image = QImage(32, 24, QImage.Format_RGB32)
    image.fill(0xffffffff)
    assert image.save(str(images / 'sample.png'))
    classes = tmp_path / 'classes.txt'
    classes.write_text('crowd\n', encoding='utf-8')
    _, window = get_main_app(['labelImg.py', str(images), str(classes), str(images)])
    qt_app.processEvents()
    try:
        actions = window.canvas.menus[1].actions()
        assert [action.text() for action in actions] == ['&Copy here', '&Move here']

        crowd = Shape(label='crowd')
        crowd.coco_crowd = True
        window.add_label(crowd)
        assert window.shapes_to_items[crowd].toolTip() == 'Read-only COCO crowd annotation'

        controller = window.assist
        assert isinstance(controller, AssistController)
        controller._uncertainty[window.file_path] = 0.5
        controller._update_score_label()
        assert controller._score_label.text() == 'Uncertainty 0.50 (unranked)'
        assert controller._score_label.toolTip() == OLD_STRINGS['str5UncertaintyScoreTooltip']
        controller.accept_all()
        assert window.statusBar().currentMessage() == 'No suggestions to accept.'
        controller.reject_all()
        assert window.statusBar().currentMessage() == 'No suggestions to reject.'
    finally:
        window.set_clean()
        window.close()
        qt_app.processEvents()
