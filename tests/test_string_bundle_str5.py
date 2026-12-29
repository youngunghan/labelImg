from collections import Counter
from pathlib import Path
import os
from types import SimpleNamespace

import pytest
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox

import resources
from libs.assist import controller as assist_controller
from libs.assist.controller import AssistController
from libs.inference.service import SynchronousExecutor
from libs.inference.types import Detection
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
    'str5NoBackendConfiguredHint': "No model backend configured — set a backend (e.g. 'yolo_onnx') and a model path in Settings; installing the extras alone is not enough. This fork isn't on PyPI: install from your checkout with pip install -e \".[ai]\"",
    'str5BackendUnavailableHint': "Model backend %r is unavailable — install from your checkout with pip install -e \".[ai]\" (this fork isn't on PyPI) and check that the configured model path is valid",
    'str5AnnotationReadable': 'readable',
    'str5AnnotationReadableWithSkips': 'readable with skips',
    'str5AnnotationNotRead': 'not read',
    'str5AnnotationUninspectable': 'uninspectable',
    'str5AnnotationUnreadable': 'unreadable',
}

FORMATTED = {
    'str5BackendUnavailableHint': ('yolo_onnx',),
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
    monkeypatch.setenv('LC_ALL', 'C')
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


def _open_string_test_window(tmp_path, monkeypatch, *, image_count=1):
    qt_app = QApplication.instance() or QApplication([])
    monkeypatch.setenv('LC_ALL', 'C')
    images = tmp_path / 'images'
    images.mkdir()
    image = QImage(32, 24, QImage.Format_RGB32)
    image.fill(0xffffffff)
    for index in range(image_count):
        assert image.save(str(images / ('image%d.png' % index)))
    monkeypatch.setattr(os.path, 'expanduser', lambda _path: str(tmp_path))
    _, window = get_main_app(['labelImg.py', str(images)])
    window.settings.path = str(tmp_path / 'settings.pkl')
    window.inference_service.set_executor(SynchronousExecutor())
    return qt_app, window


def _close_string_test_window(qt_app, window):
    window.set_clean()
    window.close()
    qt_app.processEvents()


def test_choose_annotation_load_button_has_exact_text(tmp_path, monkeypatch):
    qt_app, window = _open_string_test_window(tmp_path, monkeypatch)
    window._annotation_choices = [SimpleNamespace(
        location='primary', state='read', path='sample.xml', format=window.label_file_format)]
    seen = {}

    def inspect_dialog(dialog):
        buttons = dialog.findChild(QDialogButtonBox)
        seen['labels'] = [button.text() for button in buttons.buttons()]
        return QDialog.Rejected

    monkeypatch.setattr(QDialog, 'exec', inspect_dialog)
    try:
        assert window._choose_annotation() is None
        assert 'Load selected' in seen['labels']
    finally:
        _close_string_test_window(qt_app, window)


def test_unavailable_hints_and_annotation_states_use_string_bundle(tmp_path, monkeypatch):
    qt_app, window = _open_string_test_window(tmp_path, monkeypatch)
    controller = window.assist
    try:
        controller.backend_name = None
        assert controller._unavailable_hint() == assist_controller.NO_BACKEND_CONFIGURED_HINT
        controller.backend_name = 'yolo_onnx'
        assert controller._unavailable_hint() == assist_controller.BACKEND_UNAVAILABLE_HINT % ('yolo_onnx',)

        window._annotation_choices = [
            SimpleNamespace(location='primary', state='readable', path='a.xml', format=window.label_file_format),
            SimpleNamespace(location='legacy', state='not read', path='b.xml', format=window.label_file_format),
            SimpleNamespace(location='legacy', state='unreadable', path='c.xml', format=window.label_file_format),
        ]
        captured = []

        def inspect_dialog(dialog):
            from PySide6.QtWidgets import QListWidget
            lw = dialog.findChild(QListWidget)
            captured.extend(lw.item(i).text() for i in range(lw.count()))
            return QDialog.Rejected

        monkeypatch.setattr(QDialog, 'exec', inspect_dialog)
        assert window._choose_annotation() is None
        assert captured[0].endswith(', readable)')
        assert captured[1].endswith(', legacy, masked by primary)')
        assert captured[2].endswith(', legacy, masked by primary, unreadable)')
    finally:
        _close_string_test_window(qt_app, window)


def test_string_bundle_strips_only_matched_wrapping_quotes(tmp_path):
    # Verify our bundled hint ending with a literal quote keeps it intact.
    assert _bundle().get_string('str5NoBackendConfiguredHint').endswith('".[ai]"')

    # Verify matched outer quotes are still stripped.
    sample = tmp_path / 'sample.properties'
    sample.write_text('wrapped="hello"\ntrailing=run "cmd"\n', encoding='utf-8')
    sb = StringBundle(StringBundle._StringBundle__create_key, None)
    sb.id_to_message.clear()
    sb._StringBundle__load_bundle(str(sample))
    assert sb.get_string('wrapped') == 'hello'
    assert sb.get_string('trailing') == 'run "cmd"'


def test_interactive_model_statuses_render_exact_text(tmp_path, monkeypatch):
    qt_app, window = _open_string_test_window(tmp_path, monkeypatch)
    controller = window.assist
    controller.set_backend(object())
    try:
        window.file_path = None
        assert not controller.auto_label_image()
        assert window.statusBar().currentMessage() == 'Open an image before running the model.'

        window.file_path = str(tmp_path / 'no-image.png')
        window.image = None
        assert not controller.auto_label_image()
        assert window.statusBar().currentMessage() == 'No image data to run the model on.'

        window.image = QImage(32, 24, QImage.Format_RGB32)
        monkeypatch.setattr(controller, '_dispatch_request', lambda *_args: True)
        assert controller.auto_label_image()
        assert window.statusBar().currentMessage() == (
            'Running the model on %s...' % window.file_path)

        controller.on_prediction_failed(window.file_path, 'model unavailable')
        assert window.statusBar().currentMessage() == 'Model failed: model unavailable'
    finally:
        _close_string_test_window(qt_app, window)


def test_suggestion_statuses_render_exact_text(tmp_path, monkeypatch):
    qt_app, window = _open_string_test_window(tmp_path, monkeypatch)
    controller = window.assist
    controller.set_threshold(0.5)
    try:
        detections = [
            Detection(label='cat', box=(1, 1, 8, 8), score=0.9),
            Detection(label='', box=(2, 2, 9, 9), score=0.8),
        ]
        controller.on_prediction_ready(window.file_path, detections)
        assert window.statusBar().currentMessage() == (
            '1 suggestion(s) at >=50% (2 found), 1 skipped: blank class name')

        assert controller.accept_all() == 1
        assert window.statusBar().currentMessage() == 'Accepted 1 suggestion(s).'

        controller.on_prediction_ready(window.file_path, [
            Detection(label='dog', box=(1, 1, 8, 8), score=0.9)])
        assert controller.reject_all() == 1
        assert window.statusBar().currentMessage() == 'Rejected 1 suggestion(s).'
    finally:
        _close_string_test_window(qt_app, window)


def test_active_learning_statuses_render_exact_text(tmp_path, monkeypatch):
    qt_app, window = _open_string_test_window(tmp_path, monkeypatch, image_count=2)
    controller = window.assist
    controller.set_backend(object())
    try:
        window.m_img_list = []
        assert not controller.score_folder()
        assert window.statusBar().currentMessage() == 'Open a directory with images before scoring.'

        window.m_img_list = ['first.png', 'second.png']
        monkeypatch.setattr(controller, '_load_model_image', lambda _path: object())
        monkeypatch.setattr(controller, '_dispatch_request', lambda *_args: True)
        assert controller.score_folder()
        assert window.statusBar().currentMessage() == 'Scoring 1/2...'
        assert not controller.sort_by_uncertainty()
        assert window.statusBar().currentMessage() == (
            'Wait for uncertainty scoring to finish (or cancel it) before sorting.')
        assert not controller.restore_original_order()
        assert window.statusBar().currentMessage() == (
            'Wait for uncertainty scoring to finish (or cancel it) before restoring order.')
        assert controller.cancel_batch_scoring()
        assert window.statusBar().currentMessage() == 'Uncertainty scoring cancelled (0/2 image(s) scored).'

        controller._batch_snapshot = ['first.png', 'second.png']
        controller._batch_index = 0
        controller._batch_total = 2
        controller._batch_scored = 0
        controller._batch_failed = 0
        controller._batch_active = True
        controller._advance_batch('first.png', 0.75)
        assert window.statusBar().currentMessage() == 'Scoring 2/2...'
        controller._advance_batch('second.png', 0.25, failed=True)
        assert window.statusBar().currentMessage() == 'Scored 1 image(s) for uncertainty (1 failed).'

        controller._uncertainty = {'first.png': 0.75, 'second.png': 0.25}
        controller._batch_active = False
        controller._batch_snapshot = []
        controller._original_order = ['first.png', 'second.png']
        assert controller.sort_by_uncertainty()
        assert window.statusBar().currentMessage() == (
            'Sorted 2 image(s) by uncertainty, most uncertain first (0 unscored at the end).')
        controller._uncertainty = {}
        assert not controller.sort_by_uncertainty()
        assert window.statusBar().currentMessage() == (
            'Score the folder first (AI > Score Folder for Active Learning).')
        assert controller.restore_original_order()
        assert window.statusBar().currentMessage() == 'Restored filesystem order.'
        controller._original_order = None
        assert not controller.restore_original_order()
        assert window.statusBar().currentMessage() == 'Nothing to restore.'
    finally:
        controller._batch_active = False
        _close_string_test_window(qt_app, window)


def test_model_setting_statuses_render_exact_text(tmp_path, monkeypatch):
    qt_app, window = _open_string_test_window(tmp_path, monkeypatch)
    controller = window.assist
    model_path = tmp_path / 'model.onnx'
    model_path.touch()
    monkeypatch.setattr(assist_controller, '_importable', lambda _name: True)
    monkeypatch.setattr(assist_controller, 'build_backend', lambda _config: object())
    try:
        controller.apply_model_settings('yolo_onnx', str(model_path))
        assert window.statusBar().currentMessage() == (
            'AI model applied: yolo_onnx (%s) Uncertainty scores cleared.' % model_path)
        controller.apply_model_settings(None, '')
        assert window.statusBar().currentMessage() == (
            'AI model disabled. Uncertainty scores cleared.')
        controller.set_backend(object())
        assert window.statusBar().currentMessage() == 'Uncertainty scores cleared.'
    finally:
        _close_string_test_window(qt_app, window)


def test_uncertainty_score_label_renders_exact_rank_and_unranked_text(tmp_path, monkeypatch):
    qt_app, window = _open_string_test_window(tmp_path, monkeypatch)
    controller = window.assist
    try:
        current = window.file_path
        window.m_img_list = [current, 'other.png']
        controller._uncertainty = {current: 0.375, 'other.png': 0.5}
        controller._invalidate_ranks()
        controller._update_score_label()
        assert controller._score_label.text() == 'Uncertainty 0.38 (rank 2/2)'

        window.m_img_list = ['other.png']
        controller._uncertainty = {current: 0.375}
        controller._invalidate_ranks()
        controller._update_score_label()
        assert controller._score_label.text() == 'Uncertainty 0.38 (unranked)'
    finally:
        _close_string_test_window(qt_app, window)
