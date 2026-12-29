from collections import deque
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PySide6.QtWidgets import QApplication, QListWidget, QWidget

from libs.assist import controller as assist
from libs.constants import SETTING_MODEL_BACKEND
from libs.inference.registry import build_backend
from libs.inference.service import InferenceService
from libs.inference.types import Detection
from libs.settings import Settings


SCORES_CLEARED = 'Uncertainty scores cleared.'
CORRUPT_NAMES = (['yolo_onnx'], {'backend': 'yolo_onnx'}, {'yolo_onnx'},
                 ('yolo_onnx', 'stub'), 42, b'yolo_onnx', [], {}, set(), 0, b'')


class DeferredExecutor:
    def __init__(self):
        self.jobs = deque()

    def submit(self, job):
        self.jobs.append(job)

    def run_next(self):
        self.jobs.popleft()()


class StubBackend:
    def __init__(self, *scores):
        self.scores = iter(scores)

    def predict(self, image):
        score = next(self.scores)
        if score is None:
            raise RuntimeError('model A failed')
        return [Detection(label='box', box=(0, 0, 1, 1), score=score)]


@pytest.fixture
def make_controller(tmp_path, monkeypatch):
    qt_app = QApplication.instance() or QApplication([])

    def make(persisted_settings=None):
        settings = Settings()
        settings.path = str(tmp_path / 'settings.pkl')
        if persisted_settings is not None:
            settings.data.update(persisted_settings)
            assert settings.save()
        settings.data.clear()
        settings.load()

        app = QWidget()
        app.settings = settings
        app.m_img_list = ['a.png', 'c.png']
        app.file_path = 'a.png'
        app.cur_img_idx = 0
        app.canvas = SimpleNamespace(shapes=[])
        app.file_list_widget = QListWidget(app)
        app.status_messages = []
        app.status = app.status_messages.append
        executor = DeferredExecutor()
        service = InferenceService(app, executor=executor)
        controller = assist.AssistController(app, service)
        monkeypatch.setattr(controller, '_load_model_image', lambda path: object())
        controller.on_directory_scanned()
        return controller, executor

    yield make
    qt_app.processEvents()


def list_rows(app):
    widget = app.file_list_widget
    return [widget.item(index).text() for index in range(widget.count())]


def complete_scan(controller, executor):
    assert controller.score_folder()
    while executor.jobs:
        executor.run_next()
    assert not controller._batch_active


@pytest.mark.parametrize('late_score', [0.2, None], ids=['success', 'failure'])
def test_swap_cancels_batch_and_drops_late_old_model_callback(make_controller, late_score):
    controller, executor = make_controller()
    controller.set_backend(StubBackend(0.25, late_score))
    assert controller.score_folder()
    executor.run_next()
    assert controller._uncertainty == {'a.png': 0.75}
    assert controller._batch_current_path == 'c.png'

    with patch.object(controller, 'cancel_batch_scoring',
                      wraps=controller.cancel_batch_scoring) as cancel:
        controller.set_backend(StubBackend(0.75, 0.5))
        cancel.assert_called_once_with()
    assert not controller._batch_active
    assert controller._uncertainty == {}

    # Model B is waiting for the same path as model A's pending callback.
    controller.app.m_img_list.reverse()
    assert controller.score_folder()
    assert controller._batch_current_path == 'c.png'
    before = list(controller.app.status_messages)
    executor.run_next()
    assert controller._batch_current_path == 'c.png'
    assert controller._uncertainty == {}
    assert controller.app.status_messages == before

    while executor.jobs:
        executor.run_next()
    assert not controller._batch_active
    assert controller._uncertainty == {'c.png': 0.25, 'a.png': 0.5}


def test_swap_after_completed_scan_clears_scores_ranks_and_file_rows(make_controller):
    controller, executor = make_controller()
    controller.set_backend(StubBackend(0.75, 0.25))
    complete_scan(controller, executor)
    assert controller._ranks() == {'c.png': 1, 'a.png': 2}
    assert list_rows(controller.app) == [
        'a.png   [#2/2, uncertainty 0.25]', 'c.png   [#1/2, uncertainty 0.75]']

    controller.set_backend(StubBackend())

    assert controller._uncertainty == {}
    assert controller._ranks() == {}
    assert list_rows(controller.app) == ['a.png', 'c.png']
    assert controller.app.status_messages[-1] == SCORES_CLEARED


def test_swap_restores_sorted_list_after_cancelling_batch(make_controller):
    controller, executor = make_controller()
    controller.set_backend(StubBackend(0.75, 0.25))
    complete_scan(controller, executor)
    assert controller.sort_by_uncertainty()
    assert controller.app.m_img_list == ['c.png', 'a.png']
    assert controller.score_folder()

    controller.set_backend(StubBackend())

    assert not controller._sort_active
    assert controller.app.m_img_list == ['a.png', 'c.png']
    assert controller.app.cur_img_idx == 0
    assert list_rows(controller.app) == ['a.png', 'c.png']
    assert controller.app.status_messages[-1] == SCORES_CLEARED


def test_swap_preserves_unsorted_order_after_same_folder_rescan(make_controller):
    controller, executor = make_controller()
    controller.set_backend(StubBackend(0.75, 0.25))
    complete_scan(controller, executor)
    # Match import_dir_images(reset_active_learning=False): keep the initial
    # snapshot while rescanning the folder after an image was added.
    controller.app.m_img_list = ['a.png', 'b.png', 'c.png']
    controller.reapply_sort_if_active()
    controller.refresh_file_list()
    assert controller._original_order == ['a.png', 'c.png']

    controller.set_backend(StubBackend())

    assert controller.app.m_img_list == ['a.png', 'b.png', 'c.png']
    assert list_rows(controller.app) == ['a.png', 'b.png', 'c.png']


def test_applied_model_status_ends_with_scores_cleared(make_controller, tmp_path, monkeypatch):
    controller, executor = make_controller()
    controller.set_backend(StubBackend(0.75, 0.25))
    complete_scan(controller, executor)
    assert controller.sort_by_uncertainty()
    model_path = tmp_path / 'model-b.onnx'
    model_path.touch()
    backend = StubBackend()
    monkeypatch.setattr(assist, '_importable', lambda module: True)
    monkeypatch.setattr(assist, 'build_backend', lambda config: backend)

    controller.apply_model_settings('yolo_onnx', str(model_path))

    assert controller.service.backend() is backend
    assert list_rows(controller.app) == ['a.png', 'c.png']
    assert controller.app.status_messages[-1] == (
        'AI model applied: yolo_onnx (%s) %s' % (model_path, SCORES_CLEARED))


def test_disabled_model_status_ends_with_scores_cleared(make_controller):
    controller, executor = make_controller()
    controller.set_backend(StubBackend(0.75, 0.25))
    assert controller.score_folder()
    executor.run_next()
    assert controller._uncertainty

    controller.apply_model_settings(None, '')

    assert not controller.is_available()
    assert not controller._batch_active
    assert controller._uncertainty == {}
    assert controller.app.status_messages[-1] == 'AI model disabled. ' + SCORES_CLEARED


@pytest.mark.parametrize('raw_name', CORRUPT_NAMES)
def test_corrupt_persisted_backend_name_is_unconfigured(make_controller, caplog, raw_name):
    controller, _ = make_controller({SETTING_MODEL_BACKEND: raw_name})

    assert not controller.is_available()
    assert controller._unavailable_hint() == assist.NO_BACKEND_CONFIGURED_HINT
    # closeEvent only writes a truthy backend_name. Check the controller value
    # it sees while the original corrupt value is still present in Settings.
    assert controller.app.settings[SETTING_MODEL_BACKEND] == raw_name
    assert controller.backend_name is None
    assert [(record.name, record.levelname) for record in caplog.records] == [
        (assist.__name__, 'WARNING')]
    assert SETTING_MODEL_BACKEND in caplog.text


@pytest.mark.parametrize('raw_name', CORRUPT_NAMES)
def test_registry_rejects_non_string_backend_names_before_lookup(caplog, raw_name):
    assert build_backend({'backend': raw_name}) is None
    assert [(record.name, record.levelname) for record in caplog.records] == [
        ('libs.inference.registry', 'WARNING')]
    assert 'non-string backend name' in caplog.text


@pytest.mark.parametrize('settings', [None, {SETTING_MODEL_BACKEND: None}],
                         ids=['fresh-install', 'explicit-none'])
def test_missing_and_none_backend_names_are_silent(make_controller, caplog, settings):
    controller, _ = make_controller(settings)

    assert controller.backend_name is None
    assert not controller.is_available()
    assert controller._unavailable_hint() == assist.NO_BACKEND_CONFIGURED_HINT
    assert build_backend() is None
    assert build_backend({'backend': None}) is None
    assert not caplog.records


def test_unavailable_hint_formats_a_tuple_as_one_value(make_controller):
    controller, _ = make_controller()
    # Startup sanitizes persisted values. Exercise formatting defensively if
    # a caller ever assigns a bad value to the live controller directly.
    controller.backend_name = ('yolo_onnx', 'stub')

    assert "Model backend ('yolo_onnx', 'stub') is unavailable" in controller._unavailable_hint()
