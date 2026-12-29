"""Accepted-close shutdown, including the real executable's exit path."""

import gc
import os
import subprocess
import sys
import weakref
from pathlib import Path
from threading import Event
from time import monotonic

import pytest
import shiboken6
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QMessageBox

import labelImg
from labelImg import get_main_app
from libs.inference.service import InferenceService
from libs.inference.types import Detection

APP = QApplication.instance() or QApplication([])


class BlockedBackend:
    def __init__(self, late_failure):
        self.late_failure = late_failure
        self.started = Event()
        self.release = Event()
        self.finished = Event()
        self.calls = []

    def predict(self, image):
        self.calls.append(image)
        self.started.set()
        try:
            if not self.release.wait(10):
                raise RuntimeError('test worker was never released')
            if self.late_failure:
                raise RuntimeError('late model failure')
            return [Detection(label='late', box=(1, 1, 4, 4), score=1.0)]
        finally:
            self.finished.set()


@pytest.mark.parametrize('late_failure', [False, True], ids=['success', 'failure'])
def test_destroy_window_with_a_real_inflight_job(tmp_path, monkeypatch, late_failure):
    image = QImage(16, 16, QImage.Format_RGB32)
    image.fill(0xffffffff)
    assert image.save(str(tmp_path / 'a.png'))
    outcomes, errors, calls, prompts, clears = [], [], [], [], []
    answers = iter([QMessageBox.Cancel, QMessageBox.No])
    monkeypatch.setattr(sys, 'excepthook', lambda _, error, __: errors.append(error))
    monkeypatch.setattr(QMessageBox, 'critical',
                        lambda *args: errors.append(args) or QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, 'warning',
                        lambda *args: prompts.append(args[1]) or next(answers, QMessageBox.Cancel))
    qt_app, window = get_main_app(['labelImg', str(tmp_path)])
    controller = window.assist
    service = window.inference_service
    backend = BlockedBackend(late_failure)
    controller.set_backend(backend)
    pool = service._executor._pool
    clear = pool.clear

    def clear_queue():
        clears.append(True)
        clear()

    monkeypatch.setattr(pool, 'clear', clear_queue)
    service.predictionReady.connect(lambda *args: outcomes.append(args), Qt.DirectConnection)
    service.predictionFailed.connect(lambda *args: outcomes.append(args), Qt.DirectConnection)

    try:
        assert controller.score_folder()
        assert backend.started.wait(3)
        assert service.predict_async('queued-behind-worker', object())
        window.set_dirty()
        assert window.close() is False
        assert service.parent() is window and controller._batch_active and not clears
        assert window.close() is True
        assert len(prompts) == 2
        assert controller._held_result is None and controller._held_sync is None
        assert clears == [True]
        assert not backend.finished.is_set()
        assert not controller._batch_active and controller._pending_requests == []
        assert service.parent() is None
        assert service.signalsBlocked()
        from PySide6.QtCore import SIGNAL
        assert service.receivers(SIGNAL('predictionReady(QString,PyObject)')) == 1
        assert service.receivers(SIGNAL('predictionFailed(QString,QString)')) == 1
        assert not service.predict_async('blocked-new-job', object())
        assert not controller.auto_label_image() and not controller.score_folder()
        assert not controller._dispatch_request('interactive', 'late', object())
        assert controller._pending_requests == []

        monkeypatch.setattr(window, 'status', lambda *args: calls.append(args))
        monkeypatch.setattr(window, 'toggle_actions', lambda *args: calls.append(args))
        controller.on_prediction_ready(window.file_path, [Detection(
            label='queued', box=(1, 1, 4, 4), score=1.0)])
        controller.on_prediction_failed(window.file_path, 'queued failure')
        assert calls == [] and window.canvas.shapes == []
        # Probe the worker checks independently of QObject's signal block.
        service.blockSignals(False)

        shiboken6.delete(window)
        assert not shiboken6.isValid(window) and not shiboken6.isValid(controller)
        assert shiboken6.isValid(service) and shiboken6.isValid(pool)
        assert not backend.finished.is_set()
    finally:
        backend.release.set()
        assert service.wait_for_done(4000)
        qt_app.processEvents()
        if shiboken6.isValid(window):
            window.set_clean()
            window.close()
            shiboken6.delete(window)

    assert backend.finished.is_set() and len(backend.calls) == 1
    assert outcomes == [] and errors == []


def test_service_stops_and_ignores_deferred_failure_timer():
    app = QApplication.instance() or QApplication([])
    service = InferenceService()
    failures = []
    service.predictionFailed.connect(lambda *args: failures.append(args))
    assert service.predict_async('before-shutdown', object()) is False
    assert service._failure_timer.isActive()

    service.shutdown()

    assert not service._failure_timer.isActive()
    assert not service._deferred_failures
    # Model a timeout already queued before the timer stopped.
    service.blockSignals(False)
    service._deferred_failures.append(('late', 'late failure'))
    service._deliver_deferred_failure()
    app.processEvents()
    assert failures == []


def test_failure_delivery_is_deferred_and_restarts_for_each_queued_failure():
    app = QApplication.instance() or QApplication([])
    service = InferenceService()
    failures = []
    service.predictionFailed.connect(lambda *args: failures.append(args))

    service._emit_failed_deferred('first', 'one')
    service._emit_failed_deferred('second', 'two')

    assert failures == []
    deadline = monotonic() + 2
    while len(failures) < 2 and monotonic() < deadline:
        app.processEvents()
    assert failures == [('first', 'one'), ('second', 'two')]


def test_close_event_accepts_when_close_is_already_accepted(
        tmp_path, monkeypatch):
    prompts = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: prompts.append(args) or QMessageBox.Cancel)
    image = QImage(8, 8, QImage.Format_RGB32)
    image.fill(0xffffffff)
    assert image.save(str(tmp_path / 'a.png'))
    _, window = get_main_app(['labelImg', str(tmp_path)])
    window._close_accepted = True
    window.set_dirty()

    assert window.close() is True
    assert prompts == []


def test_close_event_prompts_when_only_assist_is_shutting_down(
        tmp_path, monkeypatch):
    prompts = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: prompts.append(args) or QMessageBox.Cancel)
    image = QImage(8, 8, QImage.Format_RGB32)
    image.fill(0xffffffff)
    assert image.save(str(tmp_path / 'a.png'))
    _, window = get_main_app(['labelImg', str(tmp_path)])
    window.assist._shutting_down = True
    window.set_dirty()

    assert window.close() is False
    assert len(prompts) == 1
    assert window.dirty is True
    assert window._close_accepted is False


def test_controller_shutdown_resets_document_tracking(tmp_path):
    image = QImage(8, 8, QImage.Format_RGB32)
    image.fill(0xffffffff)
    assert image.save(str(tmp_path / 'a.png'))
    _, window = get_main_app(['labelImg', str(tmp_path)])
    controller = window.assist
    controller._held_result = (1, 2, [])
    controller._held_sync = (1, 2)
    controller._detections = [object()]
    controller._shapes = {0: object()}
    controller._dismissed = {0}

    controller.shutdown()

    assert controller._held_result is None and controller._held_sync is None
    assert controller._detections == [] and controller._shapes == {}
    assert controller._dismissed == set()


def test_main_shuts_down_service_after_event_loop(monkeypatch):
    events = []

    class Service:
        def shutdown(self):
            events.append('shutdown')

        def wait_for_done(self, msecs):
            events.append(('wait', msecs))
            return True

    service = Service()

    class Window:
        inference_service = service

    class App:
        def exec(self):
            events.append('exec')
            return 7

    monkeypatch.delenv('LABELIMG_SELF_TEST', raising=False)
    monkeypatch.setattr(labelImg, 'get_main_app', lambda _argv: (App(), Window()))
    monkeypatch.setattr(sys, 'argv', ['labelImg'])

    assert labelImg.main() == 7
    assert events == ['exec', 'shutdown', ('wait', 5000)]


def test_shutdown_retains_emitter_and_ignores_a_runnable_waiting_to_start():
    class DeferredExecutor:
        def submit(self, job):
            self.job = job

    executor = DeferredExecutor()
    backend = BlockedBackend(False)
    backend.release.set()
    service = InferenceService(backend=backend, executor=executor)
    assert service.predict_async('queued', object())
    service.shutdown()

    job = executor.job
    del executor.job
    job()
    del job
    assert not backend.started.is_set()
    reference = weakref.ref(service)
    del service
    gc.collect()
    assert reference() is not None and shiboken6.isValid(reference())


# Inject a deterministic backend before executing labelImg.py as __main__.
# The parent process only observes events through the child's scratch directory.
CHILD = """
import atexit
import logging
import runpy
import sys
from pathlib import Path
from threading import Event

import libs.msvc_runtime
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QMessageBox

from libs.inference.service import InferenceService

entry, outcome, trace_file, images = sys.argv[1:]
trace_file = Path(trace_file)
started, release = Event(), Event()

def record(message):
    with trace_file.open('a', encoding='utf-8') as trace:
        trace.write(message + '\\n')

class WatchedStream:
    def __init__(self, stream):
        self.stream = stream

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def flush(self):
        record('synchronous flush after deadline')
        self.stream.flush()

class Backend:
    def predict(self, image):
        record('started')
        started.set()
        if not release.wait(25):
            record('worker wait expired')
            return []
        record('released-' + outcome)
        if outcome == 'failure':
            raise RuntimeError('late model error')
        return []

original_init = InferenceService.__init__
original_wait = InferenceService.wait_for_done

def close_after_dispatch(self, parent=None, backend=None, executor=None):
    original_init(self, parent, backend, executor)

    def close_window():
        parent.assist.set_backend(Backend())
        if not parent.assist.score_folder() or not started.wait(3):
            record('worker did not start')
            QApplication.exit(11)
            return
        record('accepted' if parent.close() else 'refused')

    QTimer.singleShot(0, close_window)

def drain(self, msecs):
    record('wait-%d' % msecs)
    if outcome in ('success', 'failure'):
        release.set()
    done = original_wait(self, msecs)
    record('drained' if done else 'deadline reached')
    if not done:
        sys.stdout = WatchedStream(sys.stdout)
        sys.stderr = WatchedStream(sys.stderr)
        logging.shutdown = lambda: record('logging shutdown after deadline')
        atexit.register(record, 'atexit after deadline')
    return done

def dialog(*args):
    record('unexpected dialog: ' + str(args[1]))
    return QMessageBox.No

QMessageBox.warning = dialog
QMessageBox.critical = dialog
InferenceService.__init__ = close_after_dispatch
InferenceService.wait_for_done = drain
sys.argv = [entry, images]
runpy.run_path(entry, run_name='__main__')
"""


@pytest.mark.parametrize('outcome', ['success', 'failure', 'timeout'])
def test_real_entry_point_exits_after_accepted_close(tmp_path, outcome):
    repo = Path(__file__).resolve().parents[1]
    profile = tmp_path / 'profile'
    profile.mkdir()
    images = tmp_path / 'images'
    images.mkdir()
    image = QImage(16, 16, QImage.Format_RGB32)
    image.fill(0xffffffff)
    assert image.save(str(images / 'a.png'))
    trace = tmp_path / 'trace.txt'
    env = dict(os.environ, QT_QPA_PLATFORM='offscreen', HOME=str(profile),
               USERPROFILE=str(profile), APPDATA=str(profile), XDG_CONFIG_HOME=str(profile))
    env.pop('LABELIMG_SELF_TEST', None)

    start = monotonic()
    result = subprocess.run(
        [sys.executable, '-c', CHILD, str(repo / 'labelImg.py'), outcome, str(trace), str(images)],
        cwd=str(repo), env=env, capture_output=True, text=True, errors='replace', timeout=12,
    )
    elapsed = monotonic() - start

    assert result.returncode == 0, (result.stdout, result.stderr)
    assert 'traceback' not in result.stderr.lower()
    for fatal in ('qfatal', 'fatal python error', 'qthread: destroyed',
                  'wrapped C/C++ object has been deleted', 'could not load the Qt platform plugin'):
        assert fatal.lower() not in result.stderr.lower()
    assert (profile / '.labelImgSettings.pkl').is_file()
    expect = ['deadline reached'] if outcome == 'timeout' else ['released-' + outcome, 'drained']
    assert trace.read_text(encoding='utf-8').splitlines() == ['started', 'accepted', 'wait-5000'] + expect
    if outcome == 'timeout':
        assert 4.5 <= elapsed < 10


def _make_shutdown_image(tmp_path):
    image_path = tmp_path / 'a.png'
    image = QImage(16, 16, QImage.Format_RGB32)
    image.fill(0xffffffff)
    assert image.save(str(image_path))
    return image_path


@pytest.mark.parametrize('slow', [False, True])
def test_main_explicit_discard_close(tmp_path, monkeypatch, slow):
    image_path = _make_shutdown_image(tmp_path)
    prompts = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: prompts.append(args) or QMessageBox.No)
    monkeypatch.delenv('LABELIMG_SELF_TEST', raising=False)
    app, window = get_main_app(['labelImg', str(image_path)])
    app.processEvents()
    assert window.file_path == str(image_path)
    window.set_dirty()
    exited = []
    monkeypatch.setattr(labelImg, '_hard_exit', lambda code: exited.append(code))
    monkeypatch.setattr(window.inference_service, 'wait_for_done', lambda _ms: not slow)
    monkeypatch.setattr(app, 'exec', lambda: (window.close(), 0)[1])
    monkeypatch.setattr(labelImg, 'get_main_app', lambda _argv: (app, window))
    monkeypatch.setattr(sys, 'argv', ['labelImg'])

    result = labelImg.main()

    assert len(prompts) == 1
    assert window._close_accepted is True
    assert result == 0
    assert exited == ([0] if slow else [])


def test_close_cancel_and_annotation_save_failure_stay_open_and_dirty(tmp_path, monkeypatch):
    image_path = _make_shutdown_image(tmp_path)
    exited = []
    monkeypatch.setattr(labelImg, '_hard_exit', lambda code: exited.append(code))
    app, window = get_main_app(['labelImg', str(image_path)])
    app.processEvents()
    assert window.file_path == str(image_path)
    window.set_dirty()

    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: QMessageBox.Cancel)
    assert window.close() is False
    assert window.isVisible() and window.dirty and not window._close_accepted

    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: QMessageBox.Yes)
    monkeypatch.setattr(window, 'save_file', lambda: False)
    assert window.close() is False
    assert window.isVisible() and window.dirty and not window._close_accepted
    assert exited == []
    window.set_clean()
    window.close()


def test_close_settings_failure_rolls_back_before_slow_os_exit(tmp_path, monkeypatch):
    image_path = _make_shutdown_image(tmp_path)
    monkeypatch.delenv('LABELIMG_SELF_TEST', raising=False)
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: QMessageBox.No)
    errors = []
    monkeypatch.setattr(QMessageBox, 'critical', lambda *args: errors.append(args) or QMessageBox.Ok)
    app, window = get_main_app(['labelImg', str(image_path)])
    app.processEvents()
    assert window.file_path == str(image_path)
    target = Path(window.settings.path)
    window.settings['k'] = 'old'
    assert window.settings.save()
    before = target.read_bytes()
    orig_data = window.settings.data
    events = []

    def fail_save():
        events.append('settings_save_fail')
        raise OSError('disk full')

    monkeypatch.setattr(window.settings, 'save', fail_save)
    monkeypatch.setattr(window.inference_service, 'wait_for_done',
                        lambda _ms: (events.append('wait_timeout'), False)[1])
    monkeypatch.setattr(labelImg, '_hard_exit', lambda code: events.append(('os_exit', code)))
    window.set_dirty()
    monkeypatch.setattr(app, 'exec', lambda: (window.close(), 0)[1])
    monkeypatch.setattr(labelImg, 'get_main_app', lambda _argv: (app, window))
    monkeypatch.setattr(sys, 'argv', ['labelImg'])

    labelImg.main()

    assert len(errors) == 1 and 'disk full' in errors[0][2]
    assert window.settings.data is orig_data and orig_data == {'k': 'old'}
    assert target.read_bytes() == before
    assert events == ['settings_save_fail', 'wait_timeout', ('os_exit', 0)]


def test_dirty_close_save_persists_annotation_and_settings_before_os_exit(tmp_path, monkeypatch):
    image_path = _make_shutdown_image(tmp_path)
    monkeypatch.delenv('LABELIMG_SELF_TEST', raising=False)
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: QMessageBox.Yes)
    app, window = get_main_app(['labelImg', str(image_path)])
    app.processEvents()
    assert window.file_path == str(image_path)
    window.set_dirty()
    annotation = image_path.with_suffix('.xml')
    settings_path = Path(window.settings.path)
    observed = {}

    def fake_save():
        annotation.write_bytes(b'<annotation/>')
        window.set_clean()
        return True

    def fake_exit(code):
        observed['code'] = code
        observed['annotation'] = annotation.is_file()
        observed['settings'] = settings_path.is_file()

    monkeypatch.setattr(window, 'save_file', fake_save)
    monkeypatch.setattr(window.inference_service, 'wait_for_done', lambda _ms: False)
    monkeypatch.setattr(labelImg, '_hard_exit', fake_exit)
    monkeypatch.setattr(app, 'exec', lambda: (window.close(), 3)[1])
    monkeypatch.setattr(labelImg, 'get_main_app', lambda _argv: (app, window))
    monkeypatch.setattr(sys, 'argv', ['labelImg'])

    labelImg.main()

    assert window._close_accepted is True
    assert observed == {'code': 3, 'annotation': True, 'settings': True}


@pytest.mark.parametrize('service_kind', ['none', 'done'])
def test_abnormal_dirty_exit_ordinary_shutdown_returns_nonzero_without_os_exit(
        monkeypatch, capsys, service_kind):
    class Service:
        def shutdown(self):
            pass

        def wait_for_done(self, _msecs):
            return True

    class Window:
        dirty = True
        _close_accepted = False
        inference_service = None if service_kind == 'none' else Service()

    class App:
        def exec(self):
            return 0

    exited = []
    monkeypatch.delenv('LABELIMG_SELF_TEST', raising=False)
    monkeypatch.setattr(labelImg, '_hard_exit', lambda code: exited.append(code))
    monkeypatch.setattr(labelImg, 'get_main_app', lambda _argv: (App(), Window()))
    monkeypatch.setattr(sys, 'argv', ['labelImg'])

    assert labelImg.main() == 1
    assert exited == []
    assert 'unsaved changes' in capsys.readouterr().err


@pytest.mark.parametrize('stderr_mode', ['none', 'raising', 'recording'])
def test_abnormal_dirty_exit_slow_shutdown_survives_bad_stderr_and_exits_nonzero(
        monkeypatch, stderr_mode):
    events = []

    class RaisingStream:
        def write(self, _msg):
            raise OSError('broken pipe')

        def flush(self):
            raise OSError('broken pipe')

    class RecordingStream:
        def write(self, _msg):
            pass

        def flush(self):
            events.append('flush')

    class Service:
        def shutdown(self):
            events.append('shutdown')

        def wait_for_done(self, _msecs):
            events.append('wait_timeout')
            return False

    class Window:
        dirty = True
        _close_accepted = False
        inference_service = Service()

    class App:
        def exec(self):
            return 0

    exited = []
    monkeypatch.delenv('LABELIMG_SELF_TEST', raising=False)
    if stderr_mode == 'recording':
        monkeypatch.setattr(sys, 'stdout', RecordingStream())
        monkeypatch.setattr(sys, 'stderr', RecordingStream())
    else:
        monkeypatch.setattr(sys, 'stderr', None if stderr_mode == 'none' else RaisingStream())
    monkeypatch.setattr(labelImg, '_hard_exit', lambda code: (exited.append(code), events.append(('os_exit', code))))
    monkeypatch.setattr(labelImg, 'get_main_app', lambda _argv: (App(), Window()))
    monkeypatch.setattr(sys, 'argv', ['labelImg'])

    labelImg.main()

    assert exited == [1]
    if stderr_mode == 'recording':
        assert events == ['flush', 'flush', 'shutdown', 'wait_timeout', ('os_exit', 1)]
