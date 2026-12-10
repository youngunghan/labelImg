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
from PyQt5 import sip
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage
from PyQt5.QtWidgets import QApplication, QMessageBox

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
        assert service.receivers(service.predictionReady) == 1
        assert service.receivers(service.predictionFailed) == 1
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

        sip.delete(window)
        assert sip.isdeleted(window) and sip.isdeleted(controller)
        assert not sip.isdeleted(service) and not sip.isdeleted(pool)
        assert not backend.finished.is_set()
    finally:
        backend.release.set()
        assert service.wait_for_done(4000)
        qt_app.processEvents()
        if not sip.isdeleted(window):
            window.set_clean()
            window.close()
            sip.delete(window)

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


def test_close_event_accepts_when_assist_is_already_shutting_down(
        tmp_path, monkeypatch):
    prompts = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: prompts.append(args) or QMessageBox.Cancel)
    image = QImage(8, 8, QImage.Format_RGB32)
    image.fill(0xffffffff)
    assert image.save(str(tmp_path / 'a.png'))
    _, window = get_main_app(['labelImg', str(tmp_path)])
    window.assist._shutting_down = True
    window.set_dirty()

    assert window.close() is True
    assert prompts == []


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
        def exec_(self):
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
    assert reference() is not None and not sip.isdeleted(reference())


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
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication, QMessageBox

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
