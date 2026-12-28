#!/usr/bin/env python
# -*- coding: utf8 -*-
"""Off-the-UI-thread model execution, and the plain-data boundary around it.

This is the ONE Qt-aware module in ``libs/inference``.  The package
``__init__`` does not import it (see its ``_LAZY_EXPORTS``), so ``import
libs.inference`` still costs nothing and the zero-dependency guarantee of the
core -- types / backend ABC / registry -- is untouched.  numpy and onnxruntime
remain absent from this module as well: numpy is used **only if it happens to be
importable**, never required (see ``to_model_image``).

Three constraints shape the design:

**Single worker.**  ``QThreadPool.maxThreadCount == 1``.  An ONNX
``Session.Run`` is not reliably safe to call concurrently on one session, and
CPU inference is already internally parallel -- oversubscribing the box with a
second inference would slow both down while adding a data race.  Requests
therefore queue; they do not race.

**The worker touches no Qt object.**  A ``QImage`` may not be read from a worker
thread while the UI thread is free to repaint/replace it, so the conversion to
model input happens on the UI thread (``to_model_image``) and the worker only
ever sees plain data it owns.  Results come back through ``_workerDelivery``,
delivered queued on the UI thread (or directly under ``SynchronousExecutor``).

**Every result is tagged with the image it was computed for** (and, for
interactive segmentation, an explicit single-use 32-bit ``request_id``).
Backend lifetimes are governed by ref-counted ``_BackendLease`` objects so a
retired backend is never closed while a worker executes inside it and is always
closed exactly once.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import weakref
from collections import OrderedDict, deque

from .types import SegPrompt

try:
    from PyQt5.QtCore import (QMetaObject, QObject, QRunnable, Qt, QThread,
                              QThreadPool, QTimer, pyqtSignal, pyqtSlot)
    from PyQt5.QtGui import QImage
except ImportError:  # pragma: no cover - the app's PyQt4 fallback path
    from PyQt4.QtCore import (QMetaObject, QObject, QRunnable, Qt, QThread,
                              QThreadPool, QTimer, pyqtSignal, pyqtSlot)
    from PyQt4.QtGui import QImage

__all__ = [
    'InferenceService',
    'MAX_SEG_REQUEST_ID',
    'RawImage',
    'to_model_image',
    'ThreadPoolExecutor',
    'SynchronousExecutor',
]

logger = logging.getLogger(__name__)

# Max signed 32-bit int safely round-trippable through PyQt pyqtSignal(int, ...).
MAX_SEG_REQUEST_ID = 2_147_483_647

# Shutdown detaches the service from the window. Keep the Qt emitter and its
# pool alive even if the window and controller are destroyed before jobs finish.
_shutdown_services = set()


class RawImage(object):
    """Dependency-free stand-in for an ``HxWx3`` uint8 array."""

    __slots__ = ('shape', 'data')

    def __init__(self, height, width, data=b''):
        self.shape = (int(height), int(width), 3)
        self.data = data

    @property
    def height(self):
        return self.shape[0]

    @property
    def width(self):
        return self.shape[1]

    def __repr__(self):  # pragma: no cover - debugging aid
        return '<RawImage %dx%d>' % (self.shape[1], self.shape[0])


def _rgb888_bytes(qimage):
    """(height, width, tightly-packed RGB bytes) from a QImage, on this thread."""
    image = qimage.convertToFormat(QImage.Format_RGB888)
    width, height = image.width(), image.height()
    stride = image.bytesPerLine()

    bits = image.constBits()
    size = image.sizeInBytes() if hasattr(image, 'sizeInBytes') else image.byteCount()
    bits.setsize(size)
    buffer = bytes(bits)  # copy — the worker must not alias Qt-owned memory

    row_bytes = width * 3
    if stride == row_bytes:
        return height, width, buffer
    packed = b''.join(buffer[y * stride:y * stride + row_bytes] for y in range(height))
    return height, width, packed


def to_model_image(qimage):
    """Convert a QImage to model input **on the calling (UI) thread**."""
    if qimage is None or qimage.isNull():
        return None

    height, width, packed = _rgb888_bytes(qimage)

    try:
        import numpy as np
    except ImportError:
        return RawImage(height, width, packed)

    array = np.frombuffer(packed, dtype=np.uint8).reshape(height, width, 3)
    return np.ascontiguousarray(array)


def _compute_image_revision(image):
    """Compute a content revision ``(h, w, blake2b_16)`` on the UI thread."""
    if hasattr(image, 'shape') and hasattr(image, 'tobytes'):
        h, w = int(image.shape[0]), int(image.shape[1])
        digest = hashlib.blake2b(image.tobytes(), digest_size=16).digest()
        return (h, w, digest)
    if hasattr(image, 'shape') and hasattr(image, 'data'):
        h, w = int(image.shape[0]), int(image.shape[1])
        raw = image.data if isinstance(image.data, (bytes, bytearray, memoryview)) else bytes(image.data)
        digest = hashlib.blake2b(raw, digest_size=16).digest()
        return (h, w, digest)
    try:
        h = len(image)
        w = len(image[0]) if h else 0
    except (TypeError, IndexError):
        h, w = 0, 0
    digest = hashlib.blake2b(repr(image).encode('utf-8'), digest_size=16).digest()
    return (h, w, digest)


class _BackendLease(object):
    """Ref-counted lifetime wrapper around a non-None ``ModelBackend``."""

    __slots__ = ('backend', 'active_jobs', 'retired', 'closed')

    def __init__(self, backend):
        if backend is None:
            raise ValueError('_BackendLease requires a non-None backend')
        self.backend = backend
        self.active_jobs = 0
        self.retired = False
        self.closed = False


def _safe_close(backend):
    close = getattr(backend, 'close', None)
    if not callable(close):
        return
    try:
        close()
    except Exception:  # noqa: BLE001 - post-commit cleanup must never raise
        logger.warning('Error closing retired inference backend %r', backend, exc_info=True)


class ThreadPoolExecutor(object):
    """Default executor: one worker thread, requests queued behind each other."""

    def __init__(self, parent=None):
        # Deliberately unparented: owned via Python ref in InferenceService /
        # _shutdown_services so closing the window cannot destroy the pool
        # while a worker runnable is still executing.
        self._pool = QThreadPool()
        self._pool.setMaxThreadCount(1)

    def submit(self, job):
        self._pool.start(_Job(job))

    def wait_for_done(self, msecs=30000):
        return self._pool.waitForDone(msecs)

    def cancel_pending(self):
        self._pool.clear()


class SynchronousExecutor(object):
    """Runs the job inline, on the calling thread (deterministic test double)."""

    def submit(self, job):
        job()

    def wait_for_done(self, msecs=0):  # pragma: no cover - nothing to wait for
        return True


class _Job(QRunnable):
    """Adapts a plain callable to QRunnable (QThreadPool takes nothing else)."""

    def __init__(self, fn):
        super(_Job, self).__init__()
        self._fn = fn

    def run(self):
        self._fn()


class InferenceService(QObject):
    """Runs a ``ModelBackend`` off the UI thread and reports back by signal."""

    # (image_path, list[Detection])
    predictionReady = pyqtSignal(str, object)
    # (image_path, human-readable reason)
    predictionFailed = pyqtSignal(str, str)
    # (request_id, image_path, Mask)
    segmentationReady = pyqtSignal(int, str, object)
    # (request_id, image_path, human-readable reason)
    segmentationFailed = pyqtSignal(int, str, str)
    # Emitted with zero locks held after a non-no-op set_backend() commits.
    backendChanged = pyqtSignal()
    # Internal relay: (lease, kind, args) -> _on_worker_delivery on UI thread.
    _workerDelivery = pyqtSignal(object)

    def __init__(self, parent=None, backend=None, executor=None, max_cached_embeddings=4):
        super(InferenceService, self).__init__(parent)
        if (isinstance(max_cached_embeddings, bool)
                or not isinstance(max_cached_embeddings, int)
                or max_cached_embeddings < 1):
            raise ValueError('max_cached_embeddings must be an integer >= 1')

        self._state_lock = threading.Lock()
        self._lease = _BackendLease(backend) if backend is not None else None
        self._retired_backends = {}
        self._retired_nonweak = []
        self._retired_leases = set()
        self._queued_jobs = {}
        self._next_job_id = 0
        self._backend_swap_generation = 0
        self._cache_generation = 0
        self._shutting_down = False

        self._executor = executor if executor is not None else ThreadPoolExecutor(self)
        self._deferred_failures = deque()
        self._failure_timer = QTimer(self)
        self._failure_timer.setSingleShot(True)
        self._failure_timer.timeout.connect(self._deliver_deferred_failure)

        self._embeddings = OrderedDict()
        self._max_cached_embeddings = int(max_cached_embeddings)
        self._next_seg_request_id = 0
        self._pending_seg_ids = set()

        self._workerDelivery.connect(self._on_worker_delivery, Qt.AutoConnection)

    # -- internal lease helpers --------------------------------------------

    def _retire_backend_ref_locked(self, backend):
        if len(self._retired_backends) >= 64:
            dead_ids = [k for k, r in self._retired_backends.items() if r() is None]
            for k in dead_ids:
                del self._retired_backends[k]
        bid = id(backend)
        try:
            ref = weakref.ref(backend)
        except TypeError:
            if not any(item is backend for item in self._retired_nonweak):
                self._retired_nonweak.append(backend)
            return
        self._retired_backends[bid] = ref

    def _is_retired_backend_locked(self, backend):
        bid = id(backend)
        ref = self._retired_backends.get(bid)
        if ref is not None:
            obj = ref()
            if obj is backend:
                return True
            if obj is None:
                del self._retired_backends[bid]
        return any(item is backend for item in self._retired_nonweak)

    def _claim_close_locked(self, lease):
        """Return ``lease.backend`` iff caller won sole close ownership."""
        if (lease is not None
                and lease.retired
                and lease.active_jobs == 0
                and not lease.closed):
            lease.closed = True
            self._retired_leases.discard(lease)
            return lease.backend
        return None

    def _release_lease(self, lease):
        with self._state_lock:
            lease.active_jobs -= 1
            to_close = self._claim_close_locked(lease)
        if to_close is not None:
            _safe_close(to_close)

    def _evict_embedding_locked(self, cache_gen, image_path):
        stale_keys = [k for k in self._embeddings if k[0] == cache_gen and k[1] == image_path]
        for k in stale_keys:
            del self._embeddings[k]

    def _store_embedding_locked(self, cache_gen, image_path, image_revision, embedding):
        self._evict_embedding_locked(cache_gen, image_path)
        key = (cache_gen, image_path, image_revision)
        self._embeddings[key] = embedding
        self._embeddings.move_to_end(key)
        while len(self._embeddings) > self._max_cached_embeddings:
            self._embeddings.popitem(last=False)

    # -- backend -----------------------------------------------------------

    def backend(self):
        with self._state_lock:
            return self._lease.backend if self._lease is not None else None

    def set_backend(self, new_backend):
        """Swap the model under ref-counted lease ownership."""
        to_close = None
        changed = False
        with self._state_lock:
            if self._shutting_down:
                if new_backend is not None and not self._is_retired_backend_locked(new_backend):
                    self._retire_backend_ref_locked(new_backend)
                    to_close = new_backend
                else:
                    return
            elif (self._lease is None and new_backend is None) or (
                self._lease is not None
                and self._lease.backend is new_backend
                and not self._lease.retired
            ):
                return
            elif new_backend is not None and self._is_retired_backend_locked(new_backend):
                raise ValueError(
                    'Cannot reinstall a retired ModelBackend instance; construct a fresh backend instead.'
                )
            else:
                old_lease = self._lease
                if old_lease is not None:
                    old_lease.retired = True
                    self._retire_backend_ref_locked(old_lease.backend)
                    self._retired_leases.add(old_lease)
                self._lease = _BackendLease(new_backend) if new_backend is not None else None
                self._backend_swap_generation += 1
                self._cache_generation += 1
                self._embeddings.clear()
                to_close = self._claim_close_locked(old_lease)
                changed = True
        if to_close is not None:
            _safe_close(to_close)
        if changed:
            self.backendChanged.emit()

    def is_available(self):
        with self._state_lock:
            return self._lease is not None

    # -- executor ----------------------------------------------------------

    def set_executor(self, executor):
        """Swap how jobs are run (tests inject SynchronousExecutor)."""
        self._executor = executor

    # -- embedding cache ---------------------------------------------------

    def embedding(self, image_path, image_revision=None):
        with self._state_lock:
            key = (self._cache_generation, image_path, image_revision)
            if key not in self._embeddings:
                return None
            self._embeddings.move_to_end(key)
            return self._embeddings[key]

    def set_embedding(self, image_path, embedding, image_revision=None):
        with self._state_lock:
            if self._shutting_down:
                return
            self._store_embedding_locked(
                self._cache_generation, image_path, image_revision, embedding
            )

    def clear_embeddings(self):
        """Invalidate cached embeddings without bumping ``_backend_swap_generation``."""
        with self._state_lock:
            self._cache_generation += 1
            self._embeddings.clear()

    # -- request IDs -------------------------------------------------------

    def allocate_seg_request_id(self) -> int:
        with self._state_lock:
            if self._next_seg_request_id >= MAX_SEG_REQUEST_ID:
                raise ValueError('Segmentation request_id space exhausted')
            self._next_seg_request_id += 1
            req_id = self._next_seg_request_id
            self._pending_seg_ids.add(req_id)
            return req_id

    # -- inference ---------------------------------------------------------

    @pyqtSlot()
    def _cleanup_qt_on_owner_thread(self):
        self.blockSignals(True)
        self._failure_timer.stop()
        self.setParent(None)

    def _safe_emit_worker_delivery(self, lease, kind, args):
        with self._state_lock:
            if self._shutting_down or lease.retired:
                return
        try:
            self._workerDelivery.emit((lease, kind, args))
        except RuntimeError:
            # Qt parent may have destroyed the C++ wrapper before queued
            # cross-thread shutdown detached it.
            return

    def shutdown(self):
        """Stop dispatch and result delivery, without waiting on active workers."""
        candidate_leases = set()
        with self._state_lock:
            if self._shutting_down:
                return
            self._shutting_down = True
            self._backend_swap_generation += 1
            self._cache_generation += 1
            self._embeddings.clear()
            self._pending_seg_ids.clear()
            self._deferred_failures.clear()
            if self._lease is not None:
                self._lease.retired = True
                self._retire_backend_ref_locked(self._lease.backend)
                self._retired_leases.add(self._lease)
                candidate_leases.add(self._lease)
                self._lease = None

        _shutdown_services.add(self)
        try:
            if QThread.currentThread() is self.thread():
                self._cleanup_qt_on_owner_thread()
            else:
                QMetaObject.invokeMethod(
                    self, '_cleanup_qt_on_owner_thread', Qt.QueuedConnection
                )
        except RuntimeError:
            # Qt parent may already have destroyed the C++ wrapper; still drain
            # queued jobs and close retired leases below.
            pass
        cancel_pending = getattr(self._executor, 'cancel_pending', None)
        if cancel_pending is not None:
            cancel_pending()

        to_close_list = []
        with self._state_lock:
            for _job_id, q_lease in list(self._queued_jobs.items()):
                q_lease.active_jobs -= 1
                candidate_leases.add(q_lease)
            self._queued_jobs.clear()
            for lease in candidate_leases:
                backend = self._claim_close_locked(lease)
                if backend is not None:
                    to_close_list.append(backend)

        for backend in to_close_list:
            _safe_close(backend)

    def predict_async(self, image_path, image):
        """Queue a detection run for ``image``, tagged with ``image_path``."""
        norm_path = image_path or ''
        with self._state_lock:
            if self._shutting_down:
                return False
            swap_gen = self._backend_swap_generation
            lease = self._lease
            if lease is None:
                reason = 'No model backend is loaded.'
                job_id = None
            elif image is None:
                reason = 'No image to run the model on.'
                job_id = None
            else:
                reason = None
                lease.active_jobs += 1
                self._next_job_id += 1
                job_id = self._next_job_id
                self._queued_jobs[job_id] = lease

        if reason is not None:
            self._emit_failed_deferred(norm_path, reason, swap_gen=swap_gen)
            return False

        def job():
            with self._state_lock:
                popped = self._queued_jobs.pop(job_id, None)
            if popped is None:
                return
            try:
                with self._state_lock:
                    if self._shutting_down or lease.retired:
                        return
                try:
                    detections = list(lease.backend.predict(image))
                except Exception as exc:  # noqa: BLE001 - a bad model must not kill the app
                    logger.warning('Inference failed for %s: %s', norm_path, exc)
                    self._safe_emit_worker_delivery(
                        lease, 'predictionFailed', (norm_path, '%s' % exc)
                    )
                    return
                self._safe_emit_worker_delivery(
                    lease, 'predictionReady', (norm_path, detections)
                )
            finally:
                self._release_lease(lease)

        try:
            self._executor.submit(job)
        except Exception as exc:  # noqa: BLE001
            self._rollback_submit_failure(job_id, lease)
            self._emit_failed_deferred(norm_path, '%s' % exc, swap_gen=swap_gen)
            return False
        return True

    def segment_async(self, image_path, image, prompts, *, request_id=None):
        """Queue an interactive segmentation run with a single-use 32-bit request ID."""
        norm_path = image_path or ''
        with self._state_lock:
            if self._shutting_down:
                self._pending_seg_ids.discard(request_id)
                return None

            if request_id is None:
                if self._next_seg_request_id >= MAX_SEG_REQUEST_ID:
                    raise ValueError('Segmentation request_id space exhausted')
                self._next_seg_request_id += 1
                req_id = self._next_seg_request_id
            else:
                if (type(request_id) is not int
                        or request_id < 1
                        or request_id > MAX_SEG_REQUEST_ID):
                    raise ValueError('Duplicate or invalid segmentation request_id: %r' % (request_id,))
                if request_id in self._pending_seg_ids:
                    self._pending_seg_ids.remove(request_id)
                    req_id = request_id
                elif request_id > self._next_seg_request_id:
                    self._next_seg_request_id = request_id
                    req_id = request_id
                else:
                    raise ValueError('Duplicate or invalid segmentation request_id: %r' % (request_id,))

            swap_gen = self._backend_swap_generation
            cache_gen = self._cache_generation
            lease = self._lease

            if lease is None:
                reason = 'No model backend is loaded.'
                job_id = None
            elif not getattr(lease.backend, 'supports_segmentation', False):
                reason = 'Current model backend does not support segmentation.'
                job_id = None
            elif image is None:
                reason = 'No image to run the model on.'
                job_id = None
            elif prompts is None or (not prompts.points and prompts.box is None):
                reason = 'No segmentation prompt provided.'
                job_id = None
            else:
                reason = None
                prompt_copy = SegPrompt(points=list(prompts.points), box=prompts.box)
                image_revision = _compute_image_revision(image)
                lease.active_jobs += 1
                self._next_job_id += 1
                job_id = self._next_job_id
                self._queued_jobs[job_id] = lease

        if reason is not None:
            self._emit_segmentation_failed_deferred(req_id, norm_path, reason, swap_gen=swap_gen)
            return req_id

        cache_key = (cache_gen, norm_path, image_revision)

        def job():
            with self._state_lock:
                popped = self._queued_jobs.pop(job_id, None)
            if popped is None:
                return
            try:
                with self._state_lock:
                    if self._shutting_down or lease.retired:
                        return
                    emb = self._embeddings.get(cache_key)
                    if emb is not None:
                        self._embeddings.move_to_end(cache_key)
                try:
                    if emb is None:
                        emb = lease.backend.embed(image)
                        with self._state_lock:
                            if self._shutting_down or lease.retired:
                                return
                            if (self._cache_generation == cache_gen
                                    and self._lease is lease):
                                self._store_embedding_locked(
                                    cache_gen, norm_path, image_revision, emb
                                )
                    mask = lease.backend.segment(image, prompt_copy, embedding=emb)
                except Exception as exc:  # noqa: BLE001
                    logger.warning('Segmentation failed for %s: %s', norm_path, exc)
                    self._safe_emit_worker_delivery(
                        lease, 'segmentationFailed', (req_id, norm_path, '%s' % exc)
                    )
                    return
                self._safe_emit_worker_delivery(
                    lease, 'segmentationReady', (req_id, norm_path, mask)
                )
            finally:
                self._release_lease(lease)

        try:
            self._executor.submit(job)
        except Exception as exc:  # noqa: BLE001
            self._rollback_submit_failure(job_id, lease)
            self._emit_segmentation_failed_deferred(req_id, norm_path, '%s' % exc, swap_gen=swap_gen)
            return req_id
        return req_id

    def _rollback_submit_failure(self, job_id, lease):
        to_close = None
        with self._state_lock:
            popped = self._queued_jobs.pop(job_id, None)
            if popped is not None:
                lease.active_jobs -= 1
                to_close = self._claim_close_locked(lease)
        if to_close is not None:
            _safe_close(to_close)

    def _on_worker_delivery(self, delivery):
        lease, kind, args = delivery
        with self._state_lock:
            drop = self._shutting_down or lease.retired
        if drop:
            return
        if kind == 'predictionReady':
            self.predictionReady.emit(*args)
        elif kind == 'predictionFailed':
            self.predictionFailed.emit(*args)
        elif kind == 'segmentationReady':
            self.segmentationReady.emit(*args)
        elif kind == 'segmentationFailed':
            self.segmentationFailed.emit(*args)

    def _emit_failed_deferred(self, image_path, reason, *, swap_gen=None):
        with self._state_lock:
            if self._shutting_down:
                return
            if swap_gen is None:
                swap_gen = self._backend_swap_generation
            self._deferred_failures.append((swap_gen, 'predict', (image_path or '', reason)))
        if not self._failure_timer.isActive():
            self._failure_timer.start(0)

    def _emit_segmentation_failed_deferred(self, request_id, image_path, reason, *, swap_gen=None):
        with self._state_lock:
            if self._shutting_down:
                return
            if swap_gen is None:
                swap_gen = self._backend_swap_generation
            self._deferred_failures.append((swap_gen, 'segment', (request_id, image_path or '', reason)))
        if not self._failure_timer.isActive():
            self._failure_timer.start(0)

    def _deliver_deferred_failure(self):
        with self._state_lock:
            if self._shutting_down:
                self._deferred_failures.clear()
                return
            if not self._deferred_failures:
                return
            swap_gen, kind, args = self._deferred_failures.popleft()
            drop = swap_gen != self._backend_swap_generation
            has_more = bool(self._deferred_failures)
        if not drop:
            if kind == 'predict':
                self.predictionFailed.emit(*args)
            elif kind == 'segment':
                self.segmentationFailed.emit(*args)
        if has_more:
            with self._state_lock:
                still_live = not self._shutting_down
            if still_live and not self._failure_timer.isActive():
                self._failure_timer.start(0)

    def wait_for_done(self, msecs=30000):
        """Block until queued work drains (shutdown / tests)."""
        return self._executor.wait_for_done(msecs)
