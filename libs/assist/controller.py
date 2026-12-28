#!/usr/bin/env python
# -*- coding: utf8 -*-
"""AssistController -- the one object MainWindow delegates "AI" to.

MainWindow is already a god object; the point of this class is that adding the
ML-assist feature costs it *wiring only* (construct, splice the actions into a
menu and into ``onLoadActive``, one filter in ``save_labels``).  All behaviour --
which actions exist, what the confidence threshold means, what accept/reject do
-- lives here.

Two invariants worth stating out loud, because breaking either produces a silent
data bug rather than a crash:

**A suggestion is not data until the user accepts or edits it.**  Provisional shapes live
on the canvas and in the label list, but ``MainWindow.save_labels`` filters them
out, so they cannot reach an annotation file.  Accepting one is exactly
"clear ``provisional``"; rejecting one is exactly "remove it".

**A result may arrive for an image the user has already left.**  Inference is
slow, navigation is not. Interactive results carry the document token from
dispatch, so returning to the same path cannot revive an old request.
"""

import logging
import os
from contextlib import contextmanager

try:
    from PyQt5.QtCore import QObject, Qt, QTimer, pyqtSlot
    from PyQt5.QtGui import QColor, QImageReader
    from PyQt5.QtWidgets import (QHBoxLayout, QLabel, QListWidgetItem, QSlider,
                                 QWidget, QWidgetAction)
except ImportError:  # pragma: no cover - the app's PyQt4 fallback path
    from PyQt4.QtCore import QObject, Qt, QTimer, pyqtSlot
    from PyQt4.QtGui import (QColor, QHBoxLayout, QImageReader, QLabel,
                             QListWidgetItem, QSlider, QWidget, QWidgetAction)

from libs.assist.batch_label import has_existing_annotation, write_auto_labels
from libs.assist.suggestion import (detection_to_shape, mask_to_shape,
                                    style_as_committed)
from libs.constants import (SETTING_CONF_THRESHOLD, SETTING_DECODER_MODEL_PATH,
                            SETTING_MODEL_BACKEND, SETTING_MODEL_PATH)
from libs.inference.registry import DEFAULT_BACKEND, build_backend
from libs.inference.service import to_model_image
from libs.inference.types import SegPrompt, least_confidence
from libs.labelFile import LabelFileFormat
from libs.utils import generate_color_by_text, new_action

logger = logging.getLogger(__name__)

DEFAULT_CONF_THRESHOLD = 0.5

# Batch uncertainty only drops the backend's score < 0.1 noise tail.
# It is still 1 - mean over kept boxes, or 1.0 if nothing is kept ("nothing found").
UNCERTAINTY_MIN_SCORE = 0.1

# Checked against every shortcut the app actually binds at runtime (dump of
# QAction.shortcut() over MainWindow.findChildren(QAction)), not against a
# guess: this fork has already shipped one bug caused by a double-bound key
# (Single Class Mode had to move off Ctrl+Shift+S). Qt does not warn about an
# ambiguous shortcut -- it silently disables BOTH actions bound to it.
#   Taken and deliberately avoided: Delete ("Delete RectBox"), Ctrl+D
#   ("Duplicate RectBox"), Ctrl+A/Ctrl+H (show/hide boxes), Ctrl+S/Ctrl+Shift+S,
#   Ctrl+E/Ctrl+Shift+E, a/d/w/g/b/space, Ctrl+{O,Q,R,U,V,W,Y,Z,J,L,F},
#   Ctrl+Shift+{A,C,D,F,L,O,P,R}, Ctrl+{+,-,=} and Ctrl+Shift+{+,-,=}.
SHORTCUT_AUTO_LABEL = 'Ctrl+I'
SHORTCUT_ACCEPT_SELECTED = 'Ctrl+Shift+Return'
SHORTCUT_REJECT_SELECTED = 'Ctrl+Shift+Backspace'
SHORTCUT_ACCEPT_ALL = 'Ctrl+Return'
SHORTCUT_REJECT_ALL = 'Ctrl+Backspace'
# Phase 4 (active-learning triage). Ctrl+Shift+U is free against the same
# checked-at-runtime dump as the block above ('U' is not in either the
# Ctrl+{...} or Ctrl+Shift+{...} taken sets listed there) -- 'U' for
# "Uncertainty". Score Folder and Restore Order deliberately get NO shortcut:
# they are one-shot/rare menu actions (a batch scan; an order reset), and
# every remaining free key is also at the mercy of File > Edit Classify
# Categories, which lets a user rebind classify actions to arbitrary single
# keys at runtime -- stacking more static shortcuts into that space buys
# little for actions nobody needs to reach without the mouse.
SHORTCUT_SORT_BY_UNCERTAINTY = 'Ctrl+Shift+U'
SHORTCUT_SMART_SEGMENT = 'Ctrl+M'

# Two distinct "AI disabled" causes need two distinct hints (see
# _unavailable_hint / refresh_actions): nothing was configured at all (fresh
# install, SETTING_MODEL_BACKEND unset -- DEFAULT_BACKEND is None precisely so
# this is the out-of-the-box state), versus a backend WAS named but its
# construction failed (missing extras, or extras present but SETTING_MODEL_PATH
# missing/invalid). Telling a fresh-install user to just install the extras
# would be accurate but incomplete -- they alone do nothing without also
# choosing a backend and a model path -- so that case gets its own message
# rather than reusing the "something failed" one. Both hints point at
# `pip install -e ".[ai]"` from this checkout: this fork is not published to
# PyPI, so the plain package-name form would silently fetch an unrelated
# upstream project instead.
NO_BACKEND_CONFIGURED_HINT = (
    "No model backend configured — set a backend (e.g. 'yolo_onnx') and a model "
    "path in Settings; installing the extras alone is not enough. This fork "
    "isn't on PyPI: install from your checkout with pip install -e \".[ai]\"")
BACKEND_UNAVAILABLE_HINT = (
    "Model backend %r is unavailable — install from your checkout with "
    "pip install -e \".[ai]\" (this fork isn't on PyPI) and check that the "
    "configured model path is valid")

# Before DEFAULT_BACKEND was fixed to None, it was 'stub'. Anyone who ran
# labelImg during that window and closed it even once now has 'stub' sitting
# in their settings pickle as an EXPLICIT SETTING_MODEL_BACKEND value -- the
# old, unconditional closeEvent write (see labelImg.py MainWindow.closeEvent)
# turned that implicit default into a sticky one. There is no settings-picker
# UI (see NO_BACKEND_CONFIGURED_HINT above) and no doc ever tells a user to
# set 'stub' by hand, so a persisted 'stub' can only be that old leak -- never
# a deliberate opt-in -- and reading it back must not resurrect StubBackend's
# fabricated (image-dimension-derived) detections. This is checked here, at
# the single choke point every AssistController construction reads settings
# through, so it holds no matter how many times the tainted pickle is loaded
# and re-saved. `stub` remains fully usable when selected EXPLICITLY
# in-process (AssistController.set_backend, or build_backend({'backend':
# 'stub', ...}) directly, as the tests do) -- only this settings-read path
# treats the persisted name as unset.
_LEGACY_IMPLICIT_DEFAULT_BACKEND = 'stub'


class ModelSettingsError(Exception):
    """Raised by AssistController.apply_model_settings; ``str(exc)`` is the
    user-facing message.

    Two different failure causes are deliberately kept apart (see
    apply_model_settings): the backend's runtime not being installed in this
    build at all, versus everything being installed but the CHOSEN
    configuration (empty/missing/non-.onnx path, or a file that fails to
    load) being wrong. A user with no onnxruntime needs a completely
    different next step (``pip install -e ".[ai]"``) from one who has it but
    pointed the dialog at the wrong file, so the two must not collapse into
    one generic "something went wrong" message.
    """


# Backends the in-app Model Settings dialog is allowed to offer.
# Deliberately excludes 'stub': see _LEGACY_IMPLICIT_DEFAULT_BACKEND above --
# a persisted 'stub' is unconditionally read back as *unset* by this
# controller's own __init__, so letting a user explicitly pick it here would
# create a setting that silently stops applying the moment the app is
# restarted. 'stub' remains fully usable PROGRAMMATICALLY (tests, this
# module's own set_backend) -- it is just never offered as a UI choice.
AVAILABLE_UI_BACKENDS = ('yolo_onnx', 'mobile_sam')

# Optional-dependency modules each UI-selectable backend needs to actually
# construct, checked BEFORE attempting to build the backend (see
# apply_model_settings) so "the extras are not installed" can be reported as
# its own, distinct cause rather than folded into "bad model path".
_BACKEND_REQUIRED_MODULES = {
    'yolo_onnx': ('numpy', 'onnxruntime'),
    'mobile_sam': ('numpy', 'onnxruntime'),
}

RUNTIME_MISSING_HINT = (
    "This backend needs %s, which %s not installed in this build. Install "
    "the extras from your checkout with pip install -e \".[ai]\" (this fork "
    "isn't on PyPI) -- or use a released build/exe, which already bundles "
    "it.")


def _importable(module_name):
    """Whether ``module_name`` can be imported right now, without keeping it
    imported for longer than the check needs (a plain ``__import__`` leaves
    it in ``sys.modules``, same as any other import -- there is nothing to
    undo, this just doesn't add any new state beyond that).

    Deliberately the same probe ``libs/inference/yolo_onnx.py``'s ``_require``
    and the test suite's own ``_importable`` helpers use (``mock.patch.dict``
    on ``sys.modules`` with the module name set to ``None`` is what makes
    this raise ``ImportError``, exactly like a genuinely absent package
    would) -- so a test can simulate "no onnxruntime in this install" the
    same way whether it is exercising the backend directly or this dialog
    logic.
    """
    try:
        __import__(module_name)
    except ImportError:
        return False
    return True


class AssistController(QObject):

    def __init__(self, app, service, parent=None):
        super(AssistController, self).__init__(parent if parent is not None else app)
        self.app = app
        self.service = service
        self._shutting_down = False

        settings = app.settings
        raw_backend_name = settings.get(SETTING_MODEL_BACKEND, DEFAULT_BACKEND)
        if raw_backend_name is not None and not isinstance(raw_backend_name, str):
            logger.warning('Ignoring non-string persisted %s=%r',
                           SETTING_MODEL_BACKEND, raw_backend_name)
            raw_backend_name = None
        if raw_backend_name == _LEGACY_IMPLICIT_DEFAULT_BACKEND:
            logger.info(
                "Ignoring persisted %s=%r: this is the pre-fix implicit "
                "default (DEFAULT_BACKEND used to be 'stub'), never a "
                "deliberate choice -- there is no settings UI that writes "
                "it. Treating it as unset instead of building StubBackend "
                "and showing fabricated detections as if a real model ran.",
                SETTING_MODEL_BACKEND, raw_backend_name)
            raw_backend_name = None
        self.backend_name = raw_backend_name or DEFAULT_BACKEND
        self.model_path = settings.get(SETTING_MODEL_PATH, None)
        self.decoder_model_path = settings.get(SETTING_DECODER_MODEL_PATH, None)
        self.threshold = self._sanitize_threshold(
            settings.get(SETTING_CONF_THRESHOLD, DEFAULT_CONF_THRESHOLD))

        # Detections for the current image, kept whole (unfiltered) so that
        # moving the threshold re-filters what is on screen WITHOUT re-running
        # the model. `_shapes` maps detection index -> the Shape currently
        # showing it (absent = filtered out / never shown / dismissed).
        self._detections = []
        self._shapes = {}
        # Detection indices the user removed or promoted. Threshold changes
        # must leave those detections alone for the rest of this result.
        self._dismissed = set()
        # The shape this controller is currently removing. remove_label reports
        # EVERY removal back to us (discard_shape); this is how the ones we asked
        # for are told apart from the user's own, which must not be mistaken for
        # a dismissal.
        self._removing = None

        self.action_auto = None
        self.action_accept_selected = None
        self.action_reject_selected = None
        self.action_accept = None
        self.action_reject = None
        self.action_threshold = None
        self.action_auto_label_folder = None
        self.action_smart_segment = None
        self._threshold_slider = None
        self._threshold_value_label = None
        self._actions = []

        # -- interactive segmentation (Phase 6 / MobileSAM) ------------------
        self._sam_mode_active = False
        self._sam_prompt = SegPrompt()
        self._active_seg_request_id = None
        self._sam_preview_shape = None
        self._sam_preview_request_id = None
        self._sam_preview_backend = None
        self._in_controller_set_backend = False

        # -- active-learning triage (Phase 4) -------------------------------
        # image_path -> uncertainty (0..1, least_confidence of detections at
        # or above the batch score floor). Populated by score_folder and used by
        # sort_by_uncertainty. It belongs to the CURRENTLY SCANNED folder, so a
        # fresh directory scan clears it (on_directory_scanned) but a
        # same-directory refresh after a classify/delete/undo move does not
        # (see import_dir_images' reset_active_learning parameter) -- that
        # refresh must not throw away the triage order mid-session.
        self._uncertainty = {}
        # Failure scores stay in _uncertainty for ranking. Sort availability
        # considers only scored paths that have a successful result.
        self._failed_scores = set()
        self._ranks_cache = None  # invalidated on score or image-list changes
        # Filesystem-order snapshot taken at the same moment _uncertainty is
        # cleared, so "Restore Original Order" has something to restore even
        # after several sorts.
        self._original_order = None
        # True from a successful sort_by_uncertainty() until
        # restore_original_order() or a fresh directory scan. Lets
        # reapply_sort_if_active() keep the triage queue in uncertainty order
        # across the same-directory rescans classify/delete/undo trigger --
        # see that method's docstring for why this is not optional.
        self._sort_active = False

        # One batch run at a time; state for the currently running scan (or
        # all-default/empty when none is running). _batch_current_path is
        # the one image the batch is currently waiting a result for (used by
        # _load_model_image / status text / _advance_batch), but which FLOW
        # a result belongs to is decided by _dispatch_request /
        # _pop_request_kind's FIFO tag, not by matching this path -- see
        # _dispatch_request's docstring for why bare path equality is wrong.
        self._batch_active = False
        self._batch_snapshot = []
        self._batch_index = 0
        self._batch_total = 0
        self._batch_scored = 0
        self._batch_failed = 0
        self._batch_current_path = None
        # Bumped every time a batch run's IDENTITY changes -- a fresh run
        # starting (score_folder), or the current run ending/invalidating
        # (cancel_batch_scoring, on_directory_scanned, _finish_batch). Tags
        # each batch dispatch (see _dispatch_request) so a result belonging
        # to a run that has since been superseded by a NEWER run (not merely
        # "no run right now", which `_batch_active` alone already covers) is
        # detectable -- see on_prediction_ready/on_prediction_failed.
        self._batch_generation = 0

        # -- safe batch auto-label (Phase 3) --------------------------------
        self._autolabel_active = False
        self._autolabel_snapshot = []
        self._autolabel_index = 0
        self._autolabel_total = 0
        self._autolabel_labeled = 0
        self._autolabel_skipped = 0
        self._autolabel_empty = 0
        self._autolabel_failed = 0
        self._autolabel_current_path = None
        self._autolabel_current_qimage = None
        self._autolabel_context = None
        self._autolabel_generation = 0

        # Bumped for each interactive request and backend swap. Each dispatch
        # carries its generation so a superseded result or failure is dropped
        # even if it still targets the current image.
        self._interactive_generation = 0
        self._document_token = 0
        self._label_dialogs = 0
        self._held_result = None
        self._held_sync = None

        # FIFO of (kind, generation, document token) tags, one per predict_async
        # dispatch (_dispatch_request) and popped by on_prediction_ready /
        # on_prediction_failed (_pop_request_kind). InferenceService's single
        # worker resolves requests strictly in submission order, so the KIND
        # half of the tag is what tells an interactive result and a batch
        # result apart CORRECTLY even when a Ctrl+I request is still
        # outstanding when score_folder() starts and both happen to target
        # the same image path -- routing by bare path equality (the pre-fix
        # approach) misattributes exactly that race. The GENERATION half
        # drops results from superseded batch runs and interactive requests.
        self._pending_requests = []

        self.action_score_folder = None
        self.action_sort = None
        self.action_restore_order = None
        self._score_label = None
        # The tooltip/statusTip each action carries while available (set by
        # new_action's `tip` argument, or '' for the threshold widget action).
        # refresh_actions overwrites both with the disabled-state hint while the
        # backend is unavailable, and must restore exactly this -- not whatever
        # is left sitting in statusTip() -- once it becomes available again.
        self._base_tips = {}

        self.service.predictionReady.connect(self.on_prediction_ready)
        self.service.predictionFailed.connect(self.on_prediction_failed)
        self.service.segmentationReady.connect(self.on_segmentation_ready)
        self.service.segmentationFailed.connect(self.on_segmentation_failed)
        backend_changed = getattr(self.service, 'backendChanged', None)
        if backend_changed is not None:
            backend_changed.connect(self._on_service_backend_changed)
        canvas = getattr(self.app, 'canvas', None)
        if canvas is not None:
            for sig_name, slot in (
                ('samPromptClicked', self.on_sam_prompt_click),
                ('samPromptUndo', self.on_sam_prompt_undo),
                ('samPromptCancelled', self.cancel_sam_mode),
                ('samPromptAccepted', self.accept_sam_preview),
            ):
                sig = getattr(canvas, sig_name, None)
                if sig is not None:
                    sig.connect(slot)
        self.service.set_backend(self._build_backend())

    def shutdown(self):
        """Stop window-side inference after the close has been accepted."""
        if self._shutting_down:
            return
        self._shutting_down = True
        self.cancel_sam_mode()
        self.cancel_batch_scoring()
        self.cancel_auto_label_folder()
        self.reset_document()
        self._pending_requests.clear()
        self.service.predictionReady.disconnect(self.on_prediction_ready)
        self.service.predictionFailed.disconnect(self.on_prediction_failed)
        self.service.segmentationReady.disconnect(self.on_segmentation_ready)
        self.service.segmentationFailed.disconnect(self.on_segmentation_failed)
        backend_changed = getattr(self.service, 'backendChanged', None)
        if backend_changed is not None:
            backend_changed.disconnect(self._on_service_backend_changed)
        canvas = getattr(self.app, 'canvas', None)
        if canvas is not None:
            for sig_name, slot in (
                ('samPromptClicked', self.on_sam_prompt_click),
                ('samPromptUndo', self.on_sam_prompt_undo),
                ('samPromptCancelled', self.cancel_sam_mode),
                ('samPromptAccepted', self.accept_sam_preview),
            ):
                sig = getattr(canvas, sig_name, None)
                if sig is not None:
                    sig.disconnect(slot)
        self.service.shutdown()

    # -- backend -----------------------------------------------------------

    def _build_backend(self):
        """Ask the registry for the configured backend; None is a normal answer.

        ``conf_threshold`` is deliberately 0.0: the *backend* must not pre-filter
        by confidence, because then a user lowering the UI threshold would need a
        second inference run to see the boxes it had already discarded. The model
        returns everything it found; this controller decides what is shown.
        """
        config = {
            'backend': self.backend_name,
            'model_path': self.model_path,
            'conf_threshold': 0.0,
        }
        if self.backend_name == 'mobile_sam':
            config['decoder_model_path'] = self.decoder_model_path
        return build_backend(config)

    @pyqtSlot()
    def _on_service_backend_changed(self):
        if self._shutting_down or self._in_controller_set_backend:
            return
        self.cancel_sam_mode()
        if self._pending_requests:
            self._pending_requests.clear()
            if self._batch_active:
                self.cancel_batch_scoring()
            if self._autolabel_active:
                self.cancel_auto_label_folder()
            self._interactive_generation += 1
        try:
            self.refresh_actions()
        except Exception:  # noqa: BLE001
            logger.warning('Failed to refresh actions after direct backend swap', exc_info=True)

    def set_backend(self, backend, *, model_status=''):
        """Replace the backend and discard the previous model's output.

        Cancelling the batch and bumping the interactive generation invalidate
        outstanding requests. Clear completed scores and provisional boxes too.
        Restore filesystem order only when uncertainty sorting was active:
        a same-folder rescan can leave an older snapshot on an unsorted list.
        """
        self.cancel_sam_mode()
        if self._batch_active:
            self.cancel_batch_scoring()
        if self._autolabel_active:
            self.cancel_auto_label_folder()
        old_backend = self.service.backend()
        self._in_controller_set_backend = True
        try:
            self.service.set_backend(backend)
        finally:
            self._in_controller_set_backend = False
        if old_backend is not backend:
            self._pending_requests.clear()
        self._uncertainty.clear()
        self._failed_scores.clear()
        self._invalidate_ranks()
        self.refresh_file_list()
        if self._sort_active:
            self.restore_original_order()
        self._interactive_generation += 1
        self.clear_suggestions()  # also calls refresh_actions()
        status = _get_string(self.app, 'str5UncertaintyScoresCleared')
        if model_status:
            status = '%s %s' % (model_status, status)
        self.app.status(status)

    @staticmethod
    def _close_candidate_safely(backend):
        if backend is None:
            return
        try:
            backend.close()
        except Exception:  # noqa: BLE001
            logger.warning('Error closing rejected candidate backend %r', backend, exc_info=True)

    def apply_model_settings(self, backend_name, model_path, decoder_model_path=None):
        """Validate, persist and apply one Model Settings choice.

        Implements a persist-then-swap commit and failure-recovery contract:
        construct the candidate backend first, atomically save staged settings
        on a copy of ``settings.data``, commit ``settings.data`` in memory on
        write success, then swap the live backend and commit controller
        attributes. Any pre-commit failure closes the candidate once and
        preserves (or rolls back) settings and prior state.
        """
        if self._shutting_down or getattr(self.service, '_shutting_down', False):
            raise ModelSettingsError('Application is shutting down.')

        prev_data = self.app.settings.data.copy()
        backend_name = (backend_name or '').strip() or None

        if backend_name is None:
            staged = prev_data.copy()
            # Keep the last model path(s) for re-enabling the backend later.
            staged.pop(SETTING_MODEL_BACKEND, None)
            if not self._save_model_settings(staged):
                return
            try:
                self.set_backend(None, model_status=_get_string(self.app, 'str5AiModelDisabled'))
            except Exception as exc:
                if self.service.backend() is not None:
                    self._rollback_model_settings(prev_data, exc)
                logger.warning('Post-commit UI refresh failed after disabling AI backend: %s', exc, exc_info=True)
            self.backend_name = None
            try:
                self.refresh_actions()
            except Exception:  # noqa: BLE001
                logger.warning('Post-commit action refresh failed after disabling AI backend', exc_info=True)
            return

        if backend_name not in AVAILABLE_UI_BACKENDS:
            raise ModelSettingsError('Unknown or unsupported backend: %r' % (backend_name,))

        model_path = (model_path or '').strip()
        if not model_path:
            raise ModelSettingsError('Choose a model file (.onnx) before applying.')
        if not model_path.lower().endswith('.onnx'):
            raise ModelSettingsError('Not an .onnx file: %s' % model_path)
        if not os.path.isfile(model_path):
            raise ModelSettingsError('Model file not found: %s' % model_path)

        dec_path = None
        if backend_name == 'mobile_sam':
            dec_path = (decoder_model_path or '').strip() or None
            if dec_path is not None:
                if not dec_path.lower().endswith('.onnx'):
                    raise ModelSettingsError('Decoder is not an .onnx file: %s' % dec_path)
                if not os.path.isfile(dec_path):
                    raise ModelSettingsError('Decoder model file not found: %s' % dec_path)
            else:
                from libs.inference.mobile_sam import _discover_decoder_path
                try:
                    _discover_decoder_path(model_path)
                except (ValueError, OSError) as exc:
                    raise ModelSettingsError(str(exc)) from exc

        missing = [name for name in _BACKEND_REQUIRED_MODULES.get(backend_name, ())
                   if not _importable(name)]
        if missing:
            plural = len(missing) > 1
            raise ModelSettingsError(RUNTIME_MISSING_HINT % (
                ' and '.join(missing), 'are' if plural else 'is'))

        config = {
            'backend': backend_name,
            'model_path': model_path,
            'conf_threshold': 0.0,
        }
        if backend_name == 'mobile_sam':
            config['decoder_model_path'] = dec_path

        backend = build_backend(config)
        if backend is None:
            if backend_name == 'mobile_sam':
                raise ModelSettingsError(
                    'Could not load this MobileSAM model pair -- check that the '
                    'encoder and decoder .onnx files match the MobileSAM export '
                    'contract. Check the log for details.')
            raise ModelSettingsError(
                'Could not load this model -- the file may be corrupt, not a '
                'YOLOv5/v8 ONNX export, or otherwise unsupported. Check the '
                'log for details.')

        staged = prev_data.copy()
        staged[SETTING_MODEL_BACKEND] = backend_name
        staged[SETTING_MODEL_PATH] = model_path
        if backend_name == 'mobile_sam':
            if dec_path is not None:
                staged[SETTING_DECODER_MODEL_PATH] = dec_path
            else:
                staged.pop(SETTING_DECODER_MODEL_PATH, None)

        try:
            saved = self._save_model_settings(staged)
        except Exception:
            self._close_candidate_safely(backend)
            raise
        if not saved:
            self._close_candidate_safely(backend)
            return

        try:
            self.set_backend(backend, model_status=_get_string(self.app, 'str5AiModelApplied') % (
                backend_name, model_path))
        except Exception as exc:
            service = self.service
            if service.backend() is backend:
                # The swap already committed in InferenceService; keep controller
                # attributes and persisted settings consistent with the live backend.
                logger.warning('Post-commit UI refresh failed after backend swap: %s', exc, exc_info=True)
            else:
                is_retired = False
                check_retired = getattr(service, '_is_retired_backend_locked', None)
                lock = getattr(service, '_state_lock', None)
                if callable(check_retired) and lock is not None:
                    with lock:
                        is_retired = check_retired(backend)
                if not is_retired:
                    self._close_candidate_safely(backend)
                self._rollback_model_settings(prev_data, exc)
        else:
            if self.service.backend() is not backend:
                self._rollback_model_settings(
                    prev_data, RuntimeError('InferenceService rejected candidate backend during shutdown.')
                )

        self.backend_name = backend_name
        self.model_path = model_path
        if backend_name == 'mobile_sam':
            self.decoder_model_path = dec_path
        try:
            self.refresh_actions()
        except Exception:  # noqa: BLE001
            logger.warning('Post-commit action refresh failed after backend swap', exc_info=True)

    def _rollback_model_settings(self, prev_data, swap_error):
        self.app.settings.data = prev_data
        try:
            self.app.settings.save(data=prev_data)
            if hasattr(self.app, '_committed_settings_data'):
                self.app._committed_settings_data = prev_data.copy()
        except Exception as rollback_error:
            raise ModelSettingsError(
                'Failed to activate backend (%s), and disk rollback also failed '
                '(%s). The next launch may attempt to load the rejected candidate path.'
                % (swap_error, rollback_error)
            ) from swap_error
        raise ModelSettingsError(
            'Failed to activate backend (%s). Previous settings have been restored.'
            % swap_error
        ) from swap_error

    def _save_model_settings(self, data):
        settings = self.app.settings
        try:
            saved = settings.save(data=data)
        except Exception as error:
            raise ModelSettingsError('Could not save model settings: %s' % error) from error
        if saved:
            settings.data = data
            if hasattr(self.app, '_committed_settings_data'):
                self.app._committed_settings_data = data.copy()
        return saved

    def open_model_settings_dialog(self, _value=False):
        """AI menu > Model Settings... . The ONLY place that ever calls
        ``exec_()`` on ``ModelSettingsDialog`` -- every behaviour the dialog
        triggers (validate, persist, rebuild) lives in
        ``apply_model_settings`` above, which is what the tests drive
        directly instead of reaching this method (see that method's
        docstring). Imported lazily so importing this module never drags in
        the dialog module for no reason (mirrors the lazy imports the
        backends themselves use for their optional deps).
        """
        from libs.assist.settings_dialog import ModelSettingsDialog

        dialog = ModelSettingsDialog(self, parent=self.app)
        dialog.exec_()

    def is_available(self):
        return self.service.is_available()

    def _unavailable_hint(self):
        """Which "AI disabled" message applies right now.

        ``self.backend_name`` is ``None`` on a fresh install (DEFAULT_BACKEND is
        None; see libs/inference/registry.py) -- that is "nothing configured
        yet", not "something configured is broken", and the two need different
        advice: installing the extras alone does not help someone who has not
        also picked a backend and a model path.
        """
        if not self.backend_name:
            return _get_string(self.app, 'str5NoBackendConfiguredHint')
        return _get_string(self.app, 'str5BackendUnavailableHint') % (self.backend_name,)

    # -- actions -----------------------------------------------------------

    def create_actions(self):
        """Build the AI actions at runtime, like MainWindow.create_classify_actions.

        MainWindow only has to splice the returned list into a menu and (for the
        image-dependent ones, see load_active_actions) into ``onLoadActive``.
        """
        app = self.app
        get_str = app.string_bundle.get_string
        # Always enabled -- this is the action a fresh install with nothing
        # configured needs in order to turn AI on in the first place, so it
        # must NOT be gated on is_available() the way every action below it
        # is, and it is deliberately kept OUT of self._actions (set below) so
        # refresh_actions' unavailable-hint loop never stamps it with the
        # "AI disabled" tooltip either.
        self.action_model_settings = new_action(
            app, get_str('aiModelSettings'), self.open_model_settings_dialog, None, 'edit',
            get_str('aiModelSettingsDetail'), enabled=True)

        self.action_auto = new_action(
            app, get_str('aiAutoLabelImage'), self.auto_label_image, SHORTCUT_AUTO_LABEL, 'new',
            get_str('aiAutoLabelImageDetail'),
            enabled=False)
        self.action_smart_segment = new_action(
            app, get_str('aiSmartSegment'), self.toggle_smart_segment, SHORTCUT_SMART_SEGMENT,
            'objects', get_str('aiSmartSegmentDetail'), checkable=True, enabled=False)
        self.action_accept_selected = new_action(
            app, get_str('aiAcceptSelectedSuggestion'), self.accept_selected_suggestion,
            SHORTCUT_ACCEPT_SELECTED, 'done',
            get_str('aiAcceptSelectedSuggestionDetail'),
            enabled=False)
        self.action_reject_selected = new_action(
            app, get_str('aiRejectSelectedSuggestion'), self.reject_selected_suggestion,
            SHORTCUT_REJECT_SELECTED, 'delete',
            get_str('aiRejectSelectedSuggestionDetail'),
            enabled=False)
        self.action_accept = new_action(
            app, get_str('aiAcceptAllSuggestions'), self.accept_all, SHORTCUT_ACCEPT_ALL, 'done',
            get_str('aiAcceptAllSuggestionsDetail'),
            enabled=False)
        self.action_reject = new_action(
            app, get_str('aiRejectAllSuggestions'), self.reject_all, SHORTCUT_REJECT_ALL, 'delete',
            get_str('aiRejectAllSuggestionsDetail'),
            enabled=False)
        self.action_threshold = self._create_threshold_action()

        self.action_auto_label_folder = new_action(
            app, get_str('aiAutoLabelFolder'), self.auto_label_folder, None, 'new',
            get_str('aiAutoLabelFolderDetail'),
            enabled=False)
        self.action_score_folder = new_action(
            app, get_str('aiScoreFolder'), self.score_folder, None, 'new',
            get_str('aiScoreFolderDetail'),
            enabled=False)
        self.action_sort = new_action(
            app, get_str('aiSortByUncertainty'), self.sort_by_uncertainty,
            SHORTCUT_SORT_BY_UNCERTAINTY, 'labels',
            get_str('aiSortByUncertaintyDetail'),
            enabled=False)
        self.action_restore_order = new_action(
            app, get_str('aiRestoreFilesystemOrder'), self.restore_original_order, None, 'undo',
            get_str('aiRestoreFilesystemOrderDetail'),
            enabled=False)

        self._actions = [self.action_auto, self.action_smart_segment,
                         self.action_accept_selected,
                         self.action_reject_selected, self.action_accept,
                         self.action_reject, self.action_threshold,
                         self.action_auto_label_folder, self.action_score_folder,
                         self.action_sort, self.action_restore_order]
        # Captured before refresh_actions ever runs, so the very first refresh
        # (which may find no backend and stamp the hint over everything) still
        # has the real base tip to restore once a backend becomes available.
        self._base_tips = {action: action.statusTip() for action in self._actions}
        self.refresh_actions()
        # action_model_settings goes first in the menu and is NOT part of
        # self._actions (see its construction above) -- it stays enabled and
        # keeps its own tooltip regardless of backend availability.
        return [self.action_model_settings] + list(self._actions)

    def context_menu_actions(self):
        """Per-suggestion actions spliced into canvas and label-list context menus."""
        return (self.action_accept_selected, self.action_reject_selected)

    def _create_threshold_action(self):
        """A slider embedded in the menu (QWidgetAction), like the zoom widget.

        A slider is the right control because the threshold is explored, not
        entered: the user drags it and watches suggestions appear/disappear.
        Integer percent, because a QSlider is integer-only and 1% granularity is
        far finer than a confidence number is meaningful.
        """
        widget = QWidget()
        layout = QHBoxLayout()
        layout.setContentsMargins(8, 2, 8, 2)
        layout.addWidget(QLabel(self.app.string_bundle.get_string('aiConfidenceLabel')))

        slider = QSlider(Qt.Horizontal)
        slider.setMinimum(0)
        slider.setMaximum(100)
        slider.setValue(int(round(self.threshold * 100)))
        slider.setMinimumWidth(120)
        slider.valueChanged.connect(self._on_slider_changed)
        layout.addWidget(slider)

        value_label = QLabel(self._threshold_text())
        value_label.setMinimumWidth(36)
        layout.addWidget(value_label)
        widget.setLayout(layout)

        action = QWidgetAction(self.app)
        action.setDefaultWidget(widget)
        action.setText(self.app.string_bundle.get_string('aiConfidenceThreshold'))

        self._threshold_slider = slider
        self._threshold_value_label = value_label
        return action

    def load_active_actions(self):
        """The actions that only make sense with an image (or a scanned
        folder) open.

        The threshold is not among them: it is a preference the user may set
        before opening anything. Score/Sort/Restore key off the FOLDER
        (m_img_list), not the single open image, but toggle_actions' on/off
        cycle only fires from load_file/close_file -- exactly the folder-open
        / folder-closed transitions this app has -- so it is still the right
        base gate; refresh_actions narrows each one further.
        """
        return (self.action_auto, self.action_smart_segment,
                self.action_accept_selected, self.action_reject_selected,
                self.action_accept, self.action_reject, self.action_auto_label_folder,
                self.action_score_folder, self.action_sort, self.action_restore_order)

    def refresh_actions(self):
        """(Re-)apply availability. MainWindow calls this from toggle_actions.

        This must run *after* toggle_actions' own loop: that loop enables every
        onLoadActive action when an image loads, which would happily re-enable
        the AI actions on a machine with no model backend.
        """
        if not self._actions:
            return

        backend = self.service.backend()
        available = backend is not None
        supports_det = bool(
            available
            and (
                backend.supports_detection
                if hasattr(backend, 'supports_detection')
                else callable(getattr(backend, 'predict', None))
            )
        )
        supports_seg = bool(available and getattr(backend, 'supports_segmentation', False))
        has_image = bool(getattr(self.app, 'file_path', None))
        has_suggestions = bool(self.provisional_shapes())
        has_selected_provisional = self.selected_provisional_shape() is not None
        has_folder = bool(getattr(self.app, 'm_img_list', None))
        batch_running = self._batch_active
        autolabel_running = self._autolabel_active
        any_batch = batch_running or autolabel_running
        sam_active = self._sam_mode_active

        self.action_auto.setEnabled(supports_det and has_image and not any_batch)
        if self.action_smart_segment is not None:
            self.action_smart_segment.setEnabled(supports_seg and has_image and not any_batch)
            self.action_smart_segment.blockSignals(True)
            self.action_smart_segment.setChecked(sam_active)
            self.action_smart_segment.blockSignals(False)
        if self.action_accept_selected is not None:
            self.action_accept_selected.setEnabled(
                supports_det and has_image and has_selected_provisional and not any_batch and not sam_active)
        if self.action_reject_selected is not None:
            self.action_reject_selected.setEnabled(
                supports_det and has_image and has_selected_provisional and not any_batch and not sam_active)
        self.action_accept.setEnabled(
            supports_det and has_image and has_suggestions and not any_batch and not sam_active)
        self.action_reject.setEnabled(
            supports_det and has_image and has_suggestions and not any_batch and not sam_active)
        if self.action_threshold is not None:
            self.action_threshold.setEnabled(supports_det and not autolabel_running)

        if self.action_auto_label_folder is not None:
            self.action_auto_label_folder.setEnabled(
                (supports_det and has_folder and not batch_running) or autolabel_running)

        if self.action_score_folder is not None:
            self.action_score_folder.setEnabled(
                (supports_det and has_folder and not autolabel_running) or batch_running)
        if self.action_sort is not None:
            self.action_sort.setEnabled(supports_det and self._has_successful_scores() and not any_batch)
        if self.action_restore_order is not None:
            self.action_restore_order.setEnabled(
                supports_det and self._original_order is not None and not any_batch)

        # A greyed-out menu with no explanation reads as a bug; say why.
        #
        # The unavailable branch below OVERWRITES both toolTip and statusTip with
        # the hint. If the backend later becomes available, `hint` is '' here --
        # falling back to action.statusTip() would read back the hint this same
        # method wrote last time (never cleared), so an ENABLED action would keep
        # showing "No model backend configured". The available branch must
        # restore the action's own base tip explicitly, not read whatever is
        # still sitting in statusTip().
        hint = self._unavailable_hint() if not available else ''
        for action in self._actions:
            if hint:
                action.setStatusTip(hint)
                action.setToolTip(hint)
            else:
                base_tip = self._base_tips.get(action, '')
                action.setStatusTip(base_tip)
                action.setToolTip(base_tip or action.text())

        self._update_batch_action_text()
        self._update_score_label()

    # -- threshold ---------------------------------------------------------

    @staticmethod
    def _sanitize_threshold(value):
        # Unpickled from settings: a corrupted/hand-edited value must not be able
        # to hide every suggestion forever (or crash the comparison below).
        try:
            value = float(value)
        except (TypeError, ValueError):
            return DEFAULT_CONF_THRESHOLD
        return min(1.0, max(0.0, value))

    def _threshold_text(self):
        return '%d%%' % int(round(self.threshold * 100))

    def _on_slider_changed(self, percent):
        self.set_threshold(percent / 100.0)

    def set_threshold(self, value):
        """Re-filter the suggestions already on screen. Never re-runs the model."""
        value = self._sanitize_threshold(value)
        if value == self.threshold:
            return
        self.threshold = value

        if self._threshold_slider is not None:
            percent = int(round(value * 100))
            if self._threshold_slider.value() != percent:
                self._threshold_slider.blockSignals(True)
                self._threshold_slider.setValue(percent)
                self._threshold_slider.blockSignals(False)
        if self._threshold_value_label is not None:
            self._threshold_value_label.setText(self._threshold_text())

        self._sync_suggestions()
        self.refresh_actions()

    # -- inference ---------------------------------------------------------

    def auto_label_image(self, _value=False):
        if self._shutting_down or self._batch_active or self._autolabel_active:
            return False
        self.cancel_sam_mode()
        if not self.is_available():
            self.app.status(self._unavailable_hint())
            return False
        file_path = self.app.file_path
        if not file_path:
            self.app.status(_get_string(self.app, 'str5OpenImageBeforeModel'))
            return False

        # Re-running replaces the previous round rather than stacking a second
        # set of boxes on top of it.
        self._interactive_generation += 1
        self.clear_suggestions()

        # UI thread: the QImage is converted to plain data here, so the worker
        # thread never touches a Qt object the UI may repaint or free under it.
        image = to_model_image(self.app.image)
        if image is None:
            self.app.status(_get_string(self.app, 'str5NoImageDataForModel'))
            return False

        self.app.status(_get_string(self.app, 'str5RunningModelOn') % file_path)
        # Tag this dispatch with its new generation so it supersedes any
        # outstanding interactive request, including one for the same image.
        return self._dispatch_request('interactive', file_path, image,
                                      self._interactive_generation)

    def _dispatch_request(self, kind, path, image, generation=None):
        """Submit one predict_async request, tagged with which flow started
        it ('interactive' or 'batch') -- the ONLY call sites are here and
        _batch_step, and every dispatch must go through one of them.

        ROOT-CAUSE FIX (was DESIGN POINT B): routing a result by bare path
        equality against ``_batch_current_path`` is wrong -- InferenceService
        queues rather than rejects concurrent requests (single-worker pool),
        and nothing ever stopped an interactive request from still being
        outstanding when score_folder() starts. If that request and the
        batch's own first request both target the SAME path (e.g. the
        image already open when the batch begins), path-based routing
        misattributes: the interactive result gets consumed as the batch's
        progress, and the batch's own later result for that path gets
        injected into the interactive suggestion flow instead.

        The single worker resolves requests in the exact order they were
        submitted (QThreadPool runs same-priority QRunnables FIFO; the tests'
        SynchronousExecutor resolves inline, i.e. immediately, which is
        trivially FIFO too), so tagging every dispatch by ORDER rather than
        by path is unambiguous regardless of what either request's path
        happens to be. The tag is appended here, BEFORE calling
        predict_async, because predict_async can resolve synchronously
        (SynchronousExecutor, or its own no-backend/no-image early exits) --
        appending first guarantees the tag is already there for
        on_prediction_ready/on_prediction_failed to pop, however this call
        resolves.

        ``generation`` identifies the batch run or interactive request within
        its flow. The result handlers compare it with the current generation
        to drop outstanding results from a superseded run or request.
        """
        if self._shutting_down:
            return False
        self._pending_requests.append((kind, generation, self._document_token))
        return self.service.predict_async(path, image)

    def _pop_request_kind(self):
        """Get the oldest dispatch tag. Direct signal injections use current state."""
        if self._pending_requests:
            return self._pending_requests.pop(0)
        return ('interactive', self._interactive_generation, self._document_token)

    @pyqtSlot(str, object)
    def on_prediction_ready(self, image_path, detections):
        """UI thread (queued signal): safe to build Shapes and touch the canvas."""
        if self._shutting_down:
            return
        kind, generation, token = self._pop_request_kind()
        if kind == 'batch':
            if self._batch_active and generation == self._batch_generation:
                self._advance_batch(image_path, least_confidence(
                    [d for d in detections if d.score >= UNCERTAINTY_MIN_SCORE]))
            else:
                logger.info('Dropping late batch result for %r (batch already '
                            'finished/was cancelled, or superseded by a newer '
                            'run)', image_path)
            return
        if kind == 'autolabel':
            if self._autolabel_active and generation == self._autolabel_generation:
                self._handle_autolabel_ready(image_path, detections)
            else:
                logger.info('Dropping late auto-label result for %r (batch already '
                            'finished/was cancelled, or superseded by a newer '
                            'run)', image_path)
            return
        if not (self._request_is_current(generation, token) and self._is_current(image_path)):
            return
        if self._suggestions_blocked():
            self._held_result = (generation, token, list(detections))
        else:
            self._apply_prediction(list(detections))

    def _apply_prediction(self, detections):
        for shape in self.provisional_shapes():
            self._remove_shape(shape, mark_dirty=False)

        self._forget()
        if detections is not None:
            for detection in detections:
                if detection.label.strip():
                    self._detections.append(detection)
                else:
                    logger.warning('Skipping detection for class ID %s with a blank label',
                                   detection.class_id)
            skipped = len(detections) - len(self._detections)
            self._sync_suggestions()
            message = (_get_string(self.app, 'str5SuggestionsFound')
                       % (len(self._shapes), self._threshold_text(), len(detections)))
            if skipped:
                message += _get_string(self.app, 'str5SuggestionsSkippedBlankClass') % skipped
            self.app.status(message)
        self.refresh_actions()

    @pyqtSlot(str, str)
    def on_prediction_failed(self, image_path, reason):
        if self._shutting_down:
            return
        kind, generation, token = self._pop_request_kind()
        if kind == 'batch':
            if self._batch_active and generation == self._batch_generation:
                logger.info('Batch scoring: %r failed (%s); recording max uncertainty '
                            '("could not be scored" is exactly the case a human most '
                            'needs to look at -- same reasoning as least_confidence\'s '
                            'no-detection case).', image_path, reason)
                self._advance_batch(image_path, 1.0, failed=True)
            else:
                logger.info('Dropping late failed batch result for %r (batch '
                            'already finished/was cancelled, or superseded by '
                            'a newer run)', image_path)
            return
        if kind == 'autolabel':
            if self._autolabel_active and generation == self._autolabel_generation:
                logger.warning('Auto-label folder: %r failed (%s)', image_path, reason)
                self._autolabel_failed += 1
                self._autolabel_current_qimage = None
                self._advance_autolabel(synchronous=False)
            else:
                logger.info('Dropping late failed auto-label result for %r (batch '
                            'already finished/was cancelled, or superseded by '
                            'a newer run)', image_path)
            return
        if not (self._request_is_current(generation, token) and self._is_current(image_path)):
            return
        self.app.status(_get_string(self.app, 'str5ModelFailed') % reason)
        self.refresh_actions()

    def _is_current(self, image_path):
        """STALE-RESULT DROP. See the module docstring: a result for an image the
        user has already navigated away from must never be injected into the one
        now on screen."""
        current = self.app.file_path
        if current and image_path and image_path == current:
            return True
        logger.info('Dropping stale prediction for %r (current image is %r)',
                    image_path, current)
        return False

    # -- suggestions -------------------------------------------------------

    def _request_is_current(self, generation, token):
        return generation == self._interactive_generation and token == self._document_token

    def _suggestions_blocked(self):
        return getattr(self.app.canvas, 'current', None) is not None or self._label_dialogs > 0

    @contextmanager
    def hold_suggestions(self):
        self._label_dialogs += 1
        try:
            yield
        finally:
            self._label_dialogs -= 1
            self.drain_suggestions()

    def drain_suggestions(self):
        if self._suggestions_blocked():
            return
        result, self._held_result = self._held_result, None
        sync, self._held_sync = self._held_sync, None
        if result is not None and self._request_is_current(*result[:2]):
            self._apply_prediction(result[2])
        elif sync is not None and self._request_is_current(*sync):
            self._sync_suggestions()
            self.refresh_actions()

    def provisional_shapes(self):
        """Every suggestion currently ON THE CANVAS, in canvas order.

        Read from the canvas, not from `_shapes`, because `_shapes` is not the
        truth about what is on screen and cannot be:

        * a suggestion can LEAVE the canvas without this controller (the ordinary
          "Delete RectBox" action), which used to leave a stale Shape in
          `_shapes` -- and the next threshold change would then hand that dead
          shape to canvas.delete_selected(), i.e. list.remove(x) with x not in
          the list: ValueError, mid-drag, on the slider;
        * a suggestion can ARRIVE on the canvas without this controller (Ctrl+D:
          Shape.copy() faithfully clones `provisional`), and such a copy has no
          detection index, so tracking-based bulk actions could never see it --
          it stayed a dashed, unsaveable phantom no Accept/Reject All could reach.

        Reading the canvas makes Accept All / Reject All act on exactly what the
        user sees. `_shapes` keeps its one real job: mapping a detection to the
        shape showing it, so the threshold can re-filter without re-inferring.
        """
        return [shape for shape in self.app.canvas.shapes if shape.provisional]

    def discard_shape(self, shape):
        """A shape was removed from the canvas -- drop any tracking of it.

        MainWindow.remove_label calls this for EVERY shape it removes, so it must
        be a no-op for shapes we never tracked. Removals we did not ask for are
        the user deleting a suggestion by hand: that detection is recorded as
        dismissed, so a later threshold move re-filters the others without
        resurrecting the box the user just deleted.
        """
        removing = shape is self._removing
        self._untrack_shape(shape, dismiss=not removing and shape.provisional)
        if not removing:
            # The canvas has already dropped it, so Accept/Reject All may have
            # just become meaningless.
            self.refresh_actions()

    def _untrack_shape(self, shape, *, dismiss):
        for index in [i for i, tracked in self._shapes.items() if tracked is shape]:
            del self._shapes[index]
            if dismiss:
                self._dismissed.add(index)

    def _sync_suggestions(self):
        """Make what is on the canvas match (detections, threshold).

        Adds the shapes that are now above the threshold, removes the ones that
        have fallen below it. Shapes the user already accepted are left alone --
        they stopped being suggestions the moment `provisional` was cleared.
        """
        if self._suggestions_blocked():
            self._held_sync = (self._interactive_generation, self._document_token)
            return
        new_shapes = []
        for index, detection in enumerate(self._detections):
            if index in self._dismissed:
                continue
            above = float(detection.score) >= self.threshold
            shape = self._shapes.get(index)

            if above and shape is None:
                shape = detection_to_shape(detection)
                self._shapes[index] = shape
                new_shapes.append(shape)
            elif not above and shape is not None:
                self._remove_shape(shape, mark_dirty=False)
                # pop, not del: _remove_shape goes through remove_label, which
                # reports back into discard_shape and may already have dropped it.
                self._shapes.pop(index, None)

        if new_shapes:
            canvas = self.app.canvas
            # One repaint for the batch, not one per box.
            canvas.load_shapes(canvas.shapes + new_shapes)
            for shape in new_shapes:
                # MUST go through add_label: canvas selection looks the shape up
                # in shapes_to_items, and a canvas-only shape makes remove_label
                # (which does not guard the lookup) raise KeyError.
                self.app.add_label(shape)
            canvas.update()

    def selected_provisional_shape(self):
        """Return the currently selected provisional shape on the canvas, or None."""
        canvas = getattr(self.app, 'canvas', None)
        if canvas is None:
            return None
        shape = getattr(canvas, 'selected_shape', None)
        if shape is not None and shape in getattr(canvas, 'shapes', ()) and getattr(shape, 'provisional', False):
            return shape
        return None

    def _sam_guard_active(self):
        canvas = getattr(self.app, 'canvas', None)
        return self._sam_mode_active or bool(getattr(canvas, 'prompt_mode', False))

    def accept_selected_suggestion(self, _value=False):
        """Promote only the currently selected provisional shape."""
        if (self._shutting_down or self._batch_active
                or self._autolabel_active or self._sam_guard_active()):
            return False
        shape = self.selected_provisional_shape()
        if shape is None:
            self.app.status(_get_string(self.app, 'str5NoSelectedSuggestionToAccept'))
            return False
        label = shape.label
        self.promote_shape(shape)
        self.app.status(_get_string(self.app, 'str5AcceptedSelectedSuggestion') % label)
        return True

    def reject_selected_suggestion(self, _value=False):
        """Remove only the currently selected provisional shape and retire its index."""
        if (self._shutting_down or self._batch_active
                or self._autolabel_active or self._sam_guard_active()):
            return False
        shape = self.selected_provisional_shape()
        if shape is None:
            self.app.status(_get_string(self.app, 'str5NoSelectedSuggestionToReject'))
            return False
        label = shape.label
        # Untrack and dismiss BEFORE removing so lowering the threshold cannot
        # resurrect this suggestion, while mark_dirty=False keeps clean files clean.
        self._untrack_shape(shape, dismiss=True)
        self._remove_shape(shape, mark_dirty=False)
        self.app.status(_get_string(self.app, 'str5RejectedSelectedSuggestion') % label)
        self.refresh_actions()
        return True

    def promote_shape(self, shape):
        """Commit an edited suggestion and retire its detection index."""
        if self._sam_guard_active() or not shape.provisional:
            return False
        self._untrack_shape(shape, dismiss=True)
        style_as_committed(shape, generate_color_by_text(shape.label))
        self.app.register_new_label(shape.label)
        self.app.set_dirty()
        self.app.canvas.update()
        self.refresh_actions()
        return True

    def accept_all(self, _value=False):
        """Promote every suggestion to a real box. This is what makes them saveable."""
        if self._sam_guard_active():
            return 0
        shapes = self.provisional_shapes()
        if not shapes:
            self.app.status(_get_string(self.app, 'str5NoSuggestionsToAccept'))
            return 0

        self._forget()
        for shape in shapes:
            style_as_committed(shape, generate_color_by_text(shape.label))
            self.app.register_new_label(shape.label)

        self.app.set_dirty()  # they are part of the document now
        self.app.canvas.update()
        self.app.status(_get_string(self.app, 'str5AcceptedSuggestions') % len(shapes))
        self.refresh_actions()
        return len(shapes)

    def reject_all(self, _value=False):
        if self._sam_guard_active():
            return 0
        shapes = self.provisional_shapes()
        if not shapes:
            self.app.status(_get_string(self.app, 'str5NoSuggestionsToReject'))
            return 0

        for shape in shapes:
            self._remove_shape(shape, mark_dirty=True)
        self._forget()
        self.app.status(_get_string(self.app, 'str5RejectedSuggestions') % len(shapes))
        self.refresh_actions()
        return len(shapes)

    def clear_suggestions(self):
        """Drop the suggestions from the canvas (used before a re-run)."""
        if self._suggestions_blocked():
            self._held_result = (self._interactive_generation, self._document_token, None)
        else:
            self._apply_prediction(None)

    def invalidate_document(self):
        self._document_token += 1

    def reset_document(self):
        """Invalidate pending work when MainWindow replaces the canvas and labels."""
        self.cancel_sam_mode()
        self.invalidate_document()
        self._held_result = None
        self._held_sync = None
        self._forget()

    # -- interactive segmentation (Phase 6 / MobileSAM) ----------------------

    @staticmethod
    def _set_canvas_prompt_points(canvas, points):
        if canvas is None:
            return
        setter = getattr(canvas, 'set_prompt_points', None)
        if callable(setter):
            setter(points)

    @staticmethod
    def _set_canvas_prompt_preview(canvas, shape):
        if canvas is None:
            return
        setter = getattr(canvas, 'set_prompt_preview', None)
        if callable(setter):
            setter(shape)

    def _clear_sam_preview_and_request(self):
        self._sam_preview_shape = None
        self._sam_preview_request_id = None
        self._sam_preview_backend = None
        self._active_seg_request_id = None
        self._set_canvas_prompt_preview(getattr(self.app, 'canvas', None), None)

    def toggle_smart_segment(self, checked=None):
        if self._shutting_down or self._batch_active or self._autolabel_active:
            return False
        want_on = (not self._sam_mode_active) if checked is None else bool(checked)
        if not want_on:
            self.cancel_sam_mode()
            return False
        backend = self.service.backend()
        if backend is None or not getattr(backend, 'supports_segmentation', False):
            if self.action_smart_segment is not None:
                self.action_smart_segment.blockSignals(True)
                self.action_smart_segment.setChecked(False)
                self.action_smart_segment.blockSignals(False)
            self.app.status(_get_string(self.app, 'str5SamUnsupported'))
            return False
        if not getattr(self.app, 'file_path', None):
            if self.action_smart_segment is not None:
                self.action_smart_segment.blockSignals(True)
                self.action_smart_segment.setChecked(False)
                self.action_smart_segment.blockSignals(False)
            self.app.status(_get_string(self.app, 'str5OpenImageBeforeModel'))
            return False
        self._sam_mode_active = True
        self._sam_prompt = SegPrompt()
        self._clear_sam_preview_and_request()
        canvas = getattr(self.app, 'canvas', None)
        if canvas is not None:
            setter = getattr(canvas, 'set_prompt_mode', None)
            if callable(setter):
                setter(True)
        self.refresh_actions()
        return True

    def cancel_sam_mode(self):
        if not self._sam_mode_active:
            return
        self._sam_mode_active = False
        self._sam_prompt = SegPrompt()
        self._clear_sam_preview_and_request()
        canvas = getattr(self.app, 'canvas', None)
        if canvas is not None and (
            getattr(canvas, 'prompt_mode', False)
            or getattr(canvas, 'prompt_points', None)
            or getattr(canvas, 'prompt_preview_shape', None) is not None
        ):
            setter = getattr(canvas, 'set_prompt_mode', None)
            if callable(setter):
                setter(False)
        if self.action_smart_segment is not None:
            self.action_smart_segment.blockSignals(True)
            self.action_smart_segment.setChecked(False)
            self.action_smart_segment.blockSignals(False)
        if not self._shutting_down:
            self.app.status(_get_string(self.app, 'str5SamCancelled'))
        self.refresh_actions()

    def _dispatch_sam_request(self):
        file_path = getattr(self.app, 'file_path', None)
        if not file_path:
            return
        image = to_model_image(self.app.image)
        if image is None:
            self.app.status(_get_string(self.app, 'str5NoImageDataForModel'))
            return
        try:
            req_id = self.service.allocate_seg_request_id()
        except ValueError as exc:
            self._active_seg_request_id = None
            self.app.status(_get_string(self.app, 'str5SamFailed') % exc)
            return
        self._active_seg_request_id = req_id
        dispatched = self.service.segment_async(
            file_path, image, self._sam_prompt, request_id=req_id
        )
        if dispatched is None:
            self._active_seg_request_id = None

    @pyqtSlot(float, float, int)
    def on_sam_prompt_click(self, x, y, label):
        if self._shutting_down or not self._sam_mode_active:
            return
        if not getattr(self.app, 'file_path', None):
            return
        self._sam_prompt.points.append((float(x), float(y), 1 if label else 0))
        self._set_canvas_prompt_points(getattr(self.app, 'canvas', None), self._sam_prompt.points)
        self._clear_sam_preview_and_request()
        self._dispatch_sam_request()

    @pyqtSlot()
    def on_sam_prompt_undo(self):
        if self._shutting_down or not self._sam_mode_active:
            return
        self._clear_sam_preview_and_request()
        if not self._sam_prompt.points:
            return
        self._sam_prompt.points.pop()
        self._set_canvas_prompt_points(getattr(self.app, 'canvas', None), self._sam_prompt.points)
        if not self._sam_prompt.points and self._sam_prompt.box is None:
            return
        self._dispatch_sam_request()

    @pyqtSlot(int, str, object)
    def on_segmentation_ready(self, req_id, image_path, mask):
        if (self._shutting_down
                or not self._sam_mode_active
                or self._active_seg_request_id is None
                or req_id != self._active_seg_request_id
                or not self._is_current(image_path)):
            return
        shape = mask_to_shape(mask)
        canvas = getattr(self.app, 'canvas', None)
        if shape is None:
            self._sam_preview_shape = None
            self._sam_preview_request_id = None
            self._sam_preview_backend = None
            self._set_canvas_prompt_preview(canvas, None)
            self.app.status(_get_string(self.app, 'str5SamInvalidMask'))
            return
        self._sam_preview_shape = shape
        self._sam_preview_request_id = req_id
        self._sam_preview_backend = self.service.backend()
        self._set_canvas_prompt_preview(canvas, shape)
        self.app.status(_get_string(self.app, 'str5SamPreviewReady') % shape.confidence)

    @pyqtSlot(int, str, str)
    def on_segmentation_failed(self, req_id, image_path, reason):
        if (self._shutting_down
                or not self._sam_mode_active
                or self._active_seg_request_id is None
                or req_id != self._active_seg_request_id
                or not self._is_current(image_path)):
            return
        self._sam_preview_shape = None
        self._sam_preview_request_id = None
        self._sam_preview_backend = None
        self._set_canvas_prompt_preview(getattr(self.app, 'canvas', None), None)
        self.app.status(_get_string(self.app, 'str5SamFailed') % reason)

    @pyqtSlot()
    def accept_sam_preview(self):
        canvas = getattr(self.app, 'canvas', None)
        if (self._shutting_down
                or not self._sam_mode_active
                or canvas is None
                or not getattr(canvas, 'prompt_mode', False)):
            return False
        current_backend = self.service.backend()
        if (self._sam_preview_shape is None
                or self._sam_preview_request_id is None
                or self._sam_preview_request_id != self._active_seg_request_id
                or self._sam_preview_backend is None
                or current_backend is not self._sam_preview_backend):
            return False

        expected_shape = self._sam_preview_shape
        expected_req_id = self._sam_preview_request_id
        expected_doc_token = self._document_token
        expected_path = getattr(self.app, 'file_path', None)
        expected_backend = self._sam_preview_backend

        with self.hold_suggestions():
            text = self.app.label_dialog.pop_up(
                text=getattr(self.app, 'prev_label_text', '')
            )
        if not text:
            return False

        if not (
            self._sam_mode_active
            and getattr(canvas, 'prompt_mode', False)
            and self._sam_preview_shape is expected_shape
            and getattr(canvas, 'prompt_preview_shape', None) is expected_shape
            and self._sam_preview_request_id == expected_req_id
            and expected_req_id == self._active_seg_request_id
            and self._document_token == expected_doc_token
            and self._is_current(expected_path)
            and self.service.backend() is expected_backend
        ):
            return False

        expected_shape.label = text
        style_as_committed(expected_shape, generate_color_by_text(text))
        canvas.shapes.append(expected_shape)
        self.app.add_label(expected_shape)
        self.app.register_new_label(text)
        self.app.set_dirty()

        self._sam_preview_shape = None
        self._sam_preview_request_id = None
        self._sam_preview_backend = None
        self._active_seg_request_id = None
        self._sam_prompt = SegPrompt()
        self._set_canvas_prompt_preview(canvas, None)
        self._set_canvas_prompt_points(canvas, [])
        if callable(getattr(canvas, 'update', None)):
            canvas.update()
        self.app.status(_get_string(self.app, 'str5SamAccepted') % text)
        return True

    def _forget(self):
        self._detections = []
        self._shapes = {}
        self._dismissed = set()

    def _remove_shape(self, shape, mark_dirty):
        """Remove a shape through the app's own removal path.

        Going through delete_selected_shape (rather than poking canvas.shapes)
        is what keeps items_to_shapes / shapes_to_items consistent -- remove_label
        does not guard its lookup, so a shape that skipped add_label, or a label
        item that outlives its shape, is a KeyError later.

        `mark_dirty=False` is for removals that are not document edits (a
        threshold change is a *view filter*, and a provisional shape was never
        part of the saved document): they must not make an untouched file look
        unsaved.
        """
        app = self.app
        if shape not in app.canvas.shapes:
            # Already gone (removed out of band, e.g. by load_labels replacing the
            # canvas wholesale). canvas.delete_selected() would reach
            # list.remove(x) with x not in the list -> ValueError. Drop the
            # tracking instead; there is nothing left to remove.
            self.discard_shape(shape)
            return

        was_dirty = app.dirty

        self._removing = shape
        try:
            app.canvas.select_shape(shape)
            app.delete_selected_shape()  # remove_label + set_dirty + onShapesPresent
            app.canvas.de_select_shape()
        finally:
            self._removing = None

        if not mark_dirty and not was_dirty:
            app.dirty = False
            app.actions.save.setEnabled(False)

    # -- safe auto-label folder (Phase 3) -----------------------------------

    def _capture_autolabel_context(self):
        return (
            getattr(self.app, 'label_file_format', None),
            getattr(self.app, 'default_save_dir', None),
            getattr(self.app, 'coco_dataset_path', None),
            getattr(self.app, 'dir_name', None),
        )

    def auto_label_folder(self, _value=False):
        """Batch-label unlabeled images in ``m_img_list`` without overwriting."""
        if self._shutting_down:
            return False
        self.cancel_sam_mode()
        if self._autolabel_active:
            return self.cancel_auto_label_folder()
        if self._batch_active:
            self.app.status(_get_string(self.app, 'str5WaitBeforeAutoLabel'))
            return False
        if not self.is_available():
            self.app.status(self._unavailable_hint())
            return False
        if getattr(self.app, 'dirty', False):
            self.app.status(_get_string(self.app, 'str5SaveBeforeAutoLabelFolder'))
            return False
        images = list(self.app.m_img_list)
        if not images:
            self.app.status(_get_string(self.app, 'str5OpenDirectoryBeforeAutoLabel'))
            return False
        if self.app.label_file_format == LabelFileFormat.COCO:
            if self.app.coco_dataset_target(images[0]) is None:
                self.app.status(_get_string(self.app, 'str5NoCocoDatasetTarget'))
                return False

        self._autolabel_snapshot = images
        self._autolabel_index = 0
        self._autolabel_total = len(images)
        self._autolabel_labeled = 0
        self._autolabel_skipped = 0
        self._autolabel_empty = 0
        self._autolabel_failed = 0
        self._autolabel_current_path = None
        self._autolabel_current_qimage = None
        self._autolabel_context = self._capture_autolabel_context()
        self._autolabel_active = True
        self._autolabel_generation += 1
        self.refresh_actions()
        self._autolabel_step(self._autolabel_generation)
        return True

    def cancel_auto_label_folder(self, _value=False):
        """Stop an active auto-label batch, keeping already-saved files intact."""
        if not self._autolabel_active:
            return False
        counts = (self._autolabel_labeled, self._autolabel_skipped,
                  self._autolabel_empty, self._autolabel_failed)
        self._autolabel_active = False
        self._autolabel_snapshot = []
        self._autolabel_index = 0
        self._autolabel_current_path = None
        self._autolabel_current_qimage = None
        self._autolabel_context = None
        self._autolabel_generation += 1
        self.app.status(_get_string(self.app, 'str5AutoLabelCancelled') % counts)
        self.refresh_actions()
        return True

    def _autolabel_step(self, generation=None):
        if not self._autolabel_active:
            return
        if generation is not None and generation != self._autolabel_generation:
            return
        if self._capture_autolabel_context() != self._autolabel_context:
            logger.info('Auto-label folder: cancelling because format or destination changed')
            self.cancel_auto_label_folder()
            return
        if self._autolabel_index >= len(self._autolabel_snapshot):
            self._finish_autolabel()
            return

        path = self._autolabel_snapshot[self._autolabel_index]
        self._autolabel_current_path = path
        self.app.status(
            _get_string(self.app, 'str5AutoLabelProgress')
            % (self._autolabel_index + 1, self._autolabel_total))

        try:
            exists, _reason = has_existing_annotation(self.app, path)
        except Exception as exc:
            logger.warning('Auto-label folder: cannot inspect %r (%s)', path, exc)
            self._autolabel_failed += 1
            self._advance_autolabel(synchronous=False)
            return

        if exists:
            self._autolabel_skipped += 1
            self._advance_autolabel(synchronous=False)
            return

        qimage = self._load_qimage(path)
        model_image = to_model_image(qimage) if qimage is not None else None
        if model_image is None:
            logger.warning('Auto-label folder: cannot read image %r', path)
            self._autolabel_failed += 1
            self._advance_autolabel(synchronous=False)
            return

        self._autolabel_current_qimage = qimage
        self._dispatch_request('autolabel', path, model_image, self._autolabel_generation)

    def _handle_autolabel_ready(self, image_path, detections):
        qimage = self._autolabel_current_qimage
        self._autolabel_current_qimage = None
        if self._capture_autolabel_context() != self._autolabel_context:
            logger.info('Auto-label folder: cancelling because format or destination changed')
            self.cancel_auto_label_folder()
            return
        if qimage is None or image_path != self._autolabel_current_path:
            self._autolabel_failed += 1
            self._advance_autolabel(synchronous=False)
            return
        if (image_path == getattr(self.app, 'file_path', None)
                and getattr(self.app, 'dirty', False)):
            logger.info('Auto-label folder: skipping %r because it now has unsaved edits', image_path)
            self._autolabel_skipped += 1
            self._advance_autolabel(synchronous=False)
            return
        if (not os.path.isfile(image_path)
                or image_path not in getattr(self.app, 'm_img_list', ())):
            logger.info('Auto-label folder: skipping %r because it was moved or deleted', image_path)
            self._autolabel_skipped += 1
            self._advance_autolabel(synchronous=False)
            return
        try:
            outcome = write_auto_labels(self.app, image_path, qimage, detections, self.threshold)
        except Exception as exc:
            logger.warning('Auto-label folder: failed to write %r (%s)', image_path, exc)
            self._autolabel_failed += 1
        else:
            if outcome == 'labeled':
                self._autolabel_labeled += 1
                self._reload_if_current(image_path)
            elif outcome == 'skipped':
                self._autolabel_skipped += 1
            else:
                self._autolabel_empty += 1
        self._advance_autolabel(synchronous=False)

    def _advance_autolabel(self, *, synchronous=True):
        gen = self._autolabel_generation
        self._autolabel_index += 1
        self._autolabel_current_path = None
        self._update_batch_action_text()
        if synchronous:
            self._autolabel_step(gen)
        else:
            QTimer.singleShot(0, lambda g=gen: self._autolabel_step(g))

    def _finish_autolabel(self):
        counts = (self._autolabel_labeled, self._autolabel_skipped,
                  self._autolabel_empty, self._autolabel_failed)
        self._autolabel_active = False
        self._autolabel_snapshot = []
        self._autolabel_index = 0
        self._autolabel_current_path = None
        self._autolabel_current_qimage = None
        self._autolabel_context = None
        self._autolabel_generation += 1
        self.app.status(_get_string(self.app, 'str5AutoLabelSummary') % counts)
        self.refresh_actions()

    def _reload_if_current(self, image_path):
        current = getattr(self.app, 'file_path', None)
        if current == image_path and not getattr(self.app, 'dirty', False):
            reload_fn = getattr(self.app, 'show_bounding_box_from_annotation_file', None)
            if reload_fn is not None:
                reload_fn(current, reload=True)

    # -- active-learning triage (Phase 4) -----------------------------------
    #
    # THE IDEA: run the configured detector over every image in the folder,
    # score each image's uncertainty with libs.inference.types.least_confidence
    # (unchanged -- this module only calls it), and reorder m_img_list so the
    # most uncertain (highest-value) images sort first. The user then triages
    # with the EXISTING g/b shortcuts (MainWindow.classify_current_image) on
    # the reordered stream. Nothing here replaces or wraps those shortcuts --
    # they already index m_img_list by position, so reordering it is the
    # entire mechanism.

    def score_folder(self, _value=False):
        """Start a batch uncertainty scan over every image currently in
        ``self.app.m_img_list``, or cancel one already running -- this one
        action does both (see the tooltip built in create_actions and
        _update_batch_action_text's label swap), which is what makes
        "trigger it again" a correct description of how to cancel.

        Runs ONE image at a time (see _batch_step): load image i's QImage on
        this (UI) thread, hand it to predict_async, and only step to i+1 once
        that request's result comes back through on_prediction_ready /
        on_prediction_failed. The single-worker pool would serialise a flood
        of requests anyway; doing it this way instead of dispatching all N up
        front means at most one image's pixel data is ever resident, and --
        the actual point -- this method returns to the Qt event loop after
        every single step, so a folder of hundreds of images never blocks the
        UI thread inside a loop.
        """
        if self._shutting_down:
            return False
        self.cancel_sam_mode()
        if self._batch_active:
            return self.cancel_batch_scoring()
        if self._autolabel_active:
            self.app.status(_get_string(self.app, 'str5WaitBeforeScoring'))
            return False
        if not self.is_available():
            self.app.status(self._unavailable_hint())
            return False

        # A snapshot, not a live view of self.app.m_img_list: the run must
        # finish scoring exactly the images that existed when it started,
        # even if a sort/restore got through (refresh_actions disables those
        # while a batch is active, but this still makes the invariant
        # explicit rather than relying only on that gate) or a classify move
        # slips one out from under it (handled below -- a missing file scores
        # as maximally uncertain rather than wedging the run).
        images = list(self.app.m_img_list)
        if not images:
            self.app.status(_get_string(self.app, 'str5OpenDirectoryBeforeScoring'))
            return False

        self._batch_snapshot = images
        self._batch_index = 0
        self._batch_total = len(images)
        self._batch_scored = 0
        self._batch_failed = 0
        self._batch_current_path = None
        self._batch_active = True
        # A fresh run is a fresh identity: bump BEFORE the first dispatch, so
        # every request this run makes (_batch_step -> _dispatch_request)
        # carries the NEW generation, distinguishing them from any request a
        # just-cancelled/just-finished previous run may still have
        # outstanding -- see _pending_requests' docstring in __init__ and
        # on_prediction_ready/on_prediction_failed.
        self._batch_generation += 1
        self.refresh_actions()  # disables auto-label; flips this action's label
        self._batch_step()
        return True

    def cancel_batch_scoring(self, _value=False):
        """Stop a running batch scan cleanly. Scores already recorded for
        images processed so far are KEPT (a partial scan is still useful:
        Sort by Uncertainty happily sorts scored images first and pushes the
        rest -- which includes every image the cancelled run never reached --
        to the end, exactly like it does for a never-scored folder)."""
        if not self._batch_active:
            return False
        scored, total = self._batch_scored, self._batch_total
        self._batch_active = False
        self._batch_current_path = None
        self._batch_snapshot = []
        self._batch_index = 0
        # Invalidates this run's identity: any request it still has
        # outstanding now carries a STALE generation, so a late result for it
        # is dropped even if a new run starts (and flips _batch_active back
        # to True) before that result arrives -- see on_prediction_ready.
        self._batch_generation += 1
        self.app.status(_get_string(self.app, 'str5ScoringCancelled')
                        % (scored, total))
        self.refresh_file_list()
        self.refresh_actions()
        return True

    def _batch_step(self):
        """Dispatch exactly one request: the batch's own progress -- not the
        event loop, not a callback queue -- is what drives the next step,
        via _advance_batch being the only caller of this method besides
        score_folder's initial kick."""
        if not self._batch_active:
            return
        if self._batch_index >= len(self._batch_snapshot):
            self._finish_batch()
            return

        path = self._batch_snapshot[self._batch_index]
        self._batch_current_path = path
        self.app.status(_get_string(self.app, 'str5ScoringProgress') % (self._batch_index + 1, self._batch_total))

        image = self._load_model_image(path)
        if image is None:
            # Unreadable/vanished file (e.g. removed by a classify move that
            # ran concurrently with the scan): record it as maximally
            # uncertain rather than silently skipping it or stalling the run
            # waiting on a request that was never dispatched -- consistent
            # with least_confidence's own "could not tell = worth a look"
            # stance on empty detections.
            #
            # CRASH FIX: this branch reaches _advance_batch DIRECTLY, in the
            # SAME stack frame as this very call to _batch_step -- unlike
            # on_prediction_ready/on_prediction_failed below, which only ever
            # run from a (queued) Qt signal, i.e. a FRESH stack frame per
            # result, there is no such boundary here. _advance_batch's own
            # tail call is what steps to the next image, so a run of many
            # CONSECUTIVE unreadable/missing files would otherwise chain
            # _batch_step -> _advance_batch -> _batch_step -> ... in one
            # unbroken synchronous call stack -- never returning to the
            # event loop the way the async predict path always does --
            # until Python's recursion limit raises RecursionError and takes
            # the whole batch (and potentially the app) down with it.
            # synchronous=False defers only the NEXT _batch_step() call via
            # QTimer.singleShot(0, ...), which posts it as a fresh event-loop
            # iteration instead of a nested call, breaking the chain while
            # still processing images strictly in order on the UI thread.
            self._advance_batch(path, 1.0, synchronous=False, failed=True)
            return

        # predict_async may resolve SYNCHRONOUSLY -- the tests' executor runs
        # inline, and predict_async itself fails synchronously for a None
        # image/backend -- or ASYNCHRONOUSLY (the production thread pool,
        # via a queued signal). Either way _advance_batch is only ever called
        # from on_prediction_ready/on_prediction_failed, never from here, so
        # a synchronous resolution cannot double-advance the queue.
        self._dispatch_request('batch', path, image, self._batch_generation)

    def _advance_batch(self, path, score, synchronous=True, *, failed=False):
        """Record one image's score and step to the next.

        ``synchronous=False`` (used only by _batch_step's load-failure
        branch -- see its comment) defers the next ``_batch_step()`` call to
        a fresh Qt event-loop iteration via ``QTimer.singleShot(0, ...)``
        instead of calling it inline, which is what stops a run of
        consecutive failures from recursing the call stack without bound.
        The default (``True``, used by on_prediction_ready/on_prediction_failed,
        which only ever run from a queued Qt signal -- already a fresh stack
        frame per result) is unchanged: those call sites cannot recurse this
        way, and posting them through the event loop too would only add a
        pointless extra round trip per image.
        """
        self._uncertainty[path] = score
        if failed:
            self._batch_failed += 1
            self._failed_scores.add(path)
        else:
            self._failed_scores.discard(path)
        self._invalidate_ranks()
        self._batch_scored += 1
        self._batch_index += 1
        self._batch_current_path = None
        self._update_batch_action_text()
        if synchronous:
            self._batch_step()
        else:
            QTimer.singleShot(0, self._batch_step)

    def _finish_batch(self):
        scored = self._batch_scored
        self._batch_active = False
        self._batch_current_path = None
        self._batch_snapshot = []
        self._batch_index = 0
        # Same reasoning as cancel_batch_scoring's bump: a normal finish also
        # ends this run's identity, so a duplicate/late result somehow still
        # in flight for it (should not happen -- _batch_index only reaches
        # len(snapshot) after every dispatched request has been popped -- but
        # this keeps the invariant explicit rather than relying on that) is
        # recognised as stale rather than matching a future run by accident.
        self._batch_generation += 1
        self.app.status(_get_string(self.app, 'str5ScoredImagesSummary')
                        % (scored - self._batch_failed, self._batch_failed))
        self.refresh_file_list()
        self.refresh_actions()

    @staticmethod
    def _load_qimage(path):
        reader = QImageReader(path)
        reader.setAutoTransform(True)
        qimage = reader.read()
        if qimage is None or qimage.isNull():
            return None
        return qimage

    def _load_model_image(self, path):
        """Load one image from disk and convert it exactly like the
        interactive path does (to_model_image), ON THE UI THREAD -- QImage
        construction is a Qt operation and must never happen on the worker
        (see libs/inference/service.py's module docstring).

        Reimplements labelImg.read() (QImageReader + setAutoTransform, NOT a
        bare QImage(path)) rather than importing it: labelImg.py imports this
        module at load time, so `from labelImg import read` here would be a
        circular import. Using the same loader (auto EXIF transform included)
        matters for more than cosmetics -- a real detector's confidence can
        depend on orientation, so a batch score must be produced from the
        same pixels the interactive path would have scored.
        """
        qimage = self._load_qimage(path)
        if qimage is None:
            return None
        return to_model_image(qimage)

    def _update_batch_action_text(self):
        if self.action_score_folder is not None:
            if self._batch_active:
                self.action_score_folder.setText(
                    self.app.string_bundle.get_string('aiCancelScoring')
                    % (self._batch_scored, self._batch_total))
            else:
                self.action_score_folder.setText(
                    self.app.string_bundle.get_string('aiScoreFolder'))
        if self.action_auto_label_folder is not None:
            if self._autolabel_active:
                self.action_auto_label_folder.setText(
                    self.app.string_bundle.get_string('aiCancelAutoLabelFolder')
                    % (self._autolabel_index, self._autolabel_total))
            else:
                self.action_auto_label_folder.setText(
                    self.app.string_bundle.get_string('aiAutoLabelFolder'))

    # -- reordering ----------------------------------------------------------

    def sort_by_uncertainty(self, _value=False):
        """Reorder ``self.app.m_img_list`` DESCENDING by stored uncertainty:
        most uncertain (highest score) first. Unscored images (never reached
        by a scan, or added since) sort to the END, in their existing
        relative order -- they are not dropped, just deprioritised, since a
        partial/cancelled scan is still a useful ordering for the images it
        did reach.
        """
        if self._batch_active:
            self.app.status(_get_string(self.app, 'str5WaitBeforeSorting')
                            )
            return False
        if not self._has_successful_scores():
            self.app.status(_get_string(self.app, 'str5ScoreFolderFirst')
                            )
            return False

        self._reorder(self._sort_key)
        self._sort_active = True
        unscored = sum(1 for p in self.app.m_img_list if p not in self._uncertainty)
        self.app.status(
            _get_string(self.app, 'str5SortedImagesSummary')
            % (len(self.app.m_img_list), unscored))
        return True

    def _has_successful_scores(self):
        return any(path in self._uncertainty and path not in self._failed_scores
                   for path in self.app.m_img_list)

    def _sort_key(self, path):
        """DESCENDING uncertainty (most uncertain / highest score first);
        unscored images sort after every scored one. Shared by
        sort_by_uncertainty and reapply_sort_if_active so a same-directory
        rescan re-derives exactly the ordering a fresh sort would produce.
        """
        score = self._uncertainty.get(path)
        if score is None:
            return (1, 0.0)
        return (0, -score)

    def restore_original_order(self, _value=False):
        """Undo Sort by Uncertainty: put m_img_list back in the order
        scan_all_images produced it in (natural filesystem order), captured
        by on_directory_scanned at the same moment _uncertainty was cleared.
        """
        if self._batch_active:
            self.app.status(_get_string(self.app, 'str5WaitBeforeRestore')
                            )
            return False
        if self._original_order is None:
            self.app.status(_get_string(self.app, 'str5NothingToRestore'))
            return False

        order_index = {path: i for i, path in enumerate(self._original_order)}
        # A path absent from the snapshot should not happen (the snapshot is
        # taken from the very scan that produced the current file set), but
        # sorting it to the end rather than raising keeps this from crashing
        # on a state this controller does not fully control (m_img_list is
        # MainWindow's).
        self._reorder(lambda path: order_index.get(path, len(order_index)))
        self._sort_active = False
        self.app.status(_get_string(self.app, 'str5RestoredFilesystemOrder'))
        return True

    def reapply_sort_if_active(self):
        """Preserve uncertainty order after a same-directory rescan."""
        update_position = getattr(self.app, 'set_image_list_position', None)
        if update_position is None:
            self._invalidate_ranks()
        if self._sort_active:
            images = sorted(self.app.m_img_list, key=self._sort_key)
            if update_position is None:
                self.app.m_img_list = images
            else:
                update_position(self.app.cur_img_idx, images=images)

    def _reorder(self, sort_key):
        """Keep the open or last attempted image at the navigation index."""
        index = self.app.cur_img_idx
        images = self.app.m_img_list
        current_path = self.app.file_path
        if current_path is None and 0 <= index < len(images):
            current_path = images[index]

        # Reordering changes positions while leaving rank membership intact.
        images.sort(key=sort_key)
        if current_path in images:
            index = images.index(current_path)
        update_position = getattr(self.app, 'set_image_list_position', None)
        if update_position is None:
            self.app.cur_img_idx = index
        else:
            update_position(index)
        self.refresh_file_list()
        self.refresh_actions()

    def on_images_removed(self, removed_paths):
        """Drop removed paths from ``_original_order`` without rescanning."""
        if not removed_paths:
            return
        removed = set(removed_paths)
        if self._original_order is not None:
            self._original_order = [p for p in self._original_order if p not in removed]
        self._invalidate_ranks()

    def on_images_restored(self, restored_paths):
        """Re-insert restored paths into ``_original_order`` and keep sort active."""
        if not restored_paths:
            return
        if self._original_order is not None:
            from libs.utils import natural_sort
            existing = set(self._original_order)
            added = [p for p in restored_paths if p not in existing]
            if added:
                self._original_order = list(self._original_order) + added
                natural_sort(self._original_order, key=lambda x: x.lower())
        self._invalidate_ranks()
        self.reapply_sort_if_active()

    def on_directory_scanned(self):
        """Called by MainWindow.import_dir_images for a GENUINE (re)scan of a
        directory's contents (``reset_active_learning=True``, the default) --
        NOT for the same-directory refreshes that follow a classify move /
        delete / undo (those pass ``reset_active_learning=False``). Those
        refreshes reuse import_dir_images purely to re-derive m_img_list
        after a file left or returned to the folder; resetting the triage
        order on every one of them would defeat the feature's entire point,
        since g/b (classify_current_image) IS that refresh's caller and is
        also the normal way a user works through a sorted queue.

        A genuinely new folder's images share nothing with the old scores
        (different files, quite possibly different content at the same
        name), so both the score map and the "what is filesystem order"
        snapshot are invalidated here. Any batch run in flight was walking
        the OLD self.app.m_img_list snapshot, which import_dir_images has
        just replaced out from under it -- cancel it rather than let it
        silently keep scoring paths that may no longer be in this folder at
        all.
        """
        self.cancel_batch_scoring()
        self.cancel_auto_label_folder()
        self._uncertainty = {}
        self._failed_scores.clear()
        self._invalidate_ranks()
        self._original_order = list(self.app.m_img_list)
        self._sort_active = False
        self.refresh_file_list()
        self.refresh_actions()

    # -- file list display -----------------------------------------------

    def create_status_widget(self):
        """A permanent status-bar label (MainWindow adds it via
        ``statusBar().addPermanentWidget``, next to the existing coordinate
        label) showing the CURRENT image's uncertainty rank/score.
        Permanent, not ``app.status()``'s transient message area: a
        transient message would be stomped by the very next status() call
        (e.g. load_file's "Loaded ..."), but this needs to survive
        navigation -- refresh_actions keeps it in sync on every image load
        (see _update_score_label).
        """
        self._score_label = QLabel('')
        return self._score_label

    def refresh_file_list(self):
        """(Re)build ``self.app.file_list_widget`` from ``self.app.m_img_list``,
        in order, annotating each row with its uncertainty rank/score (once
        scored) as both a text suffix and a heat-scale background colour.

        Always clears and repopulates the WHOLE widget rather than patching
        individual rows in place: row i must keep mirroring m_img_list[i] for
        every other piece of navigation, and a full rebuild is the only way
        that is guaranteed after m_img_list has been reordered.

        Repopulating clears the widget's selection, so the currently open
        image's row is reselected afterwards -- reusing the exact mechanism
        load_file's own highlight uses (``item.setSelected(True)`` on the
        row at ``m_img_list.index(file_path)``). Without this, a row
        selection set by load_file (or file_item_double_clicked) BEFORE this
        rebuild runs is simply thrown away by ``widget.clear()``, and
        nothing sets it again -- exactly what happened on a genuine Open
        Directory: import_dir_images clears the widget, then open_next_image
        (-> load_file) sets the highlight while the widget is still EMPTY
        (refresh_file_list has not repopulated it yet), so the highlight is
        set on nothing and lost the moment this method runs.
        """
        widget = getattr(self.app, 'file_list_widget', None)
        if widget is None:  # pragma: no cover - defensive; always set by MainWindow
            return
        widget.clear()
        ranks = self._ranks()
        # Total among SCORED images still present in the folder, not raw
        # len(_uncertainty): an entry for a path that left m_img_list
        # (classify-out) is deliberately kept in _uncertainty so undo can
        # restore its score (see _uncertainty's own comment), but it must
        # not keep inflating the "scored N" count or leave a rank number
        # referencing an image no longer in the list -- _ranks() already
        # excludes it, so len(ranks) is exactly the present-and-scored count.
        total_scored = len(ranks)
        for image_path in self.app.m_img_list:
            item = QListWidgetItem(self._list_item_text(image_path, ranks, total_scored))
            color = self._heat_color(image_path)
            if color is not None:
                item.setBackground(color)
            widget.addItem(item)

        current_path = getattr(self.app, 'file_path', None)
        if current_path and current_path in self.app.m_img_list:
            index = self.app.m_img_list.index(current_path)
            current_item = widget.item(index)
            if current_item is not None:
                current_item.setSelected(True)

    def _list_item_text(self, image_path, ranks, total_scored):
        """Item text stays the bare path when unscored (this is what
        file_item_double_clicked's row lookup expects to display, and what a
        user would search the list by); once scored it gets a rank/score
        suffix so the priority order is legible without opening every image.
        """
        score = self._uncertainty.get(image_path)
        rank = ranks.get(image_path)
        if score is None or rank is None:
            return image_path
        return '%s   [#%d/%d, uncertainty %.2f]' % (image_path, rank, total_scored, score)

    def _heat_color(self, image_path):
        """Pale green (confident / low uncertainty) -> pale red (uncertain /
        high), so the review queue's priority is visible at a glance without
        reading numbers. ``None`` for an unscored image: no tint -- it just
        sorts to the end, it is not "confident".

        Both ends of the scale are kept pale (every channel >= 135) so the
        default (black) item text stays legible regardless of the desktop's
        light/dark widget style -- this is a native Qt list, not a themed web
        page, so there is no dark-mode stylesheet to coordinate with.
        """
        score = self._uncertainty.get(image_path)
        if score is None:
            return None
        score = min(1.0, max(0.0, float(score)))
        red = int(135 + 120 * score)
        green = int(255 - 120 * score)
        blue = 135
        return QColor(red, green, blue)

    def _ranks(self):
        """path -> 1-based rank among SCORED images STILL PRESENT in
        ``self.app.m_img_list``, most uncertain first.

        Deliberately excludes any ``_uncertainty`` entry whose path has left
        m_img_list (classify-out, delete): those entries are kept in
        ``_uncertainty`` on purpose, so undo_classify can restore the exact
        old score for an image that comes back (see ``_uncertainty``'s own
        comment) -- but until an image is actually back in the folder, it
        must not count toward the rank/total shown to the user, or the
        displayed numbers drift from what is really in the file list.

        One sort for the whole file-list refresh / status-label update
        (cached until invalidated). Invalidated both when _uncertainty
        itself changes (_invalidate_ranks, e.g. a new score recorded) AND
        when the navigation helper replaces m_img_list.
        """
        if self._ranks_cache is None:
            present = set(self.app.m_img_list)
            ordered = sorted(
                ((path, score) for path, score in self._uncertainty.items()
                 if path in present),
                key=lambda kv: -kv[1])
            self._ranks_cache = {path: i for i, (path, _score) in enumerate(ordered, start=1)}
        return self._ranks_cache

    def _invalidate_ranks(self):
        self._ranks_cache = None

    def _update_score_label(self):
        """Keep the permanent status-bar label (create_status_widget) in
        sync with whatever image is open right now. Called from
        refresh_actions, which already runs on every navigation
        (MainWindow.toggle_actions -> refresh_actions) and every scoring
        state change.
        """
        if self._score_label is None:
            return
        path = getattr(self.app, 'file_path', None)
        score = self._uncertainty.get(path) if path else None
        if score is None:
            self._score_label.setText('')
            self._score_label.setToolTip('')
            return
        ranks = self._ranks()
        rank = ranks.get(path)
        label = (_get_string(self.app, 'str5Unranked') if rank is None else _get_string(self.app, 'str5RankLabel') % (rank, len(ranks)))
        self._score_label.setText(_get_string(self.app, 'str5UncertaintyScoreLabel') % (score, label))
        self._score_label.setToolTip(_get_string(self.app, 'str5UncertaintyScoreTooltip'))

def _get_string(app, key): from libs import resources, stringBundle; return (getattr(app, 'string_bundle', None) or stringBundle.StringBundle.get_bundle('en')).get_string(key)
