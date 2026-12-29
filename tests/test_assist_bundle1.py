import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from labelImg import get_main_app
from libs.assist import controller
from libs.inference.service import SynchronousExecutor
from libs.inference.stub import StubBackend
from libs.inference.types import Detection

APP = QApplication.instance() or QApplication([])


class DeferredExecutor:
    def __init__(self):
        self.jobs = []

    def submit(self, job):
        self.jobs.append(job)

    def wait_for_done(self, msecs=0):
        return True


def detections(scores):
    return [Detection(label='person', box=(x, 1, x + 1, 5), score=score)
            for x, score in enumerate(scores, start=1)]


class TestAssistBundle1(unittest.TestCase):
    def open_folder(self, count):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name) / 'photos'
        folder.mkdir()
        image = QImage(256, 16, QImage.Format_RGB32)
        image.fill(0xffffffff)
        for index in range(count):
            self.assertTrue(image.save(str(folder / ('%d.png' % index))))
        with patch('os.path.expanduser', return_value=temp.name):
            _, win = get_main_app(['labelImg', str(folder)])
        win.settings.path = str(Path(temp.name) / 'settings.pkl')
        self.addCleanup(self.close_window, win)
        backend = StubBackend()
        win.assist.set_backend(backend)
        win.inference_service.set_executor(SynchronousExecutor())
        return win, backend

    @staticmethod
    def close_window(win):
        win.dirty = False
        win.close()

    def interactive(self):
        win, backend = self.open_folder(1)
        executor = DeferredExecutor()
        win.inference_service.set_executor(executor)
        win.assist.set_threshold(0.5)
        return win, backend, executor.jobs

    def test_interactive_rerun_drops_first_result_and_accepts_one_round(self):
        """[must-fail-on-base] Only the second outstanding request installs boxes."""
        win, backend, jobs = self.interactive()
        assist = win.assist
        second = detections([0.95, 0.85, 0.4])
        backend.predict = Mock(side_effect=[detections([0.9]), second])
        self.assertTrue(assist.auto_label_image())
        self.assertTrue(assist.auto_label_image())
        self.assertEqual(2, len(jobs))

        jobs.pop(0)()
        self.assertEqual([], assist.provisional_shapes())
        self.assertEqual({}, assist._shapes)
        self.assertNotIn(' suggestion(s) at >=', win.statusBar().currentMessage())

        jobs.pop(0)()
        expected = [d.score for d in second if d.score >= assist.threshold]
        self.assertEqual(expected, [s.confidence for s in assist.provisional_shapes()])
        assist.accept_all()
        self.assertEqual([], assist.provisional_shapes())
        self.assertEqual(expected, [s.confidence for s in win.canvas.shapes
                                    if not s.provisional])

    def test_interactive_rerun_ignores_first_failure(self):
        """[must-fail-on-base] A superseded failure has no visible side effects."""
        win, backend, jobs = self.interactive()
        assist = win.assist
        backend.predict = Mock(side_effect=[RuntimeError('first request failed'),
                                            detections([0.95])])
        self.assertTrue(assist.auto_label_image())
        self.assertTrue(assist.auto_label_image())
        self.assertEqual(2, len(jobs))
        shapes = list(win.canvas.shapes)
        status = win.statusBar()
        message = status.currentMessage()
        self.assertTrue(message.startswith('Running the model on '))

        with patch.object(assist, 'refresh_actions', wraps=assist.refresh_actions) as refresh:
            jobs.pop(0)()

        self.assertEqual(1, len(jobs))
        self.assertEqual((shapes, message, 0),
                         (win.canvas.shapes, status.currentMessage(), refresh.call_count))

    def test_current_interactive_result_removes_leftover_provisional_shapes(self):
        """[must-fail-on-base] Installing a result removes boxes left after dispatch."""
        win, backend, jobs = self.interactive()
        assist = win.assist
        backend.predict = Mock(return_value=detections([0.95]))
        self.assertTrue(assist.auto_label_image())
        assist._detections = detections([0.8])
        assist._sync_suggestions()
        leftover, = assist.provisional_shapes()

        jobs.pop(0)()

        self.assertNotIn(leftover, win.canvas.shapes)
        self.assertEqual([0.95], [s.confidence for s in win.canvas.shapes])
        self.assertFalse(win.dirty)

    def test_batch_uncertainties_rank_images_without_the_noise_tail(self):
        """[must-fail-on-base] Sub-0.1 detections do not distort the batch ranking."""
        win, backend = self.open_folder(5)
        tail = [0.05] * 200
        backend.predict = Mock(side_effect=[detections(scores) for scores in (
            [], [0.45] + tail, [0.5] * 10 + tail, [0.9] * 5 + tail, [0.95] + tail)])
        paths = list(win.m_img_list)
        self.assertTrue(win.assist.score_folder())
        scores = win.assist._uncertainty
        self.assertEqual(paths, sorted(scores, key=scores.get, reverse=True))
        for path, expected in zip(paths, [1.0, 0.55, 0.5, 0.1, 0.05]):
            self.assertAlmostEqual(expected, scores[path], msg=path)

    def test_batch_uncertainty_keeps_boundary_score_and_drops_lower_score(self):
        """[must-fail-on-base] A box at 0.1 counts and a box just below it does not."""
        win, backend = self.open_folder(2)
        backend.predict = Mock(side_effect=[detections([0.1]), detections([0.0999])])
        self.assertTrue(win.assist.score_folder())
        at_floor, below_floor = win.m_img_list
        scores = win.assist._uncertainty
        self.assertAlmostEqual(0.9, scores[at_floor])
        self.assertAlmostEqual(1.0, scores[below_floor])
        self.assertEqual(0.1, controller.UNCERTAINTY_MIN_SCORE)
