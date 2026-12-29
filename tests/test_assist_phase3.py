"""Phase 3 ML Assist tests: per-suggestion accept/reject and safe auto-label folder."""

import json
import os
from pathlib import Path

import pytest
from PySide6.QtGui import QImage
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication

from labelImg import get_main_app
from libs.assist.batch_label import detections_to_label_shapes
from libs.assist.controller import (
    SHORTCUT_ACCEPT_SELECTED,
    SHORTCUT_REJECT_SELECTED,
)
from libs.inference.service import SynchronousExecutor
from libs.inference.types import Detection
from libs.labelFile import LabelFileFormat


def _make_image(path, width=64, height=48):
    image = QImage(width, height, QImage.Format_RGB32)
    image.fill(0xFFFFFFFF)
    assert image.save(str(path))
    return str(path)


class _MappingBackend:
    def __init__(self, results_by_path):
        self._results = dict(results_by_path)
        self.calls = []
        self._next_path = None

    def set_next_path(self, path):
        self._next_path = path

    def predict(self, _image):
        path = self._next_path
        self.calls.append(path)
        return list(self._results.get(path, ()))


def _hook_backend_path(monkeypatch, service, backend):
    orig = service.predict_async

    def wrapped(path, image):
        backend.set_next_path(path)
        return orig(path, image)

    monkeypatch.setattr(service, 'predict_async', wrapped)


def _open_window(tmp_path, monkeypatch, image_names=('a.png', 'b.png', 'c.png'), fmt=LabelFileFormat.PASCAL_VOC):
    qt_app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(os.path, 'expanduser', lambda _path: str(tmp_path))
    img_dir = tmp_path / 'images'
    img_dir.mkdir(exist_ok=True)
    paths = [_make_image(img_dir / name) for name in image_names]
    classes = tmp_path / 'classes.txt'
    classes.write_text('cat\ndog\n', encoding='utf-8')
    _, window = get_main_app(['labelImg.py', str(img_dir), str(classes)])
    window.settings.path = str(tmp_path / 'settings.pkl')
    window.inference_service.set_executor(SynchronousExecutor())
    window.label_file_format = fmt
    qt_app.processEvents()
    return qt_app, window, img_dir, paths


def _close_window(qt_app, window):
    window.assist.cancel_batch_scoring()
    window.assist.cancel_auto_label_folder()
    window.set_clean()
    window.close()
    qt_app.processEvents()


def test_all_qaction_shortcuts_are_unique(tmp_path, monkeypatch):
    qt_app, window, _img_dir, _paths = _open_window(tmp_path, monkeypatch, image_names=('one.png',))
    try:
        by_shortcut = {}
        for action in window.findChildren(QAction):
            text = action.shortcut().toString()
            if text:
                by_shortcut.setdefault(text, []).append(action)
        # Pre-existing beginner/advanced Create RectBox pair both bind 'W'.
        pre_existing_pair = {window.actions.create, window.actions.createMode}
        duplicates = {
            k: [a.text() for a in acts]
            for k, acts in by_shortcut.items()
            if len(acts) > 1 and set(acts) != pre_existing_pair
        }
        assert not duplicates, f'Duplicate QAction shortcuts found: {duplicates}'
        assert window.assist.action_accept_selected.shortcut().toString() == SHORTCUT_ACCEPT_SELECTED
        assert window.assist.action_reject_selected.shortcut().toString() == SHORTCUT_REJECT_SELECTED
    finally:
        _close_window(qt_app, window)


def test_per_suggestion_accept_reject_and_context_menus(tmp_path, monkeypatch):
    qt_app, window, _img_dir, paths = _open_window(tmp_path, monkeypatch, image_names=('one.png',))
    controller = window.assist
    controller.set_backend(_MappingBackend({}))
    controller.set_threshold(0.5)
    try:
        # Actions present in AI menu, canvas context menu, and label list menu.
        acc = controller.action_accept_selected
        rej = controller.action_reject_selected
        assert acc in window.menus.ai.actions()
        assert rej in window.menus.ai.actions()
        assert acc in window.canvas.menus[0].actions()
        assert rej in window.canvas.menus[0].actions()
        assert acc in window.menus.labelList.actions()
        assert rej in window.menus.labelList.actions()
        assert not acc.isEnabled() and not rej.isEnabled()

        # Triggering without a selected provisional shape is a safe no-op.
        assert controller.accept_selected_suggestion() is False
        assert controller.reject_selected_suggestion() is False

        detections = [
            Detection(label='cat', box=(5, 5, 25, 25), score=0.9),
            Detection(label='dog', box=(30, 10, 55, 40), score=0.8),
        ]
        controller.on_prediction_ready(paths[0], detections)
        assert len(controller.provisional_shapes()) == 2
        cat_shape, dog_shape = controller.provisional_shapes()

        # Selecting a provisional shape enables both actions.
        window.canvas.select_shape(cat_shape)
        assert acc.isEnabled() and rej.isEnabled()

        # Rejecting only dog keeps cat intact, preserves clean state, and prevents resurrection on threshold drop.
        window.canvas.select_shape(dog_shape)
        assert not window.dirty
        assert controller.reject_selected_suggestion() is True
        assert not window.dirty
        assert controller.provisional_shapes() == [cat_shape]
        assert not acc.isEnabled() and not rej.isEnabled()
        controller.set_threshold(0.1)
        assert controller.provisional_shapes() == [cat_shape]

        # Accepting only cat promotes it and disables per-suggestion actions.
        window.canvas.select_shape(cat_shape)
        assert acc.isEnabled() and rej.isEnabled()
        assert controller.accept_selected_suggestion() is True
        assert not cat_shape.provisional
        assert controller.provisional_shapes() == []
        assert window.dirty
        assert not acc.isEnabled() and not rej.isEnabled()
    finally:
        _close_window(qt_app, window)


def test_detections_to_label_shapes_filters_invalid_and_small_boxes():
    detections = [
        Detection(label='cat', box=(-5, -5, 20, 20), score=0.9),
        Detection(label='', box=(1, 1, 10, 10), score=0.9),
        Detection(label='low', box=(1, 1, 10, 10), score=0.2),
        Detection(label='tiny', box=(10, 10, 10.4, 15), score=0.9),
        Detection(label='nan', box=(float('nan'), 1, 10, 10), score=0.9),
    ]
    shapes = detections_to_label_shapes(
        detections, 0.5, 64, 48, LabelFileFormat.PASCAL_VOC, (0, 255, 0, 128), (255, 0, 0, 128),
    )
    assert len(shapes) == 1
    assert shapes[0]['label'] == 'cat'
    assert shapes[0]['points'] == [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)]


@pytest.mark.parametrize('fmt,ext', [
    (LabelFileFormat.PASCAL_VOC, '.xml'),
    (LabelFileFormat.YOLO, '.txt'),
    (LabelFileFormat.CREATE_ML, '.json'),
])
def test_auto_label_folder_never_overwrites_sidecars(tmp_path, monkeypatch, fmt, ext):
    qt_app, window, img_dir, paths = _open_window(tmp_path, monkeypatch, fmt=fmt)
    p_existing, p_corrupt, p_empty, p_new = (
        paths[0],
        paths[1],
        _make_image(img_dir / 'd.png'),
        paths[2],
    )
    window.m_img_list = [p_existing, p_corrupt, p_empty, p_new]
    window._annotation_scan_cache = None

    existing_file = Path(p_existing).with_suffix(ext)
    existing_bytes = b'EXISTING_VALID_ANNOTATION'
    existing_file.write_bytes(existing_bytes)

    corrupt_file = Path(p_corrupt).with_suffix(ext)
    corrupt_bytes = b'<<<CORRUPT_UNREADABLE>>>'
    corrupt_file.write_bytes(corrupt_bytes)

    if fmt == LabelFileFormat.YOLO:
        # Provide the directory dictionary so YOLOWriter does not refuse to seed
        # classes.txt next to pre-existing orphan sidecars.
        (img_dir / 'classes.txt').write_text('cat\ndog\n', encoding='utf-8')
        window._annotation_scan_cache = None

    backend = _MappingBackend({
        p_existing: [Detection(label='cat', box=(1, 1, 20, 20), score=0.95)],
        p_corrupt: [Detection(label='dog', box=(2, 2, 22, 22), score=0.95)],
        p_empty: [Detection(label='cat', box=(1, 1, 20, 20), score=0.1)],
        p_new: [Detection(label='dog', box=(4, 6, 30, 32), score=0.85)],
    })
    controller = window.assist
    controller.set_backend(backend)
    controller.set_threshold(0.5)
    _hook_backend_path(monkeypatch, window.inference_service, backend)
    try:
        assert controller.auto_label_folder() is True
        # Drain QTimer.singleShot(0, ...) steps for skipped images.
        for _ in range(20):
            qt_app.processEvents()
            if not controller._autolabel_active:
                break
        assert not controller._autolabel_active
        assert existing_file.read_bytes() == existing_bytes
        assert corrupt_file.read_bytes() == corrupt_bytes
        assert not Path(p_empty).with_suffix(ext).exists()
        assert Path(p_new).with_suffix(ext).is_file()
        assert backend.calls == [p_empty, p_new]
        assert controller._autolabel_labeled == 1
        assert controller._autolabel_skipped == 2
        assert controller._autolabel_empty == 1
        assert controller._autolabel_failed == 0
    finally:
        _close_window(qt_app, window)


def test_auto_label_folder_coco_skips_existing_entry(tmp_path, monkeypatch):
    qt_app, window, img_dir, paths = _open_window(
        tmp_path, monkeypatch, image_names=('a.png', 'b.png'), fmt=LabelFileFormat.COCO,
    )
    coco_path = img_dir / 'annotations.json'
    existing_doc = {
        'images': [{'id': 1, 'file_name': 'a.png', 'width': 64, 'height': 48}],
        'annotations': [{'id': 1, 'image_id': 1, 'category_id': 1, 'bbox': [2, 2, 10, 10], 'area': 100, 'iscrowd': 0}],
        'categories': [{'id': 1, 'name': 'existing_cat', 'supercategory': ''}],
    }
    coco_path.write_text(json.dumps(existing_doc), encoding='utf-8')
    window.coco_dataset_path = str(coco_path)
    window._annotation_scan_cache = None

    backend = _MappingBackend({
        paths[0]: [Detection(label='dog', box=(10, 10, 30, 30), score=0.95)],
        paths[1]: [Detection(label='dog', box=(10, 10, 30, 30), score=0.95)],
    })
    controller = window.assist
    controller.set_backend(backend)
    controller.set_threshold(0.5)
    _hook_backend_path(monkeypatch, window.inference_service, backend)
    try:
        assert controller.auto_label_folder() is True
        for _ in range(20):
            qt_app.processEvents()
            if not controller._autolabel_active:
                break
        saved = json.loads(coco_path.read_text(encoding='utf-8'))
        assert [img['file_name'] for img in saved['images']] == ['a.png', 'b.png']
        # Existing annotation for image_id 1 is completely untouched.
        a_anns = [ann for ann in saved['annotations'] if ann['image_id'] == 1]
        assert a_anns == existing_doc['annotations']
        b_anns = [ann for ann in saved['annotations'] if ann['image_id'] == 2]
        assert len(b_anns) == 1
        assert backend.calls == [paths[1]]
    finally:
        _close_window(qt_app, window)


def test_auto_label_folder_guards_cancel_race_and_current_reload(tmp_path, monkeypatch):
    qt_app, window, _img_dir, paths = _open_window(tmp_path, monkeypatch, image_names=('a.png', 'b.png'))
    controller = window.assist
    controller.set_backend(_MappingBackend({}))
    try:
        # Refuses when current open document is dirty.
        window.set_dirty()
        assert controller.auto_label_folder() is False
        window.set_clean()

        # Mutual exclusion with score_folder.
        controller._batch_active = True
        assert controller.auto_label_folder() is False
        controller._batch_active = False

        # Start async-style run (real _dispatch_request FIFO tag) to test cancel + restart stale-result drop.
        dispatched = []
        with monkeypatch.context() as mp:
            mp.setattr(window.inference_service, 'predict_async', lambda p, img: dispatched.append(p) or True)
            assert controller.auto_label_folder() is True
            assert controller._autolabel_active
            assert not controller.score_folder()
            assert len(controller._pending_requests) == 1
            assert controller._pending_requests[0][0] == 'autolabel'
            # Cancel run 1 and immediately start run 2 while run 1's request is still queued in FIFO.
            assert controller.cancel_auto_label_folder() is True
            assert not controller._autolabel_active
            assert controller.auto_label_folder() is True
            assert controller._autolabel_active
            assert len(controller._pending_requests) == 2
            # Late result for cancelled run 1 is popped first and dropped without writing, leaving run 2 active.
            controller.on_prediction_ready(paths[0], [Detection(label='cat', box=(1, 1, 20, 20), score=0.9)])
            assert not Path(paths[0]).with_suffix('.xml').exists()
            assert controller._autolabel_active
            assert len(controller._pending_requests) == 1
            assert controller.cancel_auto_label_folder() is True
            # Late result for cancelled run 2 is also dropped without writing.
            controller.on_prediction_ready(paths[0], [Detection(label='dog', box=(1, 1, 20, 20), score=0.9)])
            assert not Path(paths[0]).with_suffix('.xml').exists()
            assert controller._pending_requests == []

        # Current clean image gets reloaded IMMEDIATELY after auto-label writes its sidecar,
        # even while later images in the batch are still pending.
        window.load_file(paths[0])
        assert window.canvas.shapes == []
        dispatched.clear()
        with monkeypatch.context() as mp:
            mp.setattr(window.inference_service, 'predict_async', lambda p, img: dispatched.append(p) or True)
            assert controller.auto_label_folder() is True
            assert controller._autolabel_active
            assert dispatched == [paths[0]]
            # Complete image 0 (a.png); image 1 (b.png) has NOT finished yet.
            controller.on_prediction_ready(paths[0], [Detection(label='cat', box=(5, 5, 25, 25), score=0.9)])
            assert controller._autolabel_active is True
            assert Path(paths[0]).with_suffix('.xml').is_file()
            assert len(window.canvas.shapes) == 1
            assert window.canvas.shapes[0].label == 'cat'
            assert not window.canvas.shapes[0].provisional
            # Let the queued timer dispatch b.png, then finish it.
            qt_app.processEvents()
            assert dispatched == [paths[0], paths[1]]
            assert controller._autolabel_active is True
            controller.on_prediction_ready(paths[1], [])
            for _ in range(20):
                qt_app.processEvents()
                if not controller._autolabel_active:
                    break
            assert not controller._autolabel_active
    finally:
        _close_window(qt_app, window)


def test_auto_label_folder_cross_format_skip_mid_batch_dirty_and_stale_timer(tmp_path, monkeypatch):
    qt_app, window, img_dir, paths = _open_window(
        tmp_path, monkeypatch, image_names=('a.png', 'b.png'), fmt=LabelFileFormat.YOLO,
    )
    # Pre-existing VOC sidecar on a.png must be skipped even in YOLO mode.
    voc_existing = Path(paths[0]).with_suffix('.xml')
    voc_existing.write_bytes(b'<annotation/>')
    window._annotation_scan_cache = None

    backend = _MappingBackend({
        paths[0]: [Detection(label='cat', box=(1, 1, 20, 20), score=0.95)],
        paths[1]: [Detection(label='dog', box=(2, 2, 22, 22), score=0.95)],
    })
    controller = window.assist
    controller.set_backend(backend)
    controller.set_threshold(0.5)
    _hook_backend_path(monkeypatch, window.inference_service, backend)
    try:
        # Cross-format skip in YOLO mode leaves no a.txt and touches only b.png.
        assert controller.auto_label_folder() is True
        for _ in range(20):
            qt_app.processEvents()
            if not controller._autolabel_active:
                break
        assert not Path(paths[0]).with_suffix('.txt').exists()
        assert Path(paths[1]).with_suffix('.txt').is_file()
        assert backend.calls == [paths[1]]

        # Cross-format skip in COCO mode also skips a.png (existing .xml) and b.png (existing .txt).
        window.label_file_format = LabelFileFormat.COCO
        window.coco_dataset_path = str(img_dir / 'annotations.json')
        window._annotation_scan_cache = None
        backend.calls.clear()
        assert controller.auto_label_folder() is True
        for _ in range(20):
            qt_app.processEvents()
            if not controller._autolabel_active:
                break
        assert not Path(window.coco_dataset_path).exists()
        assert backend.calls == []

        # Mid-batch dirty edit skips writing the currently open image.
        c_path = _make_image(img_dir / 'c.png')
        window.label_file_format = LabelFileFormat.PASCAL_VOC
        window.m_img_list = [c_path]
        window.load_file(c_path)
        dispatched = []
        monkeypatch.setattr(window.inference_service, 'predict_async', lambda p, img: dispatched.append(p) or True)
        assert controller.auto_label_folder() is True
        window.set_dirty()
        controller.on_prediction_ready(c_path, [Detection(label='cat', box=(1, 1, 20, 20), score=0.9)])
        assert not Path(c_path).with_suffix('.xml').exists()
        assert controller._autolabel_skipped == 1
        for _ in range(10):
            qt_app.processEvents()
            if not controller._autolabel_active:
                break
        assert not controller._autolabel_active
        window.set_clean()

        # Stale queued _autolabel_step timer from a cancelled generation is ignored.
        dispatched.clear()
        assert controller.auto_label_folder() is True
        old_gen = controller._autolabel_generation
        assert controller.cancel_auto_label_folder() is True
        assert controller.auto_label_folder() is True
        assert len(dispatched) == 2
        controller._autolabel_step(old_gen)
        assert len(dispatched) == 2
    finally:
        _close_window(qt_app, window)


def test_auto_label_sidecar_atomic_no_overwrite_race(tmp_path, monkeypatch):
    from libs.assist.batch_label import write_auto_labels
    from libs.labelFile import LabelFile

    qt_app, window, img_dir, paths = _open_window(
        tmp_path, monkeypatch, image_names=('race.png',), fmt=LabelFileFormat.PASCAL_VOC,
    )
    target = Path(paths[0]).with_suffix('.xml')
    orig_save = LabelFile.save_pascal_voc_format

    def racing_save(self, filename, *args, **kwargs):
        # Simulate another process creating target AFTER pre-check passed.
        target.write_bytes(b'<existing-race/>')
        return orig_save(self, filename, *args, **kwargs)

    monkeypatch.setattr(LabelFile, 'save_pascal_voc_format', racing_save)
    try:
        qimage = QImage(paths[0])
        before_hist = list(window.label_hist)
        outcome = write_auto_labels(
            window,
            paths[0],
            qimage,
            [Detection(label='brand_new_label', box=(2, 2, 20, 20), score=0.95)],
            0.5,
        )
        assert outcome == 'skipped'
        assert target.read_bytes() == b'<existing-race/>'
        assert list(window.label_hist) == before_hist
        assert not list(img_dir.glob('.labelimg-autolabel-*'))
    finally:
        _close_window(qt_app, window)


def test_auto_label_folder_cancels_when_format_or_save_dir_changes(tmp_path, monkeypatch):
    qt_app, window, img_dir, paths = _open_window(
        tmp_path, monkeypatch, image_names=('ctx.png',), fmt=LabelFileFormat.PASCAL_VOC,
    )
    other_dir = tmp_path / 'other_save'
    other_dir.mkdir()
    controller = window.assist
    controller.set_backend(_MappingBackend({}))
    dispatched = []
    monkeypatch.setattr(window.inference_service, 'predict_async', lambda p, img: dispatched.append(p) or True)
    try:
        # Changing format while inference is in flight cancels cleanly and writes nothing.
        assert controller.auto_label_folder() is True
        window.label_file_format = LabelFileFormat.YOLO
        controller.on_prediction_ready(paths[0], [Detection(label='cat', box=(1, 1, 20, 20), score=0.95)])
        assert not controller._autolabel_active
        assert not Path(paths[0]).with_suffix('.xml').exists()
        assert not Path(paths[0]).with_suffix('.txt').exists()

        # Changing default_save_dir while inference is in flight cancels cleanly and writes nothing.
        window.label_file_format = LabelFileFormat.PASCAL_VOC
        assert controller.auto_label_folder() is True
        window.default_save_dir = str(other_dir)
        controller.on_prediction_ready(paths[0], [Detection(label='cat', box=(1, 1, 20, 20), score=0.95)])
        assert not controller._autolabel_active
        assert not list(other_dir.iterdir())
        assert not Path(paths[0]).with_suffix('.xml').exists()
    finally:
        _close_window(qt_app, window)


def test_auto_label_skips_default_coco_when_custom_coco_pinned(tmp_path, monkeypatch):
    qt_app, window, img_dir, paths = _open_window(
        tmp_path, monkeypatch, image_names=('a.png', 'b.png'), fmt=LabelFileFormat.COCO,
    )
    default_coco = img_dir / 'annotations.json'
    existing_doc = {
        'images': [{'id': 1, 'file_name': 'a.png', 'width': 64, 'height': 64}],
        'annotations': [{'id': 1, 'image_id': 1, 'category_id': 1, 'bbox': [4, 4, 10, 10], 'area': 100, 'iscrowd': 0}],
        'categories': [{'id': 1, 'name': 'cat'}],
    }
    default_coco.write_text(json.dumps(existing_doc), encoding='utf-8')
    custom_coco = tmp_path / 'custom_coco.json'
    window.coco_dataset_path = str(custom_coco)
    window._annotation_scan_cache = None

    backend = _MappingBackend({
        paths[0]: [Detection(label='dog', box=(2, 2, 20, 20), score=0.9)],
        paths[1]: [Detection(label='bird', box=(5, 5, 25, 25), score=0.9)],
    })
    controller = window.assist
    controller.set_backend(backend)
    controller.set_threshold(0.5)
    _hook_backend_path(monkeypatch, window.inference_service, backend)
    try:
        # In COCO mode with custom_coco pinned, a.png in default annotations.json is skipped.
        assert controller.auto_label_folder() is True
        for _ in range(20):
            qt_app.processEvents()
            if not controller._autolabel_active:
                break
        saved = json.loads(custom_coco.read_text(encoding='utf-8'))
        assert [img['file_name'] for img in saved['images']] == ['images/b.png']
        assert backend.calls == [paths[1]]

        # In VOC mode with custom_coco pinned, a.png in default annotations.json is still skipped.
        window.label_file_format = LabelFileFormat.PASCAL_VOC
        window._annotation_scan_cache = None
        target_voc, reason = window.batch_annotation_target(paths[0])
        assert Path(target_voc) == default_coco
        assert reason == 'existing COCO entry'
    finally:
        _close_window(qt_app, window)


def test_auto_label_yolo_race_does_not_mutate_classes_txt(tmp_path, monkeypatch):
    from libs.assist.batch_label import write_auto_labels
    from libs.yolo_io import YOLOWriter

    qt_app, window, img_dir, paths = _open_window(
        tmp_path, monkeypatch, image_names=('y.png',), fmt=LabelFileFormat.YOLO,
    )
    target = Path(paths[0]).with_suffix('.txt')
    classes_path = img_dir / 'classes.txt'
    orig_save = YOLOWriter.save

    def racing_yolo_save(self, *args, **kwargs):
        orig_before = kwargs.get('before_publish')

        def race_then_check():
            target.write_text('0 0.5 0.5 0.2 0.2\n', encoding='utf-8')
            if orig_before is not None:
                orig_before()

        kwargs['before_publish'] = race_then_check
        return orig_save(self, *args, **kwargs)

    try:
        qimage = QImage(paths[0])
        before_hist = list(window.label_hist)
        with monkeypatch.context() as mp:
            mp.setattr(YOLOWriter, 'save', racing_yolo_save)
            outcome = write_auto_labels(
                window,
                paths[0],
                qimage,
                [Detection(label='brand_new_yolo_cls', box=(2, 2, 20, 20), score=0.95)],
                0.5,
            )
        assert outcome == 'skipped'
        assert not classes_path.exists()
        assert list(window.label_hist) == before_hist
        assert not list(img_dir.glob('.labelimg-yolo-*.tmp'))

        # On a successful no-overwrite YOLO save, classes.txt is published BEFORE target.txt.
        target.unlink()
        import os as _os
        order = []
        orig_link = _os.link
        orig_replace = _os.replace

        def track_link(src, dst):
            order.append(('link', Path(dst).name, classes_path.is_file()))
            return orig_link(src, dst)

        def track_replace(src, dst):
            order.append(('replace', Path(dst).name))
            return orig_replace(src, dst)

        with monkeypatch.context() as mp:
            mp.setattr(_os, 'link', track_link)
            mp.setattr(_os, 'replace', track_replace)
            outcome_ok = write_auto_labels(
                window,
                paths[0],
                qimage,
                [Detection(label='brand_new_yolo_cls', box=(2, 2, 20, 20), score=0.95)],
                0.5,
            )
        assert outcome_ok == 'labeled'
        assert ('link', 'y.txt', True) in order
        assert classes_path.is_file()
        assert 'brand_new_yolo_cls' in classes_path.read_text(encoding='utf-8')

        # Post-before_publish race when classes.txt does NOT change: cleanly skips.
        from libs.labelFile import LabelFileError
        target.unlink()
        orig_link_2 = _os.link

        def race_no_dict_link(src, dst):
            if Path(dst) == target:
                Path(dst).write_text('0 0.5 0.5 0.1 0.1\n', encoding='utf-8')
            return orig_link_2(src, dst)

        with monkeypatch.context() as mp:
            mp.setattr(_os, 'link', race_no_dict_link)
            outcome_skip = write_auto_labels(
                window,
                paths[0],
                qimage,
                [Detection(label='brand_new_yolo_cls', box=(2, 2, 20, 20), score=0.95)],
                0.5,
            )
        assert outcome_skip == 'skipped'
        assert target.read_text(encoding='utf-8') == '0 0.5 0.5 0.1 0.1\n'

        # Post-before_publish race AFTER classes.txt IS updated: raises LabelFileError
        # AND rolls back classes.txt to its exact pre-call contents.
        target.unlink()
        before_classes_text = classes_path.read_text(encoding='utf-8')

        def race_after_dict_link(src, dst):
            if Path(dst) == target:
                Path(dst).write_text('0 0.4 0.4 0.1 0.1\n', encoding='utf-8')
            return orig_link_2(src, dst)

        with monkeypatch.context() as mp:
            mp.setattr(_os, 'link', race_after_dict_link)
            with pytest.raises(LabelFileError, match='appeared concurrently after updating class dictionary'):
                write_auto_labels(
                    window,
                    paths[0],
                    qimage,
                    [Detection(label='even_newer_cls', box=(2, 2, 20, 20), score=0.95)],
                    0.5,
                )
        assert target.read_text(encoding='utf-8') == '0 0.4 0.4 0.1 0.1\n'
        assert classes_path.read_text(encoding='utf-8') == before_classes_text
        assert 'even_newer_cls' not in classes_path.read_text(encoding='utf-8')

        # Post-before_publish race when classes.txt was previously MISSING: raises
        # LabelFileError, preserves competing target.txt, AND unlinks the new classes.txt.
        target.unlink()
        classes_path.unlink()
        with monkeypatch.context() as mp:
            mp.setattr(_os, 'link', race_after_dict_link)
            with pytest.raises(LabelFileError, match='appeared concurrently after updating class dictionary'):
                write_auto_labels(
                    window,
                    paths[0],
                    qimage,
                    [Detection(label='brand_new_missing_dict_cls', box=(2, 2, 20, 20), score=0.95)],
                    0.5,
                )
        assert target.read_text(encoding='utf-8') == '0 0.4 0.4 0.1 0.1\n'
        assert not classes_path.exists()

        # Concurrent modification of classes.txt between read and publish fails closed without clobbering.
        target.unlink()
        classes_path.write_text('brand_new_yolo_cls\neven_newer_cls\n', encoding='utf-8')
        concurrent_classes = 'brand_new_yolo_cls\neven_newer_cls\nconcurrent_other_cls\n'
        orig_save_2 = YOLOWriter.save

        def modify_classes_before_publish(self, *args, **kwargs):
            orig_bp = kwargs.get('before_publish')

            def mutate_then_bp():
                classes_path.write_text(concurrent_classes, encoding='utf-8')
                if orig_bp is not None:
                    orig_bp()

            kwargs['before_publish'] = mutate_then_bp
            return orig_save_2(self, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(YOLOWriter, 'save', modify_classes_before_publish)
            with pytest.raises(LabelFileError, match='changed concurrently'):
                write_auto_labels(
                    window,
                    paths[0],
                    qimage,
                    [Detection(label='third_new_cls', box=(2, 2, 20, 20), score=0.95)],
                    0.5,
                )
        assert classes_path.read_text(encoding='utf-8') == concurrent_classes
        assert not target.exists()
    finally:
        _close_window(qt_app, window)


def test_auto_label_skips_image_moved_or_deleted_mid_flight(tmp_path, monkeypatch):
    qt_app, window, _img_dir, paths = _open_window(
        tmp_path, monkeypatch, image_names=('gone.png', 'left_list.png'), fmt=LabelFileFormat.PASCAL_VOC,
    )
    controller = window.assist
    controller.set_backend(_MappingBackend({}))
    dispatched = []
    monkeypatch.setattr(window.inference_service, 'predict_async', lambda p, img: dispatched.append(p) or True)
    try:
        assert controller.auto_label_folder() is True
        assert dispatched == [paths[0]]
        # Delete gone.png while its inference is in flight.
        Path(paths[0]).unlink()
        controller.on_prediction_ready(paths[0], [Detection(label='cat', box=(1, 1, 20, 20), score=0.95)])
        assert not Path(paths[0]).with_suffix('.xml').exists()
        assert controller._autolabel_skipped == 1

        # Wait for left_list.png to dispatch, then remove it from m_img_list (like Classify g/b).
        qt_app.processEvents()
        assert dispatched == [paths[0], paths[1]]
        window.m_img_list = []
        controller.on_prediction_ready(paths[1], [Detection(label='dog', box=(1, 1, 20, 20), score=0.95)])
        assert not Path(paths[1]).with_suffix('.xml').exists()
        assert controller._autolabel_skipped == 2
        for _ in range(10):
            qt_app.processEvents()
            if not controller._autolabel_active:
                break
        assert not controller._autolabel_active
    finally:
        _close_window(qt_app, window)


def test_yolo_concurrent_dictionary_writes_serialize(tmp_path):
    import threading
    from libs import yolo_io
    from libs.yolo_io import YOLOWriter, YoloSaveError

    classes_path = tmp_path / 'classes.txt'
    classes_path.write_text('person\n', encoding='utf-8')
    img1 = tmp_path / 'img1.txt'
    img2 = tmp_path / 'img2.txt'

    barrier = threading.Barrier(2)
    orig_publish = yolo_io._publish_outputs
    results = {}

    def sync_publish(*args, **kwargs):
        barrier.wait(timeout=5)
        return orig_publish(*args, **kwargs)

    yolo_io._publish_outputs = sync_publish
    try:
        def worker(name, target, label):
            writer = YOLOWriter('imgs', name, [100, 100, 3])
            writer.add_bnd_box(10, 10, 30, 30, label, 0)
            try:
                writer.save(
                    class_list=['person', label],
                    target_file=str(target),
                    no_overwrite_target=True,
                )
                results[name] = ('ok', None)
            except YoloSaveError as exc:
                results[name] = ('error', str(exc))

        t1 = threading.Thread(target=worker, args=('img1', img1, 'cat'))
        t2 = threading.Thread(target=worker, args=('img2', img2, 'dog'))
        t1.start()
        t2.start()
        t1.join(timeout=10)
        t2.join(timeout=10)
    finally:
        yolo_io._publish_outputs = orig_publish

    outcomes = sorted(status for status, _ in results.values())
    assert outcomes == ['error', 'ok'], results
    err_msg = next(msg for status, msg in results.values() if status == 'error')
    assert 'changed concurrently' in err_msg
    winner_name = next(name for name, (status, _) in results.items() if status == 'ok')
    winner_label = 'cat' if winner_name == 'img1' else 'dog'
    winner_file = img1 if winner_name == 'img1' else img2
    loser_file = img2 if winner_name == 'img1' else img1
    assert classes_path.read_text(encoding='utf-8') == f'person\n{winner_label}\n'
    assert winner_file.is_file()
    assert not loser_file.exists()

    # Manual YOLOWriter.save() (no_overwrite_target=False) also participates in
    # dictionary locking and CAS byte revalidation.
    manual_target = tmp_path / 'manual.txt'
    concurrent_text = f'person\n{winner_label}\nmanual_race_other\n'
    orig_pub = yolo_io._publish_outputs

    def mutate_before_manual_publish(*args, **kwargs):
        classes_path.write_text(concurrent_text, encoding='utf-8')
        return orig_pub(*args, **kwargs)

    yolo_io._publish_outputs = mutate_before_manual_publish
    try:
        writer = YOLOWriter('imgs', 'manual', [100, 100, 3])
        writer.add_bnd_box(10, 10, 30, 30, 'stale_manual_cls', 0)
        with pytest.raises(YoloSaveError, match='changed concurrently'):
            writer.save(
                class_list=['person', winner_label, 'stale_manual_cls'],
                target_file=str(manual_target),
            )
    finally:
        yolo_io._publish_outputs = orig_pub
    assert classes_path.read_text(encoding='utf-8') == concurrent_text
    assert not manual_target.exists()

    # Manual save creating a missing classes.txt works even when os.link is unsupported (FAT32/exFAT).
    import errno
    fat_dir = tmp_path / 'fat32'
    fat_dir.mkdir()
    orig_link = os.link

    def no_hardlink(_src, _dst):
        raise OSError(errno.ENOTSUP, 'hard links not supported')

    os.link = no_hardlink
    try:
        writer = YOLOWriter('imgs', 'fat_img', [100, 100, 3])
        writer.add_bnd_box(10, 10, 30, 30, 'cat', 0)
        writer.save(class_list=['cat'], target_file=str(fat_dir / 'fat_img.txt'))
    finally:
        os.link = orig_link
    assert (fat_dir / 'classes.txt').read_text(encoding='utf-8') == 'cat\n'
    assert (fat_dir / 'fat_img.txt').is_file()

    # Multi-dictionary save validates ALL dictionaries before publishing ANY:
    # if root classes.txt changes concurrently, local classes.txt stays untouched.
    root_dir = tmp_path / 'multi_root'
    sub_dir = root_dir / 'sub'
    sub_dir.mkdir(parents=True)
    local_classes = sub_dir / 'classes.txt'
    root_classes = root_dir / 'classes.txt'
    local_classes.write_text('person\n', encoding='utf-8')
    root_classes.write_text('person\n', encoding='utf-8')
    mutated_root = 'person\nconcurrent_root_cls\n'
    orig_pub_2 = yolo_io._publish_outputs

    def mutate_root_before_publish(*args, **kwargs):
        root_classes.write_text(mutated_root, encoding='utf-8')
        return orig_pub_2(*args, **kwargs)

    yolo_io._publish_outputs = mutate_root_before_publish
    try:
        writer = YOLOWriter('sub', 'multi_img', [100, 100, 3])
        writer.add_bnd_box(10, 10, 30, 30, 'new_multi_cls', 0)
        with pytest.raises(YoloSaveError, match='changed concurrently'):
            writer.save(
                class_list=['person', 'new_multi_cls'],
                target_file=str(sub_dir / 'multi_img.txt'),
                root_classes_path=str(root_classes),
            )
    finally:
        yolo_io._publish_outputs = orig_pub_2
    assert local_classes.read_text(encoding='utf-8') == 'person\n'
    assert root_classes.read_text(encoding='utf-8') == mutated_root
    assert not (sub_dir / 'multi_img.txt').exists()

    # Auto-label (no_overwrite_target=True) probes hard-link support in Pass 1 so
    # FAT32/exFAT filesystems fail closed BEFORE modifying classes.txt.
    autolabel_no_hl_dir = tmp_path / 'fat32_autolabel'
    autolabel_no_hl_dir.mkdir()
    os.link = no_hardlink
    try:
        writer = YOLOWriter('imgs', 'fat_auto', [100, 100, 3])
        writer.add_bnd_box(10, 10, 30, 30, 'cat', 0)
        with pytest.raises(YoloSaveError, match='does not support hard links'):
            writer.save(
                class_list=['cat'],
                target_file=str(autolabel_no_hl_dir / 'fat_auto.txt'),
                no_overwrite_target=True,
            )
    finally:
        os.link = orig_link
    assert not (autolabel_no_hl_dir / 'classes.txt').exists()
    assert not (autolabel_no_hl_dir / 'fat_auto.txt').exists()
    assert not list(autolabel_no_hl_dir.glob('.labelimg-yolo-*'))

    # Unchanged dictionary revalidation: even when classes.txt needs NO update
    # (not in outputs), a concurrent reorder before publish fails closed.
    unchanged_dir = tmp_path / 'unchanged_dict'
    unchanged_dir.mkdir()
    unchanged_classes = unchanged_dir / 'classes.txt'
    unchanged_classes.write_text('cat\ndog\n', encoding='utf-8')
    reordered = 'dog\ncat\n'
    orig_pub_3 = yolo_io._publish_outputs

    def reorder_before_publish(*args, **kwargs):
        unchanged_classes.write_text(reordered, encoding='utf-8')
        return orig_pub_3(*args, **kwargs)

    yolo_io._publish_outputs = reorder_before_publish
    try:
        writer = YOLOWriter('imgs', 'reord', [100, 100, 3])
        writer.add_bnd_box(10, 10, 30, 30, 'cat', 0)
        with pytest.raises(YoloSaveError, match='changed concurrently'):
            writer.save(
                class_list=['cat', 'dog'],
                target_file=str(unchanged_dir / 'reord.txt'),
                no_overwrite_target=True,
            )
    finally:
        yolo_io._publish_outputs = orig_pub_3
    assert unchanged_classes.read_text(encoding='utf-8') == reordered
    assert not (unchanged_dir / 'reord.txt').exists()

    # In-place external edit rollback guard: if classes.txt is edited in place
    # (retaining the same inode) between Pass 2 and a Pass 3 os.link failure,
    # rollback must NOT overwrite or delete the external writer's changes.
    inplace_dir = tmp_path / 'inplace_edit'
    inplace_dir.mkdir()
    inplace_classes = inplace_dir / 'classes.txt'
    inplace_target = inplace_dir / 'ip.txt'
    inplace_classes.write_text('cat\n', encoding='utf-8')
    external_content = 'cat\ndog\nexternal_inplace_edit\n'
    orig_link_3 = os.link

    def inplace_edit_then_fail_link(src, dst):
        if Path(dst) == inplace_target:
            with open(inplace_classes, 'r+b') as fh:
                fh.seek(0)
                fh.write(external_content.encode('utf-8'))
                fh.truncate()
            raise FileExistsError(dst)
        return orig_link_3(src, dst)

    os.link = inplace_edit_then_fail_link
    try:
        writer = YOLOWriter('imgs', 'ip', [100, 100, 3])
        writer.add_bnd_box(10, 10, 30, 30, 'dog', 0)
        with pytest.raises(YoloSaveError, match='appeared concurrently after updating class dictionary'):
            writer.save(
                class_list=['cat', 'dog'],
                target_file=str(inplace_target),
                no_overwrite_target=True,
            )
    finally:
        os.link = orig_link_3
    assert inplace_classes.read_text(encoding='utf-8') == external_content

    # Pass 2 partial-failure rollback: when replacing the second dictionary
    # (root classes.txt) raises OSError after local classes.txt was replaced,
    # local classes.txt is rolled back to its exact previous contents.
    p2_root_dir = tmp_path / 'p2_rollback_root'
    p2_sub_dir = p2_root_dir / 'sub'
    p2_sub_dir.mkdir(parents=True)
    p2_local = p2_sub_dir / 'classes.txt'
    p2_root = p2_root_dir / 'classes.txt'
    p2_local.write_text('person\n', encoding='utf-8')
    p2_root.write_text('person\n', encoding='utf-8')
    orig_rwr = yolo_io.replace_with_retry

    def fail_on_root_replace(src, dst):
        if Path(dst) == p2_root:
            raise OSError('simulated root dict replace failure')
        return orig_rwr(src, dst)

    yolo_io.replace_with_retry = fail_on_root_replace
    try:
        writer = YOLOWriter('sub', 'p2_img', [100, 100, 3])
        writer.add_bnd_box(10, 10, 30, 30, 'p2_new_cls', 0)
        with pytest.raises(OSError, match='simulated root dict replace failure'):
            writer.save(
                class_list=['person', 'p2_new_cls'],
                target_file=str(p2_sub_dir / 'p2_img.txt'),
                root_classes_path=str(p2_root),
                no_overwrite_target=True,
            )
    finally:
        yolo_io.replace_with_retry = orig_rwr
    assert p2_local.read_text(encoding='utf-8') == 'person\n'
    assert p2_root.read_text(encoding='utf-8') == 'person\n'
    assert not (p2_sub_dir / 'p2_img.txt').exists()
