#!/usr/bin/env python
# -*- coding: utf8 -*-
"""Safe batch auto-label helpers for Phase 3 (Auto-label Folder).

Pure orchestration helpers with no top-level optional ML imports and no import
of ``labelImg`` so AST import audits and unit tests stay isolated.
"""

import math
import os
import uuid

from libs.coco_io import COCOSaveRequest
from libs.labelFile import LabelFile, LabelFileFormat


class _LateAnnotationAppeared(Exception):
    """Sentinel raised from COCO commit callback when another annotation appears."""


def has_existing_annotation(app, image_path):
    """Return ``(exists, reason)`` for ``image_path`` under the active format.

    Raises ``ValueError`` / ``OSError`` on unsafe conditions such as shared-stem
    collisions, missing COCO dataset targets, or unreadable COCO JSON so batch
    auto-labeling fails closed instead of clobbering existing data.
    """
    _target, existing_reason = app.batch_annotation_target(image_path)
    return bool(existing_reason), existing_reason


def _coerce_finite_box(box):
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        vals = [float(v) for v in box]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in vals):
        return None
    x1, y1, x2, y2 = vals
    return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)


def detections_to_label_shapes(
    detections,
    threshold,
    image_width,
    image_height,
    label_format,
    line_color,
    fill_color,
):
    """Convert raw detections to save-ready shape dicts for ``LabelFile``.

    Drops blank labels, scores below ``threshold``, non-finite boxes, and boxes
    that collapse below 1 pixel in the target format.
    """
    if not detections or image_width <= 0 or image_height <= 0:
        return []
    width_f = float(image_width)
    height_f = float(image_height)
    shapes = []
    for detection in detections:
        label = getattr(detection, 'label', None)
        if not isinstance(label, str) or not label.strip():
            continue
        try:
            score = float(detection.score)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(score) or score < threshold:
            continue
        coords = _coerce_finite_box(detection.box)
        if coords is None:
            continue
        x1, y1, x2, y2 = coords
        x1 = max(0.0, min(width_f, x1))
        y1 = max(0.0, min(height_f, y1))
        x2 = max(0.0, min(width_f, x2))
        y2 = max(0.0, min(height_f, y2))
        if x2 <= x1 or y2 <= y1:
            continue

        points = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        if label_format == LabelFileFormat.CREATE_ML:
            if (x2 - x1) < 1.0 or (y2 - y1) < 1.0:
                continue
        else:
            bx1, by1, bx2, by2 = LabelFile.convert_points_to_bnd_box(
                points,
                preserve_positive_edge=(label_format == LabelFileFormat.YOLO),
            )
            if (bx2 - bx1) < 1 or (by2 - by1) < 1:
                continue

        shapes.append({
            'label': label,
            'line_color': line_color,
            'fill_color': fill_color,
            'points': points,
            'difficult': False,
        })
    return shapes


def _publish_no_overwrite(staging_path, target):
    """Atomically publish ``staging_path`` at ``target`` only if absent.

    Uses ``os.link`` exclusively so unsupported filesystems fail closed rather
    than exposing a partially written file or unlinking a concurrent writer's
    replacement. Caller owns cleanup of ``staging_path``.
    """
    try:
        os.link(staging_path, target)
        return True
    except FileExistsError:
        return False


def _image_still_present(app, image_path):
    """Return True only when ``image_path`` still exists and remains in ``m_img_list``."""
    return bool(
        image_path
        and os.path.isfile(image_path)
        and image_path in getattr(app, 'm_img_list', ())
    )


def write_auto_labels(app, image_path, qimage, detections, threshold):
    """Persist filtered detections for one unlabeled image.

    Returns ``'labeled'``, ``'skipped'``, or ``'empty'``. Never overwrites an
    existing annotation file or COCO image entry.
    """
    if not _image_still_present(app, image_path):
        return 'skipped'

    label_format = app.label_file_format
    observed = None
    if label_format == LabelFileFormat.COCO:
        coco_target = app.coco_dataset_target(image_path)
        if coco_target is None:
            raise ValueError('No COCO dataset target available.')
        # Observe the dataset version BEFORE checking whether an entry exists so
        # any entry added concurrently fails check_observation at commit time.
        observed = app.batch_observe_annotation_target(coco_target)

    target, existing_reason = app.batch_annotation_target(image_path)
    if existing_reason:
        return 'skipped'

    if label_format == LabelFileFormat.COCO and target != coco_target:
        raise ValueError('COCO dataset target changed during auto-label check.')
    line_color = app.line_color.getRgb() if getattr(app, 'line_color', None) is not None else (0, 255, 0, 128)
    fill_color = app.fill_color.getRgb() if getattr(app, 'fill_color', None) is not None else (255, 0, 0, 128)
    shapes = detections_to_label_shapes(
        detections,
        threshold,
        qimage.width(),
        qimage.height(),
        label_format,
        line_color,
        fill_color,
    )
    if not shapes:
        return 'empty'

    # Prepare class list without mutating app.label_hist until the write succeeds.
    class_list = list(getattr(app, 'label_hist', ()))
    new_labels = []
    for shape in shapes:
        lbl = shape['label']
        if lbl not in class_list:
            class_list.append(lbl)
            new_labels.append(lbl)

    label_file = LabelFile()
    label_file.verified = False
    colors = (line_color, fill_color)

    target_dir = os.path.dirname(target)
    if target_dir:
        os.makedirs(target_dir, exist_ok=True)

    if label_format == LabelFileFormat.YOLO:
        def _check_yolo_commit():
            if not _image_still_present(app, image_path):
                raise _LateAnnotationAppeared('image moved or deleted')
            if hasattr(app, '_annotation_scan_cache'):
                app._annotation_scan_cache = None
            _late_target, late_existing = app.batch_annotation_target(image_path)
            if late_existing:
                raise _LateAnnotationAppeared(late_existing)

        context = app.yolo_dataset_classes_context(image_path, target)
        try:
            label_file.save_yolo_format(
                target,
                shapes,
                image_path,
                qimage,
                class_list,
                *colors,
                before_publish=_check_yolo_commit,
                no_overwrite_target=True,
                **context,
            )
        except (_LateAnnotationAppeared, FileExistsError):
            return 'skipped'
    elif label_format in (
        LabelFileFormat.PASCAL_VOC,
        LabelFileFormat.CREATE_ML,
    ):
        ext = os.path.splitext(target)[1]
        staging_path = os.path.join(target_dir or '.', '.labelimg-autolabel-%s%s' % (uuid.uuid4().hex, ext))
        try:
            if label_format == LabelFileFormat.PASCAL_VOC:
                label_file.save_pascal_voc_format(staging_path, shapes, image_path, qimage, *colors)
            else:
                label_file.save_create_ml_format(staging_path, shapes, image_path, qimage, class_list, *colors)
            # Invalidate scan cache and re-check across all formats right before
            # atomic publish so a competing annotation created during staging skips cleanly.
            if not _image_still_present(app, image_path):
                return 'skipped'
            if hasattr(app, '_annotation_scan_cache'):
                app._annotation_scan_cache = None
            _late_target, late_existing = app.batch_annotation_target(image_path)
            if late_existing:
                return 'skipped'
            if not _publish_no_overwrite(staging_path, target):
                return 'skipped'
        finally:
            try:
                os.unlink(staging_path)
            except OSError:
                pass
    elif label_format == LabelFileFormat.COCO:
        def _check_coco_commit():
            if not _image_still_present(app, image_path):
                raise _LateAnnotationAppeared('image moved or deleted')
            if hasattr(app, '_annotation_scan_cache'):
                app._annotation_scan_cache = None
            _late_target, late_existing = app.batch_annotation_target(image_path)
            if late_existing:
                raise _LateAnnotationAppeared(late_existing)
            # Revalidate the observed dataset version LAST, immediately before commit.
            app.batch_require_annotation_current(target, observed)

        request = COCOSaveRequest(
            entry=None,
            bound=False,
            crowd_ordinals=(),
            check_observation=_check_coco_commit,
            destination_exists=(observed.version is not None),
            scan_images=tuple(app.m_img_list),
        )
        try:
            label_file.save_coco_format(target, shapes, image_path, qimage, class_list, *colors, request=request)
        except _LateAnnotationAppeared:
            return 'skipped'
    else:
        raise ValueError('Unsupported label file format: %s' % label_format)

    for lbl in new_labels:
        app.register_new_label(lbl)
    if hasattr(app, '_annotation_scan_cache'):
        app._annotation_scan_cache = None
    return 'labeled'
