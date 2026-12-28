#!/usr/bin/env python
# -*- coding: utf8 -*-
"""MobileSAM interactive segmentation backend (ONNX Runtime).

Both ``onnxruntime`` and ``numpy`` are imported lazily inside ``__init__`` so
importing this module never breaks the base ``pyqt5 + lxml`` installation.
Missing optional dependencies raise ``MissingDependency``, which the registry
turns into ``None`` ("AI disabled").
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .backend import MissingDependency, ModelBackend
from .mask_utils import mask_to_polygon
from .types import Mask, Point, SegPrompt

__all__ = [
    'MobileSamBackend',
    'INPUT_SIZE',
    'ENCODER_INPUT_NAME',
    'ENCODER_OUTPUT_NAME',
    'DECODER_INPUT_NAMES',
    'DECODER_OUTPUT_NAMES',
    'IMAGENET_MEAN',
    'IMAGENET_STD',
    'DEFAULT_PROVIDERS',
    '_sam_resize_geometry',
    '_discover_decoder_path',
]

logger = logging.getLogger(__name__)

INPUT_SIZE = 1024
ENCODER_INPUT_NAME = 'image'
ENCODER_OUTPUT_NAME = 'image_embeddings'
DECODER_INPUT_NAMES = (
    'image_embeddings',
    'point_coords',
    'point_labels',
    'mask_input',
    'has_mask_input',
    'orig_im_size',
)
DECODER_OUTPUT_NAMES = (
    'masks',
    'iou_predictions',
    'low_res_masks',
)
IMAGENET_MEAN = (123.675, 116.28, 103.53)
IMAGENET_STD = (58.395, 57.12, 50.375)
DEFAULT_PROVIDERS = ('CPUExecutionProvider',)


def _sam_resize_geometry(orig_w: int,
                         orig_h: int,
                         target_length: int = INPUT_SIZE) -> Tuple[int, int, float, float]:
    """Compute MobileSAM ``ResizeLongestSide`` geometry (single source of truth).

    Returns ``(new_w, new_h, scale_x, scale_y)`` where ``scale_x``/``scale_y``
    use the rounded integer resize dimensions so forward image resizing and
    prompt-coordinate scaling always match.
    """
    if isinstance(orig_w, bool) or isinstance(orig_h, bool):
        raise ValueError('Image dimensions must be positive integers, got %rx%r' % (orig_w, orig_h))
    orig_w_i = int(orig_w)
    orig_h_i = int(orig_h)
    if orig_w_i < 1 or orig_h_i < 1:
        raise ValueError('Image dimensions must be >= 1, got %dx%d' % (orig_w_i, orig_h_i))
    scale = target_length / float(max(orig_w_i, orig_h_i))
    new_w = int(orig_w_i * scale + 0.5)
    new_h = int(orig_h_i * scale + 0.5)
    if new_w < 1 or new_h < 1:
        raise ValueError(
            'Image dimensions %dx%d collapse short side to 0 at input_size=%d'
            % (orig_w_i, orig_h_i, target_length)
        )
    return new_w, new_h, new_w / float(orig_w_i), new_h / float(orig_h_i)


def _discover_decoder_path(encoder_path: str) -> str:
    """Resolve an unambiguous sibling decoder ``.onnx`` path next to encoder."""
    abs_encoder = os.path.abspath(encoder_path)
    norm_encoder = os.path.normcase(abs_encoder)
    parent = os.path.dirname(abs_encoder)
    stem, _ext = os.path.splitext(os.path.basename(abs_encoder))
    lower_stem = stem.lower()
    if lower_stem.endswith('_encoder') or lower_stem.endswith('-encoder'):
        base = stem[:-8]
    else:
        base = stem

    exact = os.path.join(parent, base + '_decoder.onnx')
    if os.path.isfile(exact) and os.path.normcase(os.path.abspath(exact)) != norm_encoder:
        return exact

    if not os.path.isdir(parent):
        raise ValueError('Decoder ONNX model not found next to encoder: %s' % encoder_path)

    matches: List[str] = []
    for entry in sorted(os.listdir(parent)):
        if not entry.lower().endswith('.onnx') or 'decoder' not in entry.lower():
            continue
        candidate = os.path.join(parent, entry)
        if not os.path.isfile(candidate):
            continue
        if os.path.normcase(os.path.abspath(candidate)) == norm_encoder:
            continue
        matches.append(candidate)

    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise ValueError(
            'Decoder ONNX model not found next to encoder %s; specify decoder_model_path explicitly.'
            % encoder_path
        )
    raise ValueError(
        'Multiple ambiguous decoder ONNX files found next to encoder %s (%s); '
        'specify decoder_model_path explicitly.'
        % (encoder_path, ', '.join(os.path.basename(m) for m in matches))
    )


def _is_dyn(dim: Any) -> bool:
    return dim is None or isinstance(dim, str)


def _is_batch_1_or_dyn(dim: Any) -> bool:
    return _is_dyn(dim) or (type(dim) is int and dim == 1)


def _is_static_int(dim: Any, expected: int) -> bool:
    return type(dim) is int and dim == expected


def _is_pos_int_or_dyn(dim: Any) -> bool:
    return _is_dyn(dim) or (type(dim) is int and dim >= 1)


def _check_tensor_meta(kind: str, meta: Any, expected_type: str, rank: int) -> Tuple[Any, ...]:
    t = getattr(meta, 'type', None)
    if t != expected_type:
        raise ValueError(
            'MobileSAM %s %r must have dtype %s, got %r'
            % (kind, getattr(meta, 'name', '?'), expected_type, t)
        )
    shape = getattr(meta, 'shape', None)
    if shape is None or len(shape) != rank:
        raise ValueError(
            'MobileSAM %s %r must have rank %d, got shape %r'
            % (kind, getattr(meta, 'name', '?'), rank, shape)
        )
    return tuple(shape)


def _validate_encoder_session(session: Any) -> None:
    inputs = list(session.get_inputs())
    outputs = list(session.get_outputs())
    if len(inputs) != 1 or inputs[0].name != ENCODER_INPUT_NAME:
        raise ValueError(
            'MobileSAM encoder must have exactly one input %r, got %r'
            % (ENCODER_INPUT_NAME, [i.name for i in inputs])
        )
    in_shape = _check_tensor_meta('encoder input', inputs[0], 'tensor(float)', 4)
    if not (
        _is_batch_1_or_dyn(in_shape[0])
        and _is_static_int(in_shape[1], 3)
        and _is_static_int(in_shape[2], INPUT_SIZE)
        and _is_static_int(in_shape[3], INPUT_SIZE)
    ):
        raise ValueError(
            'MobileSAM encoder input %r must have shape (1|dyn, 3, 1024, 1024), got %r'
            % (ENCODER_INPUT_NAME, in_shape)
        )

    if len(outputs) != 1 or outputs[0].name != ENCODER_OUTPUT_NAME:
        raise ValueError(
            'MobileSAM encoder must have exactly one output %r, got %r'
            % (ENCODER_OUTPUT_NAME, [o.name for o in outputs])
        )
    out_shape = _check_tensor_meta('encoder output', outputs[0], 'tensor(float)', 4)
    if not (
        _is_batch_1_or_dyn(out_shape[0])
        and _is_static_int(out_shape[1], 256)
        and _is_static_int(out_shape[2], 64)
        and _is_static_int(out_shape[3], 64)
    ):
        raise ValueError(
            'MobileSAM encoder output %r must have shape (1|dyn, 256, 64, 64), got %r'
            % (ENCODER_OUTPUT_NAME, out_shape)
        )


def _validate_decoder_session(session: Any) -> str:
    inputs = list(session.get_inputs())
    in_map: Dict[str, Any] = {i.name: i for i in inputs}
    if len(inputs) != len(DECODER_INPUT_NAMES) or set(in_map) != set(DECODER_INPUT_NAMES):
        raise ValueError(
            'MobileSAM decoder must have exact inputs %r, got %r'
            % (list(DECODER_INPUT_NAMES), [i.name for i in inputs])
        )

    emb_shape = _check_tensor_meta('decoder input', in_map['image_embeddings'], 'tensor(float)', 4)
    if not (
        _is_batch_1_or_dyn(emb_shape[0])
        and _is_static_int(emb_shape[1], 256)
        and _is_static_int(emb_shape[2], 64)
        and _is_static_int(emb_shape[3], 64)
    ):
        raise ValueError(
            "MobileSAM decoder input 'image_embeddings' must have shape (1|dyn, 256, 64, 64), got %r"
            % (emb_shape,)
        )

    pc_shape = _check_tensor_meta('decoder input', in_map['point_coords'], 'tensor(float)', 3)
    if not (_is_batch_1_or_dyn(pc_shape[0]) and _is_dyn(pc_shape[1]) and _is_static_int(pc_shape[2], 2)):
        raise ValueError(
            "MobileSAM decoder input 'point_coords' must have shape (1|dyn, dyn, 2), got %r"
            % (pc_shape,)
        )

    pl_shape = _check_tensor_meta('decoder input', in_map['point_labels'], 'tensor(float)', 2)
    if not (_is_batch_1_or_dyn(pl_shape[0]) and _is_dyn(pl_shape[1])):
        raise ValueError(
            "MobileSAM decoder input 'point_labels' must have shape (1|dyn, dyn), got %r"
            % (pl_shape,)
        )

    mi_shape = _check_tensor_meta('decoder input', in_map['mask_input'], 'tensor(float)', 4)
    if not (
        _is_batch_1_or_dyn(mi_shape[0])
        and _is_static_int(mi_shape[1], 1)
        and _is_static_int(mi_shape[2], 256)
        and _is_static_int(mi_shape[3], 256)
    ):
        raise ValueError(
            "MobileSAM decoder input 'mask_input' must have shape (1|dyn, 1, 256, 256), got %r"
            % (mi_shape,)
        )

    hm_shape = _check_tensor_meta('decoder input', in_map['has_mask_input'], 'tensor(float)', 1)
    if not _is_batch_1_or_dyn(hm_shape[0]):
        raise ValueError(
            "MobileSAM decoder input 'has_mask_input' must have shape (1|dyn,), got %r"
            % (hm_shape,)
        )

    os_shape = _check_tensor_meta('decoder input', in_map['orig_im_size'], 'tensor(float)', 1)
    if not _is_static_int(os_shape[0], 2):
        raise ValueError(
            "MobileSAM decoder input 'orig_im_size' must have shape (2,), got %r"
            % (os_shape,)
        )

    outputs = list(session.get_outputs())
    out_map: Dict[str, Any] = {o.name: o for o in outputs}
    if 'iou_predictions' not in out_map:
        raise ValueError("MobileSAM decoder missing required output 'iou_predictions'")
    iou_shape = _check_tensor_meta('decoder output', out_map['iou_predictions'], 'tensor(float)', 2)
    iou_k = iou_shape[1]
    if not (_is_batch_1_or_dyn(iou_shape[0]) and _is_pos_int_or_dyn(iou_k)):
        raise ValueError(
            "MobileSAM decoder output 'iou_predictions' must have shape (1|dyn, K>=1|dyn), got %r"
            % (iou_shape,)
        )

    has_masks = 'masks' in out_map
    has_low_res = 'low_res_masks' in out_map
    if not (has_masks or has_low_res):
        raise ValueError(
            "MobileSAM decoder must expose at least one of 'masks' or 'low_res_masks'"
        )

    static_ks = []
    if type(iou_k) is int:
        static_ks.append(iou_k)

    if has_masks:
        m_shape = _check_tensor_meta('decoder output', out_map['masks'], 'tensor(float)', 4)
        mk = m_shape[1]
        if not (
            _is_batch_1_or_dyn(m_shape[0])
            and _is_pos_int_or_dyn(mk)
            and _is_dyn(m_shape[2])
            and _is_dyn(m_shape[3])
        ):
            raise ValueError(
                "MobileSAM decoder output 'masks' must have shape (1|dyn, K>=1|dyn, dyn, dyn), got %r"
                % (m_shape,)
            )
        if type(mk) is int:
            static_ks.append(mk)

    if has_low_res:
        lr_shape = _check_tensor_meta('decoder output', out_map['low_res_masks'], 'tensor(float)', 4)
        lrk = lr_shape[1]
        if not (
            _is_batch_1_or_dyn(lr_shape[0])
            and _is_pos_int_or_dyn(lrk)
            and (_is_static_int(lr_shape[2], 256) or _is_dyn(lr_shape[2]))
            and (_is_static_int(lr_shape[3], 256) or _is_dyn(lr_shape[3]))
        ):
            raise ValueError(
                "MobileSAM decoder output 'low_res_masks' must have shape (1|dyn, K>=1|dyn, 256|dyn, 256|dyn), got %r"
                % (lr_shape,)
            )
        if type(lrk) is int:
            static_ks.append(lrk)

    if len(set(static_ks)) > 1:
        raise ValueError(
            'MobileSAM decoder outputs have incompatible static mask counts: %r'
            % (static_ks,)
        )

    return 'masks' if has_masks else 'low_res_masks'


def _bilinear_axis_params(in_size: int, out_size: int, np):
    src = (np.arange(out_size, dtype=np.float32) + 0.5) * (float(in_size) / float(out_size)) - 0.5
    src = np.clip(src, 0.0, float(in_size - 1))
    lo = np.floor(src).astype(np.int64)
    hi = np.minimum(lo + 1, in_size - 1)
    weight = (src - lo.astype(np.float32)).astype(np.float32)
    return lo, hi, weight


def _bilinear_resize_rgb(img_hwc, out_h: int, out_w: int, np):
    in_h, in_w, _c = img_hwc.shape
    if in_h == out_h and in_w == out_w:
        return img_hwc.astype(np.float32, copy=False)
    y0, y1, wy = _bilinear_axis_params(in_h, out_h, np)
    x0, x1, wx = _bilinear_axis_params(in_w, out_w, np)
    wy = wy[:, None, None]
    wx = wx[None, :, None]
    src = img_hwc.astype(np.float32, copy=False)
    top = src[y0][:, x0] * (1.0 - wx) + src[y0][:, x1] * wx
    bot = src[y1][:, x0] * (1.0 - wx) + src[y1][:, x1] * wx
    return top * (1.0 - wy) + bot * wy


def _bilinear_resize_2d(arr_hw, out_h: int, out_w: int, np):
    in_h, in_w = arr_hw.shape
    if in_h == out_h and in_w == out_w:
        return arr_hw.astype(np.float32, copy=False)
    y0, y1, wy = _bilinear_axis_params(in_h, out_h, np)
    x0, x1, wx = _bilinear_axis_params(in_w, out_w, np)
    wy = wy[:, None]
    wx = wx[None, :]
    src = arr_hw.astype(np.float32, copy=False)
    top = src[y0][:, x0] * (1.0 - wx) + src[y0][:, x1] * wx
    bot = src[y1][:, x0] * (1.0 - wx) + src[y1][:, x1] * wx
    return top * (1.0 - wy) + bot * wy


class MobileSamBackend(ModelBackend):
    """Prompt-based interactive segmentation backend using MobileSAM ONNX models."""

    name = 'mobile_sam'
    supports_detection = False
    supports_segmentation = True

    def __init__(self,
                 model_path: Optional[str] = None,
                 decoder_model_path: Optional[str] = None,
                 providers: Optional[Sequence[str]] = None,
                 input_size: int = INPUT_SIZE,
                 mask_threshold: float = 0.0,
                 simplify_epsilon: float = 2.0,
                 max_polygon_points: int = 256,
                 *,
                 _encoder_session: Any = None,
                 _decoder_session: Any = None) -> None:
        if isinstance(input_size, bool) or input_size != INPUT_SIZE:
            raise ValueError('MobileSamBackend requires input_size=1024')
        if (isinstance(max_polygon_points, bool)
                or not isinstance(max_polygon_points, int)
                or max_polygon_points < 3):
            raise ValueError('max_polygon_points must be an integer >= 3')

        try:
            import numpy as np
        except ImportError as exc:
            raise MissingDependency('numpy is required for MobileSamBackend') from exc
        self._np = np

        need_ort = _encoder_session is None or _decoder_session is None
        ort = None
        if need_ort:
            try:
                import onnxruntime as ort_mod
            except ImportError as exc:
                raise MissingDependency('onnxruntime is required for MobileSamBackend') from exc
            ort = ort_mod

        self.model_path = model_path
        self.decoder_model_path = decoder_model_path
        self.providers = list(providers) if providers is not None else list(DEFAULT_PROVIDERS)
        self.input_size = INPUT_SIZE
        self.mask_threshold = float(mask_threshold)
        self.simplify_epsilon = float(simplify_epsilon)
        self.max_polygon_points = int(max_polygon_points)

        created_encoder = False
        created_decoder = False
        enc_session = _encoder_session
        dec_session = _decoder_session
        try:
            if enc_session is None:
                if not model_path or not os.path.isfile(model_path):
                    raise ValueError('MobileSAM encoder model file not found: %r' % (model_path,))
                enc_session = ort.InferenceSession(model_path, providers=self.providers)
                created_encoder = True
            if dec_session is None:
                resolved_dec = decoder_model_path
                if not resolved_dec:
                    if not model_path:
                        raise ValueError('MobileSAM decoder_model_path is required.')
                    resolved_dec = _discover_decoder_path(model_path)
                if not os.path.isfile(resolved_dec):
                    raise ValueError('MobileSAM decoder model file not found: %r' % (resolved_dec,))
                self.decoder_model_path = resolved_dec
                dec_session = ort.InferenceSession(resolved_dec, providers=self.providers)
                created_decoder = True

            _validate_encoder_session(enc_session)
            mask_output_name = _validate_decoder_session(dec_session)
        except Exception:
            if created_encoder:
                enc_session = None
            if created_decoder:
                dec_session = None
            raise

        self._encoder_session = enc_session
        self._decoder_session = dec_session
        self._mask_output_name = mask_output_name

    def _as_rgb_array(self, image: Any):
        np = self._np
        if hasattr(image, 'data') and hasattr(image, 'shape') and not isinstance(image, np.ndarray):
            h, w, c = image.shape
            arr = np.frombuffer(image.data, dtype=np.uint8).reshape(h, w, c)
        else:
            arr = np.asarray(image)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError('Expected HxWx3 RGB image, got shape %r' % (tuple(arr.shape),))
        return arr

    def _preprocess_image(self, rgb_hwc, new_w: int, new_h: int):
        np = self._np
        resized = _bilinear_resize_rgb(rgb_hwc, new_h, new_w, np)
        mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
        std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
        normalized = (resized - mean) / std
        canvas = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), dtype=np.float32)
        canvas[:new_h, :new_w, :] = normalized
        return np.ascontiguousarray(canvas.transpose(2, 0, 1)[None, ...], dtype=np.float32)

    def embed(self, image: Any) -> Dict[str, Any]:
        if self._encoder_session is None:
            raise RuntimeError('MobileSamBackend encoder session is closed.')
        rgb = self._as_rgb_array(image)
        orig_h, orig_w = int(rgb.shape[0]), int(rgb.shape[1])
        new_w, new_h, scale_x, scale_y = _sam_resize_geometry(orig_w, orig_h, self.input_size)
        tensor = self._preprocess_image(rgb, new_w, new_h)
        outputs = self._encoder_session.run([ENCODER_OUTPUT_NAME], {ENCODER_INPUT_NAME: tensor})
        emb = self._np.asarray(outputs[0], dtype=self._np.float32)
        return {
            'image_embeddings': emb,
            'orig_size': (orig_h, orig_w),
            'new_size': (new_h, new_w),
            'scale_xy': (scale_x, scale_y),
        }

    def segment(self, image: Any, prompts: SegPrompt, embedding: Any = None) -> Mask:
        if self._decoder_session is None:
            raise RuntimeError('MobileSamBackend decoder session is closed.')
        if prompts is None or (not prompts.points and prompts.box is None):
            raise ValueError('MobileSamBackend.segment requires at least one point or a box prompt.')

        np = self._np
        rgb = self._as_rgb_array(image)
        orig_h, orig_w = int(rgb.shape[0]), int(rgb.shape[1])
        _sam_resize_geometry(orig_w, orig_h, self.input_size)

        if embedding is None or embedding.get('orig_size') != (orig_h, orig_w):
            embedding = self.embed(rgb)

        emb = np.asarray(embedding['image_embeddings'], dtype=np.float32)
        new_h, new_w = embedding['new_size']
        scale_x, scale_y = embedding['scale_xy']

        coords: List[List[float]] = []
        labels: List[float] = []
        for x, y, lbl in prompts.points:
            coords.append([float(x) * scale_x, float(y) * scale_y])
            labels.append(1.0 if lbl else 0.0)
        if prompts.box is not None:
            x1, y1, x2, y2 = prompts.box
            coords.append([float(x1) * scale_x, float(y1) * scale_y])
            labels.append(2.0)
            coords.append([float(x2) * scale_x, float(y2) * scale_y])
            labels.append(3.0)
        else:
            coords.append([0.0, 0.0])
            labels.append(-1.0)

        feeds = {
            'image_embeddings': emb,
            'point_coords': np.array([coords], dtype=np.float32),
            'point_labels': np.array([labels], dtype=np.float32),
            'mask_input': np.zeros((1, 1, 256, 256), dtype=np.float32),
            'has_mask_input': np.zeros((1,), dtype=np.float32),
            'orig_im_size': np.array([float(orig_h), float(orig_w)], dtype=np.float32),
        }

        masks_raw, iou_raw = self._decoder_session.run(
            [self._mask_output_name, 'iou_predictions'],
            feeds,
        )
        masks_out = np.asarray(masks_raw, dtype=np.float32)
        iou_out = np.asarray(iou_raw, dtype=np.float32)

        if iou_out.ndim != 2 or iou_out.shape[0] != 1 or iou_out.shape[1] < 1:
            raise ValueError('Invalid iou_predictions shape: %r' % (tuple(iou_out.shape),))
        if (masks_out.ndim != 4
                or masks_out.shape[0] != 1
                or masks_out.shape[1] != iou_out.shape[1]):
            raise ValueError(
                'Decoder mask output %r shape %r incompatible with iou_predictions %r'
                % (self._mask_output_name, tuple(masks_out.shape), tuple(iou_out.shape))
            )

        best_idx = int(np.argmax(iou_out[0]))
        best_iou = float(iou_out[0, best_idx])

        if self._mask_output_name == 'masks':
            if masks_out.shape[2:] != (orig_h, orig_w):
                raise ValueError(
                    "Decoder output 'masks' returned spatial shape %r, expected (%d, %d)"
                    % (tuple(masks_out.shape[2:]), orig_h, orig_w)
                )
            mask_2d = masks_out[0, best_idx]
        else:
            if masks_out.shape[2:] != (256, 256):
                raise ValueError(
                    "Decoder output 'low_res_masks' returned spatial shape %r, expected (256, 256)"
                    % (tuple(masks_out.shape[2:]),)
                )
            upsampled = _bilinear_resize_2d(masks_out[0, best_idx], INPUT_SIZE, INPUT_SIZE, np)
            cropped = upsampled[:new_h, :new_w]
            mask_2d = _bilinear_resize_2d(cropped, orig_h, orig_w, np)

        raw_poly = mask_to_polygon(
            mask_2d,
            threshold=self.mask_threshold,
            simplify_epsilon=self.simplify_epsilon,
            max_points=self.max_polygon_points,
        )
        fw, fh = float(orig_w), float(orig_h)
        poly: List[Point] = [
            (min(fw, max(0.0, float(x))), min(fh, max(0.0, float(y))))
            for x, y in raw_poly
        ]
        score = float(np.clip(best_iou, 0.0, 1.0))
        return Mask(polygon=poly, score=score)

    def predict(self, image: Any):
        raise NotImplementedError('MobileSamBackend supports segmentation only.')

    def close(self) -> None:
        self._encoder_session = None
        self._decoder_session = None
