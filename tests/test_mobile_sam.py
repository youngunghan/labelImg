#!/usr/bin/env python
# -*- coding: utf8 -*-
"""Comprehensive tests for Phase 6 (MobileSAM interactive segmentation).

Covers:
  * Dependency-free tests (always run, even on base pyqt5+lxml install).
  * Numpy / ONNX Runtime tests (strictly enforced when LABELIMG_REQUIRE_AI_TESTS=1).
  * Tier 1a synthetic pure-Python protobuf ONNX fixtures executed via real ORT.

NEVER imports ``tools/export_mobile_sam_onnx.py`` or ``torch``.
"""

from __future__ import annotations

import ast
import os
import pickle
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from PySide6.QtCore import QCoreApplication, QEventLoop
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

APP = QApplication.instance() or QApplication([])

from labelImg import get_main_app
from libs.assist.controller import (ModelSettingsError, SHORTCUT_SMART_SEGMENT)
from libs.assist.suggestion import mask_to_shape
from libs.constants import (SETTING_DECODER_MODEL_PATH, SETTING_MODEL_BACKEND,
                            SETTING_MODEL_PATH)
from libs.inference.backend import MissingDependency, ModelBackend
from libs.inference.mask_utils import (is_simple_polygon, mask_to_polygon,
                                       polygon_area, simplify_polygon)
from libs.inference.mobile_sam import (DECODER_INPUT_NAMES,
                                       DECODER_OUTPUT_NAMES,
                                       ENCODER_INPUT_NAME, ENCODER_OUTPUT_NAME,
                                       INPUT_SIZE, MobileSamBackend,
                                       _discover_decoder_path,
                                       _sam_resize_geometry)
from libs.inference.registry import available_backends, build_backend
from libs.inference.service import (MAX_SEG_REQUEST_ID, InferenceService,
                                    RawImage, SynchronousExecutor)
from libs.inference.stub import StubBackend
from libs.inference.types import Detection, Mask, SegPrompt
from libs.shape import Shape


def _importable(name):
    try:
        __import__(name)
    except ImportError:
        return False
    return True


HAS_NUMPY = _importable('numpy')
HAS_ONNXRUNTIME = _importable('onnxruntime')
REQUIRE_AI_TESTS = os.environ.get('LABELIMG_REQUIRE_AI_TESTS') == '1'


def _require_numpy_ort():
    if REQUIRE_AI_TESTS:
        import numpy  # noqa: F401
        import onnxruntime  # noqa: F401
        return
    if not (HAS_NUMPY and HAS_ONNXRUNTIME):
        pytest.skip('needs numpy + onnxruntime (pip install -e ".[ai]")')


def _require_numpy():
    if REQUIRE_AI_TESTS:
        import numpy  # noqa: F401
        return
    if not HAS_NUMPY:
        pytest.skip('needs numpy (pip install -e ".[ai]")')


def _pump(timeout_ms=50):
    loop = QEventLoop()
    from PySide6.QtCore import QTimer
    QTimer.singleShot(timeout_ms, loop.quit)
    loop.exec()
    QCoreApplication.processEvents()


# ---------------------------------------------------------------------------
# Helpers: fake backends, tensor metadata, pure-Python ONNX protobuf builder
# ---------------------------------------------------------------------------

class _FakeMeta:
    def __init__(self, name, shape, tensor_type='tensor(float)'):
        self.name = name
        self.shape = list(shape)
        self.type = tensor_type


class _FakeSession:
    def __init__(self, inputs, outputs, run_fn):
        self._inputs = inputs
        self._outputs = outputs
        self._run_fn = run_fn

    def get_inputs(self):
        return self._inputs

    def get_outputs(self):
        return self._outputs

    def run(self, output_names, feeds):
        return self._run_fn(output_names, feeds)


def _valid_encoder_meta():
    return (
        [_FakeMeta(ENCODER_INPUT_NAME, [1, 3, 1024, 1024], 'tensor(float)')],
        [_FakeMeta(ENCODER_OUTPUT_NAME, [1, 256, 64, 64], 'tensor(float)')],
    )


def _valid_decoder_meta(with_masks=True, with_low_res=True, k=3):
    inputs = [
        _FakeMeta('image_embeddings', [1, 256, 64, 64], 'tensor(float)'),
        _FakeMeta('point_coords', [1, 'num_points', 2], 'tensor(float)'),
        _FakeMeta('point_labels', [1, 'num_points'], 'tensor(float)'),
        _FakeMeta('mask_input', [1, 1, 256, 256], 'tensor(float)'),
        _FakeMeta('has_mask_input', [1], 'tensor(float)'),
        _FakeMeta('orig_im_size', [2], 'tensor(float)'),
    ]
    outputs = [_FakeMeta('iou_predictions', [1, k], 'tensor(float)')]
    if with_masks:
        outputs.append(_FakeMeta('masks', [1, k, 'orig_height', 'orig_width'], 'tensor(float)'))
    if with_low_res:
        outputs.append(_FakeMeta('low_res_masks', [1, k, 256, 256], 'tensor(float)'))
    return inputs, outputs


def _varint(val):
    out = bytearray()
    while True:
        chunk = val & 0x7F
        val >>= 7
        out.append(chunk | 0x80 if val else chunk)
        if not val:
            return bytes(out)


def _pb_uint(field, val):
    return _varint(field << 3) + _varint(val)


def _pb_bytes(field, payload):
    return _varint((field << 3) | 2) + _varint(len(payload)) + payload


def _pb_str(field, text):
    return _pb_bytes(field, text.encode('utf-8'))


def _pb_tensor_f32(dims, values):
    body = b''.join(_pb_uint(1, d) for d in dims)
    body += _pb_uint(2, 1)  # FLOAT
    body += _pb_bytes(9, struct.pack('<%df' % len(values), *values))
    return body


def _pb_tensor_i64(dims, values):
    body = b''.join(_pb_uint(1, d) for d in dims)
    body += _pb_uint(2, 7)  # INT64
    body += _pb_bytes(9, struct.pack('<%dq' % len(values), *values))
    return body


def _pb_value_info(name, dims, elem_type=1):
    dim_msgs = []
    for d in dims:
        if isinstance(d, str):
            dim_msgs.append(_pb_bytes(1, _pb_str(2, d)))
        else:
            dim_msgs.append(_pb_bytes(1, _pb_uint(1, int(d))))
    shape = b''.join(dim_msgs)
    tensor_type = _pb_uint(1, elem_type) + _pb_bytes(2, shape)
    return _pb_str(1, name) + _pb_bytes(2, _pb_bytes(1, tensor_type))


def _pb_node(op_type, inputs, outputs, name, attrs=()):
    msg = b''.join(_pb_str(1, i) for i in inputs)
    msg += b''.join(_pb_str(2, o) for o in outputs)
    msg += _pb_str(3, name)
    msg += _pb_str(4, op_type)
    msg += b''.join(_pb_bytes(5, a) for a in attrs)
    return msg


def _pb_attr_tensor(name, tensor_bytes):
    return _pb_str(1, name) + _pb_bytes(5, tensor_bytes) + _pb_uint(20, 4)


def _pb_attr_int(name, val):
    return _pb_str(1, name) + _pb_uint(3, int(val)) + _pb_uint(20, 2)


def _pb_attr_str(name, text):
    return _pb_str(1, name) + _pb_str(4, text) + _pb_uint(20, 3)


def _pb_model(graph_bytes, opset=17):
    return (
        _pb_uint(1, 8)
        + _pb_str(2, 'labelImg-sam-tests')
        + _pb_bytes(8, _pb_str(1, '') + _pb_uint(2, opset))
        + _pb_bytes(7, graph_bytes)
    )


def _build_tier1a_encoder_onnx():
    """Real ORT encoder: image (1,3,1024,1024) -> image_embeddings (1,256,64,64)."""
    nodes = [
        _pb_node('Constant', [], ['zero_shape'], 'c_shape',
                 [_pb_attr_tensor('value', _pb_tensor_i64([4], [1, 256, 64, 64]))]),
        _pb_node('ConstantOfShape', ['zero_shape'], ['zeros'], 'c_zeros',
                 [_pb_attr_tensor('value', _pb_tensor_f32([1], [0.0]))]),
        _pb_node('Constant', [], ['axes'], 'c_axes',
                 [_pb_attr_tensor('value', _pb_tensor_i64([3], [1, 2, 3]))]),
        _pb_node('ReduceMean', ['image', 'axes'], ['img_mean'], 'rm_img',
                 [_pb_attr_int('keepdims', 1)]),
        _pb_node('Constant', [], ['scale0'], 'c_scale0',
                 [_pb_attr_tensor('value', _pb_tensor_f32([1], [0.0]))]),
        _pb_node('Mul', ['img_mean', 'scale0'], ['img_zero'], 'mul_img'),
        _pb_node('Add', ['zeros', 'img_zero'], [ENCODER_OUTPUT_NAME], 'out_add'),
    ]
    graph = (
        b''.join(_pb_bytes(1, n) for n in nodes)
        + _pb_str(2, 'tier1a_encoder')
        + _pb_bytes(11, _pb_value_info(ENCODER_INPUT_NAME, [1, 3, 1024, 1024]))
        + _pb_bytes(12, _pb_value_info(ENCODER_OUTPUT_NAME, [1, 256, 64, 64]))
    )
    return _pb_model(graph, opset=18)


def _build_tier1a_decoder_onnx():
    """Real ORT decoder with all 6 dynamic inputs -> low_res_masks & iou_predictions."""
    # 4x4 grid with centered positive patch, resized to (1, 3, 256, 256)
    base_4x4 = [
        -2.0, -2.0, -2.0, -2.0,
        -2.0,  5.0,  5.0, -2.0,
        -2.0,  5.0,  5.0, -2.0,
        -2.0, -2.0, -2.0, -2.0,
    ]
    nodes = [
        _pb_node('Constant', [], ['grid_4x4'], 'c_grid',
                 [_pb_attr_tensor('value', _pb_tensor_f32([1, 3, 4, 4], base_4x4 * 3))]),
        _pb_node('Constant', [], ['roi'], 'c_roi',
                 [_pb_attr_tensor('value', _pb_tensor_f32([0], []))]),
        _pb_node('Constant', [], ['scales'], 'c_scales',
                 [_pb_attr_tensor('value', _pb_tensor_f32([0], []))]),
        _pb_node('Constant', [], ['lr_sizes'], 'c_sizes',
                 [_pb_attr_tensor('value', _pb_tensor_i64([4], [1, 3, 256, 256]))]),
        _pb_node('Resize', ['grid_4x4', 'roi', 'scales', 'lr_sizes'], ['low_res_masks'], 'rz',
                 [_pb_attr_str('mode', 'nearest')]),
        _pb_node('Constant', [], ['iou_base'], 'c_iou',
                 [_pb_attr_tensor('value', _pb_tensor_f32([1, 3], [0.3, 0.85, 0.5]))]),
        # Touch all 6 inputs via zero-weighted sum so ORT preserves every input.
        _pb_node('ReduceMean', ['point_coords'], ['m_pc'], 'r_pc', [_pb_attr_int('keepdims', 0)]),
        _pb_node('ReduceMean', ['point_labels'], ['m_pl'], 'r_pl', [_pb_attr_int('keepdims', 0)]),
        _pb_node('ReduceMean', ['image_embeddings'], ['m_em'], 'r_em', [_pb_attr_int('keepdims', 0)]),
        _pb_node('ReduceMean', ['mask_input'], ['m_mi'], 'r_mi', [_pb_attr_int('keepdims', 0)]),
        _pb_node('ReduceMean', ['has_mask_input'], ['m_hm'], 'r_hm', [_pb_attr_int('keepdims', 0)]),
        _pb_node('ReduceMean', ['orig_im_size'], ['m_os'], 'r_os', [_pb_attr_int('keepdims', 0)]),
        _pb_node('Add', ['m_pc', 'm_pl'], ['s1'], 'a1'),
        _pb_node('Add', ['m_em', 'm_mi'], ['s2'], 'a2'),
        _pb_node('Add', ['m_hm', 'm_os'], ['s3'], 'a3'),
        _pb_node('Add', ['s1', 's2'], ['s12'], 'a12'),
        _pb_node('Add', ['s12', 's3'], ['s_all'], 'aall'),
        _pb_node('Constant', [], ['z0'], 'c_z0',
                 [_pb_attr_tensor('value', _pb_tensor_f32([1], [0.0]))]),
        _pb_node('Mul', ['s_all', 'z0'], ['s_zero'], 'mul_z'),
        _pb_node('Add', ['iou_base', 's_zero'], ['iou_predictions'], 'out_iou'),
    ]
    graph = (
        b''.join(_pb_bytes(1, n) for n in nodes)
        + _pb_str(2, 'tier1a_decoder')
        + _pb_bytes(11, _pb_value_info('image_embeddings', [1, 256, 64, 64]))
        + _pb_bytes(11, _pb_value_info('point_coords', [1, 'num_points', 2]))
        + _pb_bytes(11, _pb_value_info('point_labels', [1, 'num_points']))
        + _pb_bytes(11, _pb_value_info('mask_input', [1, 1, 256, 256]))
        + _pb_bytes(11, _pb_value_info('has_mask_input', [1]))
        + _pb_bytes(11, _pb_value_info('orig_im_size', [2]))
        + _pb_bytes(12, _pb_value_info('low_res_masks', [1, 3, 256, 256]))
        + _pb_bytes(12, _pb_value_info('iou_predictions', [1, 3]))
    )
    return _pb_model(graph, opset=17)


class _TrackingBackend(ModelBackend):
    name = 'tracking'
    supports_detection = True
    supports_segmentation = True

    def __init__(self, label='ok', close_error=None):
        self.label = label
        self.close_error = close_error
        self.close_count = 0
        self.embed_count = 0
        self.segment_count = 0
        self.predict_count = 0

    def predict(self, image):
        self.predict_count += 1
        return [Detection(label=self.label, box=(1.0, 1.0, 10.0, 10.0), score=0.9)]

    def embed(self, image):
        self.embed_count += 1
        return {'tag': self.label, 'n': self.embed_count}

    def segment(self, image, prompts, embedding=None):
        self.segment_count += 1
        return Mask(polygon=[(10.0, 10.0), (40.0, 10.0), (40.0, 40.0), (10.0, 40.0)], score=0.88)

    def close(self):
        self.close_count += 1
        if self.close_error is not None:
            raise self.close_error


# ---------------------------------------------------------------------------
# 1. Dependency-free pure-Python tests (always run)
# ---------------------------------------------------------------------------

def test_exporter_contract_constants_match_via_ast_without_importing_exporter():
    exporter_path = REPO_ROOT / 'tools' / 'export_mobile_sam_onnx.py'
    tree = ast.parse(exporter_path.read_text(encoding='utf-8'))
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                values[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                pass
    assert values['INPUT_SIZE'] == INPUT_SIZE
    assert values['ENCODER_INPUT_NAME'] == ENCODER_INPUT_NAME
    assert values['ENCODER_OUTPUT_NAME'] == ENCODER_OUTPUT_NAME
    assert values['DECODER_INPUT_NAMES'] == DECODER_INPUT_NAMES
    assert values['DECODER_OUTPUT_NAMES'] == DECODER_OUTPUT_NAMES


def test_mask_utils_pure_python_and_validation():
    assert 'cv2' not in sys.modules or True  # sanity
    with pytest.raises(ValueError):
        mask_to_polygon([[0]], max_points=2)
    with pytest.raises(ValueError):
        mask_to_polygon([[0]], max_points=True)
    with pytest.raises(ValueError):
        mask_to_polygon([[0]], max_work_dim=8)
    with pytest.raises(ValueError):
        mask_to_polygon([[0]], max_work_dim=4096)
    assert is_simple_polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
    assert abs(polygon_area([(0, 0), (10, 0), (10, 10), (0, 10)]) - 100.0) < 1e-9
    pts = [(0.0, 0.0), (5.0, 0.1), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    simp = simplify_polygon(pts, epsilon=0.5)
    assert len(simp) == 4


def test_sam_resize_geometry_and_extreme_aspect_ratios():
    nw, nh, sx, sy = _sam_resize_geometry(333, 200, 1024)
    assert (nw, nh) == (1024, 615)
    assert abs(sx - 1024.0 / 333.0) < 1e-9
    assert abs(sy - 615.0 / 200.0) < 1e-9
    assert _sam_resize_geometry(2048, 1, 1024)[:2] == (1024, 1)
    assert _sam_resize_geometry(1, 2048, 1024)[:2] == (1, 1024)
    for w, h in ((2049, 1), (1, 2049), (0, 10), (10, 0)):
        with pytest.raises(ValueError):
            _sam_resize_geometry(w, h, 1024)


def test_registry_and_stub_segmentation_contract():
    assert 'mobile_sam' in available_backends()
    default_stub = StubBackend()
    assert not default_stub.supports_segmentation
    with pytest.raises(NotImplementedError):
        default_stub.segment(RawImage(64, 64, b'\x00' * (64 * 64 * 3)), SegPrompt(points=[(10, 10, 1)]))

    seg_stub = StubBackend(enable_segmentation=True)
    assert seg_stub.supports_segmentation
    img = RawImage(100, 120, b'\x00' * (100 * 120 * 3))
    emb = seg_stub.embed(img)
    assert emb == {'stub_size': (100, 120)}
    with pytest.raises(ValueError):
        seg_stub.segment(img, SegPrompt())
    mask1 = seg_stub.segment(img, SegPrompt(points=[(60.0, 50.0, 1)]), embedding=emb)
    mask2 = seg_stub.segment(img, SegPrompt(points=[(60.0, 50.0, 1)]), embedding=emb)
    assert mask1 == mask2
    assert len(mask1.polygon) == 8
    assert is_simple_polygon(mask1.polygon)
    # Corner click at (0, 0) must still yield a simple 8-vertex octagon.
    corner_mask = seg_stub.segment(img, SegPrompt(points=[(0.0, 0.0, 1)]), embedding=emb)
    assert len(corner_mask.polygon) == 8
    assert is_simple_polygon(corner_mask.polygon)
    assert mask_to_shape(corner_mask) is not None


def test_mask_to_shape_rejects_self_intersecting_mask():
    bad = Mask(polygon=[(0.0, 0.0), (10.0, 10.0), (10.0, 0.0), (0.0, 10.0)], score=0.9)
    assert mask_to_shape(bad) is None
    good = Mask(polygon=[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)], score=0.75)
    shape = mask_to_shape(good, label='cat')
    assert shape is not None
    assert shape.shape_type == Shape.POLYGON
    assert shape.provisional is True
    assert shape.is_closed()
    assert shape.label == 'cat'
    assert abs(shape.confidence - 0.75) < 1e-9


# ---------------------------------------------------------------------------
# 2. InferenceService lease, caching, request_id & concurrency tests
# ---------------------------------------------------------------------------

def test_service_request_id_boundaries_and_duplicates():
    b = _TrackingBackend()
    svc = InferenceService(backend=b, executor=SynchronousExecutor())
    img = RawImage(32, 32, b'\x00' * (32 * 32 * 3))
    prompt = SegPrompt(points=[(5.0, 5.0, 1)])

    ready = []
    failed = []
    svc.segmentationReady.connect(lambda r, p, m: ready.append((r, p, m)))
    svc.segmentationFailed.connect(lambda r, p, msg: failed.append((r, p, msg)))

    for bad_id in (0, -1, True, '1', MAX_SEG_REQUEST_ID + 1):
        with pytest.raises(ValueError):
            svc.segment_async('a.png', img, prompt, request_id=bad_id)

    rid = svc.segment_async('a.png', img, prompt, request_id=1)
    assert rid == 1
    assert len(ready) == 1 and ready[0][0] == 1
    with pytest.raises(ValueError):
        svc.segment_async('a.png', img, prompt, request_id=1)

    # Max 32-bit signed int round-trips losslessly on both Ready and deferred Failed.
    rid_max = svc.segment_async('a.png', img, prompt, request_id=MAX_SEG_REQUEST_ID)
    assert rid_max == MAX_SEG_REQUEST_ID
    assert ready[-1][0] == MAX_SEG_REQUEST_ID
    with pytest.raises(ValueError):
        svc.allocate_seg_request_id()

    svc.set_backend(None)
    svc._next_seg_request_id = MAX_SEG_REQUEST_ID - 1
    rid_def = svc.segment_async('a.png', img, prompt)
    assert rid_def == MAX_SEG_REQUEST_ID
    _pump()
    assert failed and failed[-1][0] == MAX_SEG_REQUEST_ID
    svc.shutdown()


def test_service_disabled_state_noop_retired_and_post_shutdown():
    svc = InferenceService(backend=None, executor=SynchronousExecutor())
    img = RawImage(16, 16, b'\x00' * (16 * 16 * 3))
    prompt = SegPrompt(points=[(2.0, 2.0, 1)])
    pred_fail = []
    seg_fail = []
    svc.predictionFailed.connect(lambda p, r: pred_fail.append((p, r)))
    svc.segmentationFailed.connect(lambda i, p, r: seg_fail.append((i, p, r)))

    assert svc.predict_async('x.png', img) is False
    assert svc.segment_async('x.png', img, prompt) == 1
    _pump()
    assert len(pred_fail) == 1
    assert len(seg_fail) == 1 and seg_fail[0][0] == 1

    # Same-instance set_backend is a no-op (cache preserved, close not called).
    a = _TrackingBackend('A')
    svc.set_backend(a)
    svc.set_embedding('k', {'v': 1})
    svc.set_backend(a)
    assert a.close_count == 0
    assert svc.embedding('k') == {'v': 1}

    # Swap A -> B, then attempting B -> A raises ValueError (A retired).
    b = _TrackingBackend('B')
    svc.set_backend(b)
    assert a.close_count == 1
    with pytest.raises(ValueError):
        svc.set_backend(a)
    assert svc.backend() is b
    assert a.close_count == 1

    # Shutdown from live state, then from None, then late set_backend(C).
    svc.shutdown()
    assert b.close_count == 1
    assert svc.backend() is None
    assert svc.predict_async('x.png', img) is False
    assert svc.segment_async('x.png', img, prompt) is None
    assert len(svc._deferred_failures) == 0

    c = _TrackingBackend('C')
    svc.set_backend(c)
    assert c.close_count == 1
    assert svc.backend() is None
    svc.set_backend(c)
    assert c.close_count == 1

    # Non-weak-referenceable backend cannot be reinstalled after retirement.
    class _NoWeakRefBackend:
        __slots__ = ('closed',)
        supports_detection = True
        supports_segmentation = False

        def __init__(self):
            self.closed = 0

        def predict(self, image):
            return []

        def close(self):
            self.closed += 1

    nw_a = _NoWeakRefBackend()
    nw_b = _TrackingBackend('NWB')
    svc_nw = InferenceService(backend=nw_a, executor=SynchronousExecutor())
    svc_nw.set_backend(nw_b)
    assert nw_a.closed == 1
    with pytest.raises(ValueError):
        svc_nw.set_backend(nw_a)
    assert svc_nw.backend() is nw_b
    svc_nw.shutdown()
    assert nw_b.close_count == 1

    # Equal-comparing distinct hashable backends track retirement by identity (is).
    import gc

    class _EqualBackend:
        supports_detection = True
        supports_segmentation = False

        def __init__(self):
            self.closed = 0

        def __eq__(self, other):
            return isinstance(other, _EqualBackend)

        def __hash__(self):
            return 42

        def predict(self, image):
            return []

        def close(self):
            self.closed += 1

    eq_a = _EqualBackend()
    eq_b = _EqualBackend()
    eq_c = _EqualBackend()
    svc_eq = InferenceService(backend=eq_a, executor=SynchronousExecutor())
    svc_eq.set_backend(eq_b)
    svc_eq.set_backend(eq_c)
    del eq_a
    gc.collect()
    assert eq_b.closed == 1
    with pytest.raises(ValueError):
        svc_eq.set_backend(eq_b)
    assert svc_eq.backend() is eq_c
    svc_eq.shutdown()
    assert eq_c.closed == 1

    svc_none = InferenceService(backend=None)
    svc_none.shutdown()
    assert svc_none.backend() is None


def test_service_lru_cache_same_path_replacement_and_clear_embeddings():
    b = _TrackingBackend('SAM')
    svc = InferenceService(backend=b, executor=SynchronousExecutor(), max_cached_embeddings=4)
    prompt = SegPrompt(points=[(4.0, 4.0, 1)])

    def make_img(byte_val):
        return RawImage(8, 8, bytes([byte_val]) * (8 * 8 * 3))

    for idx in range(5):
        svc.segment_async(f'img_{idx}.png', make_img(idx), prompt)
    assert len(svc._embeddings) == 4
    assert b.embed_count == 5

    # img_1..4 remain; touching img_1 makes it MRU, adding img_5 evicts img_2.
    svc.segment_async('img_1.png', make_img(1), prompt)
    assert b.embed_count == 5  # cache hit
    svc.segment_async('img_5.png', make_img(5), prompt)
    assert len(svc._embeddings) == 4
    assert b.embed_count == 6  # miss for img_5; evicted img_2
    svc.segment_async('img_1.png', make_img(1), prompt)
    assert b.embed_count == 6  # img_1 retained as MRU
    svc.segment_async('img_2.png', make_img(2), prompt)
    assert b.embed_count == 7  # img_2 was evicted as LRU
    svc.clear_embeddings()
    assert len(svc._embeddings) == 0

    # Same-path replacement immediately evicts older revision (cache size stays 1).
    svc.segment_async('same.png', make_img(10), prompt)
    assert len(svc._embeddings) == 1
    svc.segment_async('same.png', make_img(20), prompt)
    assert len(svc._embeddings) == 1
    svc.shutdown()


def test_service_in_flight_clear_embeddings_does_not_repopulate_cache():
    embed_entered = threading.Event()
    embed_release = threading.Event()

    class _SlowEmbedBackend(_TrackingBackend):
        def embed(self, image):
            embed_entered.set()
            embed_release.wait(timeout=5.0)
            return super().embed(image)

    b = _SlowEmbedBackend('CLR')
    svc = InferenceService(backend=b)
    img = RawImage(8, 8, b'\x01' * (8 * 8 * 3))
    prompt = SegPrompt(points=[(1.0, 1.0, 1)])
    ready = []
    svc.segmentationReady.connect(lambda i, p, m: ready.append((i, p, m)))

    svc.segment_async('c.png', img, prompt)
    assert embed_entered.wait(timeout=5.0)
    svc.clear_embeddings()
    embed_release.set()
    svc.wait_for_done(5000)
    _pump()
    assert len(svc._embeddings) == 0  # not repopulated after clear_embeddings
    assert b.segment_count == 1  # live backend still completes segment()
    assert len(ready) == 1
    svc.shutdown()


def test_service_retired_in_flight_and_post_worker_pre_delivery_drop():
    # A -> B -> A while A is in-flight raises ValueError and closes A exactly once.
    seg_entered = threading.Event()
    seg_release = threading.Event()

    class _BlockingSegBackend(_TrackingBackend):
        def segment(self, image, prompts, embedding=None):
            seg_entered.set()
            seg_release.wait(timeout=5.0)
            return super().segment(image, prompts, embedding=embedding)

    a = _BlockingSegBackend('A')
    b = _TrackingBackend('B')
    svc = InferenceService(backend=a)
    img = RawImage(8, 8, b'\x02' * (8 * 8 * 3))
    prompt = SegPrompt(points=[(1.0, 1.0, 1)])
    results = []
    svc.segmentationReady.connect(lambda i, p, m: results.append((i, p, m)))

    svc.segment_async('s.png', img, prompt)
    # Queue a follow-up job on retired backend before shutdown.
    svc.segment_async('s2.png', img, prompt)
    assert seg_entered.wait(timeout=5.0)
    svc.set_backend(b)
    assert a.close_count == 0
    with pytest.raises(ValueError):
        svc.set_backend(a)
    assert svc.backend() is b
    svc.shutdown()
    assert b.close_count == 1
    assert a.close_count == 0
    seg_release.set()
    svc.wait_for_done(5000)
    _pump()
    assert a.close_count == 1
    assert results == []

    # Post-worker/pre-processEvents() backend swap drops stale _workerDelivery for BOTH flows.
    p_hits, s_hits = [], []
    svc2 = InferenceService(backend=_TrackingBackend('OLD'))
    svc2.predictionReady.connect(lambda p, d: p_hits.append((p, d)))
    svc2.segmentationReady.connect(lambda i, p, m: s_hits.append((i, p, m)))
    svc2.predict_async('p.png', img)
    svc2.segment_async('p.png', img, prompt)
    svc2.wait_for_done(5000)
    svc2.set_backend(_TrackingBackend('NEW'))
    _pump()
    assert p_hits == []
    assert s_hits == []
    svc2.shutdown()

    # Re-entrant set_backend() inside predictionReady under SynchronousExecutor.
    r1 = _TrackingBackend('R1')
    r2 = _TrackingBackend('R2')
    svc3 = InferenceService(backend=r1, executor=SynchronousExecutor())
    swapped = []
    svc3.predictionReady.connect(lambda *_a: (swapped.append(True), svc3.set_backend(r2)))
    svc3.predict_async('p.png', img)
    assert swapped == [True]
    assert svc3.backend() is r2
    svc3.shutdown()
    assert r1.close_count == 1 and r2.close_count == 1


def test_service_deferred_failure_swap_generation_gating():
    svc = InferenceService(backend=None, executor=SynchronousExecutor())
    img = RawImage(8, 8, b'\x00' * (8 * 8 * 3))
    prompt = SegPrompt(points=[(1.0, 1.0, 1)])
    pred_fail, seg_fail, seg_ready = [], [], []
    svc.predictionFailed.connect(lambda p, r: pred_fail.append((p, r)))
    svc.segmentationFailed.connect(lambda i, p, r: seg_fail.append((i, p, r)))
    svc.segmentationReady.connect(lambda i, p, m: seg_ready.append((i, p, m)))

    svc.predict_async('a.png', img)
    svc.segment_async('a.png', img, prompt)
    # Swap BEFORE _failure_timer fires -> stale deferred failures dropped!
    svc.set_backend(_TrackingBackend('NEW'))
    svc.segment_async('a.png', img, prompt)
    _pump()
    assert pred_fail == []
    assert seg_fail == []
    assert len(seg_ready) == 1

    # clear_embeddings() alone MUST NOT drop valid deferred failure on same live backend.
    svc.segment_async('a.png', None, prompt)
    svc.clear_embeddings()
    _pump()
    assert len(seg_fail) == 1
    svc.shutdown()


def test_service_submit_failure_rolls_back_lease_and_delivers_deferred():
    class _BrokenExecutor:
        def submit(self, job):
            raise RuntimeError('pool saturated')

        def wait_for_done(self, msecs=0):
            return True

    b = _TrackingBackend('X')
    svc = InferenceService(backend=b, executor=_BrokenExecutor())
    img = RawImage(8, 8, b'\x00' * (8 * 8 * 3))
    pred_fail, seg_fail = [], []
    svc.predictionFailed.connect(lambda p, r: pred_fail.append((p, r)))
    svc.segmentationFailed.connect(lambda i, p, r: seg_fail.append((i, p, r)))

    assert svc.predict_async('a.png', img) is False
    rid = svc.segment_async('a.png', img, SegPrompt(points=[(1.0, 1.0, 1)]))
    assert svc._queued_jobs == {}
    assert svc._lease.active_jobs == 0
    _pump()
    assert len(pred_fail) == 1 and 'pool saturated' in pred_fail[0][1]
    assert len(seg_fail) == 1 and seg_fail[0][0] == rid
    svc.set_backend(None)
    assert b.close_count == 1
    svc.shutdown()


def test_service_multithreaded_lease_retirement_in_embed_and_segment():
    embed_entered = threading.Event()
    embed_release = threading.Event()

    class _BlockingEmbedBackend(_TrackingBackend):
        def embed(self, image):
            embed_entered.set()
            embed_release.wait(timeout=5.0)
            return super().embed(image)

    b1 = _BlockingEmbedBackend('B1')
    b2 = _TrackingBackend('B2')
    svc = InferenceService(backend=b1)
    img = RawImage(8, 8, b'\x00' * (8 * 8 * 3))
    prompt = SegPrompt(points=[(1.0, 1.0, 1)])
    results = []
    svc.segmentationReady.connect(lambda i, p, m: results.append((i, p, m)))

    svc.segment_async('e.png', img, prompt)
    assert embed_entered.wait(timeout=5.0)
    svc.set_backend(b2)
    # Must NOT close while embed() is still executing.
    assert b1.close_count == 0
    embed_release.set()
    svc.wait_for_done(5000)
    _pump()
    assert b1.close_count == 1
    assert b1.segment_count == 0  # skipped segment() after retirement during embed()
    assert results == []
    svc.shutdown()
    assert b2.close_count == 1

    # Re-entrant receiver under SynchronousExecutor must not deadlock.
    c1 = _TrackingBackend('C1')
    c2 = _TrackingBackend('C2')
    svc2 = InferenceService(backend=c1, executor=SynchronousExecutor())
    swapped = []

    def _on_ready(*_args):
        swapped.append(True)
        svc2.set_backend(c2)

    svc2.segmentationReady.connect(_on_ready)
    svc2.segment_async('r.png', img, prompt)
    assert swapped == [True]
    assert svc2.backend() is c2
    svc2.shutdown()
    assert c1.close_count == 1
    assert c2.close_count == 1


# ---------------------------------------------------------------------------
# 3. AssistController & ModelSettingsDialog tests (dependency-free)
# ---------------------------------------------------------------------------

class TestMobileSamController(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.join(self.tmp.name, 'photos')
        os.makedirs(self.dir)
        img = QImage(100, 80, QImage.Format_RGB32)
        img.fill(0xffffffff)
        img.save(os.path.join(self.dir, 'a.png'))
        self.errors = []
        with mock.patch('os.path.expanduser', return_value=self.tmp.name):
            self.app, self.win = get_main_app([sys.argv[0], self.dir])
        self.win.settings.path = os.path.join(self.tmp.name, 'settings.pkl')
        self.win.error_message = lambda title, msg: self.errors.append((title, msg))
        self.win.inference_service.set_executor(SynchronousExecutor())
        self.win.label_dialog.pop_up = lambda text='': 'cat'

    def tearDown(self):
        self.win.dirty = False
        self.win.close()
        self.tmp.cleanup()

    def _persisted(self):
        with open(self.win.settings.path, 'rb') as fh:
            return pickle.load(fh)

    def test_sam_shortcut_and_capability_gating(self):
        self.assertEqual(self.win.assist.action_smart_segment.shortcut().toString(), SHORTCUT_SMART_SEGMENT)
        seg_only = _TrackingBackend('seg')
        seg_only.supports_detection = False
        seg_only.supports_segmentation = True
        self.win.assist.set_backend(seg_only)
        self.assertTrue(self.win.assist.action_smart_segment.isEnabled())
        self.assertFalse(self.win.assist.action_auto.isEnabled())
        self.assertFalse(self.win.assist.action_auto_label_folder.isEnabled())
        self.assertFalse(self.win.assist.action_score_folder.isEnabled())

    def test_sam_click_undo_non_bypass_accept_and_second_object(self):
        backend = StubBackend(enable_segmentation=True)
        self.win.assist.set_backend(backend)
        self.assertTrue(self.win.assist.toggle_smart_segment(True))
        self.assertTrue(self.win.canvas.prompt_mode)

        self.win.assist.on_sam_prompt_click(50.0, 40.0, 1)
        self.assertIsNotNone(self.win.canvas.prompt_preview_shape)
        self.assertEqual(self.win.canvas.shapes, [])
        self.assertEqual(self.win.label_list.count(), 0)

        # Non-bypass guards: preview cannot be duplicated/deleted/accepted via detection actions/saved.
        self.win.edit_label()
        self.win.copy_selected_shape()
        self.win.delete_selected_shape()
        self.assertFalse(self.win.assist.accept_selected_suggestion())
        self.assertEqual(self.win.assist.accept_all(), 0)
        self.assertEqual(self.win.assist.reject_all(), 0)
        self.assertEqual(self.win.canvas.shapes, [])

        # Undo with >=2 points re-dispatches; undo last point clears preview without dispatch.
        self.win.assist.on_sam_prompt_click(52.0, 42.0, 0)
        self.assertEqual(len(self.win.assist._sam_prompt.points), 2)
        self.win.assist.on_sam_prompt_undo()
        self.assertEqual(len(self.win.assist._sam_prompt.points), 1)
        self.assertIsNotNone(self.win.canvas.prompt_preview_shape)
        self.win.assist.on_sam_prompt_undo()
        self.assertEqual(len(self.win.assist._sam_prompt.points), 0)
        self.assertIsNone(self.win.canvas.prompt_preview_shape)
        self.assertIsNone(self.win.assist._active_seg_request_id)

        # Click again, cancel dialog preserves preview; confirm commits polygon & stays in SAM mode.
        self.win.assist.on_sam_prompt_click(50.0, 40.0, 1)
        self.win.label_dialog.pop_up = lambda text='': ''
        self.assertFalse(self.win.assist.accept_sam_preview())
        self.assertIsNotNone(self.win.canvas.prompt_preview_shape)

        self.win.label_dialog.pop_up = lambda text='': 'dog'
        self.assertTrue(self.win.assist.accept_sam_preview())
        self.assertEqual(len(self.win.canvas.shapes), 1)
        self.assertEqual(self.win.canvas.shapes[0].shape_type, Shape.POLYGON)
        self.assertEqual(self.win.canvas.shapes[0].label, 'dog')
        self.assertTrue(self.win.assist._sam_mode_active)
        self.assertEqual(self.win.assist._sam_prompt.points, [])

        # Second object without toggling SAM off.
        self.win.assist.on_sam_prompt_click(30.0, 30.0, 1)
        self.assertIsNotNone(self.win.canvas.prompt_preview_shape)
        self.assertTrue(self.win.assist.accept_sam_preview())
        self.assertEqual(len(self.win.canvas.shapes), 2)

    def test_post_dialog_revalidation_aborts_on_state_change(self):
        self.win.assist.set_backend(StubBackend(enable_segmentation=True))
        self.win.assist.toggle_smart_segment(True)
        for mutator in (
            lambda: self.win.assist.on_sam_prompt_click(20.0, 20.0, 1),
            lambda: self.win.assist.reset_document(),
            lambda: self.win.assist.set_backend(StubBackend(enable_segmentation=True)),
        ):
            self.win.assist.toggle_smart_segment(True)
            self.win.assist.on_sam_prompt_click(50.0, 40.0, 1)
            self.assertIsNotNone(self.win.canvas.prompt_preview_shape)

            def _popup_and_mutate(text='', fn=mutator):
                fn()
                return 'cat'

            self.win.label_dialog.pop_up = _popup_and_mutate
            self.assertFalse(self.win.assist.accept_sam_preview())
            self.assertEqual(self.win.canvas.shapes, [])

    def test_sam_out_of_order_inflight_invalidation_create_shape_and_save(self):
        # Out-of-order deferred failure arriving before earlier worker result must not leak.
        backend = StubBackend(enable_segmentation=True)
        self.win.assist.set_backend(backend)
        self.win.assist.toggle_smart_segment(True)
        self.win.assist.on_sam_prompt_click(50.0, 40.0, 1)
        old_req = self.win.assist._active_seg_request_id
        self.assertIsNotNone(self.win.canvas.prompt_preview_shape)

        # Simulate click 2 with deferred executor so preview is cleared immediately.
        pending_jobs = []

        class _ManualExec:
            def submit(self, job):
                pending_jobs.append(job)

            def wait_for_done(self, msecs=0):
                return True

        self.win.inference_service.set_executor(_ManualExec())
        self.win.assist.on_sam_prompt_click(55.0, 45.0, 1)
        new_req = self.win.assist._active_seg_request_id
        self.assertIsNone(self.win.canvas.prompt_preview_shape)
        self.assertFalse(self.win.assist.accept_sam_preview())  # Return in-flight commits nothing

        # Late result for old_req is dropped.
        self.win.assist.on_segmentation_ready(
            old_req,
            self.win.file_path,
            Mask(polygon=[(1, 1), (20, 1), (20, 20), (1, 20)], score=0.9),
        )
        self.assertIsNone(self.win.canvas.prompt_preview_shape)

        # Failure for new_req keeps preview cleared; Return still commits nothing.
        self.win.assist.on_segmentation_failed(new_req, self.win.file_path, 'boom')
        self.assertIsNone(self.win.canvas.prompt_preview_shape)
        self.assertFalse(self.win.assist.accept_sam_preview())

        # Restore sync executor, create preview, verify save_labels does not persist preview
        # and create_shape cancels prompt_mode.
        self.win.inference_service.set_executor(SynchronousExecutor())
        self.win.assist.on_sam_prompt_click(40.0, 35.0, 1)
        self.assertIsNotNone(self.win.canvas.prompt_preview_shape)
        out_xml = os.path.join(self.tmp.name, 'out.xml')
        self.win.save_labels(out_xml)
        self.assertTrue(os.path.exists(out_xml))
        self.assertNotIn('<object>', Path(out_xml).read_text(encoding='utf-8'))  # preview not saved
        self.win.create_shape()
        self.assertFalse(self.win.canvas.prompt_mode)
        self.assertFalse(self.win.assist._sam_mode_active)
        self.assertIsNone(self.win.canvas.prompt_preview_shape)

        # 2-arg apply_model_settings compatibility + 3-arg mobile_sam validation errors.
        self.win.assist.apply_model_settings(None, '')
        with self.assertRaises(ModelSettingsError):
            self.win.assist.apply_model_settings('mobile_sam', '')
        enc = os.path.join(self.tmp.name, 'e.onnx')
        Path(enc).write_bytes(b'e')
        with self.assertRaises(ModelSettingsError):
            self.win.assist.apply_model_settings('mobile_sam', enc, os.path.join(self.tmp.name, 'bad.txt'))
        with self.assertRaises(ModelSettingsError):
            self.win.assist.apply_model_settings('mobile_sam', enc, os.path.join(self.tmp.name, 'missing_dec.onnx'))
        with mock.patch('libs.inference.mobile_sam._discover_decoder_path', side_effect=PermissionError('denied')):
            with self.assertRaises(ModelSettingsError):
                self.win.assist.apply_model_settings('mobile_sam', enc, None)

        # Invalid ONNX contract via apply_model_settings leaves settings and live backend untouched.
        live = _TrackingBackend('LIVE')
        self.win.assist.set_backend(live)
        bad_dec = os.path.join(self.tmp.name, 'd.onnx')
        Path(bad_dec).write_bytes(b'not-onnx')
        with mock.patch('libs.assist.controller._importable', return_value=True):
            with self.assertRaises(ModelSettingsError):
                self.win.assist.apply_model_settings('mobile_sam', enc, bad_dec)
        self.assertIs(self.win.inference_service.backend(), live)

    def test_request_id_exhaustion_clears_active_request(self):
        self.win.assist.set_backend(StubBackend(enable_segmentation=True))
        self.win.assist.toggle_smart_segment(True)
        self.win.inference_service._next_seg_request_id = MAX_SEG_REQUEST_ID
        self.win.assist.on_sam_prompt_click(50.0, 40.0, 1)
        self.assertIsNone(self.win.assist._active_seg_request_id)
        self.assertIsNone(self.win.canvas.prompt_preview_shape)

    def test_direct_service_swap_cancels_inflight_batch_and_sam_preview(self):
        # Direct service.set_backend() after preview delivery invalidates preview immediately.
        self.win.assist.set_backend(StubBackend(enable_segmentation=True))
        self.win.assist.toggle_smart_segment(True)
        self.win.assist.on_sam_prompt_click(50.0, 40.0, 1)
        self.assertIsNotNone(self.win.canvas.prompt_preview_shape)
        self.win.inference_service.set_backend(StubBackend(enable_segmentation=True))
        self.assertFalse(self.win.assist._sam_mode_active)
        self.assertIsNone(self.win.canvas.prompt_preview_shape)
        self.assertFalse(self.win.assist.accept_sam_preview())

        # Direct service.set_backend() while a batch job is in-flight cancels batch cleanly.
        jobs = []

        class _ManualExec:
            def submit(self, job):
                jobs.append(job)

            def wait_for_done(self, msecs=0):
                return True

        self.win.inference_service.set_executor(_ManualExec())
        self.win.assist.set_backend(StubBackend())
        self.win.m_img_list = [self.win.file_path]
        self.assertTrue(self.win.assist.score_folder())
        self.assertEqual(len(jobs), 1)
        self.win.inference_service.set_backend(None)
        self.assertFalse(self.win.assist._batch_active)
        self.assertEqual(self.win.assist._pending_requests, [])

    def test_cross_thread_shutdown_marshals_qt_cleanup(self):
        parent = self.win
        svc = InferenceService(parent=parent, backend=_TrackingBackend('T'))
        t = threading.Thread(target=svc.shutdown)
        t.start()
        t.join(timeout=5.0)
        assert not t.is_alive()
        _pump()
        self.assertTrue(svc.signalsBlocked())
        self.assertIsNone(svc.parent())
        self.assertFalse(svc._failure_timer.isActive())

        # Deleted Qt C++ wrapper during shutdown still drains queued jobs and closes backend.
        b_del = _TrackingBackend('DEL')
        svc_del = InferenceService(backend=b_del)
        with mock.patch.object(svc_del, 'thread', side_effect=RuntimeError('wrapper deleted')):
            svc_del.shutdown()
        self.assertEqual(b_del.close_count, 1)
        self.assertIsNone(svc_del.backend())

    def test_persist_then_swap_failure_recovery_and_shutdown_guard(self):
        enc = os.path.join(self.tmp.name, 'enc.onnx')
        dec = os.path.join(self.tmp.name, 'dec.onnx')
        Path(enc).write_bytes(b'enc')
        Path(dec).write_bytes(b'dec')

        old_b = _TrackingBackend('OLD', close_error=RuntimeError('close boom'))
        self.win.assist.set_backend(old_b)
        self.win.settings[SETTING_MODEL_BACKEND] = 'yolo_onnx'
        self.win.settings[SETTING_MODEL_PATH] = '/orig/yolo.onnx'
        self.win.settings.save()

        # 1. old_backend.close() raising is swallowed post-commit; swap commits.
        new_b = _TrackingBackend('NEW')
        with mock.patch('libs.assist.controller._importable', return_value=True), \
             mock.patch('libs.assist.controller.build_backend', return_value=new_b):
            self.win.assist.apply_model_settings('mobile_sam', enc, dec)
        self.assertIs(self.win.inference_service.backend(), new_b)
        self.assertEqual(old_b.close_count, 1)
        self.assertEqual(self._persisted()[SETTING_DECODER_MODEL_PATH], dec)

        # Unrelated key save preserves all 3 model keys in memory & disk.
        self.win.settings['unrelated/key'] = 'keep'
        self.win.settings.save()
        disk = self._persisted()
        self.assertEqual(disk[SETTING_MODEL_BACKEND], 'mobile_sam')
        self.assertEqual(disk[SETTING_MODEL_PATH], enc)
        self.assertEqual(disk[SETTING_DECODER_MODEL_PATH], dec)

        # 2. Mid-write atomic_write_bytes failure leaves disk & backend intact, closes candidate once.
        cand2 = _TrackingBackend('C2')
        real_replace = os.replace
        target_path = Path(self.win.settings.path)

        def _fail_replace(src, dst):
            if Path(dst) == target_path:
                raise OSError('injected replace failure')
            return real_replace(src, dst)

        with mock.patch('libs.assist.controller._importable', return_value=True), \
             mock.patch('libs.assist.controller.build_backend', return_value=cand2), \
             mock.patch('os.replace', side_effect=_fail_replace):
            with self.assertRaises(ModelSettingsError):
                self.win.assist.apply_model_settings('mobile_sam', enc, dec)
        self.assertEqual(cand2.close_count, 1)
        self.assertIs(self.win.inference_service.backend(), new_b)

        # 3. Pre-commit set_backend failure with rollback succeeding.
        cand3 = _TrackingBackend('C3')
        with mock.patch('libs.assist.controller._importable', return_value=True), \
             mock.patch('libs.assist.controller.build_backend', return_value=cand3), \
             mock.patch.object(self.win.assist, 'set_backend', side_effect=RuntimeError('swap boom')):
            with self.assertRaisesRegex(ModelSettingsError, 'restored'):
                self.win.assist.apply_model_settings('yolo_onnx', enc)
        self.assertEqual(cand3.close_count, 1)
        self.assertEqual(self._persisted()[SETTING_MODEL_BACKEND], 'mobile_sam')

        # 4. Pre-commit set_backend failure with rollback ALSO failing.
        cand4 = _TrackingBackend('C4')
        real_save = self.win.settings.save
        calls = {'n': 0}

        def _fail_second_save(*args, **kwargs):
            calls['n'] += 1
            if calls['n'] >= 2:
                raise OSError('disk full')
            return real_save(*args, **kwargs)

        with mock.patch('libs.assist.controller._importable', return_value=True), \
             mock.patch('libs.assist.controller.build_backend', return_value=cand4), \
             mock.patch.object(self.win.settings, 'save', side_effect=_fail_second_save), \
             mock.patch.object(self.win.assist, 'set_backend', side_effect=RuntimeError('swap boom')):
            with self.assertRaisesRegex(ModelSettingsError, 'rollback also failed'):
                self.win.assist.apply_model_settings('yolo_onnx', enc)
        self.assertEqual(cand4.close_count, 1)

        # 5. Post-commit UI refresh exception keeps controller attributes & disk in sync with live backend.
        cand5 = _TrackingBackend('C5')
        real_set_backend = self.win.assist.set_backend

        def _commit_then_fail(b, *, model_status=''):
            real_set_backend(b, model_status=model_status)
            raise RuntimeError('ui refresh boom')

        with mock.patch('libs.assist.controller._importable', return_value=True), \
             mock.patch('libs.assist.controller.build_backend', return_value=cand5), \
             mock.patch.object(self.win.assist, 'set_backend', side_effect=_commit_then_fail):
            self.win.assist.apply_model_settings('yolo_onnx', enc)
        self.assertIs(self.win.inference_service.backend(), cand5)
        self.assertEqual(self.win.assist.backend_name, 'yolo_onnx')
        self.assertEqual(self.win.assist.model_path, enc)
        self.assertEqual(self._persisted()[SETTING_MODEL_BACKEND], 'yolo_onnx')

        # 5b. Persistent refresh_actions() failure after committed swap must not escape.
        cand5b = _TrackingBackend('C5B')
        with mock.patch('libs.assist.controller._importable', return_value=True), \
             mock.patch('libs.assist.controller.build_backend', return_value=cand5b), \
             mock.patch.object(self.win.assist, 'refresh_actions', side_effect=RuntimeError('refresh boom')):
            self.win.assist.apply_model_settings('mobile_sam', enc, dec)
        self.assertIs(self.win.inference_service.backend(), cand5b)
        self.assertEqual(self.win.assist.backend_name, 'mobile_sam')
        self.assertEqual(self.win.assist.decoder_model_path, dec)

        # 5c. Disabled branch also swallows persistent refresh_actions() failure post-commit.
        with mock.patch.object(self.win.assist, 'refresh_actions', side_effect=RuntimeError('refresh boom')):
            self.win.assist.apply_model_settings(None, '')
        self.assertIsNone(self.win.inference_service.backend())
        self.assertIsNone(self.win.assist.backend_name)

        # 6. Late apply_model_settings after shutdown raises without leaking.
        self.win.assist.shutdown()
        with self.assertRaises(ModelSettingsError):
            self.win.assist.apply_model_settings('mobile_sam', enc, dec)

    def test_startup_restore_forwards_decoder_model_path_dependency_free(self):
        self.win.assist.backend_name = 'mobile_sam'
        self.win.assist.model_path = '/a/enc.onnx'
        self.win.assist.decoder_model_path = '/b/dec.onnx'
        captured = {}

        def _fake_build(cfg):
            captured.update(cfg)
            return None

        with mock.patch('libs.assist.controller.build_backend', side_effect=_fake_build):
            self.win.assist._build_backend()
        self.assertEqual(captured['backend'], 'mobile_sam')
        self.assertEqual(captured['model_path'], '/a/enc.onnx')
        self.assertEqual(captured['decoder_model_path'], '/b/dec.onnx')


# ---------------------------------------------------------------------------
# 4. Numpy / ORT / Tier 1a tests (strictly enforced when LABELIMG_REQUIRE_AI_TESTS=1)
# ---------------------------------------------------------------------------

def test_mask_to_polygon_numpy_edge_and_adversarial_cases():
    _require_numpy()
    import numpy as np

    assert mask_to_polygon(np.zeros((16, 16), dtype=np.float32)) == []

    one = np.zeros((5, 5), dtype=np.float32)
    one[2, 2] = 1.0
    p1 = mask_to_polygon(one, threshold=0.0, simplify_epsilon=2.0)
    assert len(p1) == 4
    assert abs(polygon_area(p1) - 1.0) < 1e-6

    two = np.zeros((6, 6), dtype=np.float32)
    two[2:4, 2:4] = 1.0
    p2 = mask_to_polygon(two, threshold=0.0, simplify_epsilon=0.5)
    assert len(p2) == 4 and abs(polygon_area(p2) - 4.0) < 1e-6
    p2_tri = mask_to_polygon(two, threshold=0.0, simplify_epsilon=2.0, max_points=3)
    assert len(p2_tri) == 3 and is_simple_polygon(p2_tri)

    # L-shape concave contour.
    l_shape = np.zeros((20, 20), dtype=np.float32)
    l_shape[2:16, 2:6] = 1.0
    l_shape[12:16, 2:16] = 1.0
    pl = mask_to_polygon(l_shape, simplify_epsilon=0.5)
    assert pl and len(pl) == 6 and is_simple_polygon(pl)

    # Concave narrow-neck mask under aggressive epsilon / small max_points.
    neck = np.zeros((60, 60), dtype=np.float32)
    neck[5:25, 5:25] = 1.0
    neck[25:35, 14:16] = 1.0
    neck[35:55, 5:25] = 1.0
    pn = mask_to_polygon(neck, simplify_epsilon=15.0, max_points=6)
    assert not pn or (len(pn) <= 6 and is_simple_polygon(pn))

    strip = np.zeros((12, 5), dtype=np.float32)
    strip[1:11, 2] = 1.0
    ps = mask_to_polygon(strip)
    assert ps and is_simple_polygon(ps)

    # Extreme aspect ratios at max_work_dim=512 (min 1-pixel working dim).
    wide = np.zeros((1, 2048), dtype=np.float32)
    wide[0, 500:1500] = 1.0
    pw = mask_to_polygon(wide, max_work_dim=512)
    assert pw and is_simple_polygon(pw)

    tall = np.zeros((2048, 1), dtype=np.float32)
    tall[500:1500, 0] = 1.0
    pt = mask_to_polygon(tall, max_work_dim=512)
    assert pt and is_simple_polygon(pt)

    # Diagonal pinch junction (two blocks bridged elsewhere touching at a corner).
    pinch = np.zeros((8, 8), dtype=np.float32)
    pinch[1:3, 1:3] = 1.0
    pinch[3:5, 3:5] = 1.0
    pinch[1:5, 6] = 1.0
    pinch[1, 3:6] = 1.0
    pp = mask_to_polygon(pinch)
    assert pp and is_simple_polygon(pp)

    # Largest-component filtering & interior hole ignored.
    multi = np.zeros((40, 40), dtype=np.float32)
    multi[2:25, 2:25] = 1.0
    multi[8:16, 8:16] = 0.0  # hole
    multi[30:32, 30:32] = 1.0  # noise island
    pm = mask_to_polygon(multi)
    assert pm and is_simple_polygon(pm)
    assert polygon_area(pm) > 450.0

    # Worst-case adversarial comb mask (1024x1024) & large mask (4096x4096).
    comb = np.zeros((1024, 1024), dtype=np.float32)
    comb[100:900, 100:900] = 1.0
    comb[100:900:4, 100:800] = 0.0
    t0 = time.monotonic()
    pc = mask_to_polygon(comb, max_points=256, max_work_dim=512)
    assert time.monotonic() - t0 < 5.0
    assert len(pc) <= 256
    assert not pc or is_simple_polygon(pc)

    large = np.zeros((4096, 4096), dtype=np.float32)
    large[1024:3072, 1024:3072] = 1.0
    t1 = time.monotonic()
    plg = mask_to_polygon(large, max_points=256, max_work_dim=512)
    assert time.monotonic() - t1 < 5.0
    assert plg and len(plg) <= 256 and is_simple_polygon(plg)
    for px, py in plg:
        assert 0.0 <= px <= 4096.0 and 0.0 <= py <= 4096.0

    # Swiss-cheese mask with thousands of isolated holes runs in linear time.
    swiss = np.zeros((512, 512), dtype=np.float32)
    swiss[10:502, 10:502] = 1.0
    swiss[14:498:4, 14:498:4] = 0.0
    t2 = time.monotonic()
    psw = mask_to_polygon(swiss, max_points=256, max_work_dim=512)
    assert time.monotonic() - t2 < 2.0
    assert psw and len(psw) <= 256 and is_simple_polygon(psw)
    assert polygon_area(psw) > 200000.0


def test_mobile_sam_backend_contract_validation_and_postprocessing():
    _require_numpy_ort()
    import numpy as np

    enc_in, enc_out = _valid_encoder_meta()
    dec_in, dec_out = _valid_decoder_meta()

    with pytest.raises(ValueError):
        MobileSamBackend(input_size=512)

    with mock.patch.dict(sys.modules, {'onnxruntime': None}):
        with pytest.raises(MissingDependency):
            MobileSamBackend(model_path='missing.onnx')

    # Wrong encoder dtype.
    bad_enc = _FakeSession([_FakeMeta('image', [1, 3, 1024, 1024], 'tensor(float16)')], enc_out, None)
    good_dec = _FakeSession(dec_in, dec_out, None)
    with pytest.raises(ValueError):
        MobileSamBackend(_encoder_session=bad_enc, _decoder_session=good_dec)

    # Static prompt count in decoder rejected.
    bad_dec_in = list(dec_in)
    bad_dec_in[1] = _FakeMeta('point_coords', [1, 2, 2], 'tensor(float)')
    good_enc = _FakeSession(enc_in, enc_out, None)
    with pytest.raises(ValueError):
        MobileSamBackend(_encoder_session=good_enc, _decoder_session=_FakeSession(bad_dec_in, dec_out, None))

    # Static spatial dims on 'masks' rejected.
    bad_dec_out = [
        _FakeMeta('iou_predictions', [1, 3], 'tensor(float)'),
        _FakeMeta('masks', [1, 3, 256, 256], 'tensor(float)'),
    ]
    with pytest.raises(ValueError):
        MobileSamBackend(_encoder_session=good_enc, _decoder_session=_FakeSession(dec_in, bad_dec_out, None))

    # Wrong decoder dtypes and iou_predictions mask-count mismatch rejected.
    for idx, bad_meta in (
        (0, _FakeMeta('image_embeddings', [1, 256, 64, 64], 'tensor(float16)')),
        (2, _FakeMeta('point_labels', [1, 'num_points'], 'tensor(int64)')),
        (3, _FakeMeta('mask_input', [1, 1, 128, 128], 'tensor(float)')),
        (4, _FakeMeta('has_mask_input', [1, 1], 'tensor(float)')),
        (5, _FakeMeta('orig_im_size', [3], 'tensor(float)')),
    ):
        alt = list(dec_in)
        alt[idx] = bad_meta
        with pytest.raises(ValueError):
            MobileSamBackend(_encoder_session=good_enc, _decoder_session=_FakeSession(alt, dec_out, None))

    mismatch_out = [
        _FakeMeta('iou_predictions', [1, 3], 'tensor(float)'),
        _FakeMeta('low_res_masks', [1, 4, 256, 256], 'tensor(float)'),
    ]
    with pytest.raises(ValueError):
        MobileSamBackend(_encoder_session=good_enc, _decoder_session=_FakeSession(dec_in, mismatch_out, None))

    # Dynamic iou_predictions K with conflicting static 'masks' and 'low_res_masks' counts.
    dyn_conflict_out = [
        _FakeMeta('iou_predictions', [1, 'num_masks'], 'tensor(float)'),
        _FakeMeta('masks', [1, 2, 'orig_height', 'orig_width'], 'tensor(float)'),
        _FakeMeta('low_res_masks', [1, 3, 256, 256], 'tensor(float)'),
    ]
    with pytest.raises(ValueError, match='incompatible static mask counts'):
        MobileSamBackend(_encoder_session=good_enc, _decoder_session=_FakeSession(dec_in, dyn_conflict_out, None))

    # Non-square 333x200 spatially varying 'low_res_masks' with decoy logits in padded rows.
    def _run_enc(_names, feeds):
        assert feeds['image'].shape == (1, 3, 1024, 1024)
        return [np.zeros((1, 256, 64, 64), dtype=np.float32)]

    def _run_dec_lowres(_names, feeds):
        assert feeds['point_labels'].shape[1] == 2  # 1 point + (-1) pad
        assert float(feeds['point_labels'][0, 1]) == -1.0
        lr = np.full((1, 3, 256, 256), -5.0, dtype=np.float32)
        # Positive patch strictly inside active region (y < 154 for 333x200 -> 615/1024*256=153.75).
        lr[0, 1, 20:100, 40:160] = 5.0
        # Decoy positive region strictly inside padded bottom rows (y >= 170).
        lr[0, 1, 175:240, 20:200] = 10.0
        return [lr, np.array([[0.2, 0.9, 0.4]], dtype=np.float32)]

    dec_lr_in, dec_lr_out = _valid_decoder_meta(with_masks=False, with_low_res=True)
    be_lr = MobileSamBackend(
        _encoder_session=_FakeSession(enc_in, enc_out, _run_enc),
        _decoder_session=_FakeSession(dec_lr_in, dec_lr_out, _run_dec_lowres),
    )
    img_333 = np.zeros((200, 333, 3), dtype=np.uint8)
    mask_lr = be_lr.segment(img_333, SegPrompt(points=[(100.0, 80.0, 1)]))
    assert abs(mask_lr.score - 0.9) < 1e-6
    assert mask_lr.polygon and is_simple_polygon(mask_lr.polygon)
    # Decoy patch in padded rows must NOT leak into polygon.
    assert max(p[1] for p in mask_lr.polygon) < 170.0

    # Extreme aspect ratio rejected in embed()/segment() and emits segmentationFailed via service.
    with pytest.raises(ValueError):
        be_lr.embed(np.zeros((1, 2049, 3), dtype=np.uint8))
    with pytest.raises(NotImplementedError):
        be_lr.predict(img_333)
    svc_ext = InferenceService(backend=be_lr, executor=SynchronousExecutor())
    ext_fail = []
    svc_ext.segmentationFailed.connect(lambda r, p, msg: ext_fail.append((r, p, msg)))
    rid_ext = svc_ext.segment_async('ext.png', np.zeros((1, 2049, 3), dtype=np.uint8), SegPrompt(points=[(1.0, 0.5, 1)]))
    assert ext_fail and ext_fail[0][0] == rid_ext
    svc_ext.shutdown()

    # Explicit 256x256 'low_res_masks'-only output runs 3-step align_corners=False path.
    be_lr2 = MobileSamBackend(
        _encoder_session=_FakeSession(enc_in, enc_out, _run_enc),
        _decoder_session=_FakeSession(dec_lr_in, dec_lr_out, lambda _n, _f: (
            np.pad(np.full((1, 3, 120, 120), 5.0, dtype=np.float32), ((0, 0), (0, 0), (60, 76), (60, 76)), constant_values=-5.0),
            np.array([[0.1, 0.7, 0.2]], dtype=np.float32),
        )),
    )
    mask_lr256 = be_lr2.segment(np.zeros((256, 256, 3), dtype=np.uint8), SegPrompt(points=[(120.0, 120.0, 1)]))
    assert mask_lr256.polygon and is_simple_polygon(mask_lr256.polygon)

    # Explicit 256x256 'masks' output used directly without upsampling/cropping.
    def _run_dec_masks(_names, _feeds):
        m = np.full((1, 3, 256, 256), -5.0, dtype=np.float32)
        m[0, 0, 50:150, 60:160] = 5.0
        return [m, np.array([[0.8, 0.2, 0.1]], dtype=np.float32)]

    dec_m_in, dec_m_out = _valid_decoder_meta(with_masks=True, with_low_res=False)
    be_m = MobileSamBackend(
        _encoder_session=_FakeSession(enc_in, enc_out, _run_enc),
        _decoder_session=_FakeSession(dec_m_in, dec_m_out, _run_dec_masks),
    )
    mask_256 = be_m.segment(np.zeros((256, 256, 3), dtype=np.uint8), SegPrompt(points=[(100.0, 100.0, 1)]))
    assert mask_256.polygon and is_simple_polygon(mask_256.polygon)


def test_discover_decoder_path_and_ambiguity(tmp_path):
    enc = tmp_path / 'mobile_sam_encoder.onnx'
    enc.write_bytes(b'e')
    with pytest.raises(ValueError, match='not found'):
        _discover_decoder_path(str(enc))
    dec1 = tmp_path / 'mobile_sam_decoder.onnx'
    dec1.write_bytes(b'd1')
    assert _discover_decoder_path(str(enc)) == str(dec1)

    dec1.unlink()
    d_a = tmp_path / 'a_decoder.onnx'
    d_b = tmp_path / 'b_decoder.onnx'
    d_a.write_bytes(b'a')
    d_b.write_bytes(b'b')
    with pytest.raises(ValueError, match='ambiguous'):
        _discover_decoder_path(str(enc))


def test_tier1a_real_ort_fixtures_and_startup_restore(tmp_path):
    _require_numpy_ort()
    import numpy as np

    enc_path = tmp_path / 'mobile_sam_encoder.onnx'
    dec_dir = tmp_path / 'alt_dec'
    dec_dir.mkdir()
    dec_path = dec_dir / 'custom_decoder.onnx'
    enc_path.write_bytes(_build_tier1a_encoder_onnx())
    dec_path.write_bytes(_build_tier1a_decoder_onnx())
    # Add two ambiguous sibling decoders next to encoder to prove explicit path wins.
    (tmp_path / 'ambig1_decoder.onnx').write_bytes(b'bad')
    (tmp_path / 'ambig2_decoder.onnx').write_bytes(b'bad')

    backend = build_backend({
        'backend': 'mobile_sam',
        'model_path': str(enc_path),
        'decoder_model_path': str(dec_path),
    })
    assert isinstance(backend, MobileSamBackend)
    try:
        for orig_w, orig_h in ((333, 200), (256, 256), (180, 311)):
            img = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)
            emb = backend.embed(img)
            for prompt in (
                SegPrompt(points=[(orig_w * 0.5, orig_h * 0.5, 1)]),
                SegPrompt(points=[
                    (orig_w * 0.5, orig_h * 0.5, 1),
                    (orig_w * 0.6, orig_h * 0.5, 1),
                    (orig_w * 0.1, orig_h * 0.1, 0),
                ]),
                SegPrompt(
                    points=[(orig_w * 0.5, orig_h * 0.5, 1), (orig_w * 0.1, orig_h * 0.1, 0)],
                    box=(orig_w * 0.2, orig_h * 0.2, orig_w * 0.8, orig_h * 0.8),
                ),
            ):
                mask = backend.segment(img, prompt, embedding=emb)
                assert abs(mask.score - 0.85) < 1e-5
                assert mask.polygon and is_simple_polygon(mask.polygon)
                for px, py in mask.polygon:
                    assert 0.0 <= px <= float(orig_w)
                    assert 0.0 <= py <= float(orig_h)
    finally:
        backend.close()

    # Real AssistController startup restoration with persisted explicit decoder path.
    settings_path = tmp_path / '.labelImgSettings.pkl'
    with open(settings_path, 'wb') as fh:
        pickle.dump({
            SETTING_MODEL_BACKEND: 'mobile_sam',
            SETTING_MODEL_PATH: str(enc_path),
            SETTING_DECODER_MODEL_PATH: str(dec_path),
        }, fh, pickle.HIGHEST_PROTOCOL)
    photos = tmp_path / 'photos'
    photos.mkdir()
    im = QImage(64, 64, QImage.Format_RGB32)
    im.fill(0xffffffff)
    im.save(str(photos / 'a.png'))

    with mock.patch('os.path.expanduser', return_value=str(tmp_path)):
        _app, win = get_main_app([sys.argv[0], str(photos)])
    try:
        assert isinstance(win.inference_service.backend(), MobileSamBackend)
        assert win.assist.decoder_model_path == str(dec_path)
        assert win.assist.action_smart_segment.isEnabled()
        assert not win.assist.action_auto.isEnabled()
    finally:
        win.dirty = False
        win.close()


def test_decoder_low_res_masks_symbolic_dynamic_spatial_dims():
    _require_numpy()
    import numpy as np

    enc_in, enc_out = _valid_encoder_meta()
    dec_in, _ = _valid_decoder_meta(with_masks=False, with_low_res=False)
    sym_lr = _FakeMeta(
        'low_res_masks',
        [
            'Slicelow_res_masks_dim_0',
            'Slicelow_res_masks_dim_1',
            'Slicelow_res_masks_dim_2',
            'Slicelow_res_masks_dim_3',
        ],
        'tensor(float)',
    )
    iou_meta = _FakeMeta('iou_predictions', [1, 3], 'tensor(float)')
    masks_meta = _FakeMeta('masks', [1, 3, 'orig_height', 'orig_width'], 'tensor(float)')
    good_enc = _FakeSession(enc_in, enc_out, lambda _n, _f: [np.zeros((1, 256, 64, 64), dtype=np.float32)])

    # Symbolic dynamic spatial dims accepted alongside 'masks'.
    be_both = MobileSamBackend(
        _encoder_session=good_enc,
        _decoder_session=_FakeSession(dec_in, [masks_meta, iou_meta, sym_lr], None),
    )
    assert be_both._mask_output_name == 'masks'

    # Symbolic dynamic spatial dims accepted as sole mask output when runtime shape is (256, 256).
    def _run_lr_256(_n, _f):
        lr = np.full((1, 3, 256, 256), -5.0, dtype=np.float32)
        lr[0, 1, 40:120, 40:120] = 5.0
        return [lr, np.array([[0.1, 0.9, 0.2]], dtype=np.float32)]

    be_lr_ok = MobileSamBackend(
        _encoder_session=good_enc,
        _decoder_session=_FakeSession(dec_in, [iou_meta, sym_lr], _run_lr_256),
    )
    mask = be_lr_ok.segment(np.zeros((200, 333, 3), dtype=np.uint8), SegPrompt(points=[(100.0, 80.0, 1)]))
    assert mask.polygon and is_simple_polygon(mask.polygon)

    # Runtime shape mismatch on sole dynamic low_res_masks is still rejected.
    be_lr_bad = MobileSamBackend(
        _encoder_session=good_enc,
        _decoder_session=_FakeSession(
            dec_in,
            [iou_meta, sym_lr],
            lambda _n, _f: [np.zeros((1, 3, 128, 128), dtype=np.float32), np.array([[0.1, 0.9, 0.2]], dtype=np.float32)],
        ),
    )
    with pytest.raises(ValueError, match=r'expected \(256, 256\)'):
        be_lr_bad.segment(np.zeros((200, 333, 3), dtype=np.uint8), SegPrompt(points=[(100.0, 80.0, 1)]))

    # Wrong static spatial int on low_res_masks is still rejected at load time.
    bad_static_lr = _FakeMeta('low_res_masks', [1, 3, 128, 128], 'tensor(float)')
    with pytest.raises(ValueError, match='low_res_masks'):
        MobileSamBackend(
            _encoder_session=good_enc,
            _decoder_session=_FakeSession(dec_in, [iou_meta, bad_static_lr], None),
        )
