#!/usr/bin/env python
# -*- coding: utf8 -*-
"""Offline provenance, trust-boundary, Tier 1b, and Tier 2 MobileSAM export tests.

Excluded from ``pytest tests`` and default CI.  Has **zero** module-level
``torch``, ``onnx``, ``timm``, or ``mobile_sam`` imports so offline provenance
and CLI security checks always execute even without the export stack.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import io
import math
import os
import sys
import types
from pathlib import Path
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import export_mobile_sam_onnx as exporter

EXPORTER_PATH = REPO_ROOT / 'tools' / 'export_mobile_sam_onnx.py'
TIER1B_PKGS = ('torch', 'onnx', 'onnxruntime', 'numpy')
TIER2_PKGS = ('torch', 'onnx', 'onnxruntime', 'numpy', 'timm', 'mobile_sam')


def _missing_pkgs(names):
    return [pkg for pkg in names if importlib.util.find_spec(pkg) is None]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_checkpoint_provenance_offline(ckpt_path: str) -> str:
    data = exporter._read_checkpoint_snapshot(ckpt_path, allow_unverified=False)
    return hashlib.sha256(data).hexdigest()


def _rasterize_polygon(polygon, width: int, height: int):
    import numpy as np

    mask = np.zeros((height, width), dtype=bool)
    if len(polygon) < 3:
        return mask
    ys = np.arange(height, dtype=np.float32) + 0.5
    xs = np.arange(width, dtype=np.float32) + 0.5
    gx, gy = np.meshgrid(xs, ys)
    inside = np.zeros((height, width), dtype=bool)
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        cond = (y1 > gy) != (y2 > gy)
        dy = y2 - y1
        if abs(dy) < 1e-12:
            continue
        x_int = (x2 - x1) * (gy - y1) / dy + x1
        inside ^= cond & (gx < x_int)
    return inside


def _polygon_centroid(polygon):
    n = len(polygon)
    area2 = 0.0
    cx = 0.0
    cy = 0.0
    for i in range(n):
        x0, y0 = polygon[i]
        x1, y1 = polygon[(i + 1) % n]
        cross = x0 * y1 - x1 * y0
        area2 += cross
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross
    if abs(area2) < 1e-12:
        return (sum(p[0] for p in polygon) / n, sum(p[1] for p in polygon) / n)
    return (cx / (3.0 * area2), cy / (3.0 * area2))


def _point_in_polygon(px: float, py: float, polygon) -> bool:
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (y1 > py) != (y2 > py):
            x_int = (x2 - x1) * (py - y1) / (y2 - y1) + x1
            if px < x_int:
                inside = not inside
    return inside


# ---------------------------------------------------------------------------
# Offline provenance & CLI trust-boundary checks (always run)
# ---------------------------------------------------------------------------

def test_exporter_has_no_top_level_torch_imports_or_nn_module_subclasses():
    tree = ast.parse(EXPORTER_PATH.read_text(encoding='utf-8'))
    for node in tree.body:
        if isinstance(node, ast.Import):
            names = [alias.name.split('.')[0] for alias in node.names]
            assert 'torch' not in names
            assert 'onnx' not in names
            assert 'mobile_sam' not in names
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or '').split('.')[0]
            assert mod not in ('torch', 'onnx', 'mobile_sam')
        elif isinstance(node, ast.ClassDef):
            for base in node.bases:
                assert 'Module' not in ast.unparse(base)

    source = EXPORTER_PATH.read_text(encoding='utf-8')
    assert "sam_model_registry['vit_t'](checkpoint=None)" in source
    assert 'torch.load(io.BytesIO(data), map_location=' in source
    assert 'weights_only=True' in source


def test_cli_refuses_unverified_checkpoint(tmp_path):
    bad_ckpt = tmp_path / 'tampered.pt'
    bad_ckpt.write_bytes(b'not-a-valid-mobile-sam-checkpoint')

    with mock.patch.dict(sys.modules, {'torch': None}):
        rc = exporter.main([
            '--checkpoint', str(bad_ckpt),
            '--encoder-out', str(tmp_path / 'enc.onnx'),
            '--decoder-out', str(tmp_path / 'dec.onnx'),
        ])
    assert rc != 0

    # Same-size tampered checkpoint must fail the Git blob SHA-1 digest check before torch import.
    original = b'same-size-verified-bytes!'
    same_size_tampered = b'same-size-verified-byteS!'
    assert len(original) == len(same_size_tampered)
    expected_sha = hashlib.sha1(('blob %d\0' % len(original)).encode('ascii') + original).hexdigest()
    tampered_path = tmp_path / 'same_size_tampered.pt'
    tampered_path.write_bytes(same_size_tampered)
    with mock.patch.object(exporter, 'OFFICIAL_MOBILE_SAM_SIZE_BYTES', len(original)), \
         mock.patch.object(exporter, 'OFFICIAL_MOBILE_SAM_GIT_BLOB_SHA1', expected_sha), \
         mock.patch.dict(sys.modules, {'torch': None}):
        with pytest.raises(ValueError, match='SHA-1 mismatch'):
            exporter.load_verified_mobile_sam(str(tampered_path), allow_unverified=False)


def test_cli_rejects_colliding_output_and_checkpoint_paths(tmp_path):
    ckpt = tmp_path / 'mobile_sam.pt'
    ckpt.write_bytes(b'original-weights')
    same = tmp_path / 'model.onnx'
    with mock.patch.dict(sys.modules, {'torch': None}):
        assert exporter.main([
            '--checkpoint', str(ckpt),
            '--encoder-out', str(same),
            '--decoder-out', str(same),
        ]) != 0
        assert exporter.main([
            '--checkpoint', str(ckpt),
            '--encoder-out', str(ckpt),
            '--decoder-out', str(tmp_path / 'dec.onnx'),
        ]) != 0
    assert ckpt.read_bytes() == b'original-weights'
    hardlink = tmp_path / 'ckpt_link.onnx'
    try:
        os.link(ckpt, hardlink)
    except OSError:
        return
    with mock.patch.dict(sys.modules, {'torch': None}):
        assert exporter.main([
            '--checkpoint', str(ckpt),
            '--encoder-out', str(hardlink),
            '--decoder-out', str(tmp_path / 'dec2.onnx'),
        ]) != 0
    assert ckpt.read_bytes() == b'original-weights'


@pytest.mark.parametrize('version', [
    '2.5.1',
    '2.0.1',
    '2.6.0rc1',
    '2.6.0a0',
    '2.6.0.dev20250101',
    'unknown',
])
def test_allow_unverified_checkpoint_rejects_unsafe_torch_version(tmp_path, version):
    fake_ckpt = tmp_path / 'custom.pt'
    fake_ckpt.write_bytes(b'custom-bytes')

    fake_load = mock.Mock(side_effect=AssertionError('torch.load must not be called'))
    fake_torch = types.ModuleType('torch')
    fake_torch.__version__ = version
    fake_torch.load = fake_load

    with mock.patch.dict(sys.modules, {'torch': fake_torch}):
        with pytest.raises(ValueError, match='CVE-2025-32434'):
            exporter.load_verified_mobile_sam(str(fake_ckpt), allow_unverified=True)
    assert fake_load.call_count == 0


def test_load_verified_mobile_sam_uses_single_immutable_snapshot_no_toctou(tmp_path):
    import builtins

    ckpt = tmp_path / 'official.pt'
    verified_bytes = b'verified-snapshot-payload'
    tampered_bytes = b'replaced-after-verify-pay'
    assert len(verified_bytes) == len(tampered_bytes)
    ckpt.write_bytes(verified_bytes)

    # Independent Git blob SHA-1 computation (not calling exporter.git_blob_sha1).
    expected_sha = hashlib.sha1(
        ('blob %d\0' % len(verified_bytes)).encode('ascii') + verified_bytes
    ).hexdigest()
    seen_streams = []
    open_count = {'n': 0}
    real_open = builtins.open
    real_git_blob_sha1 = exporter.git_blob_sha1

    def counting_open(file, *args, **kwargs):
        if os.path.abspath(str(file)) == os.path.abspath(str(ckpt)):
            open_count['n'] += 1
        return real_open(file, *args, **kwargs)

    def digest_then_tamper_disk(data):
        digest = real_git_blob_sha1(data)
        # Replace file on disk RIGHT AFTER digest verification, BEFORE torch.load.
        ckpt.write_bytes(tampered_bytes)
        return digest

    def fake_torch_load(stream, *, map_location=None, weights_only=None):
        assert isinstance(stream, io.BytesIO)
        assert map_location == 'cpu'
        assert weights_only is True
        payload = stream.read()
        seen_streams.append(payload)
        return {'ok': True}

    fake_torch = types.ModuleType('torch')
    fake_torch.__version__ = '2.6.0'
    fake_torch.load = fake_torch_load

    class _FakeSam:
        def __init__(self):
            self.loaded = None

        def load_state_dict(self, state):
            self.loaded = state

        def eval(self):
            return self

    fake_mobile_sam = types.ModuleType('mobile_sam')
    fake_mobile_sam.sam_model_registry = {'vit_t': lambda checkpoint=None: _FakeSam()}

    with mock.patch.object(exporter, 'OFFICIAL_MOBILE_SAM_SIZE_BYTES', len(verified_bytes)), \
         mock.patch.object(exporter, 'OFFICIAL_MOBILE_SAM_GIT_BLOB_SHA1', expected_sha), \
         mock.patch.object(exporter, 'git_blob_sha1', side_effect=digest_then_tamper_disk), \
         mock.patch.object(builtins, 'open', side_effect=counting_open), \
         mock.patch.dict(sys.modules, {'torch': fake_torch, 'mobile_sam': fake_mobile_sam}):
        sam, sha256 = exporter.load_verified_mobile_sam(str(ckpt), allow_unverified=False)

    assert open_count['n'] == 1
    assert seen_streams == [verified_bytes]
    assert sam.loaded == {'ok': True}
    assert sha256 == hashlib.sha256(verified_bytes).hexdigest()


def test_real_checkpoint_provenance_if_supplied():
    ckpt = os.environ.get('LABELIMG_TEST_SAM_CHECKPOINT')
    if not ckpt:
        pytest.skip('UNVERIFIED (LABELIMG_TEST_SAM_CHECKPOINT not supplied)')
    sha256 = _verify_checkpoint_provenance_offline(ckpt)
    print('VERIFIED official MobileSAM checkpoint_sha256=%s' % sha256)


# ---------------------------------------------------------------------------
# Tier 1b: actual exporter -> MobileSamBackend parity (no checkpoint needed)
# ---------------------------------------------------------------------------

def test_tier1b_exporter_to_backend_parity(tmp_path):
    missing = _missing_pkgs(TIER1B_PKGS)
    if missing:
        pytest.skip('UNVERIFIED (missing Tier 1b packages: %s)' % ', '.join(missing))

    import numpy as np
    import torch
    import torch.nn as nn

    class _ToyPeLayer(nn.Module):
        def forward_with_coords(self, coords, image_size):
            # Deterministic linear projection into 256-d embedding space.
            norm_x = coords[..., 0:1] / float(image_size[1])
            norm_y = coords[..., 1:2] / float(image_size[0])
            base = torch.cat([norm_x, norm_y, torch.ones_like(norm_x) * 0.25], dim=-1)
            return base.repeat(1, 1, 86)[..., :256]

    class _ToyPromptEncoder(nn.Module):
        def __init__(self):
            super(_ToyPromptEncoder, self).__init__()
            self.input_image_size = (exporter.INPUT_SIZE, exporter.INPUT_SIZE)
            self.image_embedding_size = (64, 64)
            self.pe_layer = _ToyPeLayer()
            self.not_a_point_embed = nn.Embedding(1, 256)
            self.point_embeddings = nn.ModuleList([nn.Embedding(1, 256) for _ in range(4)])
            self.mask_downscaling = nn.Conv2d(1, 256, kernel_size=4, stride=4)
            self.no_mask_embed = nn.Embedding(1, 256)
            self.register_buffer('_dense_pe', torch.zeros((1, 256, 64, 64), dtype=torch.float32))
            with torch.no_grad():
                self.not_a_point_embed.weight.fill_(-1.0)
                for i, emb in enumerate(self.point_embeddings):
                    emb.weight.fill_(float(i + 1) * 0.1)
                self.no_mask_embed.weight.fill_(0.05)

        def get_dense_pe(self):
            return self._dense_pe

        def forward(self, points=None, boxes=None, masks=None):
            sparse = torch.empty((1, 0, 256), dtype=torch.float32)
            if points is not None:
                coords, labels = points
                coords = coords + 0.5
                pe = self.pe_layer.forward_with_coords(coords, self.input_image_size)
                is_pad = (labels == -1).unsqueeze(-1)
                pe = torch.where(is_pad, torch.zeros_like(pe), pe)
                pe = pe + is_pad.to(pe.dtype) * self.not_a_point_embed.weight
                for lbl in range(4):
                    pe = pe + (labels == lbl).unsqueeze(-1).to(pe.dtype) * self.point_embeddings[lbl].weight
                sparse = torch.cat([sparse, pe], dim=1)
            if boxes is not None:
                bc = boxes.reshape(-1, 2, 2) + 0.5
                bpe = self.pe_layer.forward_with_coords(bc, self.input_image_size)
                bpe = bpe.clone()
                bpe[:, 0, :] += self.point_embeddings[2].weight
                bpe[:, 1, :] += self.point_embeddings[3].weight
                sparse = torch.cat([sparse, bpe], dim=1)
            if masks is not None:
                dense = self.mask_downscaling(masks)
            else:
                dense = self.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(1, -1, 64, 64)
            return sparse, dense

    class _ToyEncoder(nn.Module):
        def forward(self, image):
            mean_val = image.mean(dim=(2, 3), keepdim=True)[:, :1, :, :]
            return mean_val.expand(image.shape[0], 256, 64, 64).contiguous()

    class _ToyMaskDecoder(nn.Module):
        def forward(self,
                    image_embeddings,
                    image_pe,
                    sparse_prompt_embeddings,
                    dense_prompt_embeddings,
                    multimask_output=True):
            # Each token produces a distinct spatial mask driven by prompt coordinates:
            # token 0 (excluded when multimask_output=True) has highest score 0.99.
            # token 2 (multimask index 1, score 0.85) shifts its disk center using the
            # first prompt's encoded (norm_x, norm_y) channels so prompt propagation,
            # token selection, and spatial postprocessing are all genuinely verified.
            grid = torch.linspace(0.0, 1.0, 256, dtype=torch.float32)
            yy, xx = torch.meshgrid(grid, grid, indexing='ij')
            # Aggregate ALL prompt tokens (coords + label/pad embeddings) so missing pad,
            # wrong bg label, or wrong box corners shift the output mask measurably.
            sp = sparse_prompt_embeddings[0]
            cx = torch.clamp(0.15 + 0.70 * torch.sigmoid(sp[:, 0].mean() * 1.5 + sp[:, 0].sum() * 0.2), 0.15, 0.85)
            cy = torch.clamp(0.15 + 0.70 * torch.sigmoid(sp[:, 1].mean() * 1.5 + sp[:, 1].sum() * 0.2), 0.15, 0.85)
            # Keep image_embeddings and dense_prompt_embeddings live in the ONNX graph.
            live_bias = (image_embeddings.mean() + dense_prompt_embeddings.mean()) * 1e-6
            # Distinct spatial regions for each token (radius ~0.12 -> ~24-40 px on 333x200).
            t0 = 1.0 - (((xx - 0.1) ** 2 + (yy - 0.1) ** 2) * 80.0) + live_bias
            t1 = 1.0 - (((xx - 0.2) ** 2 + (yy - 0.8) ** 2) * 80.0) + live_bias
            t2 = 1.0 - (((xx - cx) ** 2 + (yy - cy) ** 2) * 60.0) + live_bias
            t3 = 1.0 - (((xx - 0.8) ** 2 + (yy - 0.2) ** 2) * 80.0) + live_bias
            all_masks = torch.stack([t0, t1, t2, t3], dim=0).unsqueeze(0)
            all_iou = torch.tensor([[0.99, 0.40, 0.85, 0.20]], dtype=torch.float32)
            if multimask_output:
                return all_masks[:, 1:, :, :], all_iou[:, 1:]
            return all_masks[:, :1, :, :], all_iou[:, :1]

    class _ToySam(nn.Module):
        def __init__(self):
            super(_ToySam, self).__init__()
            self.image_encoder = _ToyEncoder()
            self.prompt_encoder = _ToyPromptEncoder()
            self.mask_decoder = _ToyMaskDecoder()

    sam = _ToySam()
    sam.eval()
    wrapper = exporter._build_decoder_onnx_wrapper(sam)
    wrapper.eval()

    # Prompt-encoding parity (points-only with single -1 pad, box-only, box+points).
    with torch.no_grad():
        pts_only = torch.tensor([[[100.0, 120.0], [0.0, 0.0]]], dtype=torch.float32)
        lbl_only = torch.tensor([[1.0, -1.0]], dtype=torch.float32)
        ref_pts, _ = sam.prompt_encoder(points=(pts_only, lbl_only), boxes=None, masks=None)
        wrap_pts = wrapper._embed_points(pts_only, lbl_only)
        assert np.allclose(ref_pts.numpy(), wrap_pts.numpy(), atol=1e-6)

        box_tensor = torch.tensor([[40.0, 50.0, 200.0, 180.0]], dtype=torch.float32)
        box_pts = torch.tensor([[[40.0, 50.0], [200.0, 180.0]]], dtype=torch.float32)
        box_lbl = torch.tensor([[2.0, 3.0]], dtype=torch.float32)
        ref_box, _ = sam.prompt_encoder(points=None, boxes=box_tensor, masks=None)
        wrap_box = wrapper._embed_points(box_pts, box_lbl)
        assert np.allclose(ref_box.numpy(), wrap_box.numpy(), atol=1e-6)

        both_pts = torch.tensor([[[100.0, 120.0], [40.0, 50.0], [200.0, 180.0]]], dtype=torch.float32)
        both_lbl = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32)
        ref_both, _ = sam.prompt_encoder(
            points=(both_pts[:, :1, :], both_lbl[:, :1]),
            boxes=box_tensor,
            masks=None,
        )
        wrap_both = wrapper._embed_points(both_pts, both_lbl)
        assert np.allclose(ref_both.numpy(), wrap_both.numpy(), atol=1e-6)

        # Multimask-selection parity: single-mask token 0 (0.99) excluded, token 2 (0.85) chosen.
        masks_t, iou_t, low_res_t = wrapper(
            torch.zeros((1, 256, 64, 64), dtype=torch.float32),
            pts_only,
            lbl_only,
            torch.zeros((1, 1, 256, 256), dtype=torch.float32),
            torch.zeros((1,), dtype=torch.float32),
            torch.tensor([200.0, 333.0], dtype=torch.float32),
        )
        assert tuple(iou_t.shape) == (1, 3)
        assert tuple(low_res_t.shape) == (1, 3, 256, 256)
        assert tuple(masks_t.shape) == (1, 3, 200, 333)
        assert int(torch.argmax(iou_t[0]).item()) == 1
        assert abs(float(iou_t[0, 1].item()) - 0.85) < 1e-6

    enc_path = str(tmp_path / 'toy_encoder.onnx')
    dec_path = str(tmp_path / 'toy_decoder.onnx')
    exporter.export_mobile_sam(sam, enc_path, dec_path, opset=17)
    exporter.verify_exported_pair(enc_path, dec_path)

    from libs.inference.mask_utils import is_simple_polygon
    from libs.inference.mobile_sam import MobileSamBackend, _sam_resize_geometry
    from libs.inference.types import SegPrompt

    backend = MobileSamBackend(model_path=enc_path, decoder_model_path=dec_path)
    try:
        orig_w, orig_h = 333, 200
        img = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)
        new_w, new_h, scale_x, scale_y = _sam_resize_geometry(orig_w, orig_h, exporter.INPUT_SIZE)

        centroids = []
        prompt_cases = (
            SegPrompt(points=[(90.0, 60.0, 1)]),
            SegPrompt(points=[(90.0, 60.0, 1), (220.0, 130.0, 0)]),
            SegPrompt(
                points=[(150.0, 100.0, 1), (20.0, 20.0, 0)],
                box=(50.0, 40.0, 260.0, 160.0),
            ),
        )
        for prompt in prompt_cases:
            mask = backend.segment(img, prompt)
            assert abs(mask.score - 0.85) < 1e-5
            assert mask.polygon and is_simple_polygon(mask.polygon)

            # Compare exported ONNX mask directly against native PyTorch reference path.
            with torch.no_grad():
                ref_emb = sam.image_encoder(torch.zeros((1, 3, 1024, 1024), dtype=torch.float32))
                pt_coords = [[float(x) * scale_x, float(y) * scale_y] for x, y, _l in prompt.points]
                pt_labels = [float(1 if l else 0) for _x, _y, l in prompt.points]
                if prompt.box is not None:
                    x1, y1, x2, y2 = prompt.box
                    box_t = torch.tensor(
                        [[x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y]],
                        dtype=torch.float32,
                    )
                    ref_pts = torch.tensor([pt_coords], dtype=torch.float32)
                    ref_lbl = torch.tensor([pt_labels], dtype=torch.float32)
                else:
                    box_t = None
                    pt_coords.append([0.0, 0.0])
                    pt_labels.append(-1.0)
                    ref_pts = torch.tensor([pt_coords], dtype=torch.float32)
                    ref_lbl = torch.tensor([pt_labels], dtype=torch.float32)
                sp, dp = sam.prompt_encoder(points=(ref_pts, ref_lbl), boxes=box_t, masks=None)
                lr_ref, iou_ref = sam.mask_decoder(
                    image_embeddings=ref_emb,
                    image_pe=sam.prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sp,
                    dense_prompt_embeddings=dp,
                    multimask_output=True,
                )
                best_idx = int(torch.argmax(iou_ref[0]).item())
                assert best_idx == 1  # token 2 selected, token 0 excluded
                up_ref = torch.nn.functional.interpolate(
                    lr_ref[:, best_idx:best_idx + 1],
                    size=(exporter.INPUT_SIZE, exporter.INPUT_SIZE),
                    mode='bilinear',
                    align_corners=False,
                )
                crop_ref = up_ref[..., :new_h, :new_w]
                full_ref = torch.nn.functional.interpolate(
                    crop_ref, size=(orig_h, orig_w), mode='bilinear', align_corners=False
                )[0, 0].numpy() > 0.0

            onnx_mask = _rasterize_polygon(mask.polygon, orig_w, orig_h)
            inter = int(np.logical_and(full_ref, onnx_mask).sum())
            union = int(np.logical_or(full_ref, onnx_mask).sum())
            iou = inter / float(union) if union else 0.0
            assert iou >= 0.90, 'Tier 1b ONNX vs PyTorch mask IoU %.4f < 0.90' % iou

            centroids.append(_polygon_centroid(mask.polygon))

        # Verify points-only, points+bg, and box+points produce distinct spatial outputs.
        assert math.hypot(centroids[1][0] - centroids[0][0], centroids[1][1] - centroids[0][1]) > 5.0
        assert math.hypot(centroids[2][0] - centroids[0][0], centroids[2][1] - centroids[0][1]) > 10.0
    finally:
        backend.close()


# ---------------------------------------------------------------------------
# Tier 2: official weights end-to-end vs mobile_sam.SamPredictor
# ---------------------------------------------------------------------------

def test_real_mobile_sam_checkpoint_end_to_end(tmp_path):
    ckpt = os.environ.get('LABELIMG_TEST_SAM_CHECKPOINT')
    if not ckpt:
        pytest.skip('UNVERIFIED (LABELIMG_TEST_SAM_CHECKPOINT not supplied)')

    # Always verify provenance offline BEFORE checking optional export packages.
    _verify_checkpoint_provenance_offline(ckpt)

    missing = _missing_pkgs(TIER2_PKGS)
    if missing:
        pytest.skip(
            'UNVERIFIED (checkpoint provenance verified, standalone torch/onnx export env unavailable: %s)'
            % ', '.join(missing)
        )

    import numpy as np
    from mobile_sam import SamPredictor

    from libs.inference.mask_utils import is_simple_polygon
    from libs.inference.mobile_sam import MobileSamBackend
    from libs.inference.types import SegPrompt

    sam_model, checkpoint_sha256 = exporter.load_verified_mobile_sam(ckpt, allow_unverified=False)

    orig_w, orig_h = 333, 200
    image = np.full((orig_h, orig_w, 3), 24, dtype=np.uint8)
    image[40:120, 200:280, :] = 235
    prompt_x, prompt_y = 240.0, 80.0

    predictor = SamPredictor(sam_model)
    predictor.set_image(image)
    ref_masks, ref_scores, _ = predictor.predict(
        point_coords=np.array([[prompt_x, prompt_y]], dtype=np.float32),
        point_labels=np.array([1], dtype=np.int32),
        multimask_output=True,
    )
    best_ref_idx = int(np.argmax(ref_scores))
    ref_mask = ref_masks[best_ref_idx].astype(bool)

    from libs.inference.mask_utils import mask_to_polygon
    ref_poly = mask_to_polygon(ref_mask.astype(np.float32), threshold=0.5)
    assert ref_poly and is_simple_polygon(ref_poly)

    enc_path = tmp_path / 'mobile_sam_encoder.onnx'
    dec_path = tmp_path / 'mobile_sam_decoder.onnx'
    exporter.export_mobile_sam(sam_model, str(enc_path), str(dec_path), opset=17)

    backend = MobileSamBackend(model_path=str(enc_path), decoder_model_path=str(dec_path))
    try:
        onnx_res = backend.segment(image, SegPrompt(points=[(prompt_x, prompt_y, 1)]))
    finally:
        backend.close()

    onnx_poly = onnx_res.polygon
    assert onnx_poly and is_simple_polygon(onnx_poly)

    onnx_mask = _rasterize_polygon(onnx_poly, orig_w, orig_h)
    inter = int(np.logical_and(ref_mask, onnx_mask).sum())
    union = int(np.logical_or(ref_mask, onnx_mask).sum())
    iou = inter / float(union) if union else 0.0
    assert iou >= 0.95, 'Mask IoU %.4f < 0.95' % iou

    rx = [p[0] for p in ref_poly]
    ry = [p[1] for p in ref_poly]
    ox = [p[0] for p in onnx_poly]
    oy = [p[1] for p in onnx_poly]
    max_edge_diff = max(
        abs(min(rx) - min(ox)),
        abs(max(rx) - max(ox)),
        abs(min(ry) - min(oy)),
        abs(max(ry) - max(oy)),
    )
    assert max_edge_diff <= 2.0, 'BBox max edge diff %.3f > 2.0 px' % max_edge_diff

    rcx, rcy = _polygon_centroid(ref_poly)
    ocx, ocy = _polygon_centroid(onnx_poly)
    centroid_dist = math.hypot(rcx - ocx, rcy - ocy)
    assert centroid_dist <= 2.0, 'Centroid dist %.3f > 2.0 px' % centroid_dist

    assert _point_in_polygon(prompt_x, prompt_y, onnx_poly)

    print('checkpoint_sha256=%s' % checkpoint_sha256)
    print('encoder_sha256=%s' % _sha256_file(enc_path))
    print('decoder_sha256=%s' % _sha256_file(dec_path))
    print('iou=%.4f max_edge_diff=%.3f centroid_dist=%.3f' % (iou, max_edge_diff, centroid_dist))


# ---------------------------------------------------------------------------
# Optional custom pre-exported ONNX smoke (never earns Tier 2 PASS)
# ---------------------------------------------------------------------------

def test_custom_preexported_onnx_smoke_if_supplied():
    enc = os.environ.get('LABELIMG_TEST_SAM_ENCODER')
    dec = os.environ.get('LABELIMG_TEST_SAM_DECODER')
    if not (enc and dec):
        pytest.skip('Custom pre-exported ONNX pair not supplied')
    missing = _missing_pkgs(('onnxruntime', 'numpy'))
    if missing:
        pytest.skip('UNVERIFIED (missing %s)' % ', '.join(missing))
    exporter.verify_exported_pair(enc, dec)
