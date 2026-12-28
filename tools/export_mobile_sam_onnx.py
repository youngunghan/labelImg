#!/usr/bin/env python
# -*- coding: utf8 -*-
"""Offline MobileSAM PyTorch -> ONNX exporter and contract verifier.

This is a standalone CLI helper for an optional export environment.  It is
never imported by ``labelImg``, ``libs/``, or default tests/CI, and it has
**zero** module-level ``torch``, ``onnx``, ``timm``, or ``mobile_sam`` imports
so offline checkpoint-provenance checks run even without the export stack.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import io
import os
import re
import sys
from typing import Any, List, Optional, Tuple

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

# Pinned upstream provenance: ChaoningZhang/MobileSAM
# commit a509aac54fdd7af59f843135f2f7cee307283c88, weights/mobile_sam.pt
OFFICIAL_MOBILE_SAM_REPO = 'ChaoningZhang/MobileSAM'
OFFICIAL_MOBILE_SAM_COMMIT = 'a509aac54fdd7af59f843135f2f7cee307283c88'
OFFICIAL_MOBILE_SAM_PATH = 'weights/mobile_sam.pt'
OFFICIAL_MOBILE_SAM_SIZE_BYTES = 40728226
OFFICIAL_MOBILE_SAM_GIT_BLOB_SHA1 = '7ef2d090979fd9853adf17b7a99c8b94a1c5a6a7'

_SAFE_TORCH_VERSION_RE = re.compile(r'^(\d+)\.(\d+)\.(\d+)(?:\+[A-Za-z0-9._-]+)?$')


def git_blob_sha1(data: bytes) -> str:
    """Compute the Git blob SHA-1 digest of raw immutable bytes."""
    header = ('blob %d\0' % len(data)).encode('ascii')
    return hashlib.sha1(header + data).hexdigest()


def _require_safe_torch_version(version_str: str) -> None:
    """Enforce PyTorch >= 2.6.0 final release for unverified checkpoints (CVE-2025-32434)."""
    match = _SAFE_TORCH_VERSION_RE.match(str(version_str or '').strip())
    if not match:
        raise ValueError(
            'Refusing unverified checkpoint: unparseable or prerelease torch version %r '
            '(requires final release >= 2.6.0 for CVE-2025-32434 protection).'
            % (version_str,)
        )
    major, minor, patch = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
    if (major, minor, patch) < (2, 6, 0):
        raise ValueError(
            'Refusing unverified checkpoint: torch %s is older than 2.6.0 '
            '(CVE-2025-32434 protection).'
            % (version_str,)
        )


def _read_checkpoint_snapshot(checkpoint_path: str, *, allow_unverified: bool = False) -> bytes:
    """Read a checkpoint file once into immutable bytes and verify provenance."""
    if not checkpoint_path or not os.path.isfile(checkpoint_path):
        raise FileNotFoundError('MobileSAM checkpoint not found: %r' % (checkpoint_path,))
    with open(checkpoint_path, 'rb') as handle:
        if allow_unverified:
            data = handle.read()
        else:
            data = handle.read(OFFICIAL_MOBILE_SAM_SIZE_BYTES + 1)

    if not allow_unverified:
        if len(data) != OFFICIAL_MOBILE_SAM_SIZE_BYTES:
            raise ValueError(
                'Checkpoint size mismatch: got %d bytes, expected %d bytes '
                '(%s@%s %s). Pass --allow-unverified-checkpoint only for local trusted weights.'
                % (
                    len(data),
                    OFFICIAL_MOBILE_SAM_SIZE_BYTES,
                    OFFICIAL_MOBILE_SAM_REPO,
                    OFFICIAL_MOBILE_SAM_COMMIT,
                    OFFICIAL_MOBILE_SAM_PATH,
                )
            )
        digest = git_blob_sha1(data)
        if digest != OFFICIAL_MOBILE_SAM_GIT_BLOB_SHA1:
            raise ValueError(
                'Checkpoint Git blob SHA-1 mismatch: got %s, expected %s '
                '(%s@%s %s). Pass --allow-unverified-checkpoint only for local trusted weights.'
                % (
                    digest,
                    OFFICIAL_MOBILE_SAM_GIT_BLOB_SHA1,
                    OFFICIAL_MOBILE_SAM_REPO,
                    OFFICIAL_MOBILE_SAM_COMMIT,
                    OFFICIAL_MOBILE_SAM_PATH,
                )
            )
    return data


def load_verified_mobile_sam(checkpoint_path: str,
                             *,
                             allow_unverified: bool = False) -> Tuple[Any, str]:
    """Load MobileSAM ``vit_t`` from a single immutable byte snapshot.

    Verifies pinned upstream size and Git blob SHA-1 **before** importing
    ``torch`` when ``allow_unverified`` is False.  Always deserializes from
    ``io.BytesIO(data)`` with ``weights_only=True`` (never reopening the path).
    Returns ``(sam_model, checkpoint_sha256)``.
    """
    data = _read_checkpoint_snapshot(checkpoint_path, allow_unverified=allow_unverified)
    checkpoint_sha256 = hashlib.sha256(data).hexdigest()

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            'PyTorch is required to load MobileSAM checkpoints. '
            'Install in a separate export env: pip install "torch>=2.0,<3.0" onnx timm mobile-sam'
        ) from exc

    if allow_unverified:
        _require_safe_torch_version(getattr(torch, '__version__', ''))

    if 'weights_only' not in inspect.signature(torch.load).parameters:
        raise RuntimeError(
            'Installed torch.load does not support weights_only=True; refusing unsafe deserialization.'
        )

    try:
        from mobile_sam import sam_model_registry
    except ImportError as exc:
        raise RuntimeError(
            'mobile_sam is required to load vit_t checkpoints. '
            'Install in a separate export env: pip install timm git+https://github.com/ChaoningZhang/MobileSAM.git'
        ) from exc

    sam = sam_model_registry['vit_t'](checkpoint=None)
    state_dict = torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
    sam.load_state_dict(state_dict)
    sam.eval()
    return sam, checkpoint_sha256


def _build_decoder_onnx_wrapper(sam_model: Any) -> Any:
    """Build an inline TorchScript-ONNX-traceable MobileSAM decoder wrapper.

    Reimplements upstream ``SamOnnxModel._embed_points`` and ``_embed_masks``
    exactly (never calling ``prompt_encoder(points=..., boxes=None)`` directly,
    which would double-pad the ``-1`` point supplied by ``MobileSamBackend``).
    Exports the 3 multimask tokens ``1..3`` (``multimask_output=True``).
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _SamDecoderOnnxWrapper(nn.Module):
        def __init__(self, model: Any, img_size: int = INPUT_SIZE) -> None:
            super(_SamDecoderOnnxWrapper, self).__init__()
            self.prompt_encoder = model.prompt_encoder
            self.mask_decoder = model.mask_decoder
            self.img_size = int(img_size)
            self.pe_layer = model.prompt_encoder.pe_layer
            self.not_a_point_embed = model.prompt_encoder.not_a_point_embed
            self.point_embeddings = model.prompt_encoder.point_embeddings
            self.mask_downscaling = model.prompt_encoder.mask_downscaling
            self.no_mask_embed = model.prompt_encoder.no_mask_embed
            self.input_image_size = model.prompt_encoder.input_image_size
            self.image_embedding_size = getattr(
                model.prompt_encoder, 'image_embedding_size', (64, 64)
            )

        def _embed_points(self, point_coords, point_labels):
            coords = point_coords + 0.5
            point_embedding = self.pe_layer.forward_with_coords(coords, self.input_image_size)
            dtype = point_embedding.dtype

            is_pad = (point_labels == -1).unsqueeze(-1)
            point_embedding = torch.where(
                is_pad, torch.zeros_like(point_embedding), point_embedding
            )
            point_embedding = point_embedding + is_pad.to(dtype) * self.not_a_point_embed.weight
            point_embedding = (
                point_embedding
                + (point_labels == 0).unsqueeze(-1).to(dtype) * self.point_embeddings[0].weight
            )
            point_embedding = (
                point_embedding
                + (point_labels == 1).unsqueeze(-1).to(dtype) * self.point_embeddings[1].weight
            )
            point_embedding = (
                point_embedding
                + (point_labels == 2).unsqueeze(-1).to(dtype) * self.point_embeddings[2].weight
            )
            point_embedding = (
                point_embedding
                + (point_labels == 3).unsqueeze(-1).to(dtype) * self.point_embeddings[3].weight
            )
            return point_embedding

        def _embed_masks(self, mask_input, has_mask_input):
            flag = has_mask_input.reshape(-1, 1, 1, 1).to(mask_input.dtype)
            no_mask = self.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(
                mask_input.shape[0],
                -1,
                self.image_embedding_size[0],
                self.image_embedding_size[1],
            )
            return flag * self.mask_downscaling(mask_input) + (1.0 - flag) * no_mask

        def _postprocess_masks(self, low_res_masks, orig_im_size):
            upsampled = F.interpolate(
                low_res_masks,
                size=(self.img_size, self.img_size),
                mode='bilinear',
                align_corners=False,
            )
            orig_h = orig_im_size[0]
            orig_w = orig_im_size[1]
            scale = float(self.img_size) / torch.maximum(orig_h, orig_w)
            new_h = torch.clamp((orig_h * scale + 0.5).to(torch.int64), min=1, max=self.img_size)
            new_w = torch.clamp((orig_w * scale + 0.5).to(torch.int64), min=1, max=self.img_size)
            cropped = upsampled[..., :new_h, :new_w]
            out_h = torch.clamp(orig_h.to(torch.int64), min=1)
            out_w = torch.clamp(orig_w.to(torch.int64), min=1)
            return F.interpolate(
                cropped,
                size=(out_h, out_w),
                mode='bilinear',
                align_corners=False,
            )

        def forward(self,
                    image_embeddings,
                    point_coords,
                    point_labels,
                    mask_input,
                    has_mask_input,
                    orig_im_size):
            sparse_embeddings = self._embed_points(point_coords, point_labels)
            dense_embeddings = self._embed_masks(mask_input, has_mask_input)
            low_res_masks, iou_predictions = self.mask_decoder(
                image_embeddings=image_embeddings,
                image_pe=self.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=True,
            )
            masks = self._postprocess_masks(low_res_masks, orig_im_size)
            return masks, iou_predictions, low_res_masks

    return _SamDecoderOnnxWrapper(sam_model, img_size=INPUT_SIZE)


def _canonical_path(path: str) -> str:
    return os.path.normcase(os.path.realpath(os.path.abspath(path)))


def _paths_collide(path_a: str, path_b: str) -> bool:
    if _canonical_path(path_a) == _canonical_path(path_b):
        return True
    try:
        if os.path.exists(path_a) and os.path.exists(path_b):
            return os.path.samefile(path_a, path_b)
    except OSError:
        return False
    return False


def _check_output_paths(encoder_path: str,
                        decoder_path: str,
                        checkpoint_path: Optional[str] = None) -> None:
    if _paths_collide(encoder_path, decoder_path):
        raise ValueError(
            'Encoder and decoder output paths must differ (both resolve to %s).' % encoder_path
        )
    if checkpoint_path:
        if _paths_collide(encoder_path, checkpoint_path) or _paths_collide(decoder_path, checkpoint_path):
            raise ValueError(
                'Output path must not overwrite the source checkpoint (%s).' % checkpoint_path
            )


def export_mobile_sam(sam_model: Any,
                      encoder_path: str,
                      decoder_path: str,
                      *,
                      opset: int = 17) -> Tuple[str, str]:
    """Export a MobileSAM-compatible PyTorch model to encoder/decoder ONNX files."""
    _check_output_paths(encoder_path, decoder_path)
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            'PyTorch is required to export ONNX models. '
            'Install in a separate export env: pip install "torch>=2.0,<3.0" onnx'
        ) from exc

    try:
        import onnx  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            'The onnx package is required to export ONNX models. '
            'Install in a separate export env: pip install "torch>=2.0,<3.0" onnx'
        ) from exc

    export_kwargs = {
        'opset_version': int(opset),
        'do_constant_folding': True,
    }
    if 'dynamo' in inspect.signature(torch.onnx.export).parameters:
        export_kwargs['dynamo'] = False

    sam_model.eval()
    encoder_dir = os.path.dirname(os.path.abspath(encoder_path))
    decoder_dir = os.path.dirname(os.path.abspath(decoder_path))
    if encoder_dir:
        os.makedirs(encoder_dir, exist_ok=True)
    if decoder_dir:
        os.makedirs(decoder_dir, exist_ok=True)

    dummy_image = torch.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            sam_model.image_encoder,
            dummy_image,
            encoder_path,
            input_names=[ENCODER_INPUT_NAME],
            output_names=[ENCODER_OUTPUT_NAME],
            **export_kwargs,
        )

    decoder_wrapper = _build_decoder_onnx_wrapper(sam_model)
    decoder_wrapper.eval()
    dummy_emb = torch.zeros((1, 256, 64, 64), dtype=torch.float32)
    dummy_coords = torch.zeros((1, 2, 2), dtype=torch.float32)
    dummy_labels = torch.tensor([[1.0, -1.0]], dtype=torch.float32)
    dummy_mask_in = torch.zeros((1, 1, 256, 256), dtype=torch.float32)
    dummy_has_mask = torch.zeros((1,), dtype=torch.float32)
    dummy_orig_size = torch.tensor([200.0, 333.0], dtype=torch.float32)

    with torch.no_grad():
        torch.onnx.export(
            decoder_wrapper,
            (
                dummy_emb,
                dummy_coords,
                dummy_labels,
                dummy_mask_in,
                dummy_has_mask,
                dummy_orig_size,
            ),
            decoder_path,
            input_names=list(DECODER_INPUT_NAMES),
            output_names=list(DECODER_OUTPUT_NAMES),
            dynamic_axes={
                'point_coords': {1: 'num_points'},
                'point_labels': {1: 'num_points'},
                'masks': {2: 'orig_height', 3: 'orig_width'},
            },
            **export_kwargs,
        )

    return encoder_path, decoder_path


def verify_exported_pair(encoder_path: str, decoder_path: str) -> None:
    """Exercise an exported ONNX pair through ``MobileSamBackend``."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    import numpy as np

    from libs.inference.mask_utils import is_simple_polygon
    from libs.inference.mobile_sam import MobileSamBackend
    from libs.inference.types import SegPrompt

    backend = MobileSamBackend(model_path=encoder_path, decoder_model_path=decoder_path)
    try:
        for orig_w, orig_h in ((333, 200), (256, 256), (180, 311)):
            image = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)
            emb = backend.embed(image)
            prompts = (
                SegPrompt(points=[(orig_w * 0.5, orig_h * 0.5, 1)]),
                SegPrompt(points=[
                    (orig_w * 0.5, orig_h * 0.5, 1),
                    (orig_w * 0.55, orig_h * 0.5, 1),
                    (orig_w * 0.1, orig_h * 0.1, 0),
                ]),
                SegPrompt(
                    points=[
                        (orig_w * 0.5, orig_h * 0.5, 1),
                        (orig_w * 0.1, orig_h * 0.1, 0),
                    ],
                    box=(orig_w * 0.2, orig_h * 0.2, orig_w * 0.8, orig_h * 0.8),
                ),
            )
            for prompt in prompts:
                mask = backend.segment(image, prompt, embedding=emb)
                if not (0.0 <= mask.score <= 1.0):
                    raise AssertionError('Invalid mask score %r' % (mask.score,))
                if mask.polygon:
                    if not is_simple_polygon(mask.polygon):
                        raise AssertionError(
                            'Exported pair produced non-simple polygon for %dx%d'
                            % (orig_w, orig_h)
                        )
                    for px, py in mask.polygon:
                        if not (0.0 <= px <= float(orig_w) and 0.0 <= py <= float(orig_h)):
                            raise AssertionError(
                                'Polygon vertex (%r, %r) out of bounds %dx%d'
                                % (px, py, orig_w, orig_h)
                            )
    finally:
        backend.close()


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Export MobileSAM (vit_t) PyTorch weights to labelImg ONNX pair.'
    )
    parser.add_argument('--checkpoint', required=True, help='Path to mobile_sam.pt')
    parser.add_argument(
        '--encoder-out',
        default='data/models/mobile_sam_encoder.onnx',
        help='Output path for encoder ONNX',
    )
    parser.add_argument(
        '--decoder-out',
        default='data/models/mobile_sam_decoder.onnx',
        help='Output path for decoder ONNX',
    )
    parser.add_argument('--opset', type=int, default=17, help='ONNX opset version (default: 17)')
    parser.add_argument(
        '--verify',
        action='store_true',
        help='Run MobileSamBackend contract verification on the exported ONNX pair',
    )
    parser.add_argument(
        '--allow-unverified-checkpoint',
        action='store_true',
        help='Allow non-official checkpoint (requires torch final release >= 2.6.0)',
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)
    try:
        _check_output_paths(args.encoder_out, args.decoder_out, checkpoint_path=args.checkpoint)
        sam_model, checkpoint_sha256 = load_verified_mobile_sam(
            args.checkpoint,
            allow_unverified=args.allow_unverified_checkpoint,
        )
        export_mobile_sam(sam_model, args.encoder_out, args.decoder_out, opset=args.opset)
        if args.verify:
            verify_exported_pair(args.encoder_out, args.decoder_out)
        print('Exported MobileSAM ONNX pair successfully.')
        print('checkpoint_sha256=%s' % checkpoint_sha256)
        print('encoder=%s' % args.encoder_out)
        print('decoder=%s' % args.decoder_out)
        return 0
    except Exception as exc:  # noqa: BLE001
        print('ERROR: %s' % exc, file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
