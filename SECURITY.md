# Security Policy

## Supported Versions

This fork (`youngunghan/labelImg`) maintains the current `1.8.6+fork.x` line on `master`.
Upstream `HumanSignal/labelImg` was archived in February 2024 and is no longer maintained.

| Version | Supported |
| --- | --- |
| `1.8.6+fork.x` (`master`) | Yes |
| Older fork releases / upstream `<= 1.8.6` | No |

## Reporting a Vulnerability

- **Owner / Security Contact**: `@youngunghan` (`https://github.com/youngunghan/labelImg`)
- **Primary Private Channel**: Use GitHub Private Vulnerability Reporting at
  `https://github.com/youngunghan/labelImg/security/advisories/new`.
- **Fallback Private Channel**: If Private Vulnerability Reporting is unavailable, send a
  confidential email to `hyulives@gmail.com`. Please do not post exploit details in a public issue.

Please include:
- Affected version or commit SHA
- OS, Python version, and install mode (source, pip wheel, or Windows release `.exe`)
- Minimal reproduction steps and expected vs. actual impact

## Response Targets

- Initial acknowledgment target: within 7 days (best effort)
- Coordinated disclosure: please allow reasonable time for a fix and release before public disclosure

## Security Scope

In scope:
- Local annotation/settings parsers (`libs/yolo_io.py`, `libs/create_ml_io.py`, `libs/pascal_voc_io.py`, `libs/coco_io.py`, `libs/settings.py`)
- ONNX model loading and metadata parsing (`libs/inference/yolo_onnx.py`)
- Resource compilation (`libs/build_resources.py`) and packaging/release supply chain (`.github/workflows/ci.yml`, `.github/workflows/release.yml`, `tools/release_checksums.py`, `labelImg.spec`)

Out of scope:
- Arbitrary third-party `.onnx` model weights supplied by the user
- Local workstation compromise by a same-account attacker
