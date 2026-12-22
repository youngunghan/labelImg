## Summary
Describe what changed and why.

## Verification
- [ ] `python -m libs.build_resources --check` passed
- [ ] `QT_QPA_PLATFORM=offscreen python -m pytest tests -q` passed
- [ ] `ruff check .` passed
- [ ] `README.rst` and `CONTRIBUTING.rst` validated with zero `docutils` warnings (`report_level=2`)
- [ ] Documentation citations/anchors updated if cited lines moved (`tests/test_doc_citations.py`)

## Compliance & Safety Checklist
- [ ] No model weights or unattributed third-party assets added
- [ ] No generated `libs/resources.py` or local settings files committed
- [ ] Backward compatibility / format changes documented if applicable
