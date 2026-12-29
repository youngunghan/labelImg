# Legacy `build-tools/` (Deprecated)

The inherited Python 2 / Qt4 / PyInstaller v2.1 build scripts (`run-in-container.sh`,
`envsetup.sh`, `build-for-pypi.sh`, `build-windows-binary.sh`,
`build-ubuntu-binary.sh`, `build-for-macos.sh`) have been removed because this
fork supports Python 3.8+ and PySide6 (Qt6) only.

Use the current packaging and release definitions instead:

- Build & install guide: [docs/how-to/install-and-build.md](../docs/how-to/install-and-build.md)
- Windows executable spec: [labelImg.spec](../labelImg.spec)
- Python packaging metadata: [pyproject.toml](../pyproject.toml) / [setup.py](../setup.py)
- Release workflow: [.github/workflows/release.yml](../.github/workflows/release.yml)
