# Third-party notices

This inventory covers third-party software in the published **v1.8.6-fork.7 Windows exe**. Run this command on the published `labelImg.exe` to list the PyInstaller archive's table of contents (TOC, 260 entries for this build).

```shell
python -c "from PyInstaller.archive.readers import CArchiveReader; import sys; print('\n'.join(sorted(CArchiveReader(sys.argv[1]).toc.keys())))" labelImg.exe
```

Match the TOC entries to the package, PyInstaller, and Python versions in the **Install dependencies** step log of the [Release workflow run 47286832806](https://github.com/youngunghan/labelImg/actions/runs/47286832806) on `youngunghan/labelImg` for tag `v1.8.6-fork.7`. Re-derive this inventory from a fresh TOC listing and workflow log whenever the build changes.

| Component | Version in fork.7 | License | Upstream URL | Corresponding source |
| --- | --- | --- | --- | --- |
| CPython (`python312.dll`, `python3.dll`, and the Python standard library) | 3.12.10 | PSF-2.0 | [Python](https://www.python.org/) | [CPython 3.12.10 source release](https://www.python.org/downloads/release/python-31210/) |
| PyQt5 (`QtCore`, `QtGui`, and `QtWidgets` extensions) | 5.15.11 | GPL v3 / Riverbank commercial | [Riverbank PyQt](https://www.riverbankcomputing.com/software/pyqt/) | [PyQt5 5.15.11 release files](https://pypi.org/project/PyQt5/5.15.11/#files) |
| PyQt5-sip (`PyQt5/sip.cp312-win_amd64.pyd`) | 12.20.1 | See upstream | [Riverbank SIP](https://www.riverbankcomputing.com/software/sip/) | [PyQt5-sip 12.20.1 release files](https://pypi.org/project/PyQt5-sip/12.20.1/#files) |
| Qt via PyQt5-Qt5 (modules and plugin families below) | 5.15.2 | LGPL v3 for the Qt modules listed below. See upstream for individual plugins and bundled dependencies. | [Qt](https://www.qt.io/) | [Qt 5.15.2 source archive](https://download.qt.io/archive/qt/5.15/5.15.2/single/) |
| lxml (native extensions and Schematron resources) | 6.2.1 | BSD-3-Clause, with exceptions — ElementTree-derived code (e.g. `lxml/_elementpath`) and the bundled ISO Schematron resources (`isoschematron` RNG/XSL files) carry their own notices; see upstream `LICENSES.txt`. | [lxml](https://lxml.de/) | [lxml 6.2.1 release files](https://pypi.org/project/lxml/6.2.1/#files) |
| NumPy (native extensions and DLLs in `numpy.libs/`, listed below) | 2.5.5 | BSD-3-Clause for NumPy. DLLs have their own terms. | [NumPy](https://numpy.org/) | [NumPy 2.5.5 release files](https://pypi.org/project/numpy/2.5.5/#files) |
| OpenBLAS (`numpy.libs/libscipy_openblas64_-*.dll`) | Build version unidentified | BSD-3-Clause | [OpenBLAS](https://www.openblas.net/) | [OpenBLAS source repository](https://github.com/OpenMathLib/OpenBLAS) |
| ONNX Runtime (`onnxruntime.dll`, `onnxruntime_providers_shared.dll`, and the Python extension) | 1.32.0 | MIT. The archive includes `onnxruntime/ThirdPartyNotices.txt`. | [ONNX Runtime](https://onnxruntime.ai/) | [ONNX Runtime v1.32.0 source](https://github.com/microsoft/onnxruntime/tree/v1.32.0) |
| Microsoft Visual C++ runtime (`msvcp140.dll`, `MSVCP140_1.dll`, `vcruntime140.dll`, `vcruntime140_1.dll`, and `numpy.libs/msvcp140-*.dll`) | Build version unidentified | Microsoft redistributable terms | [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) | See upstream for redistributable binaries |
| Microsoft Universal CRT and Windows API shims (`ucrtbase.dll`, `api-ms-win-crt-*.dll`, and `api-ms-win-core-*.dll`) | Build version unidentified | Microsoft redistributable terms | [Microsoft Universal CRT deployment](https://learn.microsoft.com/en-us/cpp/windows/universal-crt-deployment) | See upstream for redistributable binaries |
| ANGLE built as part of Qt (`libEGL.dll` and `libGLESv2.dll` under `PyQt5/Qt5/bin/`) | Build version unidentified | BSD-3-Clause | [ANGLE](https://chromium.googlesource.com/angle/angle/) | `qtbase/src/3rdparty/angle` in the [Qt 5.15.2 source archive](https://download.qt.io/archive/qt/5.15/5.15.2/single/) |
| Microsoft Direct3D shader compiler (`d3dcompiler_47.dll` under `PyQt5/Qt5/bin/`, Microsoft binary) | Build version unidentified | See upstream | [Microsoft Direct3D](https://learn.microsoft.com/en-us/windows/win32/direct3d) | See upstream |
| Qt's prebuilt software OpenGL, Mesa llvmpipe (`opengl32sw.dll` under `PyQt5/Qt5/bin/`) | Build version unidentified | See upstream | [Mesa llvmpipe](https://docs.mesa3d.org/drivers/llvmpipe.html) | Source is outside the Qt source archive. See upstream. |
| OpenSSL (`libcrypto-3.dll`, `libssl-3.dll`) | 3 series, exact version unidentified | Apache-2.0 | [OpenSSL](https://openssl-library.org/) | [OpenSSL source releases](https://github.com/openssl/openssl/releases) |
| libffi (`libffi-8.dll`) | Build version unidentified | See upstream | [libffi](https://sourceware.org/libffi/) | [libffi source repository](https://github.com/libffi/libffi) |
| PyInstaller bootloader | 6.22.3 | GPL v2 with the PyInstaller bootloader exception | [PyInstaller](https://pyinstaller.org/) | [PyInstaller v6.22.3 bootloader source](https://github.com/pyinstaller/pyinstaller/tree/v6.22.3/bootloader) |
| PyInstaller runtime modules bundled in the archive (`pyimod0*` and `pyi_rth_*` TOC entries) | 6.22.3 | See upstream for license terms | [PyInstaller](https://pyinstaller.org/) | [PyInstaller v6.22.3 source](https://github.com/pyinstaller/pyinstaller/tree/v6.22.3) |

## Qt DLLs and plugins

- Modules in `PyQt5/Qt5/bin/`: `Qt5Core.dll`, `Qt5DBus.dll`, `Qt5Gui.dll`, `Qt5Network.dll`, `Qt5Qml.dll`, `Qt5QmlModels.dll`, `Qt5Quick.dll`, `Qt5Svg.dll`, `Qt5WebSockets.dll`, and `Qt5Widgets.dll`.
- Plugin families in `PyQt5/Qt5/plugins/` include `generic` (TUIO touch), `iconengines` (SVG), `imageformats` (GIF, ICNS, ICO, JPEG, SVG, TGA, TIFF, WBMP, and WebP), `platforms` (minimal, offscreen, WebGL, and Windows), `platformthemes` (XDG desktop portal), and `styles` (Windows Vista). The archive also contains Qt translation files.

## Native libraries in the lxml and NumPy wheels

The TOC lists lxml extension modules and has no separate libxml2 or libxslt entries. It gives no version information for libraries linked into those extensions.

The NumPy wheel supplies `numpy.libs/libscipy_openblas64_-4e39871015dc1470c682dc512497ee22.dll` and `numpy.libs/msvcp140-a4c2229bdc2a2a630acdc095b4d86008.dll`. The archive also includes the NumPy wheel's license files under `numpy-2.5.5.dist-info/licenses/`.
