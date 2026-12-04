# Third-party notices

This inventory covers third-party software in the published **v1.8.6-fork.7 Windows exe**. The PyInstaller `CArchiveReader` table-of-contents (TOC) listing (`fork7_toc.txt`, 260 entries) identifies archive members. The release workflow log (`fork7_build_versions.txt`) provides the pip `Successfully installed` line and the PyInstaller and Python build versions. The inventory uses the log to match versions to components identified in the archive. Re-derive this inventory from a fresh TOC listing and workflow log whenever the build changes.

| Component | Version in fork.7 | License | Upstream URL | Corresponding source |
| --- | --- | --- | --- | --- |
| CPython (`python312.dll`, `python3.dll`, and the Python standard library) | 3.12.10 | PSF-2.0 | [Python](https://www.python.org/) | [CPython 3.12.10 source release](https://www.python.org/downloads/release/python-31210/) |
| PyQt5 (`QtCore`, `QtGui`, and `QtWidgets` extensions) | 5.15.11 | GPL v3 / Riverbank commercial | [Riverbank PyQt](https://www.riverbankcomputing.com/software/pyqt/) | [PyQt5 5.15.11 release files](https://pypi.org/project/PyQt5/5.15.11/#files) |
| PyQt5-sip (`PyQt5/sip.cp312-win_amd64.pyd`) | 12.20.1 | See upstream | [Riverbank SIP](https://www.riverbankcomputing.com/software/sip/) | [PyQt5-sip 12.20.1 release files](https://pypi.org/project/PyQt5-sip/12.20.1/#files) |
| Qt via PyQt5-Qt5 (modules and plugin families below) | 5.15.2 | LGPL v3 for the Qt modules listed below. See upstream for individual plugins and bundled dependencies. | [Qt](https://www.qt.io/) | [Qt 5.15.2 source archive](https://download.qt.io/archive/qt/5.15/5.15.2/single/) |
| lxml (native extensions and Schematron resources) | 6.2.1 | BSD-3-Clause | [lxml](https://lxml.de/) | [lxml 6.2.1 release files](https://pypi.org/project/lxml/6.2.1/#files) |
| NumPy (native extensions and DLLs in `numpy.libs/`, listed below) | 2.5.5 | BSD-3-Clause for NumPy. DLLs have their own terms. | [NumPy](https://numpy.org/) | [NumPy 2.5.5 release files](https://pypi.org/project/numpy/2.5.5/#files) |
| OpenBLAS (`numpy.libs/libscipy_openblas64_-*.dll`) | Build version unidentified | BSD-3-Clause | [OpenBLAS](https://www.openblas.net/) | [OpenBLAS source repository](https://github.com/OpenMathLib/OpenBLAS) |
| ONNX Runtime (`onnxruntime.dll`, `onnxruntime_providers_shared.dll`, and the Python extension) | 1.32.0 | MIT. The archive includes `onnxruntime/ThirdPartyNotices.txt`. | [ONNX Runtime](https://onnxruntime.ai/) | [ONNX Runtime v1.32.0 source](https://github.com/microsoft/onnxruntime/tree/v1.32.0) |
| Microsoft Visual C++ runtime (`msvcp140.dll`, `MSVCP140_1.dll`, `vcruntime140.dll`, `vcruntime140_1.dll`, and `numpy.libs/msvcp140-*.dll`) | Build version unidentified | Microsoft redistributable terms | [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) | See upstream for redistributable binaries |
| Microsoft Universal CRT and Windows API shims (`ucrtbase.dll`, `api-ms-win-crt-*.dll`, and `api-ms-win-core-*.dll`) | Build version unidentified | Microsoft redistributable terms | [Microsoft Universal CRT deployment](https://learn.microsoft.com/en-us/cpp/windows/universal-crt-deployment) | See upstream for redistributable binaries |
| Microsoft Direct3D shader compiler (`d3dcompiler_47.dll` under `PyQt5/Qt5/bin/`) | Build version unidentified | See upstream | [Microsoft Direct3D](https://learn.microsoft.com/en-us/windows/win32/direct3d) | See upstream |
| OpenSSL (`libcrypto-3.dll`, `libssl-3.dll`) | 3 series, exact version unidentified | Apache-2.0 | [OpenSSL](https://openssl-library.org/) | [OpenSSL source releases](https://github.com/openssl/openssl/releases) |
| libffi (`libffi-8.dll`) | Build version unidentified | See upstream | [libffi](https://sourceware.org/libffi/) | [libffi source repository](https://github.com/libffi/libffi) |
| PyInstaller bootloader | 6.22.3 | GPL v2 with the PyInstaller bootloader exception | [PyInstaller](https://pyinstaller.org/) | [PyInstaller v6.22.3 bootloader source](https://github.com/pyinstaller/pyinstaller/tree/v6.22.3/bootloader) |

## Qt DLLs and plugins

- Modules in `PyQt5/Qt5/bin/`: `Qt5Core.dll`, `Qt5DBus.dll`, `Qt5Gui.dll`, `Qt5Network.dll`, `Qt5Qml.dll`, `Qt5QmlModels.dll`, `Qt5Quick.dll`, `Qt5Svg.dll`, `Qt5WebSockets.dll`, and `Qt5Widgets.dll`.
- Additional DLLs in that directory: `d3dcompiler_47.dll`, `libEGL.dll`, `libGLESv2.dll`, and `opengl32sw.dll`. See the [Qt 5.15.2 source archive](https://download.qt.io/archive/qt/5.15/5.15.2/single/) for license and source information for the graphics libraries shipped with Qt. Their exact builds are unidentified in the supplied inputs.
- Plugin families in `PyQt5/Qt5/plugins/` include `generic` (TUIO touch), `iconengines` (SVG), `imageformats` (GIF, ICNS, ICO, JPEG, SVG, TGA, TIFF, WBMP, and WebP), `platforms` (minimal, offscreen, WebGL, and Windows), `platformthemes` (XDG desktop portal), and `styles` (Windows Vista). The archive also contains Qt translation files.

## Native libraries in the lxml and NumPy wheels

The TOC lists lxml extension modules and has no separate libxml2 or libxslt entries. It gives no version information for libraries linked into those extensions.

The NumPy wheel supplies `numpy.libs/libscipy_openblas64_-4e39871015dc1470c682dc512497ee22.dll` and `numpy.libs/msvcp140-a4c2229bdc2a2a630acdc095b4d86008.dll`. The archive also includes the NumPy wheel's license files under `numpy-2.5.5.dist-info/licenses/`.
