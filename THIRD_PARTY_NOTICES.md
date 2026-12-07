# Third-party notices

This inventory describes the Windows executable built from
`requirements/release-windows-py312.txt`. The Windows release attaches
`labelImg-third-party-notices.zip` with the full licence texts and an index
of the components in the final `labelImg.exe`, including the CPython build
version and the Windows DLL file versions and SHA256 hashes.

The dependency pins come from the Windows Python 3.12.10 release build for
`v1.8.6-fork.7`. The licence manifest records the archive match patterns and
licence sources used by the release workflow.
[Release workflow run 47286832806](https://github.com/youngunghan/labelImg/actions/runs/47286832806)

| Component | Version | License | Upstream and corresponding source |
| --- | --- | --- | --- |
| CPython and its standard library | 3.12 (3.12.10 in the reference build) | PSF-2.0 | [Python](https://www.python.org/), [CPython 3.12.10 source release](https://www.python.org/downloads/release/python-31210/) |
| PyQt5 | 5.15.11 | GPL v3 / Riverbank commercial | [Riverbank PyQt](https://www.riverbankcomputing.com/software/pyqt/), [PyQt5 5.15.11 release files](https://pypi.org/project/PyQt5/5.15.11/#files) |
| PyQt5-sip | 12.20.1 | See the attached licence files | [Riverbank SIP](https://www.riverbankcomputing.com/software/sip/), [PyQt5-sip 12.20.1 release files](https://pypi.org/project/PyQt5-sip/12.20.1/#files) |
| Qt via PyQt5-Qt5 | 5.15.2 | LGPL v3 for the Qt modules. See the attached licence files for individual plugins and bundled dependencies. | [Qt](https://www.qt.io/), [Qt 5.15.2 source archive](https://download.qt.io/archive/qt/5.15/5.15.2/single/) |
| lxml, including its Schematron resources | 6.2.1 | BSD-3-Clause, with exceptions for ElementTree-derived code and ISO Schematron resources | [lxml](https://lxml.de/), [lxml 6.2.1 release files](https://pypi.org/project/lxml/6.2.1/#files) |
| libxml2, libxslt and other native libraries in lxml | See the index | See the attached licence files | [lxml 6.2.1 release files](https://pypi.org/project/lxml/6.2.1/#files) |
| NumPy | 2.5.5 | BSD-3-Clause for NumPy. See the attached licence files for the DLLs. | [NumPy](https://numpy.org/), [NumPy 2.5.5 release files](https://pypi.org/project/numpy/2.5.5/#files) |
| OpenBLAS via NumPy | See the index | BSD-3-Clause | [OpenBLAS](https://www.openblas.net/), [OpenBLAS source repository](https://github.com/OpenMathLib/OpenBLAS) |
| GCC runtime via NumPy | See the index | See the attached licence files | [GCC releases](https://gcc.gnu.org/releases.html) |
| ONNX Runtime | 1.32.0 | MIT. See its attached `ThirdPartyNotices.txt` for bundled components. | [ONNX Runtime](https://onnxruntime.ai/), [ONNX Runtime v1.32.0 source](https://github.com/microsoft/onnxruntime/tree/v1.32.0) |
| flatbuffers | 25.12.19 | See the attached licence files | [FlatBuffers v25.12.19 source](https://github.com/google/flatbuffers/tree/v25.12.19) |
| protobuf | 7.36.2 | See the attached licence files | [protobuf 7.36.2 release files](https://pypi.org/project/protobuf/7.36.2/#files) |
| packaging | 26.4 | See the attached licence files | [packaging 26.4 release files](https://pypi.org/project/packaging/26.4/#files) |
| setuptools | 84.2.1 | See the attached licence files | [setuptools 84.2.1 release files](https://pypi.org/project/setuptools/84.2.1/#files) |
| Microsoft Visual C++ runtime | See the index | Microsoft redistributable terms | [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) |
| Microsoft Universal CRT and Windows API shims | See the index | Microsoft redistributable terms | [Microsoft Universal CRT deployment](https://learn.microsoft.com/en-us/cpp/windows/universal-crt-deployment) |
| ANGLE built as part of Qt (`libEGL.dll`, `libGLESv2.dll`) | Via Qt 5.15.2 | BSD-3-Clause | [ANGLE](https://chromium.googlesource.com/angle/angle/), [Qt source archive, `qtbase/src/3rdparty/angle`](https://download.qt.io/archive/qt/5.15/5.15.2/single/) |
| Microsoft Direct3D shader compiler (`d3dcompiler_47.dll`) | See the index | See the attached licence files | [Microsoft Direct3D](https://learn.microsoft.com/en-us/windows/win32/direct3d) |
| Mesa llvmpipe (`opengl32sw.dll`) | See the index | See the attached licence files | [Mesa llvmpipe](https://docs.mesa3d.org/drivers/llvmpipe.html) |
| OpenSSL | 3 series | Apache-2.0 | [OpenSSL](https://openssl-library.org/), [OpenSSL source releases](https://github.com/openssl/openssl/releases) |
| libffi (`libffi-8.dll`) | 8 ABI | See the attached licence files | [libffi](https://sourceware.org/libffi/), [libffi source repository](https://github.com/libffi/libffi) |
| PyInstaller bootloader | 6.22.3 | GPL v2 with the PyInstaller bootloader exception | [PyInstaller](https://pyinstaller.org/), [PyInstaller v6.22.3 bootloader source](https://github.com/pyinstaller/pyinstaller/tree/v6.22.3/bootloader) |
| PyInstaller runtime modules | 6.22.3 | See the attached licence files | [PyInstaller](https://pyinstaller.org/), [PyInstaller v6.22.3 source](https://github.com/pyinstaller/pyinstaller/tree/v6.22.3) |

The build environment also pins pyinstaller-hooks-contrib 2026.10,
altgraph 0.17.5, pefile 2024.8.26 and pywin32-ctypes 0.2.3 for the
PyInstaller build. The index lists the files that the final archive contains.
