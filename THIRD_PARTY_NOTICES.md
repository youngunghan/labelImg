# Third-party notices

This inventory describes the Windows executable built from
`requirements/release-windows-py312.txt`. The Windows release attaches
`labelImg-third-party-notices.zip` with the collected licence texts and an index
of the components in the final `labelImg.exe`, including the CPython build
version and the Windows DLL file versions and SHA256 hashes. The index also
records version evidence for the fetched licence files.

The release pins Windows Python 3.12.10 and the dependencies resolved for
`v1.8.6-fork.7`. The licence manifest records the archive match patterns and
licence sources used by the release workflow.
[Release workflow run 47286832806](https://github.com/youngunghan/labelImg/actions/runs/47286832806)

The ZIP attaches Qt 5.15.2 bundled-code notices for the entries included in
`QT_ATTRIBUTION_ENUMERATION.tsv`. The index records each entry's host DLLs.
The enumeration and its cross-engine review identify the bundled code. The
release gate checks the manifest and final executable for consistency with
that enumeration.

| Component | Version | License | Upstream and corresponding source |
| --- | --- | --- | --- |
| CPython and its standard library | 3.12.10 | PSF-2.0 | [CPython 3.12.10 source release](https://www.python.org/downloads/release/python-31210/) |
| zlib via CPython | 1.3.1 (inferred from CPython build inputs) | zlib licence | [zlib source](https://github.com/python/cpython-source-deps/tree/zlib-1.3.1) |
| Expat via CPython | 2.7.1 (inferred from CPython source) | MIT | [Expat in CPython](https://github.com/python/cpython/tree/v3.12.10/Modules/expat) |
| bzip2 via CPython | 1.0.8 (inferred from CPython build inputs) | See the attached licence file | [bzip2 source](https://github.com/python/cpython-source-deps/tree/bzip2-1.0.8) |
| libmpdec via CPython | Bundled version (inferred from CPython source) | BSD-2-Clause | [libmpdec in CPython](https://github.com/python/cpython/tree/v3.12.10/Modules/_decimal/libmpdec) |
| liblzma (XZ Utils) via CPython | 5.2.5 (inferred from CPython build inputs) | public domain (upstream attribution record attached) | [XZ Utils source](https://github.com/python/cpython-source-deps/tree/xz-5.2.5) |
| SQLite (supplemental CPython source attribution) | 3.49.1 (from CPython build inputs) | public domain (upstream attribution record attached) | [SQLite source](https://github.com/python/cpython-source-deps/tree/sqlite-3.49.1.0) |
| PyQt5 | 5.15.11 | GPL v3 / Riverbank commercial | [Riverbank PyQt](https://www.riverbankcomputing.com/software/pyqt/), [PyQt5 5.15.11 release files](https://pypi.org/project/PyQt5/5.15.11/#files) |
| PyQt5-sip | 12.20.1 | See the attached licence files | [Riverbank SIP](https://www.riverbankcomputing.com/software/sip/), [PyQt5-sip 12.20.1 release files](https://pypi.org/project/PyQt5-sip/12.20.1/#files) |
| Qt via PyQt5-Qt5 | 5.15.2 | LGPL v3 for Qt. The index lists attached notices for enumerated bundled code, including public domain (upstream attribution record attached) entries. | [Qt 5.15.2 source archive](https://download.qt.io/archive/qt/5.15/5.15.2/single/) |
| lxml, including its Schematron resources | 6.2.1 | BSD-3-Clause, with exceptions for ElementTree-derived code and ISO Schematron resources | [lxml](https://lxml.de/), [lxml 6.2.1 release files](https://pypi.org/project/lxml/6.2.1/#files) |
| libxml2 and libxslt via lxml | See the index | See the attached licence files | [lxml 6.2.1 release files](https://pypi.org/project/lxml/6.2.1/#files) |
| libiconv via lxml | 1.19 (inferred from lxml wheel build inputs) | GNU Lesser General Public License v2.1 | [libiconv 1.19 source archive](https://ftp.gnu.org/pub/gnu/libiconv/libiconv-1.19.tar.gz) |
| zlib via lxml | 1.4 (inferred from lxml wheel build inputs) | See the attached licence file | [zlib v1.4 source](https://github.com/madler/zlib/tree/v1.4) |
| NumPy | 2.5.5 | BSD-3-Clause for NumPy. See the attached licence files for the DLLs. | [NumPy](https://numpy.org/), [NumPy 2.5.5 release files](https://pypi.org/project/numpy/2.5.5/#files) |
| OpenBLAS via NumPy | See the index | BSD-3-Clause | [OpenBLAS](https://www.openblas.net/), [OpenBLAS source repository](https://github.com/OpenMathLib/OpenBLAS) |
| GCC runtime via NumPy | See the index | See the attached licence files | [GCC releases](https://gcc.gnu.org/releases.html) |
| ONNX Runtime | 1.32.0 | MIT. Its attached `ThirdPartyNotices.txt` covers bundled components, including C++ FlatBuffers. | [ONNX Runtime](https://onnxruntime.ai/), [ONNX Runtime v1.32.0 source](https://github.com/microsoft/onnxruntime/tree/v1.32.0) |
| protobuf | 7.36.2 | See the attached licence files | [protobuf 7.36.2 release files](https://pypi.org/project/protobuf/7.36.2/#files) |
| packaging | 26.4 | See the attached licence files | [packaging 26.4 release files](https://pypi.org/project/packaging/26.4/#files) |
| setuptools | 84.2.1 | See the attached licence files | [setuptools 84.2.1 release files](https://pypi.org/project/setuptools/84.2.1/#files) |
| Microsoft Visual C++ runtime (`msvcp140*.dll`, `vcruntime140*.dll` and related DLLs) | See the index | Notice-only. No licence text attached. | [Visual Studio 2022 redistribution terms](https://learn.microsoft.com/en-us/visualstudio/releases/2022/redistribution) |
| Microsoft Universal CRT (`ucrtbase.dll`) and Windows API shims | See the index | Notice-only. No licence text attached. | [Microsoft Universal CRT deployment](https://learn.microsoft.com/en-us/cpp/windows/universal-crt-deployment) |
| Microsoft Direct3D shader compiler (`d3dcompiler_47.dll`) | See the index | Notice-only. No licence text attached. | [Windows SDK redistribution terms](https://learn.microsoft.com/en-us/legal/windows-sdk/redist) |
| ANGLE (`libEGL.dll`, `libGLESv2.dll`) | Bundled version (inferred from Qt 5.15.2 attribution) | See the attached licence files | [Qt 5.15.2 source archive, `qtbase/src/3rdparty/angle`](https://download.qt.io/archive/qt/5.15/5.15.2/single/) |
| Mesa llvmpipe and LLVM (`opengl32sw.dll`) | Mesa 12.0.0-rc2 / LLVM 3.6.2 (inferred from Qt build evidence) | See the attached licence files | [Mesa 12.0.0-rc2 source](https://gitlab.freedesktop.org/mesa/mesa/-/tree/mesa-12.0.0-rc2), [LLVM 3.6.2 source](https://github.com/llvm/llvm-project/tree/llvmorg-3.6.2/llvm) |
| OpenSSL | 3.0.16 (inferred from CPython build inputs, checked against PE file versions when present) | Apache-2.0 | [OpenSSL 3.0.16 source](https://github.com/openssl/openssl/tree/openssl-3.0.16) |
| libffi (`libffi-8.dll`) | 3.4.4 (inferred from CPython build inputs, checked against the PE file version when present) | See the attached licence file | [libffi 3.4.4 source](https://github.com/libffi/libffi/tree/v3.4.4) |
| PyInstaller bootloader | 6.22.3 | GPL v2 with the PyInstaller bootloader exception | [PyInstaller](https://pyinstaller.org/), [PyInstaller v6.22.3 bootloader source](https://github.com/pyinstaller/pyinstaller/tree/v6.22.3/bootloader) |
| PyInstaller runtime modules | 6.22.3 | See the attached licence files | [PyInstaller](https://pyinstaller.org/), [PyInstaller v6.22.3 source](https://github.com/pyinstaller/pyinstaller/tree/v6.22.3) |

The build environment also pins pyinstaller-hooks-contrib 2026.10,
altgraph 0.17.5, pefile 2024.8.26 and pywin32-ctypes 0.2.3 for the
PyInstaller build. The index lists the files that the final archive contains.

## Binary distribution acknowledgements

This software is based in part on the work of the Independent JPEG Group.

This software is based in part on the work of the FreeType Team, including
FreeType and grayraster. <https://www.freetype.org/>

**This program uses the libiconv library, statically linked into lxml's
extension. The library and its use are covered by the GNU Lesser General
Public License, version 2.1 (GNU LGPL 2.1).** The licence text is in
`licenses/libiconv/libiconv-1.19/COPYING.LIB` in this ZIP.
[libiconv 1.19 source archive](https://ftp.gnu.org/pub/gnu/libiconv/libiconv-1.19.tar.gz)
