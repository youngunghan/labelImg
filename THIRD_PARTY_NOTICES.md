# Third-party notices

This inventory describes the Windows `onedir` release built from
`requirements/release-windows-py312.txt`. The Windows release publishes
`labelImg-windows-x86_64.zip` (containing `labelImg/labelImg.exe`, unpacked
`labelImg/_internal/` shared libraries and data, `labelImg/LICENSE`, and
`labelImg/THIRD_PARTY_NOTICES.md`) alongside `labelImg-third-party-notices.zip`
with the collected licence texts and an `index.json` inventory of the bundle,
including `bundle_mode: "onedir"`, `exe_sha256`, `base_library_sha256`, the
CPython build version, and Windows DLL file versions and SHA256 hashes. The
Linux release publishes `labelImg-linux-x86_64.tar.gz` (matching `onedir`
layout) alongside `labelImg-linux-x86_64-third-party-notices.zip`. The index
also records version evidence for the fetched licence files.

The release pins Windows Python 3.12.10 and `PySide6-Essentials==6.9.2` /
`shiboken6==6.9.2` (Qt 6.9.2). The licence manifest records the archive match
patterns and licence sources used by the release workflow.

The ZIP attaches Qt 6.9.2 bundled-code notices for the entries included in
`QT_ATTRIBUTION_ENUMERATION.tsv` (covering both Windows and Linux decisions).
The index records each entry's host DLLs/SOs, `module_owners`, and
`msvc_source_hashes` (Windows) or `cpython_binary_hashes` (Linux). The
enumeration and its cross-engine review identify the bundled code. The release
gate checks the manifest and final executable for consistency with that
enumeration.

| Component | Version | License | Upstream and corresponding source |
| --- | --- | --- | --- |
| CPython and its standard library | 3.12.10 | PSF-2.0 | [CPython 3.12.10 source release](https://www.python.org/downloads/release/python-31210/) |
| zlib via CPython | 1.3.1 (inferred from CPython build inputs) | zlib licence | [zlib source](https://github.com/python/cpython-source-deps/tree/zlib-1.3.1) |
| Expat via CPython | 2.7.1 (inferred from CPython source) | MIT | [Expat in CPython](https://github.com/python/cpython/tree/v3.12.10/Modules/expat) |
| bzip2 via CPython | 1.0.8 (inferred from CPython build inputs) | See the attached licence file | [bzip2 source](https://github.com/python/cpython-source-deps/tree/bzip2-1.0.8) |
| libmpdec via CPython | Bundled version (inferred from CPython source) | BSD-2-Clause | [libmpdec in CPython](https://github.com/python/cpython/tree/v3.12.10/Modules/_decimal/libmpdec) |
| liblzma (XZ Utils) via CPython | 5.2.5 (inferred from CPython build inputs) | public domain (upstream attribution record attached) | [XZ Utils source](https://github.com/python/cpython-source-deps/tree/xz-5.2.5) |
| PySide6-Essentials | 6.9.2 | LGPL v3 / GPL v3 (commercial optional) | [Qt for Python](https://doc.qt.io/qtforpython-6/), [PySide6-Essentials 6.9.2 release files](https://pypi.org/project/PySide6-Essentials/6.9.2/#files), [Qt 6.9.2 source archive](https://download.qt.io/archive/qt/6.9/6.9.2/single/) |
| shiboken6 | 6.9.2 | LGPL v3 / GPL v3 | [Qt for Python](https://doc.qt.io/qtforpython-6/), [shiboken6 6.9.2 release files](https://pypi.org/project/shiboken6/6.9.2/#files) |
| Qt via PySide6-Essentials | 6.9.2 | LGPL v3 for Qt. The index lists attached notices for enumerated bundled code (Windows and Linux, including Linux ICU 73.2 and `public-domain` `qt_attribution.json` entries `md4`/`md5`). | [Qt 6.9.2 source archive](https://download.qt.io/archive/qt/6.9/6.9.2/single/) |
| lxml, including its Schematron resources | 6.2.1 | BSD-3-Clause, with exceptions for ElementTree-derived code and ISO Schematron resources | [lxml](https://lxml.de/), [lxml 6.2.1 release files](https://pypi.org/project/lxml/6.2.1/#files) |
| libxml2 and libxslt via lxml | See the index | See the attached licence files | [lxml 6.2.1 release files](https://pypi.org/project/lxml/6.2.1/#files) |
| libiconv via lxml | 1.19 (inferred from lxml wheel build inputs) | GNU Lesser General Public License v2.1 | [libiconv 1.19 source archive](https://ftp.gnu.org/pub/gnu/libiconv/libiconv-1.19.tar.gz) |
| zlib via lxml | 1.4 (inferred from lxml wheel build inputs) | See the attached licence file | [zlib v1.4 source](https://github.com/madler/zlib/tree/v1.4) |
| NumPy | 2.5.5 | BSD-3-Clause for NumPy. See the attached licence files for the DLLs. | [NumPy](https://numpy.org/), [NumPy 2.5.5 release files](https://pypi.org/project/numpy/2.5.5/#files) |
| OpenBLAS via NumPy | See the index | BSD-3-Clause | [OpenBLAS](https://www.openblas.net/), [OpenBLAS source repository](https://github.com/OpenMathLib/OpenBLAS) |
| GCC runtime via NumPy | See the index | See the attached licence files | [GCC releases](https://gcc.gnu.org/releases.html) |
| ONNX Runtime | 1.32.0 | MIT. Its attached `ThirdPartyNotices.txt` covers bundled components, including C++ FlatBuffers. | [ONNX Runtime](https://onnxruntime.ai/), [ONNX Runtime v1.32.0 source](https://github.com/microsoft/onnxruntime/tree/v1.32.0) |
| Microsoft Visual C++ runtime (`msvcp140*.dll`, `vcruntime140*.dll` and related DLLs) | Pinned VS x64 Redistributable (`>= 14.40`, see the index) | Notice-only. No licence text attached. | [Visual Studio 2022 redistribution terms](https://learn.microsoft.com/en-us/visualstudio/releases/2022/redistribution) |
| Microsoft Universal CRT (`ucrtbase.dll`) and Windows API shims | See the index | Notice-only. No licence text attached. | [Microsoft Universal CRT deployment](https://learn.microsoft.com/en-us/cpp/windows/universal-crt-deployment) |
| Mesa llvmpipe and LLVM (`PySide6/opengl32sw.dll`) | Mesa 11.2.2 / LLVM 3.6.2 (verified by `opengl32sw.dll` SHA-256 `44c05806...`) | See the attached licence files | [Mesa 11.2.2 source](https://gitlab.freedesktop.org/mesa/mesa/-/tree/mesa-11.2.2), [LLVM 3.6.2 source](https://github.com/llvm/llvm-project/tree/llvmorg-3.6.2/llvm) |
| ICU (Linux Qt 6.9.2 wheel only) | 73.2 | Unicode-3.0 | [ICU release-73-2 source](https://github.com/unicode-org/icu/tree/release-73-2/icu4c) |
| OpenSSL | 3.0.16 (inferred from CPython build inputs, checked against PE file versions when present) | Apache-2.0 | [OpenSSL 3.0.16 source](https://github.com/openssl/openssl/tree/openssl-3.0.16) |
| libffi (`libffi-8.dll`) | 3.4.4 (inferred from CPython build inputs, checked against the PE file version when present) | See the attached licence file | [libffi 3.4.4 source](https://github.com/libffi/libffi/tree/v3.4.4) |
| PyInstaller bootloader | 6.22.3 | GPL v2 with the PyInstaller bootloader exception | [PyInstaller](https://pyinstaller.org/), [PyInstaller v6.22.3 bootloader source](https://github.com/pyinstaller/pyinstaller/tree/v6.22.3/bootloader) |
| PyInstaller runtime modules | 6.22.3 | See the attached licence files | [PyInstaller](https://pyinstaller.org/), [PyInstaller v6.22.3 source](https://github.com/pyinstaller/pyinstaller/tree/v6.22.3) |

The build-only pins are `altgraph`, `flatbuffers`, `packaging`, `pefile`,
`protobuf`, `pyinstaller-hooks-contrib`, `pywin32-ctypes`, `setuptools`.

## Binary distribution acknowledgements

This software is based in part on the work of the Independent JPEG Group.

This software is based in part on the work of the FreeType Team, including
FreeType and grayraster. <https://www.freetype.org/>

**This program uses the libiconv library, statically linked into lxml's
extension. The library and its use are covered by the GNU Lesser General
Public License, version 2.1 (GNU LGPL 2.1).** The licence text is in
`licenses/libiconv/libiconv-1.19/COPYING.LIB` in this ZIP.
[libiconv 1.19 source archive](https://ftp.gnu.org/pub/gnu/libiconv/libiconv-1.19.tar.gz)

## Combined Windows binary license and Corresponding Source

The source code of this repository (`youngunghan/labelImg`) is licensed under
the MIT License (`LICENSE`). Because the packaged executable (`labelImg.exe` /
`labelImg`) bundles `PySide6-Essentials` and `shiboken6` (`Qt 6.9.2`, LGPL v3 /
GPL v3 option), `lxml` `libiconv` (LGPL v2.1), and the `PyInstaller` bootloader
(GPL v2 with the PyInstaller bootloader exception), the combined binary is
distributed under **LGPL v3** terms (with the `GPL-3.0-only.txt` text also
attached as incorporated by LGPL v3 §0).

Note on `libjpeg-turbo`: `qjpeg.dll` embeds an unbumped `jconfigint.h` string
`VERSION="3.0.3"`, while `qt/qtbase@v6.9.2` `qt_attribution.json` declares
`3.1.1` and `LICENSE` matches upstream `3.1.1/LICENSE.md` (the only diff vs
`3.0.3` is the copyright year `2009-2023` to `2009-2024`; both are BSD-3-Clause
+ IJG). `SOURCES.tsv` records this discrepancy candidly.

For each CI-built release, `index.json` inside the notices ZIP records the
exact `git_commit` (40-hex SHA verified against `HEAD`), `release_ref`
(validated `v*` tag matching `HEAD^{commit}`, or `git_commit` for non-tag
builds), `module_owners` (mapping every dotted Python module in PYZ,
`base_library.zip`, and CArchive scripts/modules to one owner), and platform
binary hashes (`msvc_source_hashes` on Windows; `cpython_binary_hashes` on
Linux). The fork's corresponding source URL is pinned to that exact ref:
`https://github.com/youngunghan/labelImg/tree/<release_ref>`. Upstream
dependency URLs in `requirements/release-windows-py312-licenses.tsv` link to
version-specific upstream releases where available (including CPython 3.12.10),
and to upstream project repositories or release index pages for components such
as OpenBLAS, GCC runtime, libxml2, and libxslt (`index.json` records the exact
URL per entry). This repository does not self-host mirrored upstream source
tarballs (external link-rot risk and GPL v3 / LGPL v3 3-year
source-availability review remain maintainer obligations prior to public binary
redistribution).

## Unpacked `onedir` distribution and LGPL v3 §4(d)(1) relinking / §4(d)(0) rebuild notes

`labelImg.spec` builds `onedir` bundles (`exclude_binaries=True`, `COLLECT`,
`contents_directory='_internal'`, `upx=False`, `strip=False`) so Qt 6.9.2,
PySide6 6.9.2, and shiboken6 6.9.2 shared libraries ship as unpacked,
user-replaceable files under `labelImg/_internal/PySide6/` and
`labelImg/_internal/shiboken6/` (LGPL v3 §4(d)(1)), accompanied by `LICENSE`
and `THIRD_PARTY_NOTICES.md` inside each archive (`labelImg-windows-x86_64.zip`
and `labelImg-linux-x86_64.tar.gz`).

In CI (`.github/workflows/release.yml`), both `build` and `build-linux` extract
the final packaged archive and run a 3-phase LGPL v3 §4(d)(1) verification gate:
(A) baseline self-test confirming `qt_version == 6.9.2` and loaded paths inside
`labelImg/_internal/PySide6/`; (B) per-library negative test removing
`Qt6Core` and `Qt6Widgets` individually and confirming `probe_qt_imports` reports
the exact missing library; and (C) positive replacement test substituting
existing Qt C++ shared libraries and plugins from `PySide6-Essentials==6.9.3`
(distinct SHA-256) and confirming `qt_version == 6.9.3`, passing self-test,
and verifying loaded `path` and `sha256` match the replaced files.

To rebuild from source with modified or compatible dependencies (LGPL v3 §4(d)(0)):

1. Check out the exact `git_commit` recorded in `index.json`.
2. Install the pinned Windows Python 3.12.10 build dependencies from
   `requirements/release-windows-py312.txt` and `pip install --no-deps --no-build-isolation .`.
3. Select a Visual Studio x64 MSVC Redistributable CRT (`>= 14.40`) via
   `python tools/select_msvc_redist.py` and export
   `LABELIMG_MSVC_REDIST_DIR`, `LABELIMG_MSVC_REQUIRED_DLLS`, and
   `LABELIMG_MSVC_SOURCE_HASHES`.
4. Run `python -m libs.build_resources --force` and `pyinstaller --clean --noconfirm labelImg.spec`.

Public release-tag hold lifted by repository owner youngunghan.

Repository owner `youngunghan` reviewed the CI `onedir` and LGPL v3 §4(d)(1)
Qt `6.9.2` → `6.9.3` replacement verification evidence (`ci.yml` run
`53173715477`, `release.yml` run `53173718634` on
`11dc93cdaf5d4c811caef151762780206777b46e`) and approved cutting
`v1.8.6-fork.15`, acknowledging the remaining residual disclosures: (1)
upstream source URLs are pinned rather than self-hosted (3-year link-rot
risk), (2) `libjpeg-turbo` `3.0.3`/`3.1.1` embedded version string
discrepancy, (3) `LLVM 3.6.2` sub-licences in `opengl32sw.dll`, and (4)
notice-only Microsoft redistributable terms. The in-workflow
`verify_publish_eligibility()` check (`APPROVED_RELEASE_TAG` /
`APPROVED_RELEASE_SHA` + hold-lift + `index.json` binding) is defense-in-depth
only, not a standalone tamper-proof boundary against an unapproved commit
editing `release.yml`; real out-of-band control over tag creation and publish
authority rests with `youngunghan` via GitHub repository permissions (and
optional `v*` protected tag ruleset / `release` Environment required reviewer).

## Application icon artwork and dormant notice cleanup

`resources/icons/app.svg` is an original geometric icon authored for this fork
and licensed under the MIT License. The binary icons (`resources/icons/app.png`
and `resources/icons/app.icns`) have been rendered from `app.svg`, and the
dormant `third_party_licenses/sqlite-3.49.1.0/sqlite3.h` header (along with its
`SOURCES.tsv` row) has been removed via `tools/finalize_icon_and_cleanup.py`.
`.github/workflows/release.yml` unconditionally enforces
`python tools/finalize_icon_and_cleanup.py --check` before packaging.
