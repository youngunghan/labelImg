# Fork changes vs upstream

- **Upstream**: [HumanSignal/labelImg](https://github.com/HumanSignal/labelImg) @ `b33f965` — archived February 2024 (read-only), so these changes cannot be merged back.
- **This fork**: [youngunghan/labelImg](https://github.com/youngunghan/labelImg) — maintained independently. Releases are listed on the [Releases page](https://github.com/youngunghan/labelImg/releases). `master` remains at `1.8.6+fork.14`; this pre-release branch (`feat/pyside6-onedir-release`) is versioned `1.8.6+fork.15` (public release tag `v1.8.6-fork.15` and merge to `master` remain on hold pending owner `youngunghan` sign-off). AI-assist work first shipped in [`v1.8.6-fork.3`](https://github.com/youngunghan/labelImg/releases/tag/v1.8.6-fork.3) (Phase 1–4 + COCO).

## 2027-01-01 — Unreleased (post-v1.8.6-fork.14; target v1.8.6-fork.15)

- Version `1.8.6+fork.15` (pre-release, tag on hold).
- **`onedir` release packaging (LGPL v3 §4(d)(1)).** Switched `labelImg.spec` from `onefile` to `onedir` (`EXE(..., exclude_binaries=True, contents_directory='_internal')` + `COLLECT(..., strip=False, upx=False)`) so Qt 6.9.2 / PySide6 6.9.2 / shiboken6 6.9.2 shared libraries ship as unpacked, user-replaceable files under `labelImg/_internal/`. Windows publishes `labelImg-windows-x86_64.zip` and Linux publishes `labelImg-linux-x86_64.tar.gz`, each including `LICENSE` and `THIRD_PARTY_NOTICES.md`.
- **Fail-closed `onedir` inventory & LGPL replacement verification.** Updated Windows `inventory_with_sources` in `.github/workflows/release.yml` and Linux `read_onedir_contents_with_sources` in `tools/collect_linux_notices.py` to inspect launcher `CArchiveReader.options` separately from `toc` (allowing only `pyi-contents-directory _internal`), walk `_internal/` with `onerror` and symlink/reparse checks, validate `base_library.zip` in a dedicated branch (`orig_filename` NUL guard, duplicate guard, `.pyc`/`.pyo` only, CRC read, `MAGIC_NUMBER`, full-consumption `marshal.load` check), enforce non-binary data provenance on Linux, and record `bundle_mode: "onedir"`, `exe_sha256` (Windows), and `base_library_sha256`. Added `probe_qt_imports()`, `qt_version`, and `loaded_qt_libs` to `libs/self_test.py` and a 3-phase CI gate verifying baseline load, per-library missing-library failure, and Qt 6.9.2 → 6.9.3 replacement loading with matching `path` and `sha256`. Added `verify_publish_eligibility()` defense-in-depth check in `publish` bound to out-of-band `APPROVED_RELEASE_TAG` / `APPROVED_RELEASE_SHA` and hold lift.

- **PySide6 6.9.2 / Qt 6.9.2 release packaging.** Replaced `PyQt5` / `PyQt5-Qt5` / `PyQt5-sip` with `PySide6-Essentials==6.9.2` and `shiboken6==6.9.2` in the Windows and Linux Python 3.12 release lockfiles (`PySide6-Addons` excluded). Under PySide6 6.9.2, the combined release binary license transitions from GPL v3 to LGPL v3 alongside the PyInstaller bootloader (GPL v2 with exception), `lxml` `libiconv` (LGPL v2.1), and `labelImg` (MIT).
- **Packaging, QtNetwork exclusion, and runtime selection.** Updated `labelImg.spec` to include `PySide6.support.deprecated`, exclude `PySide6.QtNetwork` before `Analysis()` (preventing PyInstaller's `QtNetwork` hook from pulling runner-side OpenSSL `-x64` DLLs on Windows), filter unused Qt plugins (`qpdf`, `qtvirtualkeyboardplugin`, `qtuiotouchplugin`, `qopensslbackend`, `qcertonlybackend`, `qschannelbackend`, `qnetworklistmanager` and `lib*` variants) plus Windows `Qt6Network.dll`, target `{PySide6, shiboken6}` for MSVC deduplication, and keep `upx=False` and `strip=False`. Made `tools/select_msvc_redist.py` strictly non-destructive (removed `--clean-pyqt5` / `--pyqt5-bin`), exporting compact JSON `LABELIMG_MSVC_SOURCE_HASHES`. Added `libxcb-cursor0` to the Linux release workflow runtime packages.
- **Qt 6.9.2 third-party notices and cleanup.** Added the 12-column `third_party_licenses/QT_ATTRIBUTION_ENUMERATION.tsv` covering all 61 Qt 6.9.2 attribution entries (42 Windows / 37 Linux `in`/`pd-in`), Linux `icu-73.2` notices, Windows fail-closed `static/mesa/llvmpipe` (Mesa 11.2.2 / LLVM 3.6.2) SHA-256 verification on `PySide6/opengl32sw.dll`, build-time `module_owners`, Windows `msvc_source_hashes`, and Linux `cpython_binary_hashes` in `index.json`. Added a bidirectional `SOURCES.tsv` parity test and removed 59 obsolete Qt5 / PyQt5 / ANGLE / Mesa-12 license files (53 directories) and their `SOURCES.tsv` rows while preserving `llvm-3.6.2/LICENSE.TXT`.
- **Smoke tests and compatibility.** Added an `image_open` smoke check (temporary PNG and JPEG loaded through `MainWindow.load_file()`) to `libs/self_test.py` and enforced it across Windows, Linux, and sdist/wheel release jobs. Added `_require_numpy()` guarding in `tests/test_mobile_sam.py` and restored Python 3.8/3.9 compatibility in the extracted release helper functions and `tools/collect_linux_notices.py`.
- **Public release-tag hold (active).** No public release tag has been cut yet; releasing PySide6/Qt 6.9.2 `onedir` binaries as `v1.8.6-fork.15` remains on hold pending explicit sign-off by repository owner `youngunghan` after reviewing CI `onedir` + Qt 6.9.3 replacement verification evidence and acknowledging remaining residual disclosures (`THIRD_PARTY_NOTICES.md`).

## 2026-12-28 — v1.8.6-fork.14

- Version `1.8.6+fork.14`.

- **Phase 5 — Polygon & Keypoint Generalization.** Decoupled `Shape`, `Canvas`, and COCO I/O from the 4-point rectangle assumption. Added `Create Polygon` (`Ctrl+P`) and `Create Point` (`Ctrl+K`) with snap-close, double-click/`Return` completion, `Backspace` vertex undo, free N-vertex dragging, and full 5-locale i18n strings. `COCOReader`/`COCOWriter` round-trip single-ring simple polygons (`segmentation` + derived `bbox`/`area`, 6-invariant `is_simple_polygon`) and single keypoints (`keypoints: [x, y, v]`, preserving `v=1`); non-COCO formats (VOC/YOLO/CreateML) fail closed cleanly without silent bbox downcasting (`labelImg.py:3098-3102`).
- **Phase 6 — MobileSAM Interactive Segmentation.** Added `MobileSamBackend` (`libs/inference/mobile_sam.py`, dual-ONNX encoder/decoder with strict I/O metadata validation, sibling decoder auto-discovery, pure NumPy bilinear resize) and pure Python+NumPy `mask_to_polygon` (`libs/inference/mask_utils.py`, largest 4-connected exterior contour + iterative RDP + 6-invariant repair). Extended `InferenceService` with ref-counted `_BackendLease` close safety, content-hashed LRU embedding cache (`max_cached_embeddings=4`), and 32-bit safe segmentation request IDs (`MAX_SEG_REQUEST_ID`). Added `Canvas` `prompt_mode` overlay seam, `AssistController` Smart Segment (`Ctrl+M`), capability-gated UI actions, persist-then-swap rollback with optional `SETTING_DECODER_MODEL_PATH`, standalone `tools/export_mobile_sam_onnx.py` (Git blob SHA-1 checkpoint verification), `LABELIMG_REQUIRE_AI_TESTS=1` on CI `test-ai`, and full 5-locale i18n strings. Zero new runtime/test dependencies and zero bundled weights.
- **Disclosures.** Real MobileSAM `.pt` checkpoint end-to-end verification (Tier 2) requires a user-supplied `LABELIMG_TEST_SAM_CHECKPOINT`; synthetic Exporter-to-Backend parity (Tier 1b) runs cleanly in isolation. Non-COCO formats intentionally reject `POLYGON`/`POINT` shapes fail-closed. Multi-ring/RLE COCO polygons and multi-keypoint entries stay preserved as read-only/box-backed entries on load unless edited.

## 2026-12-28 — v1.8.6-fork.13

- Version `1.8.6+fork.13`.

- **Phase 3 ML Assist.** Added per-suggestion Accept/Reject (`Ctrl+Shift+Return` / `Ctrl+Shift+Backspace`, AI menu, canvas and label-list context menus) reusing `AssistController.promote_shape()` and non-dirty index dismissal, plus Safe Auto-label Folder (`libs/assist/batch_label.py`, `'autolabel'` FIFO request kind) that skips all existing readable/unreadable sidecars and COCO entries by default, blocks on dirty state or active scoring, supports cancellation, and reloads the current clean image when labeled.
- **Full i18n + Korean (`ko-KR`).** Completed 181/181 key and printf-placeholder parity across `ja-JP`, `zh-CN`, `zh-TW`, and new `ko-KR` (`resources/strings/strings-ko-KR.properties`, registered in `resources.qrc`), fixed duplicate/mistranslated entries, made `StringBundle` skip blank/`#` comment/no-`=` lines, pinned default `LC_ALL=C` in `tests/conftest.py` for locale-independent tests, and added `tests/test_i18n_completeness.py`.
- **Cross-platform release artifacts.** Added `requirements/release-linux-py312.txt`, `tools/collect_linux_notices.py`, a `build-linux` job (`labelImg-linux-x86_64.tar.gz` + third-party notices ZIP + SHA-256), and a `build-dist` job (clean `sdist` → isolated `wheel` + smoke-test + SHA-256) to `.github/workflows/release.yml`.
- **Attestation & optional Authenticode hook.** Added `actions/attest-build-provenance` (Node 24 pinned SHA) in `release.yml` `publish` covering all six release binaries/archives, plus an optional fail-closed `signtool.exe` Authenticode signing step activated only when `WINDOWS_SIGNING_CERT_PFX_BASE64` and `WINDOWS_SIGNING_CERT_PASSWORD` secrets are both set (with `always()` PFX cleanup).

## 2026-12-27 — v1.8.6-fork.12

- Version `1.8.6+fork.12`.

- **Registry validation.** `libs/inference/registry.py` `register_backend()` now rejects non-string, whitespace-only, and unhashable backend names with `ValueError` instead of raising `TypeError` or mutating `_BACKENDS`.
- **Node 24 GitHub Actions.** Pinned `.github/workflows/ci.yml` and `.github/workflows/release.yml` to Node 24 releases (`actions/checkout` v7.0.1, `actions/setup-python` v7.1.0, `actions/upload-artifact` v7.0.2, `actions/download-artifact` v8.0.2, `softprops/action-gh-release` v3.1.1) and guarded against deprecated Node 20 SHAs in `tests/test_packaging.py`.
- **Remaining English UI strings.** Moved the two AI unavailable hints (`str5NoBackendConfiguredHint`, `str5BackendUnavailableHint`) and five annotation-chooser state labels (`str5AnnotationReadable`, `str5AnnotationReadableWithSkips`, `str5AnnotationNotRead`, `str5AnnotationUninspectable`, `str5AnnotationUnreadable`) into `resources/strings/strings.properties`, preserving canonical `item.state` values and backward-compatible hint constants. Fixed `StringBundle.__load_bundle()` so it only strips matched wrapping quotes instead of stripping a trailing quote from values ending in `".[ai]"`.
- **Exclude broken upstream `pyqt5==5.15.13` wheel.** Excluded `pyqt5==5.15.13` alongside `5.15.12` across `setup.py`, `pyproject.toml`, `requirements/requirements-linux-python3.txt`, `.github/workflows/ci.yml`, `docs/reference/modules.md`, and `tests/test_packaging.py` after the `cp310-abi3` wheel caused `SystemError: PY_SSIZE_T_CLEAN macro must be defined for '#' formats` when pickling Qt value objects in `Settings.save()` on Python 3.10–3.12.

## 2026-12-25 — v1.8.6-fork.11

- Version `1.8.6+fork.11`.
- **Cross-CPU icon check & PyQt5 wheel guard (Phase 5).** Kept `app.png` and `ic08` pixel-exact while adding measured cross-CPU/Qt edge tolerance exclusively for downscaled `ic07` in `tools/finalize_icon_and_cleanup.py`, and excluded broken upstream `pyqt5==5.15.12` across `setup.py`, `pyproject.toml`, `requirements/requirements-linux-python3.txt`, and `.github/workflows/ci.yml`.

- **Data integrity, security & runtime (Phase 2).** Hardened annotation readers/writers, atomic writes, path/sidecar safety, and runtime guards across `labelImg.py` and `libs/`.
- **CI, packaging, resource compiler & governance (Phase 3).** Added `libs/build_resources.py` (SHA-256 stamped Qt resource compiler with strict path/XML/reparse-point checks), `tools/release_checksums.py` (strict lowercase 64-hex SHA-256 for both `labelImg.exe` and `labelImg-third-party-notices.zip`), isolated `sdist` → `wheel` verification in `ci.yml`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, and updated GitHub issue/PR templates.
- **Compliance, icon finalization & release pinning (Phase 1 & 4a/4b).** Replaced `resources/icons/app.svg` with an original MIT geometric icon, rendered binary `app.png`/`app.icns` from it, and removed dormant `third_party_licenses/sqlite-3.49.1.0/sqlite3.h` plus its `SOURCES.tsv` row via `tools/finalize_icon_and_cleanup.py`. Added `tools/select_msvc_redist.py` (fail-closed Visual Studio x64 Redistributable selection `>= 14.40`, no `System32` fallback), set `upx=False` and consistent unmangled MSVC runtime validation in `labelImg.spec`, pinned `labelImg` URLs in `requirements/release-windows-py312-licenses.tsv` to `{release_ref}` with `HEAD`-bound `git_commit`/`release_ref` verification in `index.json`, unconditionally enforced `tools/finalize_icon_and_cleanup.py --check` before packaging in `.github/workflows/release.yml`, included `THIRD_PARTY_NOTICES.md` in `MANIFEST.in`, documented GPL v3 combined Windows binary / LGPL v3 rebuild notes, added `Help > About Qt`, and updated `Help > Information` / Tutorial / Hotkeys links to point to this fork (`libs/app_info.py`).

## 2026-12-16 — v1.8.6-fork.10

- Version `1.8.6+fork.10`. The application behaves as in `v1.8.6-fork.9`; the About dialog reports the new version.
- More interface text is read from the English string bundle. The English text is unchanged, and the Japanese and Chinese bundles have no entries for the moved texts, so every language shows them in English, as in `v1.8.6-fork.9`. The “No model backend configured” / “Model backend … is unavailable” hints and the annotation chooser state words (readable, unreadable, not read, etc.) remain hard-coded.
- Source `file:line` citations in the documentation were corrected. `tests/test_doc_citations.py` now checks the recorded first and last lines of each cited source range and fails when they move or change; `--fix` moves a citation whose shifted range is found at exactly one place, and `--record` accepts reviewed text (`docs/how-to/install-and-build.md`).

## User-visible behaviour corrections — 2026-12-10

- **ONNX output checks.** End-to-end/NMS exports are rejected when ONNX metadata marks `end2end`/`nms`, or a six-column output has a candidate count that matches none of the supported raw heads. The error names the output shape and asks for a raw export without NMS (`libs/inference/yolo_onnx.py:296-359`). A configured `max_det` equal to a listed head count can pass the candidate-count check; raw head geometries absent from the supported stride sets are rejected.
- **CSV class inputs.** `label_to_csv` reads the dataset-root `classes.txt` when present, otherwise the bundled root class list; it accepts BOMs and whitespace-separated YOLO rows, and rejects out-of-range class IDs (`tools/label_to_csv.py:33-51, 174-193`).
- **COCO image binding.** Dataset rows use paths relative to the dataset JSON, bind to the named image, and read annotations by image ID. Ambiguous owners, unresolved identities, and collisions refuse the save with the affected row names. Bare-name rows migrate on first save when uniquely bindable; generated names that are unbindable or collide are refused. Same-file checks use real file identity; network probes stay within the dataset share/remote drive (`libs/coco_io.py:63-94, 366-371, 478-492, 526-540, 632-680, 897-928`).
- **Release and notices.** CI separates install, test, AI test, and lint jobs; the release workflow uses a fresh pinned build environment, runs tests before packaging, and only publishes for a `v*` tag. Both release and CI workflows pin their actions to commit SHAs and set `contents: read` permissions (`.github/workflows/release.yml:3-46`; `.github/workflows/ci.yml:9-186`). The release archive includes the third-party notices and licence texts; the completeness gate checks the manifest. The universal wheel flag was removed. The Linux requirements file now leaves `pyqt5` and `lxml` unpinned.
- **Sidecar ownership.** A same-stem sidecar that belongs to another image is not loaded or overwritten. Ownership checks account for case-insensitive paths and aliases; zero file IDs are treated as unknown. Dialogs name sharing images. Moving unreadable or empty shared CreateML asks first (`labelImg.py:1326-1338, 1341-1397, 4118-4168`).
- **Change Save Dir and text files.** Change Save Dir asks before discarding edits. Yes saves; No discards edits and reloads the current image from the selected folder. YOLO labels and class files are read as `utf-8-sig`. Staged YOLO writes fsync and retry (`labelImg.py:3763-3795`; `libs/yolo_io.py:26, 130-397, 531-546, 567`).
- **List navigation.** List mutations reload the intended image after classify, delete, and undo; classify refuses a destination inside the open tree. Empty lists and failed loads leave the list state consistent. After File > Close, Next/Prev move from the closed image's index. A command-line image path that does not exist shows an error dialog. Reset All confirms once and restarts through `sys.executable` (`labelImg.py:4085-4092, 3973-4021, 3422-3432, 5858-5881`).
- **AI suggestions and names.** Results wait while a label dialog or drawing blocks suggestion updates. Stale results are dropped. Editing a suggestion promotes it to a committed box; this includes a drag that returns to its starting coordinates when the points changed during the gesture. A sibling `classes.txt` supplies positional class names when model metadata is absent; interior blank slots are skipped and the status bar reports `N skipped: blank class name`. Generic `class_N` names are created by the ONNX backend (`libs/inference/yolo_onnx.py:665-666, 897-899, 932-948`).
- **Shutdown and settings.** Closing waits for inference for a bounded time. Settings are written atomically and restored in memory after a failed write. List changes invalidate cached ranks. A rejected close does not save settings (`labelImg.py:3671-3679, 3737-3744, 6517-6532`; `libs/settings.py:93-99`; `libs/inference/service.py:418-419, 691-693`).
- **Canvas input.** Verify is present in both beginner and advanced toolbar action lists. Canvas rejects drawn boxes smaller than one canvas pixel. Saving checks only new or edited boxes; if format conversion or edge clamping would leave one smaller than one pixel, the error names the box and coordinates and says to resize it. Return only finalises a closable multi-point shape. Key, wheel, selection, coordinate, and square-drawing focus handling were updated (`labelImg.py:1985-1993, 3116-3132`; `libs/canvas.py:743-769, 787-845`).
- **Predefined class file.** Source, pip, and frozen installs resolve the default class file differently. Missing explicit paths are not created; the app reports the missing file and loads no classes. Empty class arguments are treated as omitted. Edit Default Classes writes atomically (`labelImg.py:5962-5981, 5983-6040`).
- **Menu and action strings.** Fork menu and action text is in the English string bundle, including the canvas Copy here/Move here actions, COCO crowd tooltip, annotation chooser dialog, AI status-bar messages, and uncertainty score label/tooltip; the English text is unchanged. The “No model backend configured” / “Model backend … is unavailable” hints and annotation chooser state words (readable, unreadable, not read, etc.) remain hard-coded. Translations have not yet been supplied.

### Residual risks / disclosures

- COCO identity checks cannot detect POSIX network mounts. DFS referrals and reparse points can route a same-share path elsewhere. CIFS `noserverino`, distinct `st_dev` mounts of one export, overlapping Samba shares, and overlayfs copy-up can make the same file look different. Same-file-by-stat with a different real path remains unresolved and refuses saving. With a symlinked dataset folder, the raw dataset-relative join can be absent while its lexical path exists; binding then follows the lexical path. Windows writer round trips in per-directory case-sensitive folders may merge `A.jpg` and `a.jpg`.
- COCO's legacy bare-name migration still has a cross-drive/share boundary: when the JSON and image are on different drives or shares (or inputs are relative), a bare-name row can be adopted by a second same-basename image on another drive/share. A successful migration rewrites the row; if that new name would be unbindable or collide, saving is refused. `max_det` equal to a listed raw-head candidate count passes the ONNX postprocessed-count heuristic; unlisted raw head geometries are rejected.
- COCO binding adds cost. On one Windows machine, the ordinary 100,000-row dataset took about 2.1 times the previous cost; a 2,000-row repeated name with `..` components took about 538 ms and repeated names without `..` took about 158 ms. WSL measurements were about 1.35 times, 58 ms, and 10 ms. These are measurements from one machine, not guarantees.
- Sidecar ownership scans take about 21–35 ms per call for 20,000 NTFS entries on the measured machine and can be slower on NAS; UNC scans can stall. A `scandir` failure can miss owners. A same-stem hard-link pair counts as one image. Zero-ID volumes refuse an owner when its path spells itself through an alias. The legacy-flat load tier folds case on POSIX; YOLO loading is not ownership-gated. CreateML's legacy-flat veto can cover more paths than the currently selected image. A portable dataset root and a `sub/` folder with the same basename may be reported as unknown. Existing Windows per-directory case-sensitive folders merge `A.jpg`/`a.jpg` during scanning. A junction inside the opened tree pointing to a category folder is not refused. Partial undo failure can load a partly restored image without labels; saving then can strand the moved label, which must be resolved by hand.
- Change Save Dir has two visible edge cases. After No, the status bar can still say `Loaded <file>` rather than naming the new folder. Yes with an empty destination keeps the just-saved boxes on a clean canvas pointed at that folder. If COCO boxes snap on load and the window becomes dirty immediately, use Export COCO / COCO Save As to carry the displayed boxes to another destination; Change Save Dir is not the transfer path. A legacy classes file with a BOM in the middle of a later line keeps that line distinct (for example `﻿car`), so plain `car` receives a new class ID.
- In Pascal VOC, a class name containing two consecutive spaces is written with a tab (`'  bus  '` becomes `<name>\tbus\t</name>`). This existing writer behavior is now reachable from AI suggestions because class-name whitespace is preserved.
- The size refusal at save time can name an accepted AI box; the user may need to resize that committed suggestion before saving.
- Settings save failures show an error dialog instead of terminating. A symlinked settings file is replaced by a regular file. A read-only settings file saves on POSIX with its mode preserved; on Windows it can fail after retries. A crash between temporary write and replace can leave `.labelimg-<hex>.tmp` in the target file's directory, which can be deleted safely.
- Predefined class edits inside pip `site-packages` are overwritten by a pip upgrade before the new code can migrate them; the per-user class file is the persistent location. That per-user file is shared by pip and every frozen exe and outranks an exe-adjacent file in implicit frozen mode. In frozen mode, an explicit class path seeds only a missing exe-adjacent file. Writable explicit files in read-only folders now report an error; symlinked class files are replaced by regular files.
- Release notices identify bundled Qt LGPL terms and GPL v3 combined Windows binary terms (due to PyQt5). `labelImg.spec` builds with `upx=False`, and `.github/workflows/release.yml` pins a single Visual Studio x64 Redistributable CRT directory (`>= 14.40`, via `tools/select_msvc_redist.py`), unconditionally enforces `tools/finalize_icon_and_cleanup.py --check` (MIT `app.png`/`app.icns` rendered and dormant `sqlite3.h` removed), and records `HEAD`-bound `git_commit`/`release_ref` provenance in `index.json`. Remaining compliance boundaries: (1) `onefile` `upx=False` + rebuild notes do not replace independent LGPL v3 §4(d)(0)/(1) legal review vs `onedir`; (2) upstream source URLs are pinned rather than self-mirrored (3-year link-rot risk); (3) LLVM 3.6.2 sub-licences and notice-only Microsoft redistributable terms remain known residual items.
- Excluded or unresolved visible items: the translated Japanese and Chinese READMEs remain upstream copies. POSIX network detection and the Windows case-sensitive writer round trip remain as described above. The AI menu and action strings have no translations yet. Flat save-dir/stem sharing can still collide with an unscanned same-stem image outside `image_root`. `label_to_csv` tests are skipped by the release job when pandas is unavailable (CI's AI job installs pandas). The frozen exe's explicit class-file path only seeds a missing exe-adjacent file. `--require-hashes`/`--only-binary` and protected tag rules are not configured.
- The new tests were written alongside the code they cover. They help catch regressions, but do not independently verify the specification.

## 2026-12-05 — file operations, model switching, version

- `tools/label_to_csv.py` skips empty or whitespace-only `.txt` files and honours
  `-o`/`--output`. `txt2csv` also works when imported because the caller passes
  the class list. Its tests need pandas (installed by the CI `test-ai` job).
- Changing or disabling the AI model cancels a running batch score; late results
  from the old model are dropped, prior uncertainty scores and ranks are cleared,
  sorted images return to their original order, and the status bar reports this.
  A non-string persisted `model/backend` is ignored with a warning and removed
  when the app closes (`libs/assist/controller.py:422-454, 187-201`, `labelImg.py:3671-3744`).
- If closing is refused (Cancel or a failed save), settings are no longer written
  (`labelImg.py:3671-3679`).
- Delete Image (`Ctrl+Shift+D`) asks for confirmation (default No) and names the
  file, then shows the unsaved-changes prompt. It removes only the image; label
  files stay (`labelImg.py:4095-4116`). Folder refresh does not prompt a second time
  (`labelImg.py:3873-3923`).
- Double-clicking a file in the list autosaves or shows the unsaved-changes
  prompt before switching. Cancel keeps the current image, edits, and selection
  (`labelImg.py:2553-2585`).
- Undo Classify (`Ctrl+Z`) checks every original path before moving anything and
  refuses the whole undo if a path is occupied or a moved file is missing; no
  files move and history stays available. It checks the original paths, prompts about unsaved changes, then checks the paths again; no files move before the prompt.
  This prevents overwriting a label created at the original path after classify
  (`labelImg.py:5336-5758`).
- Classify (`g`/`b`) checks destination collisions across image and label
  extensions sharing a stem, and moves/renames the image and labels together.
  YOLO copies `classes.txt` byte-for-byte to a fresh destination when the label
  has reader-valid rows; an existing destination dictionary must match every
  class index used by that label or classify is refused before any move. Undo
  removes a copied dictionary only if it is unchanged and no other label needs
  it (`labelImg.py:4642-5334`, `2869-2919`, `labelImg.py:903-983, 1247-1314`).
- YOLO row parsing moved into `parse_yolo_row` (`libs/yolo_io.py:596-604`), so
  classify uses the reader's exact rules; reader behaviour is unchanged
  (`libs/yolo_io.py:558-582`).
- `libs/__init__.py` now reports `1.8.6+fork.9` (PEP 440 local version). Tags
  replace `+` with `-` after prefixing `v` (`v1.8.6-fork.9`). `release.yml`
  rejects a mismatching tag via `tools/check_release_version.py` and passes the
  ref through the environment (`.github/workflows/release.yml:59-63`, `tools/check_release_version.py:1-34`).

### Residual risks / disclosures

- A non-string persisted `model/path` is not sanitized (pre-existing; may break
  the Model Settings dialog).
- Undo Classify does not check dictionary compatibility in reverse: editing a
  destination `classes.txt` after classify can change class names when undone.
  Classify history also survives opening another folder (pre-existing).
- Undo remains refused while a moved file is missing or an original path is
  occupied; resolve that state by hand (no data loss, by design).
- On case-insensitive macOS volumes, the stem collision check (`os.path.normcase`)
  does not fold case.
- A YOLO label with no reader-valid rows moves to a fresh destination without
  `classes.txt`, with a status-bar warning. The dictionary check also runs for
  a stale `.txt` sidecar in VOC/CreateML/COCO mode; the destination orphan check
  counts any non-empty `.txt`, causing extra refusals but no loss.
- In COCO mode, Delete Image leaves the dataset entry for the deleted image.
- Master builds report `1.8.6+fork.9` before the tag exists. Unused
  `setup.py upload` would tag `v1.8.6+fork.9`, which the release check rejects.
  A requirement `labelImg==1.8.6` is satisfied by `1.8.6+fork.9`.
- A tag name ending in `"` was observed to lose the quote under Windows
  PowerShell 5.1 (the runner uses pwsh 7; not reproduced).

## 2026-12-04 — pip install and release executable smoke tests

- `pip install .` now compiles Qt resources during `build_py` and includes the
  predefined classes file; source and editable installs continue to use
  `make qt5py3`.
- Added `LABELIMG_SELF_TEST` to check resources, window/string startup, the
  bundled class file, and optional ONNX inference without closing the window or
  writing settings. The ONNX smoke model comes from the onnxruntime data files.
- CI now smoke-tests installed console scripts on Linux and Windows. The release
  workflow also starts the frozen exe, requires its ONNX check, and publishes
  only for version-tag pushes; master/dispatch runs build and smoke-test only.
- Updated the documented PyInstaller command to use `labelImg.spec`, which
  bundles `data/` and the onnxruntime runtime.
- The MSVC conflict occurs because PyQt5-Qt5 5.15.2 loads its private 14.26
  runtime before onnxruntime (which needs at least 14.40). PyInstaller Analysis
  crashing in its isolated `onnxruntime.capi` import was observed on GitHub's
  `windows-latest` runner. Separately, `pip install ".[ai]"` followed by
  launching labelImg crashed locally with a python.org CPython 3.12.10 layout
  (the NuGet package), not on a runner. The release workflow verifies
  System32's runtime version and removes Qt's private MSVC DLL copies from the
  build environment; it also fails if the bundled `msvcp140` is older than
  14.40 or cannot be version-checked. `libs/msvc_runtime.py` preloads a suitable
  System32 runtime at source startup before PyQt5 imports. Windows source users
  with a redistributable older than 14.40 can still hit the crash and should
  install the current VC++ 2015-2022 redistributable.
- **Known issue in the v1.8.6-fork.6 Windows exe:** it bundles PyQt5's 14.26
  MSVC runtime, which is expected to keep onnxruntime from loading (reproduced
  by preloading that runtime before onnxruntime 1.27 outside PyInstaller; the
  published exe's AI assist itself was not exercised), so AI assist should be
  treated as unavailable; rebuild from a fixed tag.

## 2026-12-04 — annotation I/O and sidecar safety

- The app now requires Python 3.8 or newer, tests Python 3.8 in CI, and includes
  `THIRD_PARTY_NOTICES.md` for components in the Windows executable.
- VOC, CreateML, and COCO writes use atomic replacement. Readers reject malformed
  files as a whole instead of leaving partially loaded annotations. A file that
  failed to load for the current image cannot be used as a save target until the
  image is reloaded. Copy Previous and Import COCO leave the current image
  unchanged if their source cannot be read. CreateML boxes now load with
  `difficult=False` (previously they all loaded with `difficult=True`), stray
  non-COCO `annotations.json` files are ignored, and COCO keeps
  platform-native line endings.
- When several sidecars are available, the app loads the newest readable file by
  modification time. Exact ties are resolved VOC → YOLO → CreateML. An unreadable
  candidate makes the image ambiguous; its sidecars are refused until the user
  chooses one. Saving over an existing annotation that was not loaded for this
  image asks first; autosave does not overwrite it. Copy Previous uses the
  current image's dimensions for YOLO boxes.
- COCO saves preserve unchanged annotation rows, IDs, and fields. Moving or
  resizing a box keeps non-geometric fields, removes segmentation, keypoints,
  `num_keypoints`, and `score`, recomputes `area`, and sets `iscrowd` to 0;
  relabeling preserves all non-geometric fields. Crowd rows are displayed as
  dashed, locked boxes. Rows without usable boxes or categories remain hidden
  and preserved. Saving to another dataset writes only fresh ordinary boxes
  and omits crowd shapes with a notice. Stale dataset entries are refused with
  recovery options, and new IDs avoid orphaned IDs.

### Residual risks / disclosures

- Atomic replacement replaces a symlinked annotation with a regular file,
  breaks hardlinks, requires a writable directory, and does not fsync the
  directory on POSIX.
- Stricter readers reject whole files that older versions loaded partially,
  including an empty VOC `<difficult/>` and COCO `"bbox": []`.
- Newest-mtime selection is arbitrary after copies or checkouts that do not
  preserve mtimes; exact ties favour XML.
- After Save As to another path, the next save to the image's own file asks
  once for confirmation.
- YOLO files with malformed lines still load partially; the next save drops
  those lines (unchanged behaviour).
- Crowd boxes are written as ordinary boxes if the user switches to VOC, YOLO,
  or CreateML and saves.
- On a very large COCO dataset, each save parses the dataset more than before
  (measured at about 70% longer on a 59 MB dataset with 400,000 annotations).
- After a COCO readback failure, the “reload the image” message does not name
  the image.

## At a glance

Figures measured at commit c874d49.

| Metric | Value |
|---|---|
| Diff vs upstream | 183 files changed, 52,987 insertions(+), 830 deletions(-) |
| Core app (`labelImg.py`) | 2,650 insertions, 416 deletions |
| New documentation | `docs/`: 20 Markdown files (21 files including `llms.txt`), 2,294 lines (Diátaxis: tutorials / how-to / reference / explanation) |
| Packaging | reproducible PyInstaller `labelImg.spec` (SPECPATH-anchored, bundles `data/`, surgically bundles onnxruntime + numpy into the exe when `[ai]` is installed at build time — no model weights, but the in-app **Model Settings...** dialog picks the `.onnx` path); optional `ai` extra (`pip install -e ".[ai]"` from this checkout — not published to PyPI under the `labelImg` name) |
| Tests | 37 `tests/test_*.py` files; full suite: 1,319 passed, 14 skipped, 13 subtests passed |
| Upstream bugs fixed | 6 crash / silent-failure / data-integrity defects (see table) |
| CI | GitHub Actions: 5 jobs — `pip-install`, `pip-install-ai-windows`, `test`, `test-ai`, `lint` |

## Features added

### AI-assisted auto-labeling (`Ctrl+I` / `Ctrl+Return` / `Ctrl+Backspace`)

Upstream labelImg has no model-in-the-loop assist at all — every box is drawn by hand.
This fork adds one, behind a seam designed so the UI never has to know which model is
underneath (`libs/inference/backend.py`'s `ModelBackend` ABC — `predict`/`segment`/`embed`
plus capability flags):

- **`libs/inference/`** is a zero-dependency core: `types.py` (`Detection`, `Mask`,
  `SegPrompt`, `Prediction`, `least_confidence` for future active learning),
  `backend.py`, `stub.py` (a deterministic `StubBackend` that drives most of the test
  suite with no model file and no `onnxruntime`), `registry.py` (`build_backend`).
  `import libs.inference` pulls in no numpy, no onnxruntime, no Qt.
- **`libs/inference/yolo_onnx.py`** — the first real backend: ONNX YOLOv5/v8 detection
  via `onnxruntime`. Aspect-preserving letterbox preprocessing with whole-pixel pads (a
  single `_letterbox_geometry()` feeds both the forward paste and the inverse mapping,
  so boxes land back on original image pixels exactly — see the bug table below for what
  happens when forward/inverse compute this twice). Autodetects the YOLOv5
  `(1,N,5+nc)` and YOLOv8 `(1,4+nc,N)` export layouts from the output shape and **fails
  loudly** rather than guessing when a shape is ambiguous. Class-aware NMS (a "person"
  and the backpack they're wearing don't suppress each other). Pipeline order is
  decode → confidence filter → NMS → inverse-letterbox, with NMS run in model-input
  space on purpose.
- **`libs/inference/service.py`** — `InferenceService` runs the model on a single-worker
  `QThreadPool` so a slow prediction never blocks the UI thread; workers see only plain
  data (no `QImage` crosses the thread boundary), results come back as queued Qt
  signals, and every result is tagged with the image path it was computed for so
  navigating away mid-inference can't deposit boxes on the wrong image.
- **`libs/assist/`** — `AssistController`, the one object `MainWindow` delegates AI
  behaviour to (construction, menu wiring, and one filter at the save choke point is
  all `MainWindow` itself does). A new **AI menu** adds *Auto-label Image* (`Ctrl+I`),
  *Accept All* (`Ctrl+Return`), *Reject All* (`Ctrl+Backspace`), and a confidence
  threshold slider that **re-filters on-screen suggestions without re-running the
  model** (the backend is asked for everything at `conf_threshold=0.0`; the slider is a
  pure display filter).
- **`libs/shape.py`** gained `provisional` / `confidence` / `shape_type`. A
  model's guess is drawn dashed and translucent and is **never written to disk** — one
  filter at the single save choke point (`save_labels`, `labelImg.py:3085-3092`) drops every
  provisional shape, so accepting one is exactly "clear the flag" and every existing
  VOC/YOLO/CreateML/COCO writer stays byte-for-byte the same for real annotations.
- **No model weights ship with this fork.** Ultralytics YOLOv5/v8 weights are
  AGPL-3.0 and would conflict with this MIT app (see `data/models/README.md` for the
  full reasoning and permissive alternatives such as YOLOX/Apache-2.0). The user points
  the model-path setting at their own `.onnx` file. `pip install -e ".[ai]"` (run from
  this checkout — this fork is not on PyPI, so `pip install labelImg[ai]` would fetch
  the unrelated upstream package) pulls in
  `onnxruntime>=1.15` + `numpy`; the base install stays `pyqt5`+`lxml` and ships with
  no backend configured at all, so AI actions other than Model Settings stay disabled
  (with an install/configure hint) until both the extra is installed and a model backend/path are set — installing
  the extra by itself is not enough.

### COCO import/export (dataset-level lane)

The other most-requested gap: upstream ships VOC, YOLO and CreateML but no COCO. COCO
doesn't fit the per-image-sidecar model the other three formats use — **a COCO dataset
is one JSON covering many images** — so it's wired in as its own lane rather than a
fourth `<stem>.json` writer:

- `libs/coco_io.py` — `COCOReader`/`COCOWriter`. The default dataset target is
  `<save dir>/annotations.json`; explicit *Import COCO...* / *Export COCO...*
  File-menu commands let you point at a different file. Saving does a
  read-modify-write merge: the current image's `images[]`/`annotations[]` entries are
  replaced in place, every other image's entries are left untouched.
- Images are keyed by their path **relative to the dataset JSON**, not by bare
  basename — `train/0001.jpg` and `val/0001.jpg` are recognised as different images
  even though labelImg's recursive directory scan can put both in view at once (see
  the bug table below for what basename-keying used to do).
- `bbox` is `[x, y, w, h]`, `area = w*h`, `iscrowd = 0`; `category_id`↔name mapping is
  stable across merges (existing ids are never renumbered, so re-saving doesn't
  relabel annotations already in the file).
- Both COCO and CreateML use the `.json` extension, so every load site content-sniffs
  before picking a reader: a top-level dict with `images`/`annotations`/`categories`
  is COCO, a top-level list is CreateML.
- COCO has no schema slot for `difficult` or `verified`. Both are dropped on write
  and read back `False`; `difficult` is dropped silently. Verify alone posts the
  status-bar note (`labelImg.py:3950-3971`).
- COCO is **not** wired into per-image autosave in the sense of writing a
  `<stem>.json` sidecar — it never does that — but `Ctrl+S`/Save As/next-prev
  autosave/verify all merge into the same dataset file, so "I saved but the box isn't
  there" can't happen either.

### Good/Bad image triage (`g` / `b` / `Ctrl+Z`) — ~200 LOC

`g` 또는 `b`를 누르면 현재 이미지와 기본 위치의 사이드카를
`<folder>_good` / `<folder>_bad` 형제 폴더로 옮긴 뒤 다음 이미지를 연다.
선택된 플랫 VOC의 절대 경로가 일치하면 그 XML을 함께 옮기고, 남겨 둔 별도
플랫 파일의 경로를 상태바에 표시한다. COCO 데이터셋은 기존 위치에 유지된다.

- **Atomic**: if any label move fails, everything already moved is rolled back and
  freshly-created empty target folders are cleaned up — an image is never separated
  from its label.
- **Undoable**: `Ctrl+Z` pops a move-set from a history stack and restores the files;
  a partially failed undo re-queues itself so retrying self-heals.
- **Safe**: name collisions are resolved by `stem_N` renaming; a standalone image
  opened via *Open File* is guarded from being mis-moved relative to a stale directory.

### In-app class editing (`Ctrl+Shift+E`) — ~60 LOC

*File → Edit Default Classes* opens a multiline editor for the predefined class list and
persists it. The label dialog (`w`) and the default-label combo refresh immediately —
no restart. For the packaged exe (where the bundled file lives in a temp dir and is
lost on exit) the list is bootstrapped to a writable file **next to the executable**.
클래스 목록의 순서를 바꿔도 기존 YOLO 클래스 ID는 유지된다.

### Command-line save dir respected at startup

`labelImg.py <image_dir> [class_file] [save_dir]`에서 명령줄의 이미지 폴더가
`lastOpenDir`보다 우선하고 시작할 때 지정한 저장 폴더를 유지한다. 실행 중
Open Dir는 폴더를 선택한 뒤 미저장 편집을 한 번 확인하고 동의가 확인되면
저장 폴더를 바꾸고 첫 이미지를 연다.

### User-defined triage categories (2026-07-08)

good/bad are just the defaults: *File > Edit Classify Categories* accepts any
number of `<shortcut> <folder-name>` pairs (e.g. ``k keep`` / ``x trash``),
rebuilds the menu and shortcuts live, and persists them in the settings
pickle. Atomicity and undo are category-agnostic.

### Shortcut conflict fix

Single Class Mode moved from `Ctrl+Shift+S` — which upstream double-bound to
*Save As* — to `Ctrl+Shift+C`.

## Bugs fixed (upstream defects)

| # | Symptom | Root cause | Fix |
|---|---|---|---|
| 1 | `tools/label_to_csv.py` crashes with `NotADirectoryError` when a stray file sits in a set folder | inner loop's `isdir` check re-tested the **parent** dir (always true) instead of the child | test the child path; stray files are skipped |
| 2 | *Copy Previous Bounding Boxes* crashes with `ValueError` on a standalone (Open File) image | unguarded `m_img_list.index(file_path)` | membership guard, quiet no-op |
| 3 | Saving with an unsupported format silently did nothing | `else` branch called the commented-out `LabelFile.save` → would `AttributeError` | raise `LabelFileError`, caught by the existing handler → clear error dialog |
| 4 | Opening a YOLO folder crashed on a missing `classes.txt`, a malformed line, or an out-of-range class index | `YoloReader` had no error handling (`try/except` left commented out) | clear error dialog (`YoloParseError`), malformed lines skipped and counted, status-bar notice |
| 5 | Multi-image CreateML files showed another image's *verified* badge | reader always took `verified` from the first JSON entry | read it from the entry matching the current image |
| 6 | Non-ASCII labels could mangle or crash on locale-encoded systems (e.g. cp949) | `classes.txt` and CreateML JSON were read/written with the OS default encoding | all six I/O call sites fixed to UTF-8 |

### U-A — 저장 무결성 및 사이드카 경로

- VOC·YOLO·CreateML은 이미지 루트 기준 상대 경로를 저장 폴더에서 보존한다. Save As는 지정한 경로를 사용하며, COCO는 계속 데이터셋 JSON으로 저장한다. 저장이 실패하거나 취소되면 편집을 유지하고, 저장에 동의했던 화면 전환이나 창 닫기를 중단한다. 닫기가 거부되면 설정은 기록되지 않는다.
- YOLO는 라벨 TXT 옆의 사전을 읽고, 루트에서 연 데이터셋은 저장 루트 사전에서 ID를 함께 할당한다. 매 저장 시 호환 접두사를 확인해 새 이름만 추가하고, 사전 교체를 TXT보다 먼저 수행한다. 같은 클래스 목록의 사전은 원래 바이트를 보존한다. 호환되지 않는 사전은 수동 조정이 필요하며 하위 폴더를 직접 열어 그 사전으로 작업할 수 있다. 저장 트리당 YOLO 쓰기 세션 하나를 전제로 한다.
- 새 사전을 만들 때, 대응하는 기존 TXT에 공백 이외의 내용이 있거나 읽기 또는 UTF-8 디코딩에 실패하면 고아 어노테이션 오류로 저장을 거부한다. 비어 있거나 공백뿐인 TXT가 있어도 사전을 만들 수 있다. 루트 사전이 없으면 하위 폴더의 `notes.png`와 stem이 같은 루트의 무관한 문서 `R/notes.txt`도 검사한다(`S = R` 예시).
- 자동 로드는 기본 위치를 먼저 검사한다. 별도 플랫 위치의 VOC는 일치하는 절대 경로 또는 경로가 없을 때 유일한 스캔 stem으로 식별한다. YOLO·CreateML도 유일한 스캔 stem이 필요하다. 재스캔하면 유일성이 달라질 수 있다. 일반 저장 후에도 기존 플랫 파일이 남아 해당 경로 또는 glob을 사용하는 학습 파이프라인에 보인다. 분류 시 선택된 경로 일치 VOC는 옮길 수 있고, 남은 플랫 파일은 경로를 표시한다. 플랫 위치와 기본 위치가 같은 최상위 파일은 일반 기본 사이드카 규칙을 따른다. `classes.txt`는 사전 전용이며, `classes.png`를 열거나 분류할 때도 라벨로 사용하지 않는다.
- 플랫 VOC의 기록된 경로가 현재 시스템에서 절대 경로가 아니거나, 데이터셋을 이동하거나 복사해 현재 이미지 경로와 달라지면 해당 XML은 자동 로드에서 제외된다. 다른 라벨이 없으면 빈 캔버스를 열고 상태바에 `Flat label <file> not loaded: …`로 사유를 표시한다. 현재 시스템에서 절대 경로가 아니면 기록된 값과 함께 다른 컴퓨터나 OS에서 작성했을 가능성을 알린다.
- 클래스와 박스가 모두 없는 YOLO 저장은 사전 없이 빈 TXT를 쓴다. YOLO를 저장할 때 교체 대상이 심볼릭 링크라면 `os.replace`는 링크 자체를 일반 파일로 바꾼다. Windows에서는 더 깊은 미러링 경로가 `MAX_PATH` 한도를 넘기 쉽다. 경로 길이로 저장이 실패하면 오류를 표시하고 편집을 유지한다.
- 파일 목록 더블 클릭은 autosave를 하거나 미저장 확인을 먼저 한다. 취소하면 현재 이미지, 편집, 선택을 유지한다(`labelImg.py:2553-2585`).

## Defects caught by cross-engine review before merge

The AI-assist work (COCO IO + `libs/inference/` + `libs/assist/`) went through a
second-engine (Codex/GPT) review pass before each phase merged. Listed here — not
because these are upstream bugs, but because they're a fair sample of what that review
process is actually worth catching:

| # | Symptom | Root cause | Fix | Where |
|---|---|---|---|---|
| 1 | A plain "Delete RectBox" on an AI suggestion, followed by a threshold-slider move, aborts the app with an unhandled `ValueError` inside a Qt slot | `AssistController` tracked which shapes were suggestions in its own dict, treating it as ground truth for "what's on the canvas"; an ordinary delete left a stale reference that the next re-filter tried to remove a second time | `provisional_shapes()` now reads the canvas directly instead of the tracking dict; every shape removal (not just ones the controller itself triggered) is reported back via `discard_shape` | `libs/assist/controller.py`, `a32acd3` |
| 2 | Two images sharing a basename in different subfolders (`train/0001.jpg`, `val/0001.jpg`) silently cross-contaminate each other's boxes in the shared COCO dataset json | `images[]` entries were keyed on bare basename; labelImg scans directories recursively, so both images collapsed onto one dataset entry and their annotations were unioned on read | images are keyed on the path relative to the dataset json (`dataset_relative_name`), with a guarded one-candidate-only migration for datasets written by other tools | `libs/coco_io.py`, `a32acd3` |
| 3 | Every detected box lands ~0.6–0.8px off in the original image on any image whose letterbox padding is an odd number of pixels | the forward preprocessing rounded the pad to a whole pixel for the actual array paste, while the inverse mapping subtracted the unrounded float pad — a half-model-pixel bias that a self-consistency round-trip test couldn't catch (it only checked the inverse against itself, never against the numpy paste) | forward paste and inverse mapping now derive from one `_letterbox_geometry()` call, so they cannot disagree; new tests read the paste offset off the actual tensor | `libs/inference/yolo_onnx.py`, `c2ecf8e` |
| 4 | `DEFAULT_BACKEND` was fixed from `'stub'` to `None` (fresh installs no longer light up the AI menu with `StubBackend`'s fabricated, image-dimension-derived boxes) — but anyone who had run an earlier build of this branch and closed it even once now has `'stub'` sitting explicitly in `~/.labelImgSettings.pkl`, because `closeEvent` wrote `self.assist.backend_name` unconditionally on every close. `AssistController.__init__` read that persisted value back and rebuilt `StubBackend`, completely bypassing the `DEFAULT_BACKEND=None` fix for exactly the users it was meant to protect | (a) the fix addressed the default, not the settings file it had already written; (b) `closeEvent` never distinguished "nothing configured" from "the constructor's own fallback value" when persisting | two-part fix: `AssistController.__init__` now treats a persisted `'stub'` as unset at read time, permanently (`_LEGACY_IMPLICIT_DEFAULT_BACKEND`, robust across repeated save/load cycles since it re-checks on every construction); `closeEvent` now only writes `SETTING_MODEL_BACKEND` when a backend was actually configured, and drops a stale key instead of leaving it, so this class of bug cannot recur | `libs/assist/controller.py`, `labelImg.py` |
| 5 | Scoring a folder while a slow (Ctrl+I) interactive request for the same, currently-open image was still outstanding could swap the two results: the interactive prediction got consumed as the batch's own progress, and the batch's real result for that image leaked into the interactive suggestion flow instead | routing a result to "interactive" vs. "batch" by comparing its image path against `_batch_current_path` breaks the instant both flows target the same path at once — `InferenceService`'s single-worker pool queues rather than rejects the second request | every `predict_async` dispatch is now tagged 'interactive'/'batch' in a FIFO queue at submit time (`_dispatch_request`/`_pop_request_kind`), so results are attributed by **submission order**, not by path | `libs/assist/controller.py:953-994` |
| 6 | A folder of many consecutive unreadable/vanished images could crash the whole app with `RecursionError` during Score Folder | the load-failure branch of `_batch_step` recorded the score and called the next `_batch_step()` **inline**, in the same stack frame — unlike the async predict path (always a fresh Qt signal frame), a long run of back-to-back failures chained unboundedly on the call stack | the next step is deferred via `QTimer.singleShot(0, ...)` (`_advance_batch(..., synchronous=False)`), posting it as a new event-loop iteration instead of a nested call | `libs/assist/controller.py:1850-1929`, regression test `TestBatchLoadFailureDoesNotRecurse` |
| 7 | If every remaining image in the folder got classified away *while* a batch scan was still running, Score Folder — the only control that can cancel a running batch — could grey itself out, leaving the run uncancellable | the action's enabled state was gated on `has_folder` alone; `m_img_list` emptying mid-batch made that `False` even though the batch (walking its own frozen snapshot) was still active | gate widened to `(available and has_folder) or batch_running` | `:853-855`, regression test `TestScoreFolderStaysEnabledWhenFolderEmptiesMidBatch` |
| 8 | After a genuine Open Directory, the newly-opened image's row in the file list was not highlighted | `import_dir_images` clears `file_list_widget` before loading the first image, so `load_file`'s own highlight attempt ran against an still-empty widget; nothing re-selected the row once `refresh_file_list` repopulated it afterwards | `refresh_file_list` re-selects the current image's row itself, after repopulating | `libs/assist/controller.py:2203-2208`, regression test `TestFileListSelectionAfterOpenDirectory` |
| 9 | The displayed uncertainty rank / "scored N" total kept counting an image after it left the folder (classified out, deleted) | `_ranks()` counted every entry in `_uncertainty`, which deliberately keeps an out-of-folder image's score around so undo can restore it | `_ranks()`/the displayed total now count only the intersection of `_uncertainty` and the current `m_img_list` (the score itself is still retained, not deleted, for undo) | `libs/assist/controller.py:2242-2266`, regression tests `TestRankAndTotalExcludeAbsentImages` |

Two more come from the same review passes and are handled the same way (`load_labels`
appending instead of clearing on `Import COCO...`, and the `setup.py` support floor
disagreeing with the `dataclass`/`from __future__ import annotations` code it declares
support for) — see `a32acd3`'s commit message for the full list.

## Documentation added

Upstream shipped no developer docs. This fork adds a `docs/` tree (Korean, Diátaxis):
1 tutorial, 10 how-to guides (including new COCO-annotation and auto-labeling guides
added alongside this work), 4 reference pages (byte-level format specs, module
inventory, full shortcut table, settings keys), 4 explanations (architecture,
canvas interaction model, annotation-format design, and the ML-assist design doc
added alongside the AI work, kept current through both merged phases), plus an
`llms.txt` routing map. Every factual claim was audited against the code
(multi-agent audit, 2026-07; 34 confirmed corrections applied in the initial pass).

## Roadmap — candidate improvements

Verified against the code (each item was checked at the cited location before listing).
Effort: **S** small / **M** medium / **L** large.

### Robustness

1. ~~**[M] YOLO reader crash-safety**~~ — **done (2026-07-07)**: missing `classes.txt`
   raises `YoloParseError` → error dialog; malformed lines are skipped and counted
   (`libs/yolo_io.py:531-582`, `labelImg.py:3548-3550, 3613-3622, 6179-6183`), with regression tests.
2. ~~**[S] Consistent text encodings**~~ — **done (2026-07-08)**: all YOLO and
   CreateML I/O call sites now read/write UTF-8; non-ASCII labels round-trip
   (regression-tested with Korean labels).
3. ~~**[S] CreateML `verified` read from the wrong entry**~~ — **done (2026-07-08)**:
   read from the matching entry (`create_ml_io.py:210-221`), with multi-image tests.
4. ~~**[S] Surface CreateML read errors**~~ — **fixed**: malformed JSON and invalid entries raise a read error rather than appearing as an empty annotation (`libs/create_ml_io.py:66-94`).
5. ~~**[S] Working *Reset All* restart**~~ — **done**: `reset_all` restarts through `sys.executable` (`labelImg.py:5858-5881`).
6. **[S] Revisit the 1-px minimum-coordinate clamp** — boxes drawn at the image edge are
   silently shifted from 0 to 1 on save (VOC/YOLO path, `libs/labelFile.py:239`), a
   2015-era faster-rcnn workaround that degrades edge annotations.

### Triage workflow

7. ~~**[M] User-defined categories**~~ — **done (2026-07-08)**: `(shortcut, name)`
   pairs in settings, edited live via *File > Edit Classify Categories*
   (menu/shortcut rebuild without restart, duplicate-shortcut validation).
8. **[M] Incremental list update on classify** — currently every `g`/`b` rescans the whole
   directory and decodes the image twice; pop from the list instead (also applies to
   undo and delete-image paths).
9. **[L] Batch classify** — multi-select in the file list, classify as one atomic,
   one-`Ctrl+Z` unit.
10. **[S] Honor auto-save on classify** — same save policy as next/prev navigation, so
    edits aren't dropped when triaging with auto-save on.
11. **[S] Status-bar triage stats** — remaining / per-category counts / undo depth.
12. **[M] Persist classify history across sessions** — `Ctrl+Z` after a restart.
13. **[S] i18n for the fork's new actions** — register the four new menu items in
    `stringBundle` so ja/zh locales aren't mixed-language.

### Engineering

14. ~~**[M] CI**~~ — **done (2026-07-07)**: `ci.yml` runs the test suite on
    Linux/Windows × Python 3.9/3.12 (offscreen Qt) plus a ruff critical-rules lint;
    the inherited packaging workflow is bumped to `upload-artifact@v4` and moved to
    manual dispatch.
15. ~~**[M] Tests for the fork features**~~ — **done (2026-07-07)**: `tests/test_classify.py`
    drives a real `MainWindow` (CLI dir import, move+advance, collision rename,
    fault-injected rollback, undo) and `tests/test_yolo_reader.py` covers the YOLO
    hardening; plain `unittest`, no new test dependency.
16. ~~**[M] Release automation**~~ — **partially done (2026-07-08, onnxruntime bundling fixed
    2026-07-20)**: `release.yml` builds the Windows exe from `labelImg.spec` on `v*` tag push
    and attaches exe + SHA256 to the GitHub Release. `release.yml` now installs `".[ai]"`
    (not just `pyinstaller`) so the build environment has onnxruntime + numpy, and
    `labelImg.spec` surgically bundles them into the exe (`collect_dynamic_libs` +
    `collect_data_files` + a narrow hiddenimports list, with `torch`/
    `onnxruntime.training`/`.quantization`/`.transformers` excluded -- a blanket
    `collect_all('onnxruntime')` was tried first and broke the build by dragging in
    `torch` via `onnxruntime.transformers.torch_onnx_export_helper`). Before this fix the
    released exe shipped the AI *code* but not this *runtime*, so `build_backend()` always
    hit `MissingDependency` inside the frozen app and the AI menu stayed permanently grey no
    matter what the user configured -- see `docs/how-to/install-and-build.md`'s "onnxruntime
    번들" section. The exe still ships **no model weights** (AGPL, see
    `data/models/README.md`) -- the model path is now set via the in-app **Model Settings...**
    dialog (item 26) rather than by hand-editing the settings pickle. Remaining:
    `pyproject.toml` packaging under a distinct distribution name.
17. ~~**[M] Remove Python 2 / PyQt4 remnants**~~ — **done**: removed `PyQt4` import fallbacks,
    `sip.setapi` guards, `libs/ustr.py` and `ustr()` wrappers, `have_qstring`/`util_qt_strlistclass`/`QT5`,
    and stale `qt4py2` Docker snippets; switched `tools/label_to_csv.py` to `open(..., encoding='utf-8-sig', newline='')`.
18. ~~**[S] Demo GIF in README**~~ — **done (2026-07-08)**: an app-driven recording
    (g/b classify + Ctrl+Z undo, captured programmatically frame-by-frame) now
    tops the fork section. Badge fixed 2026-07-07. Upstream-hot-linked demo
    images remain to be re-pointed.
19. ~~**[L] Qt6 migration (PySide6)**~~ — **done**: migrated runtime, build tooling
    (`libs/build_resources.py` Qt6 `rcc` with binding-scoped cache digest), CI, and tests
    to `PySide6>=6.5`, with restricted legacy PyQt5 `.pkl` unpickling in `libs/settings.py`,
    Qt6 edge-AA icon verification in `tools/finalize_icon_and_cleanup.py` (committed icons
    unchanged), and Win32 `TerminateProcess` timeout hard-exit (`_hard_exit`). **Release
    hold:** frozen `v1.8.6-fork.14` release files (`.github/workflows/release.yml`,
    `labelImg.spec`, `requirements/release-*.txt`, `third_party_licenses/`) remain pinned
    to PyQt5 — do **not** cut a release tag until the follow-up PySide6 release-packaging
    milestone updates them.

### AI-assisted labeling

20. ~~**[L] COCO import/export**~~ — **done (2026-07-13)**: dataset-level Import/Export
    COCO... lane, content-sniffed against CreateML at every `.json` load site
    (`libs/coco_io.py`, `6b48a38`).
21. ~~**[L] Model-in-the-loop assist**~~ — **done (2026-07-13/14)**: `ModelBackend` seam +
    `InferenceService` + `AssistController` + provisional shapes shipped Phase 1
    (`6b48a38`, hardened in `a32acd3`); the real `YoloOnnxBackend` (ONNX YOLOv5/v8 via
    `onnxruntime`) and the optional `[ai]` extra shipped Phase 2 (`d324e41`, letterbox
    fix `c2ecf8e`).
22. ~~**[M] Score Folder for Active Learning**~~ — **done (2026-07-15, Phase 4)**:
    `AssistController.score_folder` batch-runs the model across every image in
    `m_img_list`, one at a time, records an uncertainty score for each image (so a large
    folder never blocks the UI thread), and is cancellable mid-run by triggering the
    same action again (`libs/assist/controller.py:1767-1848`). It scores the folder for
    active-learning review; it does not create suggestions or labels on each image.
23. ~~**[S/M] Active learning (uncertainty-sorted review queue)**~~ — **done (2026-07-15,
    Phase 4)**: `sort_by_uncertainty` (`Ctrl+Shift+U`) reorders `m_img_list` by
    `least_confidence`, most-uncertain-first, so the existing `g`/`b` triage walks the
    reordered stream (`libs/assist/controller.py:1997-2020`); `Restore Filesystem Order`
    undoes it. File-list rows show a live rank/score suffix and heat-map tint
    (`refresh_file_list`, `:2161-2208`).
24. ~~**[L] Polygon / keypoint annotation modes**~~ — **done (Phase 5)**:
    `Shape`/`Canvas`/`COCOReader`/`COCOWriter` now support `RECT`, single-ring
    `POLYGON` (`Ctrl+P`), and single-keypoint `POINT` (`Ctrl+K`) with
    `is_simple_polygon` validation, `v=1` preservation, and fail-closed rejection on
    non-COCO formats (`labelImg.py:3098-3102`).
25. ~~**[L] MobileSAM prompt-based segmentation**~~ — **done (Phase 6)**:
    `MobileSamBackend` (`libs/inference/mobile_sam.py`), pure Python+NumPy
    `mask_to_polygon` (`libs/inference/mask_utils.py`), `InferenceService`
    lease/LRU/32-bit request-ID lifecycle, `Canvas` `prompt_mode` overlay,
    `AssistController` Smart Segment (`Ctrl+M`), and standalone
    `tools/export_mobile_sam_onnx.py` (zero new runtime deps, zero bundled weights).
26. **[S] In-app AI Model Settings dialog** — **done**: **AI menu > Model Settings...**
    (`ModelSettingsDialog`, `libs/assist/settings_dialog.py`) lets a user pick a backend
    (`Disabled` / `YOLO (ONNX)` -- `stub` deliberately not offered, it is a test double
    that a persisted value of it is unconditionally treated as unset, see
    `_LEGACY_IMPLICIT_DEFAULT_BACKEND`) and a `.onnx` path (typed or via
    `QFileDialog.getOpenFileName`, `*.onnx`-filtered `Browse...`). OK validates, persists
    both settings keys immediately (`settings.save()`, not deferred to `closeEvent`), and
    rebuilds the backend live via `AssistController.apply_model_settings` -- the AI actions
    enable with no restart. Distinguishes "onnxruntime not installed in this build" from
    "bad/missing/corrupt model path" with different messages. Closes the gap the exe
    packaging work (item 16) left open: released binaries had a working ONNX runtime but no
    way to point it at a model file short of hand-editing the settings pickle.
