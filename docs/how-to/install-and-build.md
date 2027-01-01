# How-to: 설치 · 빌드 · 패키징

> **범위:** labelImg 설치·빌드·패키징 — PyPI 설치, 소스에서 실행(Linux/macOS/Windows), AI 자동 라벨링 extra, Makefile 빌드 타겟, pyinstaller `onedir` 번들과 onnxruntime 번들, 테스트 실행, PyPI 패키징/배포를 다룬다. 처음 실행 따라하기는 다루지 않는다([../tutorials/first-run.md](../tutorials/first-run.md)).
> **대상:** 개발자.
> **상태:** 구현 반영 — 기준일 2026-07-20.

## 의존성

- **Python 3.8 이상**(`setup.py:15-18`). 선택 extra `[ai]`의 `onnxruntime>=1.15` 릴리스 중 Python 3.8용
  wheel이 있어 pip는 3.8에서 호환되는 이전 버전을 고른다. CI는 Python 3.8, 3.9, 3.12, 3.13에서 기본 의존성을
  설치하고 테스트 스위트를 실행하며, `[ai]`는 3.12에서만 검증한다.
- `pyqt5`, `lxml`.
- `requirements/requirements-linux-python3.txt`에는 PyQt5와 lxml 의존성이 버전 고정 없이 적혀 있다.
- **선택 extra `[ai]`**: `onnxruntime>=1.15`, `numpy`(`setup.py:27-29`, `EXTRA_DEP`). AI 자동 라벨링의
  실제 ONNX 모델 백엔드(`libs/inference/yolo_onnx.py`)에만 필요하고 기본 설치(`REQUIRED_DEP`)에는
  들어가지 않는다 — 설치 안 해도 `pyqt5`+`lxml`만으로 앱은 완전히 동작한다. 다만 기본 설치는
  **백엔드가 전혀 설정되지 않은 상태**라 Model Settings 외의 AI 액션은 비활성화돼 있다.
  Model Settings는 모델이 없어도 열 수 있다. extras를 설치하고 모델 백엔드/경로를 설정하면
  다른 AI 액션이 활성화된다. 자세한 사용법은
  [auto-label.md](auto-label.md).

## A. PyPI 설치(가장 간단)

```shell
pip3 install labelImg
labelImg
labelImg [IMAGE_PATH] [PRE-DEFINED CLASS FILE] [SAVE_DIR]
```

이 포크의 소스 트리에서 `pip install .`을 실행하면 빌드 중 Qt 리소스를 자동 컴파일한다.
빌드 격리가 PyQt5 빌드 의존성을 설치하므로 네트워크 연결이 필요하다. 소스 실행과
editable 설치(`pip install -e .`)는 기존처럼 `make qt5py3`가 필요하다.

> ⚠️ 이 PyPI 패키지는 업스트림 `labelImg`이며 **이 포크의 기능(AI 자동 라벨링, COCO
> 가져오기/내보내기 등)을 전혀 포함하지 않는다** — `[ai]` extra를 추가로 설치해도
> 업스트림 패키지에는 애초에 이 포크의 AI 코드가 없으므로 아무 의미가 없다. AI 자동
> 라벨링을 포함한 이 포크의 기능을 쓰려면 아래 **B. 소스에서 실행**을 따라야 한다.

## B. 소스에서 실행

소스로 실행하려면 **Qt 리소스를 먼저 컴파일**해야 한다. `resources.qrc`(아이콘 + 다국어 문자열 매니페스트)를 `pyrcc5`로 `libs/resources.py`에 임베드한다.

### Linux/Ubuntu (Python3 + Qt5)

```shell
sudo apt-get install pyqt5-dev-tools
python3 -m venv .venv
. .venv/bin/activate
pip install .
make qt5py3                 # = python3 -m libs.build_resources
python3 labelImg.py
python3 labelImg.py [IMAGE_PATH] [PRE-DEFINED CLASS FILE] [SAVE_DIR]
```

### macOS

```shell
pip3 install pyqt5 lxml
make qt5py3
python3 labelImg.py
```

### Windows

```shell
python -m libs.build_resources                    # PyQt5 리소스 컴파일(SHA-256 스탬프)
python labelImg.py
python labelImg.py [IMAGE_PATH] [PRE-DEFINED CLASS FILE] [SAVE_DIR]
```

### AI 자동 라벨링 extra (선택)

실제 ONNX 모델로 추론하려면(`[ai]` extra: `onnxruntime`+`numpy`), 위 세 플랫폼 어디서든 이
저장소 루트에서 다음을 실행한다:

```shell
pip install -e ".[ai]"
```

이 포크는 PyPI에 `labelImg`라는 이름으로 배포되어 있지 **않다** — `pip3 install
labelImg[ai]`(A절)를 실행하면 이 저장소와 무관한 업스트림 패키지를 받게 되므로, extra는
반드시 위처럼 로컬 체크아웃에서 설치해야 한다. 자세한 사용법은 [auto-label.md](auto-label.md).

> `make qt5py3`이 하는 일은 `$(PYTHON) -m libs.build_resources` 실행이다(`Makefile:14-15`). 소스 실행·editable 설치는 이 파일이 필요하고, 일반 `pip install .`은 빌드 단계에서 이를 자동 생성한다.

> 위치 인자 3개는 모두 선택적이다(`labelImg.py:6452-6456`): ① `IMAGE_PATH` — 이미지 폴더 또는 단일 이미지 파일, ② `PRE-DEFINED CLASS FILE` — 클래스 목록 파일(기본 `data/predefined_classes.txt`), ③ `SAVE_DIR` — 어노테이션 저장 폴더. `IMAGE_PATH`가 폴더여도 `SAVE_DIR`는 유효하다 — 시작 시 `open_dir_dialog(silent=True)`가 명령줄 `save_dir`를 `default_save_dir`로 유지한다(`labelImg.py:3835-3862`). 단, 실행 후 메뉴의 Open Dir로 폴더를 열면 `default_save_dir`가 그 폴더로 재설정되므로, 저장 폴더를 따로 쓰려면 Open Dir **이후에** Change Save Dir를 실행해야 한다.

## C. 빌드 타겟(Makefile)

| 타겟 | 동작 |
|---|---|
| `make qt5py3` (= `qt5`) | `$(PYTHON) -m libs.build_resources`로 SHA-256 스탬프 리소스 컴파일 |
| `make testpy3` | `$(PYTHON) -m pytest tests` |
| `make all` | `qt5` + `test` |
| `make clean` | 저장소 내부 `build`, `dist`, `labelImg.egg-info`, `libs/resources.py`, `__pycache__`, `.pytest_cache`, `.ruff_cache` 삭제 (`~/.labelImgSettings.pkl` 미삭제) |

## D. `onedir` 번들(pyinstaller)

```shell
pip install pyinstaller
python -m libs.build_resources --force
pyinstaller labelImg.spec
```

spec은 LGPL v3 §4(d)(1) 준수를 위해 `dist/labelImg/` `onedir` 폴더(`labelImg.exe` + 사용자가 교체 가능한 `_internal/` 공유 라이브러리)를 생성하며 `data/`와 onnxruntime 런타임을 `_internal/`에 함께 번들한다. 릴리스 workflow는 빌드한 `dist/labelImg/labelImg.exe`를 최대 180초 실행해 self-test를 수행하고, frozen 모드와 AI 추론 성공 및 Qt 라이브러리 교체 가능성을 확인한다. macOS는 별도로 `py2app`을 설치한 환경에서 `setup.py`의 `py2app` 경로로 `.app`을 만들 수 있다(구 `build-tools/build-for-macos.sh` 스크립트는 제거됨).

`LABELIMG_SELF_TEST` 환경 변수에 JSON 보고서 경로를 지정하면 Qt 리소스, 메인 창, 문자열, 번들 `predefined_classes.txt`, ONNX 추론을 검사한다. 보고서의 `bundled_class_file`은 파일이 있고 비어 있지 않을 때 `ok`이며, ONNX 모델은 onnxruntime의 `datasets/mul_1.onnx` 데이터 파일 경로에서 찾는다(없으면 AI 상태를 `error:`로 기록). 종료 코드는 성공 0, 검사 실패 1, 보고서 쓰기 실패 2이며, `LABELIMG_SELF_TEST_REQUIRE_AI=1`이면 ONNX 검사가 필수다.

> 참고: frozen exe는 암묵 실행에서 사용자 클래스 파일을 먼저 찾고, 없으면 exe 옆 `predefined_classes.txt`를 사용한다. 명시 클래스 파일 경로를 주면 exe 옆 파일을 읽고 편집하며, exe 옆 파일이 없을 때만 명시 파일을 초기 복사 원본으로 쓴다. 클래스 선택과 저장 경로는 [`more-features.md`](more-features.md#사전-정의-클래스-앱에서-편집-ctrlshifte)에 정리돼 있다(`labelImg.py:5983-6027`).

### onnxruntime(ONNX 런타임) 번들

`labelImg.spec`은 빌드 환경에 `onnxruntime`이 설치돼 있으면(`pip install -e ".[ai]"` 또는 CI의
`pip install pyinstaller ".[ai]"`) `onnxruntime`/`numpy`를 `dist/labelImg/_internal/`에 함께 번들한다 — AI 자동 라벨링 코드
(`libs/inference/yolo_onnx.py`)뿐 아니라 그 코드가 런타임에 실제로 필요로 하는 네이티브 런타임
(`onnxruntime_pybind11_state*.pyd`, `onnxruntime.dll`, `onnxruntime_providers_shared.dll`)까지 함께
들어간다는 뜻이다. 예전에는 번들에 AI *코드*만 들어가고 이 *런타임*이 빠져 있어서, 배포본으로는
`build_backend()`가 항상 `MissingDependency`로 실패했다(AI 메뉴가 늘 회색으로 남았다) — 지금은 고쳐졌다.

Windows에서는 PyQt5-Qt5가 자체 포함한 오래된 MSVC 런타임 DLL이 onnxruntime의 네이티브 모듈과 충돌할 수 있어,
`labelImg.spec`은 `upx=False`로 패키징하고 비맹글링 MSVC 런타임 DLL(`msvcp140*.dll`, `vcruntime140*.dll`, `concrt140.dll`)에 대해
PE x64(`0x8664`) 아키텍처를 항상 검사한다. 릴리스 CI(`release.yml`)는 `tools/select_msvc_redist.py --clean-pyqt5`로
`vswhere.exe`에서 Visual Studio x64 Redistributable CRT(`>= 14.40`, `System32` 폴백 없음)를 선택해
`LABELIMG_MSVC_REDIST_DIR`·`LABELIMG_MSVC_REQUIRED_DLLS`로 고정하며, Qt 디렉터리 삭제 전 모든 대체 DLL 존재를 검증하고
`labelImg.spec`이 최종 번들 루트 복사본을 해당 디렉터리에서 엄격히 채운다.
로컬 AI 빌드(`onnxruntime` 포함)는 번들된 모든 비맹글링 MSVC 런타임 DLL이 `>= 14.40`이고
`msvcp140.dll`/`vcruntime140.dll`이 포함돼야 통과한다(미고정 로컬 비-AI 빌드는 PyQt5-Qt5 5.15.2의 `14.26` x64를 허용).
`numpy.libs/msvcp140-*.dll`처럼 delvewheel 해시가 붙은 wheel 전용 복사본은 루트 교체 대상에서 제외한다.

소스 실행은 첫 PyQt5 import 전에 `libs/msvc_runtime.py`가 System32의 MSVC 런타임을 먼저 로드해 이 충돌을
막는다. 이 보호는 `labelImg.py`를 가져오는 진입점(`labelImg` 명령, `python labelImg.py`)에만 적용되며,
python.org Python on Windows에서 다른 코드가 onnxruntime보다 먼저 PyQt5를 import하면 보호되지 않는다.
단, python.org Python으로 Windows에서 AI를 소스 실행할 때 설치된 VC++ 2015-2022 재배포 패키지가
14.40보다 오래됐다면 충돌할 수 있으므로 현재 버전(14.40 이상)을 설치한다.

아이콘 소스(`resources/icons/app.svg`)는 MIT 라이선스 원본 기하 SVG이며, 바이너리 `app.png`/`app.icns` 재생성과
휴면 `third_party_licenses/sqlite-3.49.1.0/sqlite3.h` 및 `SOURCES.tsv` 행 정리는
`python tools/finalize_icon_and_cleanup.py` 후 `python -m libs.build_resources --force`로 완료되었다.
`release.yml`의 모든 빌드는 패키징 전에 `python tools/finalize_icon_and_cleanup.py --check`를 무조건 강제 통과시킨다.

`collect_all('onnxruntime')`으로 통째로 긁는 방식은 시도했지만 빌드 자체가 깨진다: 그 방식이 함께 끌어오는
`onnxruntime.transformers.torch_onnx_export_helper`(`import torch` 포함)를 PyInstaller가 정적 분석하려는
순간 `pyinstaller-hooks-contrib`의 torch 훅이 격리 서브프로세스로 torch 서브모듈을 수집하려다 죽는다(exit
code 3). 이 포크는 순수 CPU 추론만 쓰고 학습/양자화/변환기-내보내기 헬퍼는 전혀 쓰지 않으므로,
`labelImg.spec`은 `collect_dynamic_libs('onnxruntime')` + `collect_data_files('onnxruntime')`와 추론에
실제로 필요한 hiddenimports 몇 개만 골라 쓰고, `torch`/`onnxruntime.training`/`onnxruntime.quantization`/
`onnxruntime.transformers`는 `Analysis(excludes=[...])`로 명시적으로 제외한다(`labelImg.spec:47-79`).
`onnxruntime`이 빌드 환경에 없으면(기본 설치) 이 블록은 통째로 건너뛰고, `data/` 번들 등 나머지는 그대로인
평범한 exe가 만들어진다. 모델을 설정하기 전까지 모델 종속 AI 액션은 비활성 상태다.

> ⚠️ **exe에는 여전히 모델 가중치가 들어있지 않다.** 이 번들은 *런타임*(onnxruntime 자체)일 뿐, `.onnx`
> 가중치 파일이 아니다(라이선스 이유는 [`data/models/README.md`](../../data/models/README.md) 참고). 배포된
> exe를 받아 AI 메뉴를 쓰려면 사용자가 직접 `.onnx` 파일을 구해 **AI 메뉴 > Model Settings...**에서
> 지정해야 한다 — 앱 안에 파일 선택 대화상자(`Browse...`)가 있는 다이얼로그이고, 적용하면 재시작 없이
> 바로 AI 액션이 켜진다(자세한 절차는 [`docs/how-to/auto-label.md`](auto-label.md) 참고). "exe만 받으면
> AI가 바로 동작한다"는 뜻은 아니다 — 모델 파일은 여전히 사용자가 직접 준비해야 한다.

릴리스 실행 파일은 GitHub Releases에서 받아 사용한다. 저장소에는 최신 상태를 보장하는 `dist` 빌드 산출물이 없다. 직접 패키징하려면 현재 체크아웃에서 아래 절차를 따른다.

## E. 테스트

```shell
python -m pytest tests      # 또는 make testpy3
```
pytest를 먼저 설치해야 한다(`pip install pytest`).

테스트는 `tests/`의 전체 스위트를 실행한다. 테스트 파일과 케이스 수는 변경될 수 있으므로 pytest 실행 결과를 기준으로 한다.

소스 줄이 밀려 인용 검사가 실패하면 `python tests/test_doc_citations.py --fix`를 실행한다. 남은 인용은 직접 확인해 고친 뒤 `--record`로 기록한다. `--record`는 현재 줄을 맞다고 기록하므로 먼저 확인한다.

> ℹ️ `test_stringBundle`은 로케일 환경변수를 `os.environ.get()`으로 안전 조회하도록 고쳐져, `LC_ALL`/`LANG`이 없는 Windows PowerShell/cmd에서도 그대로 통과한다(`tests/test_stringBundle.py`). 별도 환경변수 설정이 필요 없다.
> `test_io`는 `tmp_path` 아래에서 VOC XML과 CreateML JSON을 작성·읽으며, 산출물은 작업 트리 밖의 임시 폴더에 작성된다.

## F. 패키징/배포(PyPI)

`setup.py`가 버전을 `libs/__init__.py`(현재 `1.8.6+fork.15`, 프리릴리스)에서 동적으로 읽고, 콘솔 스크립트 진입점 `labelImg=labelImg.labelImg:main`을 등록한다. 구 `UploadCommand` / `make pip_upload`는 제거되었다. 릴리스 워크플로(`.github/workflows/release.yml`)는 버전의 `+`를 `-`로 바꾸고 앞에 `v`를 붙인 태그와 일치하지 않으면 릴리스를 중단하며(`v`/`V` 허용), 다음 산출물을 모두 빌드·검증한다:

- **Windows PyInstaller `onedir` 번들** (`build`): `dist/labelImg-windows-x86_64.zip` (내부 `labelImg/labelImg.exe`, `_internal/`, `LICENSE`, `THIRD_PARTY_NOTICES.md`) + `dist/labelImg-third-party-notices.zip` + 각 `.sha256`.
  - 선택적 **Authenticode 서명 훅**: 저장소 시크릿 `WINDOWS_SIGNING_CERT_PFX_BASE64`와 `WINDOWS_SIGNING_CERT_PASSWORD`(선택 변수 `WINDOWS_SIGNING_TIMESTAMP_URL`)가 모두 설정된 경우에만 `dist\labelImg\labelImg.exe`에 `signtool.exe` SHA-256 서명 및 검증을 실행하고 임시 PFX를 `always()` 단계에서 삭제한다. 둘 중 하나만 설정되면 fail-closed로 중단한다.
- **Linux PyInstaller `onedir` 번들** (`build-linux`, `ubuntu-24.04`): 고정 `requirements/release-linux-py312.txt` 기반으로 `dist/labelImg-linux-x86_64.tar.gz`를 빌드·스모크 테스트(`LABELIMG_SELF_TEST_REQUIRE_AI=1`)하고 `tools/collect_linux_notices.py --bundle-dir dist/labelImg`로 `dist/labelImg-linux-x86_64-third-party-notices.zip`과 각 `.sha256`을 생성한다.
- **Python 배포판** (`build-dist`): 깨끗한 `sdist` 압축 해제본에서 격리 `wheel`을 빌드·오프라인 스모크 테스트하고 `dist/python/*.whl`, `dist/python/*.tar.gz`와 각 `.sha256`을 생성한다.
- **GitHub Artifact Attestation** (`publish`): `actions/attest-build-provenance`로 6개 배포 아카이브/바이너리에 무료 출처 증명을 발급한다. 사용자는 다음 명령으로 검증할 수 있다:

```shell
gh attestation verify labelImg-windows-x86_64.zip --repo youngunghan/labelImg
gh attestation verify labelImg-linux-x86_64.tar.gz --repo youngunghan/labelImg
```

관련: [../explanation/architecture.md](../explanation/architecture.md)(리소스 파이프라인) · [reset-and-troubleshoot.md](reset-and-troubleshoot.md)
