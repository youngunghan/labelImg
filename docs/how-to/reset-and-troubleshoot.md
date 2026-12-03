# How-to: 설정 리셋 · 문제 해결

> **범위:** 설정 리셋 방법과 자주 겪는 문제의 증상별 해결을 다룬다 — 클래스 목록, 아이콘/문자열·import 에러, YOLO 라벨 인덱스, difficult/verify 소실, 라벨 파일이 열리지 않는 경우, 단일 파일 Open 시 File List, 비ASCII 클래스명. 설정 키의 의미는 다루지 않는다([../reference/settings.md](../reference/settings.md)).
> **대상:** 운영.
> **상태:** 구현 반영 — 기준일 2026-07-20.

## 설정 리셋

설정(창 배치·저장 폴더·최근 파일 등)이 꼬였을 때:

1. 메뉴 `File → Reset All`, 또는
2. 홈 디렉터리의 `~/.labelImgSettings.pkl`을 직접 삭제:
   ```shell
   rm ~/.labelImgSettings.pkl        # Linux/macOS
   del %USERPROFILE%\.labelImgSettings.pkl   # Windows
   ```

`make clean`도 이 파일을 지운다. 내부적으로 `Reset All`은 `Settings.reset()`(파일 삭제 + 메모리 초기화) 후 창을 닫고 `QProcess.startDetached`로 앱을 재시작한다(`labelImg.py:2264-2268`). 단, 재시작은 `os.path.abspath(__file__)`(파이썬 스크립트 경로)를 직접 실행하는 방식이라 Windows나 빌드된 exe에서는 자동 재시작이 안 될 수 있다 — 그 경우 창이 닫힌 뒤 수동으로 다시 실행하면 된다(설정 초기화 자체는 완료된 상태).

> 설정 로더(`Settings.load`)는 손상된 pkl을 무시하고 빈 설정으로 동작한다(GUI에는 에러가 뜨지 않고, 콘솔 실행 시에만 `Loading setting failed`가 출력된다 — `libs/settings.py:37`). "왜 설정이 안 먹지" 싶으면 파일 삭제가 가장 확실하다.

## 자주 겪는 문제

### 클래스 목록이 안 뜨거나 이상하다

클래스 목록은 설정 pkl이 아니라 `predefined_classes.txt`에서 읽는다(소스 실행: `data/predefined_classes.txt`, exe 실행: exe 옆 `predefined_classes.txt` — `get_persistent_classes_file`, `labelImg.py:2345`). pkl을 지우거나 `Reset All`을 해도 클래스는 바뀌지 않는다. 메뉴 `File → Edit Default Classes`(Ctrl+Shift+E)로 수정하거나 해당 txt 파일을 직접 편집하라(한 줄에 한 클래스).

### 아이콘/문자열이 안 보이거나 import 에러

`libs/resources.py`가 없거나 옛 버전이다. 리소스를 다시 컴파일한다:
```shell
pyrcc5 -o libs/resources.py resources.qrc     # PyQt5
```
PyQt5는 `pyrcc5`, 구버전 PyQt4는 `pyrcc4`다. 섞으면 안 된다. → [install-and-build.md](install-and-build.md)

### YOLO 라벨 인덱스가 어긋난다

기존 라벨을 만든 `classes.txt`가 그 라벨 TXT 옆에 있는지 확인하라. 이 버전은 기존 ID 순서를 유지하고 새 이름만 추가한다. 루트 세션에서 사전 간 순서 충돌이 발견되면 오류에 표시된 사전 경로와 첫 불일치 ID를 기준으로 수동 조정한다. 하위 폴더는 그 인접 사전으로 따로 열 수 있다. 빈 사전은 저장을 거부한다. 사전 없는 기존 TXT는 공백 이외의 내용이 있거나 읽기 또는 UTF-8 디코딩에 실패하면 저장을 거부한다. [YOLO 사전과 거부 조건](../reference/formats.md#2-yolo-txt--classestxt)

### difficult/verify가 사라진다

포맷별 지원이 다르다. YOLO는 difficult를 저장하지 않고, CreateML은 읽을 때 difficult를 모두 True로 만든다. verify는 YOLO에 저장되지 않는다. → [verify-and-difficult.md](verify-and-difficult.md) · [../reference/formats.md](../reference/formats.md)

### 라벨 파일이 안 열리는데 에러도 없다

`PascalVocReader`는 모든 파싱 예외를, `CreateMLReader`는 JSON 디코드 실패(ValueError)를 삼키고 **빈 결과**를 돌려준다(조용한 실패). 단 CreateML JSON이 문법은 맞지만 구조가 다르면(필수 키 누락 등) 예외가 그대로 전파된다. 라벨 파일이 손상됐거나 포맷이 안 맞으면 박스가 그냥 안 뜬다. 파일을 직접 열어 구조를 확인하라. → [../reference/formats.md](../reference/formats.md)

라벨 파일이 멀쩡한데도 박스가 안 뜨면 `Change Save Dir`의 저장 루트와 이미지의 상대 경로를 확인하라. 기본 위치에 빈 파일이나 읽을 수 없는 파일이 있으면 예전 플랫 파일이 가려질 수 있다. 플랫 VOC의 절대 `<path>`가 달라진 경우에는 File → Open Annotation으로 직접 열 수 있다. 플랫 YOLO·CreateML·경로 없는 VOC는 스캔 목록에서 stem의 소유자가 유일해야 자동 로드된다. [위치 우선 탐색과 남겨 둔 플랫 파일](../reference/formats.md#저장-경로와-자동-탐색)

### Open으로 단일 파일을 열었더니 File List가 사라짐

`load_file`은 열려는 파일이 현재 이미지 목록(`m_img_list`)에 없으면 File List를 비운다(`labelImg.py:1476-1478`). 폴더 단위로 작업하려면 `Open Dir`을 쓰라.

### 한글(비ASCII) 클래스명이 깨진다

(2026-07-08 해결) YOLO 라벨 txt·`classes.txt`·CreateML JSON 모두 읽기/쓰기가 UTF-8로 고정되어 비ASCII 클래스명이 플랫폼과 무관하게 라운드트립된다. 이전 버전으로 저장한 사전이 cp949 같은 인코딩이면 읽기와 저장에 실패할 수 있다. 기존 클래스 순서를 보존한 채 UTF-8로 변환한다. YOLO 사전은 읽을 때 UTF-8 BOM을 제거하고 개행을 정규화한다.

관련: [../reference/settings.md](../reference/settings.md) · [../reference/modules.md](../reference/modules.md)
