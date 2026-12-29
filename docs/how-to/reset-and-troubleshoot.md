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

`Reset All`은 미저장 편집이 있으면 저장·폐기·취소를 묻는다. 취소하면 설정을 바꾸지 않는다. 계속하면 창을 닫고 설정 파일을 초기화한 뒤 앱을 다시 연다(`labelImg.py:5858-5881`).

> 설정 로더(`Settings.load`)는 손상된 pkl을 무시하고 빈 설정으로 동작한다(GUI에는 에러가 뜨지 않고, 콘솔 실행 시에만 `Loading setting failed`가 출력된다 — `libs/settings.py:121`). "왜 설정이 안 먹지" 싶으면 파일 삭제가 가장 확실하다.

## 자주 겪는 문제

### 클래스 목록이 안 뜨거나 이상하다

클래스 목록은 설정 pkl이 아니라 클래스 파일에서 읽는다. 선택 우선순위는 다음과 같다.

| 실행 형태 | 명시 경로가 있을 때 | 경로를 생략했을 때 | Edit Default Classes 저장 위치 |
|---|---|---|---|
| 소스 | 명시 파일 | `data/predefined_classes.txt` | 선택 파일 |
| pip | 명시 파일 | 사용자 파일이 있으면 사용, 아니면 패키지 기본 파일 | 명시 파일은 그 파일; 생략 시 사용자 파일 |
| frozen exe | 명시 파일이면 exe 옆 파일을 읽고 편집하며, exe 옆 파일이 없을 때 명시 파일을 초기 복사 원본으로 쓴다 | 사용자 파일이 있으면 사용, 없으면 exe 옆 파일; 둘 다 없으면 exe 옆에 생성 | 명시 모드는 exe 옆 파일. 암묵 모드는 `self.predefined_classes_file`(기존 사용자 파일이 있으면 그것, 아니면 exe 옆 파일); exe 옆 파일 쓰기 실패 시 사용자 파일로 대체 |

사용자 파일은 `$XDG_CONFIG_HOME/labelImg/predefined_classes.txt`(기본 `~/.config/labelImg/predefined_classes.txt`) 또는 `%APPDATA%\labelImg\predefined_classes.txt`다. 상대 `XDG_CONFIG_HOME`과 상대 `APPDATA`는 무시한다. frozen exe에서 명시 경로를 주면 빠진 exe 옆 파일을 그 경로의 내용으로 한 번 시드한다. 소스와 pip에서 빠진 명시 경로는 생성하지 않고 오류 대화상자를 표시하며 클래스 목록을 비운다. 빈 클래스 파일 인자는 생략으로 처리된다. pkl을 지우거나 `Reset All`을 해도 클래스는 바뀌지 않는다. Edit Default Classes는 원자적으로 쓴다. pip 업데이트는 site-packages 안에서 직접 편집한 기본 파일을 덮어쓸 수 있으므로 사용자 파일을 유지한다.

### 아이콘/문자열이 안 보이거나 import 에러

`libs/resources.py`가 없거나 옛 버전이다. 리소스를 다시 컴파일한다:
```shell
python -m libs.build_resources --force
```
이 포크는 PyQt5와 `libs.build_resources`(SHA-256 스탬프 포함)만 지원한다. 구버전 `pyrcc4`나 직접 `pyrcc5` 호출은 사용하지 않는다(`--check`가 stale로 보고한다). → [install-and-build.md](install-and-build.md)

### YOLO 라벨 인덱스가 어긋난다

기존 라벨을 만든 `classes.txt`가 그 라벨 TXT 옆에 있는지 확인하라. 이 버전은 기존 ID 순서를 유지하고 새 이름만 추가한다. 루트 세션에서 사전 간 순서 충돌이 발견되면 오류에 표시된 사전 경로와 첫 불일치 ID를 기준으로 수동 조정한다. 하위 폴더는 그 인접 사전으로 따로 열 수 있다. 빈 사전은 저장을 거부한다. 사전 없는 기존 TXT는 공백 이외의 내용이 있거나 읽기 또는 UTF-8 디코딩에 실패하면 저장을 거부한다. [YOLO 사전과 거부 조건](../reference/formats.md#2-yolo-txt--classestxt)

### difficult/verify가 사라진다

YOLO와 CreateML은 difficult를 저장하지 않으며, 읽을 때 모든 박스의 difficult는 `False`다. verify는 YOLO에 저장되지 않는다. → [verify-and-difficult.md](verify-and-difficult.md) · [../reference/formats.md](../reference/formats.md)

### 라벨 파일을 읽지 못했다는 오류가 뜬다

현재 이미지의 VOC·CreateML·COCO 파일을 읽지 못하면 파일 경로가 상태바와 오류 대화상자에 표시되고 화면에는 박스가 표시되지 않는다. 해당 경로가 저장 대상이면 저장을 거부한다. 파일을 고치거나 다른 곳으로 옮긴 뒤 이미지를 다시 열거나 편집 내용을 버릴 수 있다. 다른 경로로 저장할 수도 있다. → [../reference/formats.md](../reference/formats.md)

라벨 파일이 멀쩡한데도 박스가 안 뜨면 `Change Save Dir`의 저장 루트와 이미지의 상대 경로를 확인하라. 기본 위치에 빈 파일이나 읽을 수 없는 파일이 있으면 예전 플랫 파일이 가려질 수 있다. 플랫 VOC의 절대 `<path>`가 달라진 경우에는 File → Open Annotation으로 직접 열 수 있다. 플랫 YOLO·CreateML·경로 없는 VOC는 스캔 목록에서 stem의 소유자가 유일해야 자동 로드된다. [위치 우선 탐색과 남겨 둔 플랫 파일](../reference/formats.md#저장-경로와-자동-탐색)

### Open으로 단일 파일을 열었더니 File List가 사라짐

`load_file`은 열려는 파일이 현재 이미지 목록(`m_img_list`)에 없으면 File List를 비운다(`labelImg.py:3409-3417`). 폴더 단위로 작업하려면 `Open Dir`을 쓰라.

명령줄에서 지정한 이미지 경로가 존재하지 않거나 이미지로 읽히지 않으면 오류 대화상자가 표시된다(`labelImg.py:3422-3432`).

File > Close로 이미지를 닫아도 이미지 목록과 현재 인덱스는 유지된다. Next/Prev는 닫힌 이미지의 인덱스를 기준으로 다음/이전 이미지를 연다(`labelImg.py:4085-4092, 3973-3996, 3998-4021`).

### 한글(비ASCII) 클래스명이 깨진다

(2026-07-08 해결) YOLO 라벨 txt와 `classes.txt`는 읽을 때 `utf-8-sig`를 사용해 BOM을 제거하고, 저장할 때 UTF-8을 쓴다. CreateML JSON은 UTF-8로 읽고 쓴다. 이전 버전에서 cp949 같은 인코딩으로 저장한 파일은 읽기 오류가 날 수 있다. 기존 클래스 순서를 보존한 채 UTF-8로 변환한다(`libs/yolo_io.py:545-546,567-569`).

관련: [../reference/settings.md](../reference/settings.md) · [../reference/modules.md](../reference/modules.md)
