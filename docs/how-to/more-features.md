# How-to: 추가 기능 (분류·복사·클래스 편집·보기 모드)

> **범위:** 라벨링 핵심 외의 부가 기능 — 이미지 분류 Good/Bad(파일 이동), 이전 이미지의 박스 복사, 사전 정의 클래스 앱 내 편집, 고급 모드, 밝기 조절, 박스 색 변경, AI 메뉴 개요, 보기/탐색을 다룬다. 이 중 일부는 이 포크에서 추가된 커스텀 기능이다. AI 사용법 상세는 [auto-label.md](auto-label.md), 단축키 전체 표는 [../reference/shortcuts.md](../reference/shortcuts.md)를 본다.
> **대상:** 사용자.
> **상태:** 구현 반영 — 기준일 2026-07-20.

라벨링 핵심 외에 이 저장소에 있는 부가 기능들. 일부(이미지 분류·영속 클래스 편집)는 **이 포크에서 추가된 커스텀 기능**으로 업스트림 README에는 없다.

## ⚠️ 이미지 분류 Good/Bad (`g` / `b` / `Ctrl+Z`) — 파일을 이동함

> **주의: 파괴적 동작.** `g`/`b`는 수정자 없는 단일 키라 실수로 눌리기 쉽다. 미저장 확인과 대상 검사를 통과하면 **현재 이미지와 이동 대상으로 선택된 라벨이 디스크에서 다른 폴더로 이동**한다.

데이터셋을 빠르게 선별(검수)할 때, 현재 이미지를 좋은/나쁜 더미로 분류한다(`classify_current_image`, `labelImg.py:2979`):

- `g` (Classify Good) → 현재 이미지와 이동할 라벨을 `<연 폴더>_good/` 으로 이동
- `b` (Classify Bad) → `<연 폴더>_bad/` 으로 이동
- `Ctrl+Z` (Undo Classify) → 가장 최근 이동을 원위치로 되돌림(`undo_classify`, `labelImg.py:3196`)

분류 동작들은 File 메뉴(카테고리별 `Classify <이름> (<키> → _<이름>)` / Undo Classify / Edit Classify Categories, `labelImg.py:885-888`)에도 있으며, `g`/`b`는 이미지가 로드되기 전에는 비활성이다(`onLoadActive`, `labelImg.py:933-936`).

동작 상세:
- **`Open Dir`로 폴더를 먼저 열어야** 한다(아니면 상태바에 안내만 뜨고 아무 일도 안 함).
- **현재 이미지가 열린 디렉터리 목록(`m_img_list`)에 속할 때만 동작**한다(`labelImg.py:2761-2763`). `Open File`로 목록 밖 단일 파일을 연 상태에서는 차단된다 — 예전 `last_open_dir` 값 기준의 엉뚱한 `_good`/`_bad` 폴더로 이동하는 사고를 막기 위한 가드.
- 대상 폴더는 연 폴더의 **형제** 폴더 `os.path.dirname(연폴더) + "/<연폴더이름>_good"`(또는 `_bad`)에 자동 생성된다.
- 이미지와 기본 위치의 대응 라벨(.xml/.txt/.json)을 함께 옮긴다. 기본 파일이 없을 때는 플랫 VOC의 절대 `<path>`가 현재 이미지와 일치하는 경우에만 그 XML을 옮긴다. 다른 플랫 파일은 그대로 남고 경로마다 `label left at <path>`가 표시된다. 이동할 라벨도 남겨 둔 플랫 파일도 없으면 상태바에 `no label file found to move`가 표시된다. 최상위처럼 기본과 플랫이 겹치는 파일은 기본 위치로 취급한다. [탐색과 분류 규칙](../reference/formats.md#저장-경로와-자동-탐색)
  - ✅ **원자적**: 라벨 이동이 하나라도 실패하면(권한/잠금 등) 이미 옮긴 이미지·라벨을 모두 원위치로 되돌리고(`_rollback`) "Classify failed" 경고를 띄운다(`labelImg.py:2877-2917`). 따라서 이미지만 옮겨지고 라벨이 원래 폴더에 남는 어긋남은 생기지 않는다. 되돌리기까지 실패하면(드묾) "일부 파일이 남았을 수 있으니 확인하라"고 명시적으로 알리고, 이번에 새로 만든 빈 `_good`/`_bad` 폴더는 정리한다.
  - **YOLO 사전**. 대상 사전이 있으면 읽을 수 있어야 하고, 비어 있지 않은 TXT의 모든 행이 검증을 통과하고 사용한 클래스 ID의 이름이 원본 사전과 일치해야 한다. 대상 사전이 없으면 YOLO 리더가 건너뛰는 행을 제외하고 유효한 행이 하나 이상 있는지 확인한다. 읽을 수 있는 원본 사전은 대상에 비어 있지 않거나 읽을 수 없는 기존 TXT가 없을 때 복사한다. 원본 TXT나 사전을 검증할 수 없고 대상 사전도 없으면 파일을 이동하고 상태바에 경고를 표시한다. 빈 TXT는 사전 복사나 클래스 ID 대조 없이 이동한다. `classes.png`를 분류할 때도 `classes.txt`는 사전으로 제자리에 남는다. COCO 데이터셋은 원래 위치에 남는다.
- 대상 폴더의 이미지나 사이드카에 같은 stem이 있으면 이미지와 이동할 라벨에 동일한 `_1`, `_2` … 접미사를 붙인다.
- 미저장 변경이 있으면 저장/폐기/취소를 먼저 묻는다. 저장이 실패하거나 취소하면 분류를 중단한다. 폐기를 선택한 뒤 대상 검사나 폴더 준비에서 실패하면 디스크에서 현재 이미지를 다시 열고 편집이 폐기됐다고 알린다.
- 이동 후 디렉터리를 재스캔하고 다음 이미지를 연다. 같은 stem의 이미지가 하나만 남으면 이전에 불러오지 못했던 플랫 YOLO·CreateML·경로 없는 VOC가 로드될 수 있다. 절대 경로가 남은 이미지와 다른 플랫 VOC는 계속 제외된다.
- `classify_history`에 이동 기록이 쌓인다. `Ctrl+Z`는 복원할 이미지와 모든 사이드카의 원래 경로가 비어 있고 분류한 파일이 모두 남아 있는지 검사한다. 충돌이나 누락이 있으면 해당 경로를 알리고 파일이나 현재 편집, 이동 기록에 손대지 않는다. 검사를 통과하면 미저장 편집의 저장 여부를 확인한 뒤 복원한다.
- `Ctrl+Z` 성공 시 디렉터리를 다시 스캔하고 복원된 이미지를 연다. 이 이동에서 복사한 사전은 내용이 그대로이고 대상에 의존할 수 있는 다른 TXT가 없을 때 함께 제거한다(`labelImg.py:2947-3023`).
- 되돌리기 도중 일부 파일 복원이 실패하면 "Undo failed" 경고가 뜨고 이동 기록은 보존되므로, 원인(잠금/권한)을 해소한 뒤 `Ctrl+Z`를 다시 누르면 남은 파일부터 이어서 복원된다(`undo_classify`, `labelImg.py:3197-3233`).

판정은 **자동이 아니라** 사용자가 누른 키로만 정해진다.

### 카테고리는 사용자 정의 (2026-07-08)

g/good·b/bad는 **기본값**일 뿐이다. **File > Edit Classify Categories**에서 한 줄에
`<단축키> <폴더이름>` 형식으로 원하는 N개 카테고리(예: `k keep` / `x trash` / `r review`)를
정의하면 메뉴·단축키가 **재시작 없이** 재구성되고(`rebuild_classify_actions`,
`labelImg.py:3097`), 설정 pkl(`classifyTargets`)에 영구 저장된다. 중복 단축키는
거부된다. 이동 대상은 항상 `<현재폴더>_<이름>` 형제 폴더이고, 원자성·`Ctrl+Z` undo는
카테고리 수와 무관하게 동일하게 동작한다.

## 이전 이미지의 박스 복사 (`Ctrl+V`)

`Copy Previous Bounding Boxes`(`copy_previous_bounding_boxes`, `labelImg.py:3834`)는 **바로 이전 이미지의 어노테이션을 현재 이미지에 그대로 올리고 즉시 저장**한다. 이전 파일을 읽지 못하면 오류를 표시하고 현재 박스와 저장 대상을 유지한다. 연속 프레임/영상 캡처처럼 객체 위치가 거의 같은 이미지를 빠르게 라벨링할 때 유용하다. **File 메뉴**에 등록돼 있다(`labelImg.py:885-886`). **`Open Dir`로 연 이미지 목록 안에서만 동작**한다(목록의 이전 이미지를 참조하므로) — `Open File`로 단독으로 연 파일에서는 조용히 무시된다(현재 파일이 `m_img_list`에 없으면 그대로 반환하는 가드, `labelImg.py:3515-3523`).

## 사전 정의 클래스 앱에서 편집 (`Ctrl+Shift+E`)

`File → Edit Default Classes`(`Ctrl+Shift+E`, `edit_default_classes`, `labelImg.py:3519`)는 여러 줄 입력창을 띄워 클래스 목록을 받고 **`predefined_classes.txt`를 영구적으로 덮어쓴다**. 저장 후 라벨 히스토리·`w` 라벨 입력창·use-default-label 콤보박스를 즉시 갱신한다. 파일을 직접 편집하지 않고 앱 안에서 클래스를 관리할 수 있다. (메뉴 위치는 File, `labelImg.py:885-888`.)

**클래스 파일 선택:** 소스 실행은 명시한 파일, 아니면 `data/predefined_classes.txt`를 쓴다. pip 실행은 명시 경로가 없으면 사용자 파일이 있으면 그것을, 없으면 패키지 기본 파일을 쓴다. 명시 경로가 있으면 그 파일을 편집한다. Frozen exe는 암묵 실행에서 사용자 파일을 먼저 사용하고, 없으면 exe 옆 파일을 쓴다. 명시 경로를 주면 exe 옆 파일을 읽고 편집하며, 그 파일이 아직 없을 때만 명시 파일을 초기 복사 원본으로 쓴다. exe 옆 파일을 만들거나 편집하지 못하면 사용자 파일로 대체한다. 사용자 파일은 `$XDG_CONFIG_HOME/labelImg/predefined_classes.txt`(기본 `~/.config/labelImg/predefined_classes.txt`) 또는 `%APPDATA%\labelImg\predefined_classes.txt`다. 상대 `XDG_CONFIG_HOME`과 상대 `APPDATA`는 무시한다. 소스와 pip에서 빠진 명시 경로는 생성하지 않고 오류 대화상자를 표시하며 클래스 목록을 비운다. 빈 경로 인자는 생략으로 취급한다. Edit Default Classes는 선택된 파일에 원자적으로 쓴다. pip 업데이트는 site-packages의 수정 파일을 덮어쓸 수 있다.

## 고급 모드 (`Ctrl+Shift+A`)

`View → Advanced Mode`(`toggle_advanced_mode`, `labelImg.py:1242`, 체크형)는 초보/고급 UI를 전환한다. 고급 모드는 **Create RectBox / Edit 모드를 분리된 액션으로 노출**하고 도크 패널을 더 자유롭게 다룰 수 있게 한다. Space의 Verify는 두 모드에서 되고, `Ctrl+Shift+L`은 Advanced Mode에서만 동작한다. [explanation/canvas-interaction-model.md](../explanation/canvas-interaction-model.md)에서 말하는 CREATE/EDIT 모드가 UI에 드러나는 통로다.

## 밝기 조절 (LightWidget, `Ctrl+Shift++` / `-` / `=`)

툴바의 **밝기 스핀박스(0~100%)** 와 `Ctrl+Shift++`(밝게)/`Ctrl+Shift+-`(어둡게)/`Ctrl+Shift+=`(리셋), `Ctrl+Shift+휠`로 어두운 이미지를 밝게 보며 검수할 수 있다. **비파괴적**이다 — 화면 오버레이(`canvas.overlay_color`)만 바꾸고 저장 픽셀은 건드리지 않는다(`LightWidget.color()` → `paint_canvas`, `labelImg.py:2405`). 기본값 50%는 "변화 없음". 밝기 스핀박스는 기본(초보) 모드 툴바에만 표시된다 — 고급 모드에서는 툴바에서 사라지므로 단축키나 View 메뉴로 조절한다(`labelImg.py:791-793, 911-919, 1169-1175`).

## 박스 색 변경 (`Ctrl+L`)

`Edit → Box Line Color`(`Ctrl+L`, `choose_color1`)는 색상 다이얼로그(알파 채널·Restore Defaults)로 박스 선 색을 바꾸고 설정에 영속화한다(`SETTING_LINE_COLOR`). 선택한 박스의 선/채움 색은 고급 모드의 Shape Line/Fill Color 액션으로 따로 바꿀 수 있다.

## AI 자동 라벨링 (`&AI` 메뉴)

모델이 이미지를 보고 박스를 **제안**하고, 사람이 받아들이거나 버리는 기능이다(이 포크에서 추가). 새
**AI 메뉴**에 `Auto-label Image`(`Ctrl+I`)·`Accept All Suggestions`(`Ctrl+Return`)·
`Reject All Suggestions`(`Ctrl+Backspace`)와 신뢰도 임계값 슬라이더가 있다(`AssistController`,
`libs/assist/controller.py`). 제안은 점선/반투명으로 표시되며 **받아들이기 전까지는 저장되지 않는다**.
기본 설치는 백엔드가 전혀 설정되지 않은 상태라 Model Settings... 외의 **AI 액션이 비활성화**돼 있다.
실제 ONNX 모델로 검출하려면 이 저장소 루트에서 `pip install -e ".[ai]"`(이 포크는
PyPI 미배포이므로 `pip install labelImg[ai]`는 무관한 업스트림 패키지를 받는다)와 모델 백엔드/경로
설정이 모두 필요하다. 전체 절차 → [auto-label.md](auto-label.md).

## 보기/탐색

- **Fit Window** `Ctrl+F` · **Fit Width** `Ctrl+Shift+F` · **원본 크기(100%)** `Ctrl+=` (`labelImg.py:756-763`).
- **모든 박스 숨기기/보이기** `Ctrl+H` / `Ctrl+A` (`toggle_polygons`).
- **최근 파일** `File → Open Recent` — 최근 연 파일 최대 7개(세션 간 영속, `SETTING_RECENT_FILES`).

전체 단축키 → [../reference/shortcuts.md](../reference/shortcuts.md). 검증/플래그/모드 → [verify-and-difficult.md](verify-and-difficult.md).
