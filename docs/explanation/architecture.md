# 아키텍처

> **범위:** 단일 윈도우 데스크톱 앱 labelImg의 구성 — MainWindow(컨트롤러)·Canvas(뷰)·Shape(모델), LabelFile 파사드와 Reader/Writer, AI 어시스트 컨트롤러, 기반 모듈, 리소스 파이프라인, 진입점을 설명한다. 파일별 클래스/함수 목록은 다루지 않는다([../reference/modules.md](../reference/modules.md)). ML 어시스트의 설계 근거는 [ml-assist-architecture.md](ml-assist-architecture.md)를 본다.
> **대상:** 개발자.
> **상태:** 구현 반영 — 기준일 2026-07-20.

labelImg는 **단일 윈도우 데스크톱 앱**이다. 외부 서버·DB·네트워크가 없고, 모든 상태는 메모리에 있으며 결과는 디스크의 라벨 파일(및 포크의 good/bad 분류 시 이동되는 이미지·라벨 파일)로 떨어진다. 구조는 전형적인 **컨트롤러 + 뷰 + 모델** 변형이다.

```
                ┌──────────────────────────────────────────┐
                │  MainWindow (labelImg.py)  ── 컨트롤러     │
                │  · UI(액션/메뉴/툴바/도크) 구성             │
                │  · 모든 사용자 액션 슬롯                    │
                │  · 파일/디렉터리 탐색, 포맷 선택            │
                │  · 설정 영속화(Settings)                   │
                └───────▲───────────────┬──────────────────┘
        시그널(7종)      │               │ 메서드 호출
   newShape/selection/  │               │ load_pixmap/load_shapes/
   shapeMoved/zoom...   │               │ select_shape/delete_selected...
                ┌───────┴───────────────▼──────────────────┐
                │  Canvas (libs/canvas.py)  ── 뷰/드로잉     │
                │  · pixmap 위 사각형 그리기/선택/이동/편집   │
                │  · 마우스·키보드·휠 이벤트, paintEvent      │
                │  · CREATE / EDIT 모드, 줌·스케일 변환        │
                └───────────────┬──────────────────────────┘
                                │ Shape 인스턴스 생성/조작
                ┌───────────────▼──────────────────────────┐
                │  Shape (libs/shape.py)  ── 모델(박스 1개)  │
                │  · points(최대4) / label / difficult / 색  │
                │  · paint() / contains_point / nearest_vertex│
                └──────────────────────────────────────────┘

  저장:  MainWindow ── LabelFile(libs/labelFile.py) ──┬─ PascalVocWriter
                                                      ├─ YOLOWriter
                                                      ├─ CreateMLWriter
                                                      └─ COCOWriter(데이터셋 레인, 신규)
  로드:  MainWindow ──(직접 생성/호출)──── PascalVocReader / YoloReader / CreateMLReader / COCOReader

  AI:    MainWindow ── 소유·배선만 ──┬─ InferenceService(QObject) ── ModelBackend(StubBackend/YoloOnnxBackend)
                                    └─ AssistController(QObject) ── provisional Shape 수명주기
```

## 3개 핵심 계층

### 1. MainWindow — 컨트롤러(God-object)

`MainWindow`(`labelImg.py:1528`)는 `QMainWindow`와 `WindowMixin`을 다중 상속한다. `__init__`에서 **모든** 위젯·액션·메뉴·툴바·도크를 구성하고 `Canvas`·`ZoomWidget`·`LightWidget`·`LabelDialog`·`ColorDialog`·콤보박스들을 임베드한다. 포크 확장으로 `InferenceService`·`AssistController`도 여기서 **생성·소유**된다(`labelImg.py:1911-1914`) — 자세한 내용은 아래 **AI 어시스트 컨트롤러** 절 참고.

액션은 `partial(new_action, self)`로 생성하고(`labelImg.py:1710`), 만들어진 액션들을 `self.actions = Struct(save=..., create=..., ...)`처럼 키워드 인자로 묶어 둔다(`labelImg.py:1918-1944`).

책임이 한 클래스에 모여 있다:
- **UI 구성**: `WindowMixin.menu()`/`toolbar()` 헬퍼로 메뉴바·좌측 툴바 생성(`labelImg.py:1509-1525`).
- **액션 라우팅**: 박스 생성/편집/복사/삭제, 라벨 리스트 상호작용, 포맷 전환, verify, difficult 등.
- **모델 상태 보관**: `items_to_shapes` / `shapes_to_items` 양방향 딕셔너리(`labelImg.py:1615-1616`)가 라벨 리스트 항목(`HashableQListWidgetItem`)과 `Shape`를 잇는다.
- **파일 I/O 선택**: 어떤 Reader/Writer를 쓸지 포맷에 따라 분기(PASCAL VOC/YOLO/CreateML/**COCO**, 후자는 데이터셋 레벨 — [annotation-formats.md](annotation-formats.md) 참고).
- **설정 영속화**: 시작 시 `Settings().load()`, 닫기가 승인되면 `closeEvent`에서 설정 키를 기록한 뒤 `save()`를 호출한다. 추가로(포크 확장) predefined 클래스 목록도 영속화된다: `get_persistent_classes_file`(`labelImg.py:1608, 5989`)이 실제 파일을 결정하는데, frozen exe면 exe 옆 `predefined_classes.txt`를, 소스 실행이면 `class_file` 인자 경로를 쓰고, 파일이 없으면 번들 기본 파일 복사 또는 'person' 한 줄로 자동 생성한다. 이 파일은 Edit Default Classes 메뉴(Ctrl+Shift+E, `edit_default_classes` `labelImg.py:6048`)로 편집·덮어쓰기된다.
- **이미지 분류(포크 확장)**: `g`/`b`로 현재 이미지와 짝 라벨 파일(.xml/.txt/.json)을 형제 폴더 `<열린폴더>_good`/`_bad`로 이동(`classify_current_image`, `labelImg.py:4648-5340`; 대상 stem 충돌 시 이미지와 사이드카의 stem을 함께 변경), `Ctrl+Z`는 원래 경로와 분류한 파일을 확인하고 미저장 확인을 거쳐 되돌리기(`undo_classify`, `labelImg.py:5342-5764`). 라벨 파일은 `default_save_dir` 우선(`labelImg.py:4124-4174`), 없으면 이미지 옆 폴더에서 찾으며, 이동 이력은 `self.classify_history` 스택(`labelImg.py:1580`)에 보관.
- **AI 어시스트 컨트롤러 소유·배선(포크 확장, 신규)**: `InferenceService`/`AssistController`를 생성하고, 그 액션을 AI 메뉴와 `onLoadActive`에 등록하는 것까지만 한다 — AI 행위 자체의 코드는 `MainWindow` 안에 없다(아래 **AI 어시스트 컨트롤러** 절).

> 이 "한 클래스가 다 한다" 구조는 **God-object/Controller 패턴**으로, 작은 앱에선 단순하지만 새 포맷·기능을 추가할 때 `MainWindow`와 `LabelFile`/Reader 양쪽을 함께 고쳐야 하는 결합이 있다.

### 2. Canvas — 뷰/드로잉 위젯

`Canvas`(`libs/canvas.py:27`)는 `QWidget`을 상속한 순수 드로잉/편집 위젯이다. GPU·파일을 모르고, 오직 `pixmap` 위에 `Shape`들을 그리고 마우스·키보드로 편집한다. 두 모드 `CREATE`/`EDIT`를 오가며(`libs/canvas.py:42`) 박스를 그리거나 선택·이동·정점편집한다. 자세한 동작은 [canvas-interaction-model.md](canvas-interaction-model.md).

Canvas는 윈도우에 **9개 시그널**로 보고한다(`libs/canvas.py:27-36`):

| 시그널 | 언제 | MainWindow 슬롯 |
|---|---|---|
| `zoomRequest(int)` | Ctrl+휠 | `zoom_request` |
| `lightRequest(int)` | Ctrl+Shift+휠 | `light_request` |
| `scrollRequest(int,int)` | 휠/드래그 패닝 | `scroll_request` |
| `newShape(object)` | 박스 1개 완성 | `new_shape` → LabelDialog 팝업 후 라벨 부여 |
| `selectionChanged(bool)` | 선택 변경 | `shape_selection_changed` |
| `shapeMoved(object,object)` | 박스/정점 이동 | 좌표가 달라졌으면 제안을 승격하거나 `set_dirty` 호출 (`labelImg.py:2562-2564`) |
| `drawingPolygon(bool)` | 그리기 시작/종료 | `toggle_drawing_sensitive` |
| `drawingFinished()` | 도형 그리기 완료 | `assist.drain_suggestions` (`labelImg.py:1913`) |
| `focusLost()` | 캔버스 포커스 상실 | `toggle_draw_square` — 정사각형 그리기 설정 복원 (`labelImg.py:1905`) |

반대 방향으로 MainWindow는 Canvas의 메서드(`load_pixmap`, `load_shapes`, `set_last_label`, `select_shape`, `delete_selected`, `copy_selected_shape`, `set_editing`, `set_shape_visible` 등)를 직접 호출해 캔버스를 구동한다(예: `load_pixmap` `libs/canvas.py:913`, `load_shapes` `:918`, `set_last_label` `:881`, `select_shape` `:504`, `delete_selected` `:626`, `copy_selected_shape` `:634`, `set_shape_visible` `:923`). 시그널 연결 자체는 `__init__`의 `labelImg.py:1683-1699, 1905, 1913`에서 이뤄진다. 즉 **Canvas→Window는 시그널, Window→Canvas는 직접 호출**이라는 단방향성을 가진 MVC 변형이다.

### 3. Shape — 모델(박스 1개)

`Shape`(`libs/shape.py:23`)는 어노테이션 하나를 표현한다: `points`(꼭짓점, 사각형은 최대 4점 — `reach_max_points`가 `len>=4`로 제한, `libs/shape.py:86-95`), `label`, `difficult` 플래그, 닫힘 상태 `_closed`, 선택/하이라이트 상태, 색상. 자기 자신을 `paint(painter)`로 그리고(`libs/shape.py:112`), `contains_point`·`nearest_vertex`로 히트테스트, `move_by`·`move_vertex_by`로 이동, `copy()`로 복제한다.

색상·`point_size`·`scale`·`label_font_size`는 **클래스 변수**라(`libs/shape.py:36-47`) 한 곳에서 바꾸면 모든 `Shape`에 적용된다. MainWindow는 이를 전역 설정처럼 갱신한다(`Shape.line_color`/`Shape.difficult` 등). 단, 인스턴스에 `line_color`를 대입하면 인스턴스 속성이 클래스 색을 가린다 — `__init__` 인자는 그리기 중인 펜딩 라인 색에 쓰이고(`libs/canvas.py:56`), 라벨별 색(`generate_color_by_text`)은 `load_labels`와 라벨 변경 시 도형 인스턴스에 직접 대입된다(`labelImg.py:2664-2723, 3248-3259`).

포크 확장(신규)으로 `Shape`는 `provisional`/`confidence`/`shape_type` 필드도 갖는다(`libs/shape.py:57-65`). `provisional=True`인 도형은 AI가 제안했을 뿐 사용자가 아직 받아들이지 않은 박스로, `paint()`가 점선 윤곽 + 반투명 채움으로 다르게 그린다(`libs/shape.py:118-119`, `:178-182`). 자세한 수명주기는 아래 **AI 어시스트 컨트롤러** 절과 [ml-assist-architecture.md](ml-assist-architecture.md) §provisional Shape 수명주기를 참고.

## 저장/로드 — LabelFile 파사드와 Reader/Writer

`MainWindow.save_labels`(`labelImg.py:3077-3212`)가 입출력 디스패처다. 각 `Shape`를 `format_shape`로 `dict(label, line_color, fill_color, points, difficult)`로 직렬화한 뒤, 현재 포맷에 따라 `LabelFile`(`libs/labelFile.py:30`)의 메서드를 호출한다:

- `LabelFileFormat.PASCAL_VOC` → `save_pascal_voc_format` → `PascalVocWriter`
- `LabelFileFormat.YOLO` → `save_yolo_format(..., label_hist, **context)` → `YOLOWriter` (루트·인접 사전과 고아 후보 경로를 전달, `libs/yolo_io.py:400-510`)
- `LabelFileFormat.CREATE_ML` → `save_create_ml_format(..., label_hist)` → `CreateMLWriter`
- `LabelFileFormat.COCO` → `save_coco_format(..., label_hist)` → `COCOWriter`(이미지별 파일이 아니라 **데이터셋 json 병합**. `annotation_save_target`이 `coco_dataset_target()`을 사용하고 `save_labels`가 데이터셋 JSON을 저장한다(`labelImg.py:2765-2770, 3077-3212`). writer는 기존 이미지 행을 유지·패치하고 새 ordinary box만 추가한다. 자세한 내용은 [annotation-formats.md](annotation-formats.md) §COCO)

직렬화 직전, 이 디스패치 자체가 **단일 저장 초크포인트**다: 캔버스의 모든 도형 중 `provisional`(AI가 제안했지만 아직 수락되지 않은 도형, 포크 확장·신규)인 것은 여기서 걸러진다 — `canvas_shapes = [shape for shape in self.canvas.shapes if not shape.provisional]`(`labelImg.py:3095-3102`). `Ctrl+S`·Save As·Export COCO...·verify·자동저장 등 **모든** 저장 경로가 `_save_file` → `save_labels`로 수렴하므로, 이 한 줄이 포맷·경로에 상관없이 미확정 AI 추측이 디스크로 새는 것을 막는다. 자세한 수명주기는 아래 **AI 어시스트 컨트롤러** 절.

`LabelFile`은 포맷별 writer를 아는 **얇은 파사드**다. PascalVOC/YOLO/**COCO** 경로에서는 각 writer로 위임하기 전에 `convert_points_to_bnd_box`로 다각형 points를 축 정렬 박스 `(x_min,y_min,x_max,y_max)`로 환원한다(정의 `libs/labelFile.py:228-250`, 호출은 COCO `:100`, VOC `:133`, YOLO `:168` — 이때 x_min/y_min<1은 1로 클램프, `:242-248`). 단 CreateML 경로는 예외로, `LabelFile`이 shape dict를 그대로 넘기고 `CreateMLWriter.write()`가 내부에서 꼭짓점 순서를 가정해 중심좌표+폭·높이로 변환한다(`libs/create_ml_io.py:122-177`). 로드는 대칭으로 `PascalVocReader`/`YoloReader`/`CreateMLReader`/`COCOReader`가 라벨 파일을 읽어 `(label, points, None, None, difficult)` 5-튜플 리스트를 돌려주고, MainWindow가 이를 `Shape`로 복원해 Canvas에 싣는다(CreateML과 COCO는 difficult를 항상 False로 읽는다). 포맷별 정확한 구조는 [annotation-formats.md](annotation-formats.md) · [../reference/formats.md](../reference/formats.md).


자동 로드는 `resolve_annotation_sidecar`(`labelImg.py:1430-1494`)가 위치와 소유권을 결정한 뒤 `show_bounding_box_from_annotation_file`에서 한 번 디스패치한다. 위치 안의 읽을 수 있는 후보 중 수정 시각이 가장 최신인 사이드카를 고르고, 정확한 동률이면 VOC → YOLO → CreateML 순서로 정한다. 읽을 수 없는 후보가 있으면 모호한 이미지로 처리해 사용자가 선택할 때까지 해당 위치의 사이드카를 열지 않는다. Save는 저장에 성공한 경우에만 수정 상태를 해제하고, `may_continue`는 Yes의 저장 결과를 화면 전환에 전달한다(`labelImg.py:5889-5895`).

## AI 어시스트 컨트롤러 — `InferenceService` / `AssistController` (신규)

포크 확장으로 `MainWindow`는 두 개의 얇은 컨트롤러 객체를 **생성·소유·배선**한다(`labelImg.py:1911-1914, 1939-1943`):

- **`InferenceService`**(QObject, `libs/inference/service.py:211`) — 모델 백엔드를 들고 단일 워커 `QThreadPool`에서 추론을 돌리고 결과를 queued 시그널로 낸다.
- **`AssistController`**(QObject, `libs/assist/controller.py:183`) — AI 액션(Auto-label Image = Ctrl+I, Accept All = Ctrl+Return, Reject All = Ctrl+Backspace, 신뢰도 슬라이더), provisional 도형 수명주기를 소유한다. 만들어진 액션은 새 **AI 메뉴**(`labelImg.py:1976, 1939-1943`)와 이미지-의존 액션 집합 `onLoadActive`(`labelImg.py:1940-1943`)에 등록되고, `toggle_actions()`가 활성화 여부를 정리한 뒤 `AssistController.refresh_actions()`가 모델 유무에 따라 다시 손본다(`labelImg.py:2394-2405`, `libs/assist/controller.py:805-887`).

핵심은 **경계**다: 두 컨트롤러 안의 코드가 `MainWindow`로 새어 들어오지 않는다 — `MainWindow`가 만지는 것은 생성·소유·배선과 위 저장 초크포인트의 필터 한 줄뿐이다. `libs/inference/`의 코어(`types`/`backend`/`stub`/`registry`)는 PyQt5를 import하지 않으며, 모델 백엔드는 `ModelBackend` ABC(`libs/inference/backend.py:36`, `predict`/`segment`/`embed`)라는 하나의 심(seam) 뒤에 있다 — 결정론적인 `StubBackend`와 실제 ONNX YOLO 추론을 하는 `YoloOnnxBackend`(`libs/inference/yolo_onnx.py`)가 같은 인터페이스로 교체 가능하다.

이 설계의 근거(왜 `MainWindow`에 직접 얹지 않았는지, 스레딩 규칙, 좌표계 계약, provisional 수명주기의 세부, 열린 리스크)는 이 페이지에서 중복하지 않는다 — 전개는 [ml-assist-architecture.md](ml-assist-architecture.md)에 있다.

## 기반 모듈

- **`libs/settings.py`** `Settings`: 설정 dict을 `~/.labelImgSettings.pkl`에 pickle로 직렬화. dict 유사 인터페이스(`[]`/`get`/`save`/`load`/`reset`). → [../reference/settings.md](../reference/settings.md)
- **`libs/stringBundle.py`** `StringBundle`: 로케일별 i18n 문자열을 Qt 리소스(`:/strings*`)에서 로드. `get_bundle()` 팩토리로만 생성(생성자 보호). 기본 폴백 `en`.
- **`libs/utils.py`**: `new_action`/`new_button`/`new_icon`/`add_actions`(UI 팩토리), `generate_color_by_text`(라벨→색 해시), `natural_sort`(파일 정렬), `distance`, `label_validator`.
- **`libs/constants.py`**: `SETTING_*` 키, `FORMAT_*` 토큰, `DEFAULT_ENCODING='utf-8'`.
- **소형 위젯**: `ToolBar`/`ToolButton`(텍스트-아이콘 하단 툴바), `ZoomWidget`/`LightWidget`(QSpinBox), `HashableQListWidgetItem`(dict 키용 해시 가능 리스트 아이템).

## 리소스 파이프라인

아이콘 PNG와 다국어 `strings*.properties`는 `resources.qrc` 매니페스트에 묶여 `python -m libs.build_resources`(= `make qt5py3`)로 SHA-256 스탬프와 함께 `libs/resources.py`에 임베드된다. 런타임에 `MainWindow`는 아이콘을, `StringBundle`은 문자열을 `:/...` 경로로 읽는다. → [../how-to/install-and-build.md](../how-to/install-and-build.md)

## 진입점

`main()`(`labelImg.py:6497`) → `get_main_app()`(`labelImg.py:6443`)가 `QApplication`을 만들고(이미 살아 있는 인스턴스가 있으면 재사용 — 테스트에서 여러 번 호출 가능) `argparse`로 `image_dir`/`class_file`/`save_dir`를 파싱한 뒤 `MainWindow`를 생성·`show()`한다. `LABELIMG_SELF_TEST`가 설정되면 일반 이벤트 루프 대신 `libs.self_test.run_self_test`에 보고서 경로, 앱 팩토리, 번들 클래스 파일 경로를 전달한다. 콘솔 스크립트 진입점은 `setup.py`의 `labelImg=labelImg.labelImg:main`. 단, `class_file` 인자는 그대로 사용되지 않고 `MainWindow.__init__`(`labelImg.py:1531-1533`) 안의 `labelImg.py:1608-1609`에서 `get_persistent_classes_file`을 거친다 — frozen exe에서는 exe 옆 영속 사본으로 대체되고, 소스 실행에서는 인자 경로가 영속 파일로 사용되며 부재 시 자동 생성된다.
