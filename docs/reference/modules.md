# 레퍼런스: 모듈 인벤토리

> **범위:** 저장소의 파일별 핵심 클래스/함수 인벤토리 — 앱 본체, canvas·shape·labelFile, I/O 모듈, inference·assist(ML-assist) 패키지, 설정·i18n·유틸, 소형 위젯, 도구·빌드를 조회용으로 나열한다. 컴포넌트 간 구성과 흐름은 다루지 않는다([../explanation/architecture.md](../explanation/architecture.md)).
> **대상:** 개발자.
> **상태:** 구현 반영 — 기준일 2026-09-16.

파일별 핵심 클래스/함수. 라인 번호는 현재 저장소(`D:\labelImg`) 기준이다.

## `labelImg.py` — 앱 본체

| 심볼 | 위치 | 역할 |
|---|---|---|
| `WindowMixin` | `:1497` | `QMainWindow`에 `menu()`/`toolbar()` 생성 헬퍼 믹스인 |
| `MainWindow` | `:1516` | 앱 컨트롤러(God-object). `QMainWindow`+`WindowMixin` 다중상속 |
| `inverted(color)` | `:6419` | RGB 반전 `QColor` |
| `read(filename, default)` | `:6423` | `QImageReader`(autoTransform=EXIF 회전)로 `QImage` 읽기 |
| `get_main_app(argv)` | `:6437` | `QApplication`(기존 인스턴스 재사용)+argparse(image_dir/class_file/save_dir)+`MainWindow` |
| `main()` | `:6511` | `LABELIMG_SELF_TEST`가 있으면 `libs.self_test.run_self_test`에 보고서 경로·앱 팩토리·번들 클래스 파일 경로를 전달하고, 없으면 `get_main_app` → `exec_` |

`MainWindow` 주요 메서드:

| 메서드 | 위치 | 역할 |
|---|---|---|
| `__init__` | `:1519` | Settings 로드, 위젯/액션/메뉴/툴바/도크 전체 구성(AI 메뉴 포함), `AssistController`/`InferenceService` 생성(`:1899-1902`), Canvas 시그널 연결 |
| `set_format` / `change_format` | `:2103` / `:2128` | 포맷 표시 갱신 / VOC→YOLO→CreateML→COCO 순환(`:2128-2139`) |
| `set_dirty` / `set_clean` / `toggle_actions` | `:2361` / `:2365` / `:2375` | 저장 필요 상태·이미지 의존 액션 활성화. `toggle_actions`는 `onLoadActive` 루프 **다음에** `self.assist.refresh_actions()`를 호출한다(`:2381-2386`) — 이미지가 열렸다고 AI 액션까지 켜지는 건 아니고(백엔드 없으면 계속 꺼짐), 루프가 먼저 켜버린 것을 되돌린다 |
| `reset_state` | `:2394` | 도형/라벨리스트/캔버스 초기화 + `self.assist.reset_document()`로 대기 작업과 제안 상태를 정리 |
| `add_label` / `remove_label` / `load_labels` | `:2617` / `:2632` / `:2650` | Shape↔리스트 항목 동기화. `remove_label`은 모든 제거를 `self.assist.discard_shape(shape)`에 보고한다(`:2636-2648`) — 사용자가 직접 지운 제안(suggestion)도 AI 레이어가 추적을 놓치지 않도록 |
| `save_labels` | `:3067` | 포맷별 `LabelFile.save_*_format` 호출(입출력 디스패처). **`shape.provisional`인 도형은 저장 직전 필터링**되어 어떤 포맷에도 기록되지 않는다(`:3085-3092`) — Ctrl+S/Save As/Export COCO.../verify_image/자동저장이 모두 거치는 단일 choke point |
| `new_shape` | `:3256` | `newShape` 슬롯; LabelDialog 팝업 후 라벨 부여 |
| `shape_selection_changed` / `label_selection_changed` / `label_item_changed` | `:2599` / `:3227` / `:3240` | 선택/체크 상태 상호 동기화 |
| `zoom_request` / `light_request` / `scroll_request` / `paint_canvas` | `:3317` / `:3369` / `:3301` / `:3637` | 줌·밝기·스크롤·스케일·페인트 |
| `load_file` | `:3397` | 이미지/라벨파일 판별·로드, `canvas.load_pixmap`, 어노테이션 자동 로드 |
| `show_bounding_box_from_annotation_file` | `:3590` | `resolve_annotation_sidecar`(`:1418-1482`)가 기본 위치 → 소유권이 확인된 플랫 위치 순으로 후보를 찾고, `_annotation_source`가 가장 최신의 읽을 수 있는 파일을 고른다. 동률이면 XML → TXT → CreateML JSON 순서다. 읽을 수 없는 후보가 있거나 시각을 확인할 수 없어 선택이 모호하면 해당 위치의 사이드카를 거부한다. 대상 사이드카가 없으면 COCO 데이터셋을 확인한다. |
| `is_same_path` / `coco_dataset_target` | `:2142` / `:2219` | (포크, COCO) 대소문자 무시 경로 비교(staticmethod) · 이 세션이 병합해 쓸 COCO 데이터셋 json 경로 결정 — 명시적으로 고른 `coco_dataset_path` 우선, 없으면 `<save dir>/annotations.json`(save dir도 없으면 이미지 폴더), 그마저 없으면 `None`(`:2219-2236`) → [formats.md](formats.md) |
| `open_dir_dialog` | `:3835` | 폴더 선택 후 기존 상태에서 한 번만 저장 여부를 확인. 동의하면 새 저장 루트를 정하고 이미 확인된 상태로 import. 시작 시의 명령줄 `save_dir`가 우선 |
| `import_dir_images` / `scan_all_images` / `open_next_image` / `open_prev_image` | `:3873` / `:3750` / `:3998` / `:3973` | 디렉터리를 스캔한 뒤 첫 이미지를 직접 로드. 탐색은 미저장 자동 저장이 실패하면 중단하고 기본 저장 폴더가 없으면 선택 창만 연다 |
| `file_item_double_clicked` / `delete_image` | `:2553` / `:4095` | 파일 목록의 더블 클릭은 자동 저장 또는 미저장 확인을 거친다. Delete Image는 파일명과 편집 처리 여부를 확인하고 이미지 파일만 삭제한다. |
| `save_file` / `save_file_as` / `_save_file` | `:4032` / `:4050` / `:4078` | 일반 저장은 `annotation_stems`(`:172-180`)로 경로를 계산. Save As는 지정 경로. `_save_file`은 성공 후 수정 상태를 지우고 실제 경로를 표시 |
| `yolo_dataset_classes_context` / `may_continue` | `:2188` / `:5883` | YOLO 사전 및 고아 후보 전달 · 미저장 확인에서 Yes의 경우 저장 성공 여부 반환 |
| `classify_current_image` / `undo_classify` / `create_classify_actions` / `edit_classify_categories` / `rebuild_classify_actions` | `:5326` / `:5336` / `:5760` / `:5774` / `:5842` | (로컬 확장) 사용자 정의 카테고리(기본 g→good·b→bad, `SETTING_CLASSIFY_TARGETS`) 단축키로 현재 이미지+라벨(.xml/.txt/.json)을 형제 폴더 `<폴더>_<이름>`으로 이동 후 다음 이미지 표시, Ctrl+Z로 직전 분류 원복. File > Edit Classify Categories로 카테고리를 라이브 편집(메뉴/단축키 재구성, 재시작 불필요). 기본 사이드카 또는 선택된 절대 경로 일치 플랫 VOC를 함께 옮기고, 남은 플랫 파일은 상태바에 경로를 표시한다. 대상 stem이 충돌하면 이미지와 사이드카에 같은 새 stem을 부여한다. YOLO 사전은 이동 전에 검증하고, Undo는 원래 경로와 분류한 파일을 확인한 뒤 미저장 확인을 거쳐 파일을 복원한다. 내부 헬퍼 `_cleanup_dest_dir` `:4766-4772` / `_taken` `:4788-4801` / rollback `:5133-5282` |
| `get_persistent_classes_file` / `edit_default_classes` / `reload_predefined_classes` | `:5983` / `:6042` / `:6074` | 실행 형태와 명시 경로에 따라 기본/사용자/명시 클래스 파일을 선택 · Edit Default Classes는 선택된 경로에 원자적으로 저장 · 저장 후 클래스 목록 리로드 |
| `_read_annotation` / `_load_annotation` | `:6104` / `:6240` | 리더를 선택하고 검증된 박스를 표시한다. 현재 이미지에서 로드에 실패한 파일의 경로는 저장 거부 집합에 들어간다. |
| `import_coco_dialog` / `export_coco_dialog` | `:6305` / `:6336` | Import는 선택한 데이터셋을 검증한 후 포맷과 저장 대상을 갱신한다. Export는 현재 이미지를 지정한 파일에 병합한다. |
| `closeEvent` | `:3671` | 대부분의 `SETTING_*` 키(창 크기/위치, 색상, 마지막 포맷 등) 기록 후 `Settings.save()`(`:3738`). 저장 실패나 취소로 닫기가 거부되면 설정 저장을 건너뛴다. `SETTING_MODEL_BACKEND`만 예외로 **조건부** 기록이다 — `self.assist.backend_name`이 실제로 설정된 값일 때만 쓰고, 아무것도 설정되지 않았으면 그 키를 아예 쓰지 않는다(레거시 키가 남아 있으면 지운다, `:3730-3733`) → [settings.md](settings.md) |

주의: 소스가 수정되면 (특히 후반부) 라인 번호가 밀릴 수 있다 — 정확한 위치는 심볼명 검색으로 재확인한다.

## `libs/canvas.py` (952줄) — `Canvas(QWidget)`

드로잉/편집 캔버스. 시그널 13종: `zoomRequest(int)`,`lightRequest(int)`,`scrollRequest(int,int)`,`newShape(object)`,`selectionChanged(bool)`,`shapeMoved(object,object)`,`drawingPolygon(bool)`,`drawingFinished()`,`focusLost()`,`samPromptClicked(float,float,int)`,`samPromptUndo()`,`samPromptCancelled()`,`samPromptAccepted()`(`:21-34`). 모드 `CREATE,EDIT`(`:36`), `epsilon=24.0`(정점 근접). Phase 5에서 `set_create_shape_type`(`:109-110`)로 `RECT`/`POLYGON`/`POINT` 생성(폴리곤 스냅-클로즈 `close_enough` `:771-775`, 더블클릭 `mouseDoubleClickEvent` `:478-496`, `Backspace` 직전 정점 취소 `:833-839`, 자유 N정점 이동 `bounded_move_vertex` `:546-588`), Phase 6에서 SAM `prompt_mode` 오버레이(`set_prompt_mode`/`set_prompt_points`/`set_prompt_preview`, `:112-136`)를 지원한다.

주요 메서드: `mouseMoveEvent`(`:186`)·`mousePressEvent`(`:348`)·`mouseReleaseEvent`(`:377`)·`handle_drawing`(`:426`)·`finalise`(`:743`)·`bounded_move_vertex`(`:546`)·`bounded_move_shape`(`:590`)·`select_shape`/`select_shape_point`(`:498`/`:509`)·`paintEvent`(`:648`)·`transform_pos`(`:726`)·`wheelEvent`(`:787`)·`keyPressEvent`(`:822`)·`load_pixmap`(`:907`)·`load_shapes`(`:912`).

## `libs/shape.py` (291줄) — `Shape`

도형 1개(`RECT`/`POLYGON`/`POINT` 지원, Phase 5 일반화 완료). 상수 `P_SQUARE/P_ROUND`(`:20`), `MOVE_VERTEX/NEAR_VERTEX`(`:22`). 지오메트리 종류 `RECT/POLYGON/POINT/LINE`(`:27-30`). 클래스 변수 색상·`point_size=16`·`scale`·`label_font_size=8`(`:34-43`).

`__init__`(`:45-77`)이 받는 `shape_type` 인자와, 생성자에서 설정하는 두 AI 관련 필드(포크, ML-assist, `:53-61`):
- `provisional`(bool, 기본 `False`) — 모델이 제안한 도형(사용자 데이터 아님) 표시. `Shape.paint`가 점선 윤곽+반투명 채움으로 그리고(`:108-178`), `MainWindow.save_labels`가 저장 직전 이 값이 `True`인 도형을 걸러낸다(`labelImg.py:3092`) — Accept로 `False`가 되기 전까지는 어떤 어노테이션 파일에도 절대 기록되지 않는다.
- `confidence`(float|None, 기본 `None`) — 모델 신뢰도 점수. AI 메뉴의 임계값 슬라이더가 재추론 없이 이 값으로만 화면 표시를 다시 필터링한다(`libs/assist/controller.py`).
- `shape_type`(기본 `Shape.RECT`) — 도형 종류.

`copy()`(`libs/shape.py:261-282`)는 필드 화이트리스트 방식이라 `provisional`/`confidence`/`shape_type`도 명시적으로 복제한다(`:277-280`) — 빠뜨리면 Ctrl+D로 복제된 제안이 조용히 "확정된" 박스가 되어 저장되는 버그가 된다는 주석이 코드에 달려 있다.

메서드: `add_point`(`libs/shape.py:93`)·`pop_point`(`:97`)·`close`(`:79`)·`is_closed`(`:102`)·`set_open`(`:105`)·`reach_max_points`(`:82`, `POLYGON` 무제한/`POINT>=1`/`LINE>=2`/`RECT>=4`)·`paint`(`:108`)·`draw_vertex`(`:180`)·`nearest_vertex`(`:198`)·`contains_point`(`:219`)·`make_path`(`:234`)·`bounding_rect`(`:245`)·`move_by`(`:248`)·`move_vertex_by`(`:251`)·`highlight_vertex`/`highlight_clear`(`:254, 258`)·`copy`(`:261`)·`__len__/__getitem__/__setitem__`(`:284`).

## `libs/labelFile.py` (275줄)

| 심볼 | 위치 | 역할 |
|---|---|---|
| `LabelFileFormat(Enum)` | `:16` | `PASCAL_VOC=1`, `YOLO=2`, `CREATE_ML=3`, `COCO=4`(포크 추가) |
| `LabelFileError(Exception)` | `:23` | 라벨 파일 오류 |
| `LabelFile` | `:27` | 포맷별 writer 위임 파사드. `suffix`(클래스변수, 기본 `.xml`) |
| `LabelFile.save_create_ml_format` | `:38` | `CreateMLWriter` 위임(+`class_list`). `convert_points_to_bnd_box`를 거치지 **않음**(float 좌표 그대로) |
| `LabelFile.save_coco_format` | `:59` | (포크) `COCOWriter` 위임 — `filename`은 **데이터셋 json**(이미지별 사이드카 아님). `shape_type`/`point_visibility`를 전달해 `RECT`·단일 링 `POLYGON`·단일 키포인트 `POINT`를 저장하며, 비-COCO 포맷은 `labelImg.py:3098-3102`에서 `POLYGON`/`POINT`를 fail-closed로 거부한다 → [formats.md](formats.md) |
| `LabelFile.save_pascal_voc_format` | `libs/labelFile.py:105` | `PascalVocWriter` 위임 |
| `LabelFile.save_yolo_format` | `:138` | `YOLOWriter` 위임(+`class_list`) |
| `LabelFile.toggle_verify` | `:176` | `verified` 반전 |
| `LabelFile.is_label_file` | `:220` | 확장자 == `suffix` 판별(staticmethod) |
| `LabelFile.convert_points_to_bnd_box` | `:225` | points → `(xmin,ymin,xmax,ymax)` 정수. 기본은 min좌표 1 클램프이나 `0×0` 붕괴 경계 박스 또는 `preserve_positive_edge=True`(YOLO 저장)는 양의 축에서 0을 보존한다(staticmethod). 호출부: COCO(`:97`)·VOC(`:130`)·YOLO(`:165`) — CreateML만 호출하지 않는다 |

## I/O 모듈

| 파일 | 클래스 | 위치 |
|---|---|---|
| `libs/pascal_voc_io.py` (177줄) | `PascalVocWriter` / `PascalVocReader` | `:13` / `:120` |
| `libs/yolo_io.py` (687줄) | `YoloParseError` / `YoloSaveError` / `parse_yolo_classes` / `YOLOWriter` / `YoloReader` | `:31` / `:35` / `:39` / `:400` / `:513` |
| `libs/create_ml_io.py` (230줄) | `CreateMLWriter` / `CreateMLReader` | `:97` / `:202` |
| `libs/coco_io.py` (1137줄, 포크) | `COCOParseError` / `polygon_area` / `is_simple_polygon` / `COCOWriter` / `COCOReader` | `:45` / `:194` / `:240` / `:821` / `:1087` |

상세 포맷 → [formats.md](formats.md).

## `libs/inference/` (포크, ML-assist) — 모델 백엔드 코어, **의존성 0**

`import libs.inference`가 numpy/onnxruntime/Qt를 전혀 끌어오지 않는다는 것이 이 패키지의 불변식이다 — `libs/inference/__init__.py`(78줄)는 실제 서브모듈을 지연 임포트(PEP 562 `__getattr__`)로만 재노출한다(`:50-74`).

| 파일 | 심볼 | 역할 |
|---|---|---|
| `libs/inference/types.py` (149줄) | `Detection`(frozen dataclass, `:56`) / `Mask`(`:77`) / `SegPrompt`(`:91`) / `Prediction`(`:104`) / `least_confidence`(`:118`) | 모델 계층의 유일한 어휘. `Detection.box`는 **원본 이미지 픽셀** `(x1,y1,x2,y2)` — letterbox·줌·정규화를 전부 역변환한 뒤의 좌표(좌표 계약, `:10-28`). `least_confidence`는 상위 k 점수 평균의 여집합(Phase 4의 Score Folder 배치 채점에서 호출하며, 계산된 불확실성으로 정렬) |
| `libs/inference/backend.py` (100줄) | `ModelBackend`(ABC, `:36`) / `MissingDependency`(`:26`) | 백엔드 플러그인 시드. `predict`(추상, `:57`)·`segment`/`embed`(기본 `NotImplementedError`, `:66-85`)·`close`(no-op 기본, `:87-92`). `supports_detection`/`supports_segmentation` 캐퍼빌리티 플래그로 UI가 액션을 켜고 끔 |
| `libs/inference/stub.py` (180줄) | `StubBackend`(`:62`) / `image_size`(`:35`) | 의존성 없는 결정론적 가짜 백엔드 — `predict`(`:146-180`)가 이미지 크기만의 순수 함수로 대각선을 따라 박스를 생성하고, `embed`/`segment`(`:108-144`)가 결정론적 팔각형 마스크를 반환해 테스트가 정확한 좌표를 assert할 수 있게 함 |
| `libs/inference/registry.py` (218줄) | `build_backend`(`:151`) / `available_backends`(`:142`) / `register_backend`(`:111`) / `DEFAULT_BACKEND=None`(`:39`) | 이름→백엔드 생성 테이블(`:104-108`: `stub`/`yolo_onnx`/`mobile_sam`). `DEFAULT_BACKEND`가 `None`이라 설정에 `model/backend`가 없으면 **아무 백엔드도 자동 선택되지 않는다** — 기본 설치는 백엔드 미설정 상태. `MissingDependency`/`ImportError`/그 외 예외를 전부 흡수해 `None`을 반환 — AI 없는 머신에서도 앱이 절대 죽지 않는다 |
| `libs/inference/service.py` (693줄) | `InferenceService`(QObject, `:205`) / `_BackendLease`(`:140`) / `RawImage`(`:66`) / `to_model_image`(`:104`) | 이 패키지에서 유일하게 Qt를 아는 모듈. 싱글 워커에서 `predict_async`(`:467`)·`segment_async`(`:523`)를 실행하고 `QImage`는 UI 스레드에서 순수 데이터로 변환한다. 참조 카운트 리스로 워커 종료 후에만 구 백엔드를 `close()`하며, 내용 해시 리비전 기반 LRU 임베딩 캐시(기본 `max_cached_embeddings=4`, `:221, 245, 366-386`), 32비트 요청 ID(`MAX_SEG_REQUEST_ID`, `:59, 390-397`), 지연 실패 emit(`_emit_failed_deferred`, `service.py:650-658`)을 제공한다 |
| `libs/inference/mask_utils.py` (449줄, Phase 6) | `mask_to_polygon`(`:343`) / `simplify_polygon`(`:82`) / `_extract_exterior_loop`(`:237`) | 순수 Python+NumPy 마스크→폴리곤 유틸. 최대 4연결 성분 추출, `O(E)` 외곽 루프 추적, 반복적 RDP 단순화, 6불변식 단순 폴리곤 보정 |
| `libs/inference/mobile_sam.py` (578줄, Phase 6) | `MobileSamBackend`(`:360`) / `_discover_decoder_path`(`:84`) / `_validate_encoder_session`(`:160`) / `_validate_decoder_session`(`:198`) | onnxruntime 기반 이중 ONNX(인코더/디코더) MobileSAM 백엔드. 엄격한 I/O 메타데이터 검증, 형제 디코더 자동 탐색, 순수 NumPy 쌍선형 리사이즈, `embed()`/`segment()` 구현(`supports_detection=False`, `supports_segmentation=True`) |
| `libs/inference/yolo_onnx.py` (1080줄, Phase 2) | `YoloOnnxBackend`(`:690`) / `letterbox_params`/`inverse_letterbox`(`:167`/`:182`) / `nms`(`:235`, class-aware) / `detect_layout`(`:362`) / `decode_output`(`:440`) / `postprocess`(`:535`) | onnxruntime 기반 실제 YOLO 추론. 순수-Python 지오메트리(`_letterbox_geometry` `:129`가 유일한 소스여서 순변환/역변환이 서로 다른 값을 계산할 수 없음, `:31-57`의 설계 노트) · YOLOv5 `(1,N,5+nc)`/YOLOv8 `(1,4+nc,N)` 레이아웃을 클래스 수 일치→앵커축 휴리스틱 순서로 자동판별하고 모호하면 **예외로 실패**(`detect_layout`, `:362-437`) · 파이프라인 순서는 **decode→confidence filter→NMS→inverse-letterbox**(NMS는 모델-입력 좌표계에서, `postprocess`, `:535-590`) · `MAX_NMS_CANDIDATES=1000`(`:103`)가 안전판, 신뢰도 사전필터는 하지 않음(UI 슬라이더가 담당) · 클래스명은 ONNX 메타데이터 `names`→형제 `classes.txt`→`class_N` 순; 앱은 positional names를 읽고 blank slot 검출을 건너뜀(`_resolve_class_names`, `:873-900`; config 오버라이드는 생성자, `:761`) |

## `libs/assist/` (포크, ML-assist) — 모델↔캔버스 seam

| 파일 | 심볼 | 역할 |
|---|---|---|
| `libs/assist/__init__.py` (20줄) | (문서만) | `libs.inference.Detection` → (`suggestion.py`) → `libs.shape.Shape(provisional)` 흐름 설명 |
| `libs/assist/suggestion.py` (96줄) | `detection_to_shape`(`:40`) / `detections_to_shapes`(`:59`) / `mask_to_shape`(`:63`) / `style_as_committed`(`:84`) / `PROVISIONAL_LINE_COLOR`/`PROVISIONAL_FILL_COLOR`(호박색, `:36-37`) | `Detection`/`Mask`↔`Shape` 순수 어댑터(MainWindow·캔버스·설정 몰라도 됨). 좌표는 그대로 캔버스에 옮겨진다 — 스케일 계산이 이 파일에 등장하면 버그(`:9-14`) |
| `libs/assist/batch_label.py` (269줄, Phase 3) | `has_existing_annotation` / `detections_to_label_shapes` / `write_auto_labels` | 안전 폴더 자동 라벨링 순수 헬퍼. 최상위 ML/Qt/`labelImg` import 없이 기존 파일·COCO 항목 비덮어쓰기, 임계값/1px/빈 클래스 필터링, `COCOSaveRequest` TOCTOU 가드를 담당 |
| `libs/assist/controller.py` (2292줄) | `AssistController`(QObject, `:178`) | MainWindow가 AI를 위임하는 유일한 객체. Phase 3 개별 수락/거절(`accept_selected_suggestion`/`reject_selected_suggestion`, `Ctrl+Shift+Return`/`Ctrl+Shift+Backspace`, 컨텍스트 메뉴) 및 안전 폴더 자동 라벨링(`auto_label_folder`/`cancel_auto_label_folder`, `'autolabel'` FIFO 종류), **Phase 6 Smart Segment SAM**(`toggle_smart_segment` `:1337`, `cancel_sam_mode` `:1370`, `on_sam_prompt_click` `:1415`, `on_sam_prompt_undo` `:1426`, `on_segmentation_ready` `:1439`, `accept_sam_preview` `:1476`, `Ctrl+M`)과 캐퍼빌리티 게이팅 포함. 액션: **Auto-label Image=Ctrl+I**(`:685-688`)·**Smart Segment (SAM)=Ctrl+M**(`:76, 689-692`)·**Accept All=Ctrl+Return**(`:703-706`)·**Reject All=Ctrl+Backspace**(`:707-710`)+신뢰도 슬라이더(`_create_threshold_action`, `:750-782`). `on_prediction_ready`(`:997`)가 `_is_current`(`:1080`)로 **stale 결과를 드롭** · `provisional_shapes()`(`:1119`)는 `_shapes` 캐시가 아니라 **캔버스를 직접 읽음** · `accept_all`/`reject_all`(`:1259`/`:1279`). **설정 읽기 시 레거시 `'stub'` 무시**: `__init__`(`:180-205`)이 `SETTING_MODEL_BACKEND`가 `'stub'`이면 미설정으로 취급한다(`_LEGACY_IMPLICIT_DEFAULT_BACKEND`, `:114-133`) → [settings.md](settings.md). **모델 스왑 시 이전 상태 정리**: `set_backend`(`:422-454`)가 백엔드를 바꿀 때마다 `clear_suggestions()`를 호출하고 `_interactive_generation`을 갱신하며, `apply_model_settings`(`:465-603`)는 persist-then-swap과 실패 롤백을 수행한다. **능동학습 (Phase 4)**: `score_folder`/`cancel_batch_scoring`(`:1767-1848`)·`_dispatch_request`/`_pop_request_kind`(`:953-994`)·`refresh_actions`의 `batch_running`(`:853-855`)·`sort_by_uncertainty`/`restore_original_order`/`_reorder`(`:1997-2091`)·`refresh_file_list`(`:2161-2208`)·`_ranks()`(`:2242-2266`) |
| `libs/assist/settings_dialog.py` (141줄) | `ModelSettingsDialog`(QDialog, `:22`) | "Model Settings..." 메뉴 액션(`AssistController.open_model_settings_dialog`, `controller.py:634-647`)이 여는 다이얼로그. 백엔드 선택(`BACKEND_CHOICES`, `Disabled`/`YOLO (ONNX)`/`MobileSAM (ONNX)` — `stub`은 의도적으로 미노출, `settings_dialog.py:25-29`), `.onnx` 경로 입력 + Browse(`_browse`, `:113-118`), `MobileSAM (ONNX)` 선택 시 표시되는 선택적 디코더 경로 행(`_browse_decoder`, `:120-126`)만 모으는 얇은 셸 — 검증·영속화·백엔드 재구성은 전부 `AssistController.apply_model_settings`(`controller.py:465-603`)에 있다 |

관련 → [shortcuts.md](shortcuts.md) · [settings.md](settings.md).

## 설정·i18n·유틸

| 파일 | 심볼 | 역할 |
|---|---|---|
| `libs/settings.py` (129줄) | `Settings` (`:75`) | dict → `~/.labelImgSettings.pkl` pickle 영속화. `save`/`load`/`get`/`reset` |
| `libs/app_info.py` | `build_info_dialog_text` / `FORK_*_URL` | 포크 정보·버전·MIT/GPL v3/LGPL v3 고지 문자열 및 포크 Help URL 상수(최상위 Qt import 없음) |
| `libs/stringBundle.py` (140줄) | `StringBundle` (`:82`) | 로케일별 i18n 문자열(빈 줄·`#` 주석 무시). `get_bundle()` 팩토리, `get_string(id)` |
| `libs/msvc_runtime.py` (90줄) | `preload()` (`:54`) | Windows 소스 실행에서 PySide6보다 먼저 System32의 현재 MSVC 런타임을 로드해 onnxruntime과의 DLL 버전 충돌을 방지 |
| `libs/utils.py` (95줄) | 헬퍼 함수군 | `new_action`/`new_button`/`new_icon`/`add_actions`/`label_validator`/`generate_color_by_text`/`natural_sort`/`distance`/`format_shortcut`/`Struct`/`trimmed`(`text.strip()`, `labelDialog`에서 사용) |
| `libs/constants.py` (29줄) | 상수 | `SETTING_*` 키(분류 카테고리 `SETTING_CLASSIFY_TARGETS`, ML-assist `SETTING_MODEL_BACKEND`/`SETTING_MODEL_PATH`/`SETTING_DECODER_MODEL_PATH`/`SETTING_CONF_THRESHOLD` `:25-28` 포함), `FORMAT_PASCALVOC/YOLO/CREATEML/COCO`(`FORMAT_COCO` 포크 추가 `:18`), `DEFAULT_ENCODING='utf-8'` → [settings.md](settings.md) |

## 소형 위젯

| 파일 | 클래스 | 역할 |
|---|---|---|
| `libs/labelDialog.py` (91줄) | `LabelDialog` (`:10`) | 라벨 입력 모달(validator+completer+기존라벨 리스트) |
| `libs/combobox.py` (22줄) | `ComboBox` (`:4`) | `QComboBox` 래퍼(라벨 필터). `update_items` |
| `libs/default_label_combobox.py` (16줄) | `DefaultLabelComboBox` (`:4`) | "use default label" 모드의 기본 라벨 선택(single-class 모드와 별개) |
| `libs/colorDialog.py` (33줄) | `ColorDialog` (`:8`) | 선/채움 색 선택(알파+Restore Defaults) |
| `libs/toolBar.py` (35줄) | `ToolBar`/`ToolButton` (`:6`/`:26`) | 텍스트-아이콘 하단 좌측 툴바 |
| `libs/zoomWidget.py` (22줄) | `ZoomWidget` (`:6`) | 줌 % QSpinBox(1~500) |
| `libs/lightWidget.py` (29줄) | `LightWidget` (`:6`) | 밝기 % QSpinBox(0~100), `color()` 오버레이 |
| `libs/hashableQListWidgetItem.py` (16줄) | `HashableQListWidgetItem` (`:10`) | dict 키용 해시 가능 리스트 아이템 |

## 도구·빌드

| 파일 | 내용 |
|---|---|
| `tools/label_to_csv.py` (242줄) | `txt2csv`(`:17`)/`xml2csv`(`:87`)/CLI(`:149`) — VOC/YOLO → AutoML CSV. → [../how-to/export-to-csv.md](../how-to/export-to-csv.md) |
| `tools/export_mobile_sam_onnx.py` (482줄, Phase 6) | 공식 MobileSAM `.pt` 체크포인트 크기·Git blob SHA-1 검증 후 동적 프롬프트 ONNX 인코더/디코더 쌍을 내보내는 독립 개발자 스크립트(`--verify` 지원, 런타임 의존성 없음) |
| `tools/collect_linux_notices.py` (1805줄) | Linux PyInstaller `onedir`/CArchive 검사(`CArchiveReader.options`, `_internal/`, `base_library.zip` 검증), 고정 런타임 패키지·Qt 6.9.2·ICU 73.2 라이선스 수집, `module_owners`/`cpython_binary_hashes`, 시스템 `.so`의 `dpkg -S` copyright 매핑 및 `index.json` 출처 검증 |
| `tools/release_checksums.py` | `write` / `verify` — 릴리스 산출물(`labelImg-windows-x86_64.zip`, `labelImg-third-party-notices.zip`, Linux tarball/notices, Python wheel/sdist)의 소문자 SHA-256 체크섬 생성·검증 |
| `tools/select_msvc_redist.py` | `vswhere.exe` 전용 Visual Studio x64 MSVC Redistributable(`>= 14.40`, `System32` 폴백 없음) 비파괴 선택·검증 및 `LABELIMG_MSVC_SOURCE_HASHES` SHA-256 내보내기 |
| `tools/finalize_icon_and_cleanup.py` | MIT `resources/icons/app.svg` → `app.png`/`app.icns` 렌더링 및 휴면 `sqlite3.h`/`SOURCES.tsv` 정리(`--dry-run`/`--check`) |
| `Makefile` | `qt6py3`(`python -m libs.build_resources`)·`testpy3`(pytest)·`clean`(저장소 내부 산출물만 삭제) |
| `libs/self_test.py` | `probe_qt_imports(report_path)` 및 `run_self_test(report_path, get_main_app, bundled_class_file)` — Qt 모듈 누락 탐지, `qt_version`/`loaded_qt_libs`(`path`+`sha256`), Qt 리소스/창/문자열/이미지 열기/클래스 파일/ONNX smoke 검사. 번들 모델 파일은 onnxruntime의 `datasets/mul_1.onnx` 경로에서 찾고, 누락은 `error:`로 기록한다 |
| `libs/build_resources.py` | `compile_qt_resources(qrc, output, repo_root, *, skip_if_current=False)` 및 `python -m libs.build_resources` CLI — QRC·리소스 파일 SHA-256 스탬프 컴파일러(격리 스테이징·엄격 QRC 검증) |
| `setup.py` | PyPI 패키징. `REQUIRES_PYTHON='>=3.8'`(`[ai]`의 ONNX Runtime wheel 지원 범위, `setup.py:15-18`). 필수 의존성은 `PySide6>=6.5`, `lxml`(`setup.py:19`; 릴리스 고정은 `PySide6-Essentials==6.9.2`). 선택 extra는 `EXTRA_DEP={'ai': ['onnxruntime>=1.15', 'numpy']}`(`setup.py:27-29`). 이 포크의 extra는 로컬 체크아웃에서 `pip install -e ".[ai]"`로 설치한다. 진입점 `labelImg.labelImg:main` |
| `resources.qrc` | 아이콘 + `strings*.properties`(en/zh-TW/zh-CN/ja-JP/ko-KR) 매니페스트 |
| `libs/__init__.py` | 버전 `1.8.6+fork.15` |
| `data/models/README.md` (포크) | AI 백엔드용 `.onnx` 안내. **모델 가중치는 번들되지 않음**(Ultralytics YOLOv5/v8 가중치는 AGPL-3.0이라 MIT 앱과 라이선스 충돌) — 사용자가 직접 `.onnx`를 공급. YOLOX(Apache-2.0) 등 permissive 대안 소개 |
| `tests/` | I/O·설정·Qt·분류·YOLO·CreateML·COCO·추론·어시스트·빌드·패키징·문서 인용 회귀 테스트. CI는 기본 의존성 테스트와 별도 AI 의존성 테스트를 실행한다(`.github/workflows/ci.yml:96-168`).
