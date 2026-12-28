# 어노테이션 포맷 설계

> **범위:** PASCAL VOC·YOLO·CreateML·COCO 네 저장 포맷의 설계 근거 — 공통 박스 모델, 좌표 규약 비교, 포맷 전환, reader/writer 대칭, 설계상 함정을 설명한다. 필드 단위의 정확한 구조는 다루지 않는다([../reference/formats.md](../reference/formats.md)), 절차는 [../how-to/annotate-pascal-voc.md](../how-to/annotate-pascal-voc.md) 등 포맷별 how-to를 본다.
> **대상:** 개발자.
> **상태:** 구현 반영 — 기준일 2026-07-20.

labelImg는 같은 화면 작업 결과를 **네 가지 포맷**으로 저장할 수 있다: PASCAL VOC(XML), YOLO(txt), CreateML(JSON), COCO(JSON, 데이터셋 단위). 이 글은 "왜 네 포맷인지, 어떻게 전환되는지, reader/writer가 어떻게 대칭을 이루는지"를 설명한다. 바이트 단위 정확한 구조는 [../reference/formats.md](../reference/formats.md)에 있다.

## 공통 데이터 모델: 축 정렬 박스 (COCO는 폴리곤/키포인트 네이티브 지원)

Phase 5부터 `Shape`는 `RECT`/`POLYGON`/`POINT`를 지원한다(`Ctrl+P` 폴리곤, `Ctrl+K` 키포인트). 다만 PASCAL VOC·YOLO·CreateML은 사각형 전용 포맷이므로 저장 직전 `provisional` 제안을 먼저 걸러낸 뒤(`labelImg.py:3102`), 확정된 `POLYGON`/`POINT` 도형이 남아 있으면 조용히 bbox로 축소하지 않고 `labelImg.py:3108-3112`에서 fail-closed 오류로 저장을 거부한다(미수락 Smart Segment 제안은 저장을 막지 않는다). COCO는 단일 링 단순 폴리곤(`segmentation` + 파생 `bbox`/`area`, `is_simple_polygon` 6불변식 검증)과 단일 키포인트(`keypoints: [x, y, v]`, `v=1` 보존)를 네이티브로 왕복 저장한다(`labelImg.py:3023-3045`, `libs/coco_io.py:194-302`).

사각형 저장 직전 PASCAL VOC·YOLO·**COCO** 경로는 `LabelFile.convert_points_to_bnd_box`(`libs/labelFile.py:228-250`)로 이 꼭짓점들을 **축 정렬 바운딩 박스** `(x_min, y_min, x_max, y_max)`(절대 픽셀, 정수)로 환원한다(호출: `save_coco_format`(`libs/labelFile.py:100`), `save_pascal_voc_format`(`:133`), `save_yolo_format`(`:168`)). **CreateML은 예외다**: `save_create_ml_format`(`libs/labelFile.py:41`)은 shapes를 `CreateMLWriter`에 그대로 넘기고, writer가 꼭짓점 0/1/2를 직접 읽어(`libs/create_ml_io.py:129-132`) `calculate_coordinates`(`libs/create_ml_io.py:179-199`)로 자체적으로 min/max를 계산한다 — 정수 변환 없이 부동소수점 좌표가 그대로 기록된다. 즉 네 포맷 중 **셋(VOC/YOLO/COCO)은 같은 축소 함수를 공유**하고, CreateML만 독자 경로를 쓴다.

> 세부: `convert_points_to_bnd_box`는 `x_min`/`y_min`이 1 미만이면 기본적으로 **1로 클램프**하되, 전체 박스가 `0×0`으로 붕괴하는 경계 박스나 YOLO 저장의 `preserve_positive_edge=True`가 개별 양의 0-경계 축(예: `(0,10)-(1,20)`)을 보존할 때는 0을 보존한다(`libs/labelFile.py:242-248`). 0값 좌표가 Faster R-CNN 학습에서 오류를 내던 문제를 피하기 위한 의도적 처리다(코드 주석). 이 규칙은 VOC/YOLO/COCO 경로에 공통 적용되며, CreateML 좌표에는 적용되지 않는다(0에 붙은 좌표도 그대로 기록됨).

이미지 크기는 항상 `image_shape = [height, width, depth]` 순서로 다뤄진다. `depth`는 grayscale이면 1, 아니면 3(`libs/labelFile.py:51-52`). **이 (height, width) 순서가 포맷마다 인덱스 `[0]`/`[1]`로 등장하므로, 호출 측이 순서를 바꾸면 가로/세로가 뒤집힌다.**

## 네 포맷의 좌표 규약 비교

| | PASCAL VOC | YOLO | CreateML | COCO |
|---|---|---|---|---|
| 확장자 | `.xml` | `.txt` (+`classes.txt`) | `.json` | `.json` (CreateML과 충돌 — 내용 스니핑으로 구분) |
| 컨테이너 | 이미지 1개 = 파일 1개 | 이미지 1개 = 파일 1개 | 리스트형(기본은 이미지별 파일; 같은 파일 재사용 시 누적 가능) | **데이터셋 1개 = 파일 1개**(여러 이미지가 `images[]`/`annotations[]`를 공유) |
| 좌표 단위 | 절대 픽셀 | 0~1 정규화 | 절대 픽셀 | 절대 픽셀 |
| 좌표 원점 | 모서리(xmin,ymin,xmax,ymax) | **중심**(cx,cy)+w,h | **중심**(x,y)+w,h | 모서리(x,y)+w,h — `bbox=[x,y,width,height]` |
| 클래스 표현 | 이름 문자열 | 인덱스(↔`classes.txt`) | 이름 문자열 | 이름 문자열 ↔ `category_id`(`categories[]` 매핑) |
| difficult | 보존(0/1) | **폐기** | **폐기**(항상 False로 로드) | **폐기**(스키마에 슬롯 없음, 항상 False로 로드) |
| verified | `verified="yes"` 속성 | 없음 | `verified` 필드 | **폐기**(스키마에 슬롯 없음, 항상 False로 로드) |

### PASCAL VOC — 메타데이터가 풍부한 XML

루트 `<annotation>` 아래 `folder`/`filename`/(`path`)/`source`/`size`/`segmented`와 객체별 `<object>`(`name`,`pose`,`truncated`,`difficult`,`bndbox`)를 둔다. `lxml`로 pretty-print하고 들여쓰기는 탭이다(`libs/pascal_voc_io.py:25-32`). `truncated`는 박스가 이미지 경계에 닿으면 1(`libs/pascal_voc_io.py:90-96`), `pose`는 항상 `Unspecified`. 좌표는 정규화 없이 정수 픽셀이라 사람이 읽기 쉽고 ImageNet/VOC 도구와 호환된다.

### YOLO — 학습기 친화적 정규화 txt + classes.txt

한 줄에 박스 하나를 `class_index cx cy w h`로 쓴다. 좌표는 이미지 크기로 정규화해 기본 소수점 여섯 자리로 기록하며, 6자리 반올림이 원본 픽셀 경계를 바꾸거나 양의 축을 0으로 붕괴시킬 때만 `%.17g`로 대체한다(`libs/yolo_io.py:505, 638-687`). 라벨 TXT 바로 옆의 `classes.txt`에서 0부터 시작하는 인덱스를 이름에 대응시킨다(`libs/yolo_io.py:521-524, 545-546, 559`). YOLO에는 difficult가 없어 다시 읽으면 항상 `False`다(`libs/yolo_io.py:581-582`).

기존 사전 순서는 이전에 쓴 모든 유효한 ID가 가리키는 이름을 결정한다. 새 이름만 끝에 추가하면 이 참조가 유지된다. 중복 인덱스도 남겨 두고, 새 박스에는 같은 이름의 첫 번째 ID를 쓴다. 읽기 결과가 같은 사전의 바이트는 유지한다. 읽을 때 사전 양끝의 빈 줄은 인덱스를 차지하지 않으므로 확장 시 사라질 수 있다.

루트에서 연 세션은 저장 루트의 사전과 스캔에 대응하는 폴더의 사전을 매번 읽고, 모든 순서가 가장 긴 사전의 접두사인지 확인한다. 루트·인접 사전을 먼저 반영하고 마지막에 TXT를 교체한다. 나중 교체에 실패하면 사전만 확장된 상태가 남을 수 있지만 이전에 유효했던 ID의 해석은 유지된다. 하위 폴더를 직접 열어 작업할 수 있고 루트 세션은 호환 확장을 채택한다. 충돌은 수동으로 조정한다. 같은 저장 트리에 대한 동시 쓰기와 전원 장애 후 복구는 이 순서로 보장되지 않는다. [사전 저장·거부 조건](../reference/formats.md#2-yolo-txt--classestxt)

루트 `classes.txt`를 새로 만들 때, 하위 폴더에 `notes.png`가 있으면 루트의 무관한 문서 `R/notes.txt`도 검사한다(`S = R` 예시). 공백 이외의 내용이 있거나 읽기 또는 UTF-8 디코딩에 실패하면 고아 어노테이션 오류를 표시하고 저장을 거부한다. 비어 있거나 공백뿐인 TXT에는 클래스 ID가 없어 사전을 새로 만들 수 있다.

### CreateML — 리스트형 JSON

최상위가 이미지 객체들의 **리스트**다. 각 항목은 `image`, `verified`, `annotations`를 담는다. 좌표 `x,y`는 박스 중심이다(`libs/create_ml_io.py:197-198`). 같은 출력 파일을 지정하면 기존 `image` 항목을 교체하거나 새 항목을 추가한다(`libs/create_ml_io.py:160-170`). 기본 Save는 이미지의 상대 경로를 보존한 이미지별 JSON을 만든다(`save_file`, `labelImg.py:4038-4054`).

### 이미지별 사이드카의 경로

VOC·YOLO·CreateML은 `R/train/0001.png`에 대해 `S/train/0001.<ext>`처럼 이미지 루트부터의 상대 경로를 보존한다. 이 덕분에 `train`과 `val`에 같은 이름의 이미지가 있어도 각 파일을 따로 저장할 수 있다. 기본값 `S = R`이면 이미지 옆에 쓰고, 루트 밖에서는 플랫 경로로 저장한다. Save As는 선택한 대상을 사용한다. [경로 예시](../reference/formats.md#저장-경로와-자동-탐색)

자동 로드는 **위치를 먼저 선택**한다. 미러링된 TXT가 있으면 플랫 XML보다 먼저 선택된다. 빈 기본 파일도 이전 플랫 파일을 가린다. 기본 파일이 없을 때만 플랫 후보를 확인한다. VOC의 절대 `<path>`는 이름이 같은 이미지가 여러 장 있어도 한 장을 식별할 수 있다. 경로 없는 VOC, YOLO, CreateML은 스캔에서 stem의 소유자가 유일해야 한다. 이동으로 `<path>`가 달라진 VOC는 File → Open Annotation으로 열 수 있다. 분류 후 스캔에서 이미지가 빠지면 다른 이미지의 stem이 유일해질 수 있다.

새 저장 뒤에도 이전 플랫 파일은 남는다. 해당 경로를 읽거나 저장 트리를 glob하는 학습 도구는 두 파일을 함께 볼 수 있다. 분류는 기본 위치의 사이드카를 옮기고, 별도 플랫 위치에서는 선택된 절대 경로 일치 VOC만 옮긴다. 그 밖의 플랫 파일은 남기고 상태바에 경로를 표시한다. 최상위나 플랫 폴백처럼 기본 위치와 겹치는 경로는 기본 사이드카로 다룬다.

### COCO — 데이터셋 레벨 JSON

COCO는 `images[]`·`annotations[]`·`categories[]`에 여러 이미지의 데이터를 모아 저장한다.

- **고정된 데이터셋 대상**을 하나 갖는다 — `coco_dataset_target()`(`labelImg.py:2238-2255`)이 사용자가 Import/Export COCO...로 지정한 경로, 없으면 저장 폴더의 `annotations.json`(`COCO_DEFAULT_DATASET_NAME`, `libs/coco_io.py:42`)을 돌려준다. File 메뉴의 **Import COCO...** / **Export COCO...** 액션(`labelImg.py:1719-1722`)이 이 대상을 명시적으로 바꾼다.
- `save_file`은 COCO 데이터셋 타깃으로 바로 분기한다(`labelImg.py:4041-4042`). `annotation_save_target`이 디스패치와 저장 상태 표시에 같은 데이터셋 경로를 전달하며, `save_labels`가 그 JSON에 현재 이미지 항목을 저장한다(`labelImg.py:2765-2770, 3077-3212`). 자동 로드는 선택된 사이드카가 없을 때 데이터셋을 확인한다(`labelImg.py:3403-3466, 3494-3522`).
- 실제 쓰기는 `COCOWriter.save`(`libs/coco_io.py:1046`)의 **read-modify-write 병합**이다. 변경하지 않은 annotation 행은 ID와 전체 필드가 유지되고, 삭제된 일반 박스는 제거되며 새 박스만 새 행으로 추가된다. 이동·크기 변경은 기하 필드를 갱신하고 segmentation/keypoints 등의 공간 데이터를 제거하며, 라벨 변경은 category만 바꾼다. 다른 이미지의 행과 편집하지 않은 crowd/숨김 행은 유지된다.
- 이미지 키는 **basename이 아니라 데이터셋 파일 기준 상대경로**다(`dataset_relative_name`, `libs/coco_io.py:63-79`). labelImg는 폴더를 재귀 스캔하므로 `train/0001.jpg`와 `val/0001.jpg`가 같은 파일명을 가져도 별도 이미지로 식별한다. 다른 도구가 남긴 bare-basename 항목은 후보가 유일할 때만 채택·마이그레이션한다(`libs/coco_io.py:632-680`).
- 새 박스와 위치·크기를 바꾼 박스는 `[x, y, width, height]`의 `bbox`, `width * height`의 `area`, `iscrowd: 0`으로 쓴다(`libs/coco_io.py:936-968`). 기존에 변경하지 않은 행의 `iscrowd`와 나머지 필드는 유지된다.
- `category_id ↔ name` 매핑은 병합에도 **안정적**이다 — `sync_categories`(`libs/coco_io.py:860-872`)는 파일에 이미 있는 이름은 기존 id를 재사용하고, 새 이름에만 다음 id를 새로 붙인다. 매 저장마다 카테고리를 다시 번호 매기면 이미 저장된 다른 이미지의 주석이 조용히 재라벨링되기 때문이다.
- COCO 스키마에는 `difficult`/`verified` 슬롯이 없다 — 둘 다 저장 시 폐기되고(`add_bnd_box`가 difficult를 받아도 버림, `libs/coco_io.py:833-840`; writer에 verified 필드 자체가 없음) 읽을 때는 항상 `False`로 돌아온다(`libs/coco_io.py:1131`). `verify_image` / `_verify_coco_image`가 COCO에서 이 사실을 상태바로 알린다(`labelImg.py:3931-3977`; COCO 상태바 알림 `:3975-3976`).

CreateML과 COCO는 `.json` 확장자를 공유한다. 사이드카와 Open Annotation은 최상위 객체에 `images`·`annotations`·`categories` 중 한 키라도 있으면 COCO로 읽고, 그 외에는 CreateML 리스트를 기대한다.

유효한 COCO 데이터셋에 현재 이미지가 없으면 자동 로드는 기존 포맷을 유지한다. Import COCO는 데이터셋을 검증한 후 저장 대상으로 채택한다.

## 포맷 전환

현재 포맷은 `MainWindow.label_file_format`(`LabelFileFormat` enum, `libs/labelFile.py:19-23` — `PASCAL_VOC`/`YOLO`/`CREATE_ML`/`COCO`)으로 추적된다. 툴바의 포맷 버튼(`change_format`, `labelImg.py:2147-2158`)을 누르면 **`PASCAL_VOC → YOLO → CREATE_ML → COCO → PASCAL_VOC` 순으로 4단계 순환**하고(`labelImg.py:2147-2158` — COCO는 세 번째가 아니라 네 번째로 추가됐다), `set_format`(`labelImg.py:2122-2145`)이 버튼의 텍스트/아이콘과 함께 클래스 변수 `LabelFile.suffix`(`.xml`/`.txt`/`.json`)를 바꾼다. COCO도 `.json`을 쓰므로 `LabelFile.suffix`만으로는 COCO와 CreateML을 구분할 수 없다 — `is_label_file`(`libs/labelFile.py:222-225`)이 확장자만 보는 것은 여전하고, 실제 구분은 위 `.json` 내용 스니핑이 담당한다. 마지막 사용 포맷은 `SETTING_LABEL_FILE_FORMAT` 키로 영속화된다.

## Reader/Writer 대칭과 공통 인터페이스

네 Reader는 모두 **같은 5-튜플** `(label, points, line_color, fill_color, difficult)`을 반환한다(예: `libs/pascal_voc_io.py:154-165`, COCO는 `libs/coco_io.py:1108-1132`). 색 두 자리는 `None`이라 색 결정은 상위(MainWindow/Shape 기본색·`generate_color_by_text`)에 위임된다. `points`는 `[(xmin,ymin),(xmax,ymin),(xmax,ymax),(xmin,ymax)]` 시계방향 4코너로 통일돼, MainWindow의 라벨 로드 경로가 포맷과 무관하게 동작한다.

writer 인터페이스는 완전히 대칭이 아니다. `PascalVocWriter`·`YOLOWriter`·`COCOWriter`는 `add_bnd_box(x_min, y_min, x_max, y_max, name, difficult)`로 박스를 모은 뒤 `save()`로 직렬화한다(COCO는 `libs/coco_io.py:833-840`, `:1046`). `YOLOWriter.save()`와 `COCOWriter.save()`는 둘 다 `class_list`를 추가로 받지만(`libs/yolo_io.py:433`, `libs/coco_io.py:1046`) 쓰임이 다르다 — YOLO는 인덱스를 매기려고, COCO는 `category_id` 매핑을 만들려고(`sync_categories`, `libs/coco_io.py:860-872`) 받는다. 셋 다 `target_file`을 받지만 VOC/YOLO는 `None`이면 `self.filename` 기반 경로로 조용히 대체하는 데 반해(`libs/pascal_voc_io.py:110-111`, `libs/yolo_io.py:440-441`), COCO는 `target_file`이 없으면 **바로 예외**를 던진다(`COCOParseError`, `libs/coco_io.py:45-52`) — 데이터셋 레인에는 "이미지 stem으로 대체" 같은 폴백 경로 자체가 없기 때문이다. 반면 `CreateMLWriter`는 `add_bnd_box`가 없다 — 생성자에서 `shapes` 리스트를 통째로 받아(`libs/create_ml_io.py:98`) `write()`(`libs/create_ml_io.py:109-177`)로 직렬화하고, `class_list`는 받지 않는다(`LabelFile.save_create_ml_format`이 인자로 받지만 writer에 전달하지 않음, `libs/labelFile.py:41`).

## 설계상 함정 / 비대칭 (요약)

- VOC는 difficult를 보존한다. YOLO·CreateML·COCO는 다시 읽을 때 모든 박스의 difficult가 `False`다.
- **verified 비대칭**: VOC(XML 속성)·CreateML(JSON 필드)만 verified를 저장한다. YOLO는 애초에 슬롯이 없고, COCO는 슬롯이 없어 폐기된다(`verify_image`와 `_verify_coco_image`, `labelImg.py:3931-3977`; COCO 상태바 알림 `:3975-3976`).
- **색상은 어떤 포맷에도 안 들어간다**: `format_shape`는 색을 직렬화하지만 어떤 writer도 색을 기록하지 않는다 — 색은 화면 표시용일 뿐 라벨 파일엔 없다.
- VOC와 CreateML은 파일 전체의 필수 필드를 검증하고, COCO는 데이터셋 섹션과 제공된 `bbox`를 검증한다. 파싱 실패 시 오류를 표시하고 그 파일의 박스는 로드하지 않는다. 현재 이미지에서 읽기에 실패한 경로는 이미지를 다시 열 때까지 저장할 수 없다. YOLO는 파일 수준 오류를 표시하고, 개별 불량 라인은 건너뛰어 상태바에 개수를 표시한다. 비유한 좌표, `[0, 1]` 범위 밖의 중심/크기, `0x0` 크기, 오버플로, 빈 픽셀 범위로 붕괴하는 행은 건너뛴다(`libs/yolo_io.py:607-635`).
- VOC·CreateML·COCO 저장은 직렬화한 전체 내용을 대상 폴더의 임시 파일에 기록하고 동기화한 뒤 교체한다. 교체가 성공할 때까지 기존 파일의 바이트가 유지된다. CreateML과 COCO는 기존 파일을 검증한 뒤 병합한다.
- **CreateML verified는 보존된다**: writer는 `verified=False`로 시작하지만(`libs/create_ml_io.py:105`), 실제 저장 경로가 `writer.verified = self.verified`로 덮어쓴다(`libs/labelFile.py:55`). 따라서 화면의 verified 상태가 그대로 기록된다(COCO만 애초에 필드가 없어 저장에 영향을 주지 못한다). `CreateMLReader.parse_json`은 verified를 현재 이미지와 매칭된 엔트리에서 읽는다(`libs/create_ml_io.py:213-219`).


## 저장 실패와 화면 전환

저장이 실패하거나 취소되면 변경 상태와 현재 이미지를 유지한다. Open Dir는 폴더 선택 후 현재 이미지의 저장 여부를 확인하고, 동의한 다음 루트를 바꾸고 첫 이미지를 불러온다. 창 닫기가 승인되면 `closeEvent`가 설정을 저장한다. 저장 실패나 취소로 닫기가 거부되면 창과 설정 파일은 그대로 유지된다(`labelImg.py:3677-3750`). 파일 목록의 더블 클릭은 자동 저장 또는 저장·폐기 확인을 거친다. 저장 실패나 취소로 전환이 중단되면 현재 이미지 행을 다시 선택한다(`labelImg.py:2567-2599`). 수동 Change Save Dir도 선택에 성공하면 어노테이션을 다시 로드한다. Delete Image는 파일명을 확인하고 미저장 편집을 처리한 뒤 이미지 파일만 영구 삭제한다. 라벨 파일은 보존한다(`labelImg.py:4101-4122`). Reset All은 저장 확인 후 창을 닫고 설정을 초기화한 뒤 `sys.executable`로 재시작한다(`labelImg.py:5864-5887`).

관련: [../reference/formats.md](../reference/formats.md) · [architecture.md](architecture.md) · [ml-assist-architecture.md](ml-assist-architecture.md) §리스크 7·8 (COCO 데이터셋 레인·`.json` 충돌의 설계 검증 배경)
