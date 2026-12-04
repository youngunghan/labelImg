# 레퍼런스: 어노테이션 포맷

> **범위:** 네 출력 포맷(PASCAL VOC·YOLO·CreateML·COCO)의 정확한 구조·좌표 규약·공통 Reader 인터페이스를 조회용으로 정리한다. 배경과 설계 의도는 다루지 않는다([../explanation/annotation-formats.md](../explanation/annotation-formats.md)), 라벨링 절차는 포맷별 how-to([../how-to/annotate-pascal-voc.md](../how-to/annotate-pascal-voc.md) 등)를 본다.
> **대상:** 개발자.
> **상태:** 구현 반영 — 기준일 2026-12-03.

네 출력 포맷의 **정확한 구조**다. 배경·설계 의도는 [../explanation/annotation-formats.md](../explanation/annotation-formats.md).

공통 전제: **VOC·YOLO·COCO는** 저장 직전 박스가 `(x_min, y_min, x_max, y_max)` 절대 픽셀 정수로 환원되며(`LabelFile.convert_points_to_bnd_box`, `libs/labelFile.py:188-210`, 호출부는 `labelFile.py:79, 109, 140` 순으로 COCO·VOC·YOLO), `x_min`/`y_min`은 1 미만이면 1로 클램프된다. **CreateML은 이 변환을 거치지 않는다** — 캔버스의 float 좌표가 가공 없이 사용되어 저장값(중심 `x`/`y`, `width`/`height`)에 소수점(예: 297.5)이 나올 수 있고 1-클램프도 적용되지 않는다(`labelFile.py:41-53`, `create_ml_io.py:42-47, 73-93`). 이미지 크기는 `[height, width, depth]` 순서(`depth`=grayscale 1, 그 외 3).

## 저장 경로와 자동 탐색

`R`은 Open Dir로 스캔한 이미지 루트, `S`는 저장 루트다. 기본값 `S = R`이면 VOC·YOLO·CreateML 사이드카는 이미지 옆에 생긴다.

| 이미지 | VOC | YOLO | CreateML |
|---|---|---|---|
| `R/train/0001.png` | `S/train/0001.xml` | `S/train/0001.txt` | `S/train/0001.json` |
| `R/val/0001.png` | `S/val/0001.xml` | `S/val/0001.txt` | `S/val/0001.json` |
| `R/0001.png` | `S/0001.xml` | `S/0001.txt` | `S/0001.json` |

- 일반 Save는 이미지의 마지막 확장자를 포맷 확장자로 바꾼다. 예를 들어 `report.xml.png`는 VOC에서 `report.xml.xml`이 된다. 루트 밖 이미지나 상대 경로를 구할 수 없는 경우는 저장 폴더의 플랫 경로를 쓴다. 루트 판정은 절대 경로 문자열을 기준으로 하고 심볼릭 링크는 해석하지 않는다(`annotation_stems`, `labelImg.py:170-187`).
- 저장 폴더 없이 연 단일 이미지의 첫 Save는 경로를 묻는다. 첫 저장에 성공한 뒤 일반 Save는 이미지 옆에 쓴다. Save As는 지정한 경로를 사용한다. COCO는 아래 데이터셋 대상을 사용한다.
- 자동 탐색은 기본 위치부터 확인하고, 그곳에 대상 사이드카가 없으면 소유권이 확인된 별도 플랫 위치를 확인한다. 각 위치에서는 읽을 수 있는 사이드카 중 수정 시각(나노초)이 가장 최신인 파일을 연다. 수정 시각이 같은 파일끼리는 XML → TXT → CreateML JSON 순서로 고른다. 읽을 수 있는 파일 중 하나라도 시각을 확인할 수 없으면 그 위치의 읽을 수 있는 파일 전체에 같은 포맷 순서를 적용한다(`resolve_annotation_sidecar`, `labelImg.py:216-262`, `_annotation_source`, `labelImg.py:1820-1847`).
- 해당 위치에 읽을 수 없는 사이드카만 있으면 캔버스를 비우고 포맷 순서상 첫 파일의 형식을 선택한다. 0바이트 VOC·CreateML은 읽을 수 없으며, 유효한 문서에 객체가 0개인 경우와 빈 TXT는 수정 시각 비교에 참여한다. COCO로 판별된 같은 stem의 JSON은 시각 비교에서 제외하며, 해당 위치에 다른 사이드카가 없으면 COCO로 읽는다. 대상 위치가 없으면 고정된 COCO 경로나 COCO 형식의 기본 데이터셋을 확인한다.
- 별도 플랫 위치의 VOC는 루트 `annotation` 바로 아래 `<path>` 하나의 절대 경로가 일치할 때 로드한다. `<path>`가 없는 VOC와 YOLO·CreateML은 현재 이미지가 스캔 목록에 있고 확장자를 뺀 이름의 소유자가 그 목록에서 유일해야 로드한다. 비어 있거나 현재 시스템에서 절대 경로가 아닌 `<path>`, 복수 `<path>`, 잘못된 XML, 다른 이미지 경로의 VOC는 제외한 뒤 다음 포맷을 확인한다. 제외한 플랫 파일의 경로와 사유를 상태바에 표시한다. 기록된 경로가 현재 시스템에서 절대 경로가 아니면 `its recorded image path (<recorded>) is not a path on this system (written on another computer or OS?)`로 기록된 값을 함께 표시한다. 다른 OS나 컴퓨터에서 작성했거나 데이터셋을 이동·복사해 절대 경로가 달라진 플랫 VOC는 File → Open Annotation에서 직접 열 수 있다.
- 스캔에서 원래 이미지가 빠지면 플랫 YOLO·CreateML·경로 없는 VOC가 남은 이미지의 유일한 stem으로 보일 수 있다. 최상위 이미지처럼 기본 경로와 플랫 경로가 겹치면 기본 사이드카로 읽고 쓰고 분류한다. 같은 폴더의 서로 다른 확장자가 같은 stem을 공유하면 출력 경로도 겹친다.

기존 플랫 파일은 일반 저장 후에도 그대로 남는다. 해당 경로를 직접 읽거나 저장 트리를 glob하는 학습·내보내기 파이프라인에서 이전 라벨과 새 라벨이 함께 보일 수 있다. 분류는 표시 중인 라벨과 별개로 기본 위치의 사이드카를 함께 옮긴다. 기본 파일이 없으면 플랫 VOC의 절대 `<path>`가 현재 이미지와 일치할 때 그 XML만 옮긴다. 최신 플랫 TXT를 표시하는 중에도 이전 VOC를 옮기고 TXT를 남기는 경우가 있다. 남긴 플랫 파일은 상태바에 `label left at <path>`로 경로를 표시한다. COCO 모드에서는 현재 저장 대상 데이터셋과 경로가 같은 기본 사이드카만 이동 대상에서 제외한다. 그 조건을 벗어난 같은 stem의 COCO JSON은 기본 사이드카로 옮긴다. YOLO 인접 사전은 복사하지 않는다. `classes.txt`는 사전 전용 경로다. 같은 폴더의 `classes.png`를 열거나 분류해도 사전은 라벨로 취급되지 않는다.

### 충돌 해결과 덮어쓰기 확인

- 상태바에 함께 발견한 파일과 선택 이유를 표시한다. 읽기 또는 검사에 실패한 후보가 있으면 같은 이미지 소유의 기존 사이드카를 보호한다. 기본 위치에 가려진 소유권이 확인된 플랫 파일도 보호 범위에 포함된다. 충돌이 생기면 **File → Open Annotation**에서 전체 경로, 형식, 읽기 상태를 보고 파일을 고른다. 필요하면 파일을 수정한 뒤 **Load selected**를 누른다. 읽기에 성공하면 선택한 파일만 보호를 해제하고 캔버스를 교체한다. 취소하거나 읽기에 실패하면 편집 상태를 유지한다. 단독 파일의 읽기 실패는 파일을 수정하거나 옮긴 뒤 이미지를 다시 열어 해결한다.
- 기존 대상에 확인 없이 저장하려면 현재 이미지에 속한 로드 원본 또는 유효한 저장 기록과 최종 경로, 포맷, 파일 버전이 일치해야 한다. 다른 유효한 포맷으로 전환했거나, 로드 후 대상이 바뀌었거나, 다른 파일과 함께 발견된 TXT를 저장하면서 잘못된 행을 버리게 되면 **Overwrite annotation?**에서 최종 경로를 확인한다. Save As에서는 파일 선택 창의 확인과 최종 대상 확인이 둘 다 나올 수 있다. 자동 저장에 확인이 필요하면 현재 이미지에 머물고 편집을 유지한다. 상태바 안내에 따라 Save에서 대상을 확인할 수 있다. 백업 사본처럼 현재 이미지의 기본 어노테이션 경로와 다른 곳에 Save As로 저장하면, 이후 기존 기본 파일에 다시 쓰기 전에 덮어쓰기 확인을 요청하고 확인 후 한 번 저장에 성공할 때까지 자동 저장을 멈춘다.
- COCO는 현재 이미지의 항목 단위로 확인한다. 자동 COCO 로드 또는 **Import COCO...**로 읽은 항목과 writer가 재사용할 항목이 일치하면 덮어쓰기 권한이 생긴다. 데이터셋을 **Open Annotation**에서 직접 열면 외부 원본으로 취급해 기존 항목에 쓰기 전에 추가 확인을 받는다. 다른 이미지의 항목만 바뀌었다면 현재 항목의 저장을 계속할 수 있다. 일반적인 기존 데이터셋 저장은 병합용 읽기와 새 저장 기록용 읽기를 각각 수행한다. 검사 캐시에 현재 파일 버전이 없으면 저장 전 읽기가 한 번 추가된다.
- 최근에 내보낸 사이드카가 다음 로드부터 편집 포맷이 될 수 있다. VOC 프로젝트에서 한 번 YOLO로 내보낸 경우 TXT가 최신이면 다음에 YOLO를 열며, 포맷을 바꿀 때까지 YOLO로 저장한다. 복제, 압축 해제, 동기화 도구가 수정 시각을 다시 부여할 수 있다. Windows 파일시스템의 시각 해상도에 따라 연달아 기록한 파일의 시각이 같을 수 있으며, 읽을 수 있는 XML이 동률에 있으면 XML이 우선한다.
- 최종 파일의 존재 여부, 경로 키, 장치·inode·크기·나노초 수정 시각을 writer 호출 직전에 다시 검사한다. 검사 이후 발행 또는 COCO 병합과 동시에 외부 쓰기가 발생할 수 있다.

Windows에서는 더 깊게 미러링된 경로가 `MAX_PATH` 한도를 넘기 쉽다. 경로 길이로 저장이 실패하면 오류를 표시하고 편집을 유지한다. 파일 목록에서 이미지를 더블 클릭하면 현재 편집의 저장 여부를 묻지 않고 선택한 이미지를 연다. 저장 실패 시 전환을 중단하는 동작은 이 더블 클릭 경로에 적용되지 않는다.

---

## 1. PASCAL VOC (`.xml`)

구현: `libs/pascal_voc_io.py` (`PascalVocWriter` / `PascalVocReader`).

`lxml`로 pretty-print하며 들여쓰기는 **탭**이다(`pascal_voc_io.py:30-32`). 인코딩 `utf-8`(`DEFAULT_ENCODING`).

```xml
<annotation>                      <!-- verified면 <annotation verified="yes"> -->
	<folder>images</folder>
	<filename>img001.jpg</filename>
	<path>/abs/path/img001.jpg</path>   <!-- local_img_path가 있을 때만 -->
	<source>
		<database>Unknown</database>
	</source>
	<size>
		<width>{img_size[1]}</width>    <!-- 너비 -->
		<height>{img_size[0]}</height>  <!-- 높이 -->
		<depth>{img_size[2] if len(img_size)==3 else 1}</depth>
	</size>
	<segmented>0</segmented>            <!-- 항상 0 -->
	<object>                            <!-- 박스마다 반복 -->
		<name>person</name>
		<pose>Unspecified</pose>        <!-- 항상 고정 -->
		<truncated>0</truncated>        <!-- 박스가 이미지 경계에 닿으면 1 -->
		<difficult>0</difficult>        <!-- 0 또는 1 -->
		<bndbox>
			<xmin>60</xmin>
			<ymin>40</ymin>
			<xmax>430</xmax>
			<ymax>504</ymax>
		</bndbox>
	</object>
</annotation>
```

규칙:
- `truncated` = 1 if `ymax==height or ymin==1 or xmax==width or xmin==1` else 0 (`pascal_voc_io.py:93-99`).
- `difficult` = `str(bool(difficult) & 1)` → `'0'`/`'1'` (`pascal_voc_io.py:100-101`).
- 좌표는 **절대 픽셀, 정규화 없음**.
- Reader는 `<object>`의 `name`/`difficult`/`bndbox`와 루트 `verified` 속성만 결과에 반영한다. 단 `<filename>`도 파싱하므로(`pascal_voc_io.py:155`) 이 요소가 없으면 예외가 발생해 (아래 예외 삼킴 규칙에 따라) 파일 전체가 빈 결과가 된다 — `<filename>`은 사실상 필수다. `size`/`pose`/`truncated`/`source`는 읽지 않으므로 라운드트립 시 writer 쪽 현재 상태에서 재생성된다.
- Reader는 루트가 `<annotation>`인지 확인하고 모든 객체의 이름과 박스 좌표를 검증한다. XML 문법이나 필수 객체 필드에 문제가 있으면 파일 전체를 거부한다. `<filename>`은 생략하거나 비워 둘 수 있다.

---

## 2. YOLO (`.txt` + `classes.txt`)

구현: `libs/yolo_io.py` (`YOLOWriter` / `YoloReader`).

라벨 txt — 한 줄당 박스 하나:

```
<class_index> <x_center> <y_center> <width> <height>
```

- 출력 포맷 `"%d %.6f %.6f %.6f %.6f\n"` (`yolo_io.py:251`).
- 모두 **0~1 정규화**:
  - `x_center = (x_min + x_max) / 2 / img_size[1]`
  - `y_center = (y_min + y_max) / 2 / img_size[0]`
  - `w = (x_max - x_min) / img_size[1]`
  - `h = (y_max - y_min) / img_size[0]` (`yolo_io.py:174-178`)
- 역변환(읽기): `cx ± w/2`, `cy ± h/2`를 `[0,1]`로 클램프 후 너비·높이를 곱하고 `round` (`yolo_io.py:303-311`).

사이드카 `classes.txt` — 라벨 txt와 **같은 디렉터리**에 저장:

```
person
car
dog
```

- 한 줄당 클래스명, **줄 번호(0부터) = `class_index`**.
- 기존 인덱스는 중복과 중간 빈 줄까지 보존한다. 새 이름은 클래스 목록 순서, 박스 순서로 사본 끝에 추가한다. 새 박스는 같은 이름의 첫 번째 ID를 사용한다(`yolo_io.py:181-183, 213-218`).
- 기본 Reader는 어노테이션의 실제 경로 옆 사전을 읽는다(`yolo_io.py:264-266`). `classes.txt`를 `strip('\n').split('\n')`로 로드해 `self.classes[int(class_index)]`로 라벨 조회(`yolo_io.py:27,290,303`).

| 저장 조건 | 동작 |
|---|---|
| 루트에서 스캔한 이미지, 저장 루트 안의 출력 | `S/classes.txt`를 공통 할당에 쓰고 실제 TXT 옆에 조회용 `classes.txt`를 둔다. Save As도 이 조건이면 실제 출력 폴더를 포함한다. |
| 루트 아래 호환 사전 | 매번 현재 스캔에 대응하는 사전을 다시 읽고 가장 긴 순서를 기준으로 삼는다. 모든 기존 순서가 이 기준의 접두사여야 한다. 루트와 현재 폴더만 필요한 만큼 확장한다. |
| 단일 이미지, 바깥쪽 Save As, 루트 밖 이미지 | 실제 출력 옆의 사전만 쓴다. 하위 폴더 자체를 열면 그 폴더가 독립 루트다. 예를 들어 `R/train`과 `S/train`을 열면 루트 세션과 같은 인접 사전을 쓰고, `R/train`과 `S`를 열면 `S` 바로 아래에 쓴다. 루트를 다시 열면 호환 확장은 채택하고 다른 순서는 수동 조정 전까지 거부한다. |
| 사전의 읽기 결과가 그대로인 저장 | 클래스 파일은 원래 바이트를 보존한다. 파일 양끝의 개행만 있는 빈 줄은 인덱스를 차지하지 않아 사전 확장 시 없어질 수 있다. 중간 빈 줄과 유효한 이름의 공백은 유지한다. |
| 읽을 수 없거나 공백뿐인 사전, 호환되지 않는 순서, 정확히 읽어 들일 수 없는 후보, 예약 경로 `classes.txt` | 오류를 표시하고 쓰기 전에 저장을 거부한다. |
| 사전을 새로 쓸 폴더에 대응하는 기존 YOLO TXT가 있음 | 공백 이외의 내용이 있거나 읽기 또는 UTF-8 디코딩에 실패하면 고아 어노테이션 오류로 저장을 거부한다. 비어 있거나 공백뿐인 TXT가 있어도 사전을 만들 수 있다. 루트 사전이 없으면 스캔된 stem을 가진 기존 루트 플랫 파일도 검사한다. 기존 루트 사전이 유효하면 그 사전에 대응한 플랫 파일을 유지하면서 새 하위 사전을 만들 수 있다. |
| 최종 클래스 목록과 현재 이미지의 박스가 모두 비어 있음 | 빈 TXT를 저장한다. `classes.txt`는 만들거나 바꾸지 않는다. |

루트 `classes.txt`를 새로 만들 때, 하위 폴더에 `notes.png`가 있으면 루트의 무관한 문서 `R/notes.txt`도 검사한다(`S = R` 예시). 공백 이외의 내용이 있거나 읽기 또는 UTF-8 디코딩에 실패하면 고아 어노테이션 오류를 표시하고 저장을 거부한다. 어노테이션과 클래스 사전은 쓰지 않는다.

모든 출력은 먼저 각 대상 폴더의 임시 파일에 준비한다. 교체 순서는 루트 사전 → 인접 사전 → 라벨 TXT다. 나중 교체가 실패해도 이미 반영된 사전의 접두사는 이전에 유효했던 ID를 보존한다. 저장 트리 하나에 YOLO 쓰기 세션 하나를 사용한다. 동시 쓰기나 전원 장애에 대한 파일 간 트랜잭션은 제공하지 않는다. 스캔에서 얻은 경로 목록을 재사용하고 사전은 저장할 때마다 읽는다. `os.replace`로 교체할 `classes.txt`나 어노테이션이 심볼릭 링크라면 링크 자체가 일반 파일로 바뀌며 링크 대상의 내용은 유지된다(`YOLOWriter.save`, `yolo_io.py:190-253`).

주의:
- **difficult는 저장되지 않으며 읽을 때 항상 `False`** (`yolo_io.py:340-341`).
- (2026-07-08 통일) 저장(`yolo_io.py:231,252`)은 라벨 txt와 `classes.txt` 모두 `DEFAULT_ENCODING`(utf-8)으로 고정됐다 — 비ASCII 클래스명이 플랫폼과 무관하게 라운드트립된다. (이전에는 `classes.txt`와 읽기 경로가 OS 로케일을 따라 한국어 Windows(cp949)에서 mojibake/크래시 위험이 있었다.) 읽기는 둘로 나뉜다: 라벨 txt는 `ENCODE_METHOD`(=`DEFAULT_ENCODING`)으로 읽고(`yolo_io.py:318`), `classes.txt`는 하드코딩된 `utf-8-sig`로 읽어(`yolo_io.py:289`) 첫 클래스명 앞의 Windows/Notepad BOM을 제거한다.
- `parse_yolo_format`은 공백 분리 5필드를 검증하고 **불량 라인(필드 수·숫자 변환·NaN/inf·클래스 인덱스 범위 오류)은 건너뛰며** `skipped_lines`로 집계한다(`yolo_io.py:317-341`, 포크 견고화 2026-07-07 — 상류는 단일 공백 5필드 강제 언패킹이라 한 줄만 틀려도 크래시). 디코딩 가능한 빈 TXT와 공백뿐인 TXT는 사전이 없거나 읽히지 않아도 박스 0개로 읽는다. 공백 외 내용이 있으면 읽을 수 있는 사전이 필요하다(`yolo_io.py:275-286`, `labelImg.py:2812-2834`). 저장 시에는 사전을 검증하며, 다른 사이드카와 함께 발견된 TXT의 불량 행을 버리는 저장에는 확인이 필요하다.

---

## 3. CreateML (`.json`)

구현: `libs/create_ml_io.py` (`CreateMLWriter` / `CreateMLReader`).

최상위가 **이미지 객체들의 리스트**다. `indent` 없이 한 줄로 직렬화된다(`create_ml_io.py:71`). 앱 기본 저장은 이미지 상대 경로를 반영한 `<stem>.json`(리스트에 항목 1개)이다. 같은 출력 파일을 재사용하면 여러 이미지를 누적할 수 있다.

```json
[
  {
    "image": "img001.jpg",
    "verified": false,
    "annotations": [
      {
        "label": "face",
        "coordinates": { "x": 297.5, "y": 307.5, "width": 105, "height": 115 }
      }
    ]
  }
]
```

- `coordinates.x`/`y`는 박스 **중심**(절대 픽셀), `width`/`height`는 크기.
  - 저장: `width = x_max-x_min`, `height = y_max-y_min`, `x = x_min + width/2`, `y = y_min + height/2` (`create_ml_io.py:73-93`).
  - 복원: `x_min = x - width/2`, `y_min = y - height/2`, `x_max = x + width/2`, `y_max = y + height/2` (`create_ml_io.py:126-130`).
- writer는 기존 파일을 읽어 같은 `image`가 있으면 **그 항목을 통째로 교체**, 없으면 append한다(병합 아님; `create_ml_io.py:60-69`). 단 기본 저장은 이미지별 파일이라 보통 항목 1개.

주의:
- Reader는 현재 이미지와 **매칭되는 항목**의 `verified`를 읽는다(`create_ml_io.py:119-123`; 2026-07-08 수정 — 이전에는 첫 항목에서 읽어 다중 이미지 파일에서 오표시).
- CreateML은 difficult를 저장하지 않으며, 읽을 때 모든 박스의 difficult는 `False`다.
- writer `__init__`은 `verified=False`지만(`create_ml_io.py:21`) 저장 경로 `LabelFile.save_create_ml_format`이 `writer.verified=self.verified`로 덮어쓴다(`labelFile.py:51`) → verified는 보존됨.
- Reader는 `ValueError`만 잡아 출력하고(빈 결과) 그 외 예외는 전파한다(`create_ml_io.py:102-105`) — VOC reader의 전부-삼킴과 다름.
- (2026-07-08 통일) 저장(`create_ml_io.py:71`)·병합 읽기(`create_ml_io.py:27`)·Reader 파싱(`create_ml_io.py:108`) 모두 utf-8로 고정 — 비ASCII 라벨이 안전하게 라운드트립된다.

---

## 4. COCO (`.json`, 데이터셋 레벨)

구현: `libs/coco_io.py` (`COCOWriter` / `COCOReader`).

**CRITICAL**: COCO는 앞의 세 포맷과 달리 이미지별 사이드카가 아니라 **데이터셋 레벨** 포맷이다 — 하나의 json이 여러 이미지의 `images`/`annotations`/`categories`를 함께 담는다(설계 노트, `coco_io.py:11-17`). 기본 타깃은 `<save dir>/annotations.json`(`COCO_DEFAULT_DATASET_NAME`, `coco_io.py:17`; 타깃 결정 로직 `MainWindow.coco_dataset_target`, `labelImg.py:966-984`)이고, File 메뉴의 **Import COCO...** / **Export COCO...**(`labelImg.py:480-483, 2999-3056`)로 다른 파일을 명시적으로 고를 수 있다. `save_labels`가 COCO를 저장할 때는 이 공유 파일을 **read-modify-write**로 병합한다 — 매 저장마다 파일 전체를 읽어 현재 이미지의 `images`/`annotations` 항목만 교체하고 다시 쓴다(`COCOWriter.save`, `coco_io.py:216-256`; 대상 결정 `labelImg.py:1324-1329`, 디스패치 `labelImg.py:1521-1523`). 자동 탐색에서 사이드카가 없으면 이 데이터셋을 확인한다(`labelImg.py:1840-1847`). 별도로 발견한 `<stem>.json`도 내용이 COCO이면 COCO Reader로 열린다.

```json
{
  "images": [
    {"id": 1, "file_name": "train/0001.jpg", "width": 1920, "height": 1080}
  ],
  "annotations": [
    {
      "id": 1, "image_id": 1, "category_id": 1,
      "bbox": [60, 40, 370, 464],
      "area": 171680,
      "iscrowd": 0
    }
  ],
  "categories": [
    {"id": 1, "name": "person", "supercategory": ""}
  ]
}
```

- `bbox`는 `[x, y, width, height]`(좌상단 기준) — 나머지 세 포맷의 `(xmin,ymin,xmax,ymax)`/중심 표현과 다르다(`coco_io.py:244-247`, 읽을 때 복원은 `coco_io.py:330-334`).
- `area = width * height`, `iscrowd`는 항상 `0`(`coco_io.py:248-249`).
- `category_id` ↔ 이름 매핑은 병합을 거듭해도 안정적이다: `sync_categories`가 기존 `categories`의 id를 그대로 재사용하고 새 라벨명만 다음 id를 받는다(재넘버링 없음, `coco_io.py:140-161`).

이미지 키잉(상대 경로) — **바스네임 충돌 방지**:
- `images[].file_name`은 데이터셋 json 기준 **상대 경로**(슬래시 통일)이지, 단순 basename이 아니다(`dataset_relative_name`, `coco_io.py:34-61`). labelImg는 디렉터리를 재귀적으로 스캔하므로(`MainWindow.scan_all_images`가 `os.walk`) `train/0001.jpg`와 `val/0001.jpg`처럼 **basename이 같은 두 이미지**가 흔한 워크플로다 — basename만으로 키를 잡으면 하나가 다른 하나의 `images[]` 항목을 덮어쓰고, 읽을 때는 두 이미지의 박스가 합쳐지는 **조용한 데이터 손상**이 발생한다. 상대 경로를 계산할 수 없을 때(상대경로 입력, 또는 Windows에서 서로 다른 드라이브)만 basename으로 폴백한다(`coco_io.py:52-61`).
- 다른 도구가 만든 데이터셋처럼 basename으로만 키가 잡힌 기존 항목은, 그 basename에 해당하는 후보가 **정확히 하나**일 때만 상대 경로로 마이그레이션해 채택한다(쓰기 쪽 `COCOWriter.sync_image`, `coco_io.py:174-214`; 읽기 쪽 동등한 폴백은 `COCOReader.parse_json`, `coco_io.py:292-317`). 후보가 둘 이상이면(바로 그 basename 충돌 상황) 채택하지 않는다.

COCO가 담지 **않는** 것:
- `difficult` — COCO 스키마에 필드가 없어 저장 시 버려지고, 읽으면 항상 `False`로 복원된다(`COCOWriter.add_bnd_box` 주석, `coco_io.py:131-138`; `COCOReader.add_shape`, `coco_io.py:344-350`).
- `verified` — writer/reader 모두 `verified=False`로 고정된다(`coco_io.py:129, 273`). `MainWindow.verify_image`는 COCO 포맷으로 저장할 때 "COCO는 verified/difficult를 저장하지 않는다"는 상태바 안내를 띄운다(`labelImg.py:2213-2219`).

`.json` 콘텐츠 스니핑 (COCO vs CreateML):

사이드카와 Open Annotation의 `.json` 파일은 내용으로 구분한다. 최상위 객체에 `images`·`annotations`·`categories` 중 한 키라도 있으면 COCO 리더를 사용하고, 그 외에는 CreateML 리스트를 기대한다. 유효한 COCO 데이터셋에 현재 이미지가 없으면 자동 로드는 기존 포맷을 유지한다. **Import COCO...**는 데이터셋을 읽고 검증한 후 저장 대상으로 채택한다.

---

## 공통 Reader 인터페이스

네 Reader 모두 `get_shapes()`가 **같은 5-튜플 리스트**를 반환한다:

```python
(label, points, line_color, fill_color, difficult)
# points = [(x_min,y_min), (x_max,y_min), (x_max,y_max), (x_min,y_max)]  # 시계방향 4코너
# line_color, fill_color = None  (색은 상위에서 결정)
```

이 통일 인터페이스 덕분에 `MainWindow`의 라벨 로드 경로가 포맷과 무관하게 동작한다. 관련: [modules.md](modules.md) · [../explanation/annotation-formats.md](../explanation/annotation-formats.md)
