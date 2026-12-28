# 레퍼런스: 어노테이션 포맷

> **범위:** 네 출력 포맷(PASCAL VOC·YOLO·CreateML·COCO)의 정확한 구조·좌표 규약·공통 Reader 인터페이스를 조회용으로 정리한다. 배경과 설계 의도는 다루지 않는다([../explanation/annotation-formats.md](../explanation/annotation-formats.md)), 라벨링 절차는 포맷별 how-to([../how-to/annotate-pascal-voc.md](../how-to/annotate-pascal-voc.md) 등)를 본다.
> **대상:** 개발자.
> **상태:** 구현 반영 — 기준일 2026-12-03.

네 출력 포맷의 **정확한 구조**다. 배경·설계 의도는 [../explanation/annotation-formats.md](../explanation/annotation-formats.md).

VOC와 YOLO의 모든 박스, COCO의 새 박스와 위치·크기를 편집한 박스는 `LabelFile.convert_points_to_bnd_box`로 절대 픽셀 정수 `(x_min, y_min, x_max, y_max)`로 변환한다. 기본은 `x_min`과 `y_min`을 최소 1로 클램프하되, 클램프가 전체 박스를 `0×0`으로 붕괴시킬 때나 YOLO 저장이 `preserve_positive_edge=True`로 개별 양의 0-경계 축을 보존할 때(예: `(0,10)-(1,20)`)는 0을 보존한다. CreateML은 캔버스 좌표에서 중심과 크기를 계산하므로 소수 좌표가 저장될 수 있다(`labelFile.py:41-59`, `create_ml_io.py:97-107, 179-199`). 이미지 크기는 `[height, width, depth]` 순서이며 흑백 이미지의 `depth`는 1, 그 외에는 3이다.

저장 시 새로 추가했거나 편집한 박스만 포맷별 좌표로 검사한다. 결과 폭이나 높이가 1픽셀 미만이면 저장을 거부하고, 대화상자에 박스 이름과 좌표, 이미지 가장자리 클램프가 원인인지 표시한다. 불러온 뒤 편집하지 않은 작은 박스는 이 검사에서 건너뛴다(`labelImg.py:3126-3142`).

## 저장 경로와 자동 탐색

`R`은 Open Dir로 스캔한 이미지 루트, `S`는 저장 루트다. 기본값 `S = R`이면 VOC·YOLO·CreateML 사이드카는 이미지 옆에 생긴다.

| 이미지 | VOC | YOLO | CreateML |
|---|---|---|---|
| `R/train/0001.png` | `S/train/0001.xml` | `S/train/0001.txt` | `S/train/0001.json` |
| `R/val/0001.png` | `S/val/0001.xml` | `S/val/0001.txt` | `S/val/0001.json` |
| `R/0001.png` | `S/0001.xml` | `S/0001.txt` | `S/0001.json` |

- 일반 Save는 이미지의 마지막 확장자를 포맷 확장자로 바꾼다. 예를 들어 `report.xml.png`는 VOC에서 `report.xml.xml`이 된다. 루트 밖 이미지나 상대 경로를 구할 수 없는 경우는 저장 폴더의 플랫 경로를 쓴다. 루트 판정은 절대 경로 문자열을 기준으로 하고 심볼릭 링크는 해석하지 않는다(`annotation_stems`, `labelImg.py:184-200`).
- 저장 폴더 없이 연 단일 이미지의 첫 Save는 경로를 묻는다. 첫 저장에 성공한 뒤 일반 Save는 이미지 옆에 쓴다. Save As는 지정한 경로를 사용한다. COCO는 아래 데이터셋 대상을 사용한다.
- 자동 탐색은 기본 위치부터 확인하고, 그곳에 대상 사이드카가 없으면 소유권이 확인된 별도 플랫 위치를 확인한다. 각 위치에서는 읽을 수 있는 사이드카 중 수정 시각(나노초)이 가장 최신인 파일을 연다. 수정 시각이 같으면 XML → TXT → CreateML JSON 순서로 고른다. 읽을 수 없는 후보가 있거나 읽을 수 있는 후보의 수정 시각을 확인할 수 없어 선택이 모호하면 그 위치의 사이드카를 열지 않고 사용자의 선택을 기다린다(`resolve_annotation_sidecar`, `labelImg.py:1430-1494`, `_annotation_source`, `labelImg.py:3494-3522`).
- 해당 위치의 유일한 사이드카를 읽을 수 없으면 로드 오류를 표시하고 그 파일을 저장 대상으로 거부한다. 여러 후보 중 읽을 수 없는 파일이 있으면 충돌로 표시하고 사용자가 File → Open Annotation으로 선택할 때까지 해당 이미지의 사이드카 덮어쓰기를 막는다. 0바이트 VOC·CreateML은 읽을 수 없으며, 유효한 문서에 객체가 0개인 경우와 빈 TXT는 수정 시각 비교에 참여한다. COCO로 판별된 같은 stem의 JSON은 시각 비교에서 제외하며, 해당 위치에 다른 사이드카가 없으면 COCO로 읽는다. 대상 위치가 없으면 고정된 COCO 경로나 COCO 형식의 기본 데이터셋을 확인한다.
- 별도 플랫 위치의 VOC는 루트 `annotation` 바로 아래 `<path>` 하나의 절대 경로가 일치할 때 로드한다. `<path>`가 없는 VOC와 YOLO·CreateML은 현재 이미지가 스캔 목록에 있고 확장자를 뺀 이름의 소유자가 그 목록에서 유일해야 로드한다. 비어 있거나 현재 시스템에서 절대 경로가 아닌 `<path>`, 복수 `<path>`, 잘못된 XML, 다른 이미지 경로의 VOC는 제외한 뒤 다음 포맷을 확인한다. 제외한 플랫 파일의 경로와 사유를 상태바에 표시한다. 기록된 경로가 현재 시스템에서 절대 경로가 아니면 `its recorded image path (<recorded>) is not a path on this system (written on another computer or OS?)`로 기록된 값을 함께 표시한다. 다른 OS나 컴퓨터에서 작성했거나 데이터셋을 이동·복사해 절대 경로가 달라진 플랫 VOC는 File → Open Annotation에서 직접 열 수 있다.
- 스캔에서 원래 이미지가 빠지면 플랫 YOLO·CreateML·경로 없는 VOC가 남은 이미지의 유일한 stem으로 보일 수 있다. 최상위 이미지처럼 기본 경로와 플랫 경로가 겹치면 기본 사이드카로 읽고 쓰고 분류한다. 같은 폴더의 서로 다른 확장자가 같은 stem을 공유하면 출력 경로도 겹친다.

기존 플랫 파일은 일반 저장 후에도 그대로 남는다. 해당 경로를 직접 읽거나 저장 트리를 glob하는 학습·내보내기 파이프라인에서 이전 라벨과 새 라벨이 함께 보일 수 있다. 분류는 표시 중인 라벨과 별개로 기본 위치의 사이드카를 함께 옮긴다. 기본 파일이 없으면 플랫 VOC의 절대 `<path>`가 현재 이미지와 일치할 때 그 XML만 옮긴다. 최신 플랫 TXT를 표시하는 중에도 이전 VOC를 옮기고 TXT를 남기는 경우가 있다. 남긴 플랫 파일은 상태바에 `label left at <path>`로 경로를 표시한다. COCO 모드에서는 현재 저장 대상 데이터셋과 경로가 같은 기본 사이드카만 이동 대상에서 제외한다. 그 조건을 벗어난 같은 stem의 COCO JSON은 기본 사이드카로 옮긴다. 내용이 있는 YOLO TXT는 사용 중인 클래스 ID를 대상 사전과 대조한다. 대상 사전이 없으면 YOLO 리더가 허용하는 행이 하나 이상 있고, 비어 있지 않거나 읽을 수 없는 기존 TXT가 없을 때 읽을 수 있는 원본 사전을 복사한다. 대상 사전이 있다면 모든 행이 검증을 통과하고 사용 중인 ID의 이름이 모두 일치할 때만 이동한다. 원본 TXT나 사전을 검증할 수 없고 대상 사전도 없으면 경고를 표시하고 사전 없이 이동한다. `classes.txt`는 사전 전용 경로다. 같은 폴더의 `classes.png`를 열거나 분류해도 사전은 라벨로 취급되지 않는다.

### 충돌 해결과 덮어쓰기 확인

- 상태바에 함께 발견한 파일과 선택 이유를 표시한다. 읽기 또는 검사에 실패한 후보가 있으면 같은 이미지 소유의 기존 사이드카를 보호한다. 기본 위치에 가려진 소유권이 확인된 플랫 파일도 보호 범위에 포함된다. 충돌이 생기면 **File → Open Annotation**에서 전체 경로, 형식, 읽기 상태를 보고 파일을 고른다. 필요하면 파일을 수정한 뒤 **Load selected**를 누른다. 읽기에 성공하면 선택한 파일만 보호를 해제하고 캔버스를 교체한다. 취소하거나 읽기에 실패하면 편집 상태를 유지한다. 단독 파일의 읽기 실패는 파일을 수정하거나 옮긴 뒤 이미지를 다시 열어 해결한다.
- 기존 대상에 확인 없이 저장하려면 현재 이미지에 속한 로드 원본 또는 유효한 저장 기록과 최종 경로, 포맷, 파일 버전이 일치해야 한다. 다른 유효한 포맷으로 전환했거나, 로드 후 대상이 바뀌었거나, 다른 파일과 함께 발견된 TXT를 저장하면서 잘못된 행을 버리게 되면 **Overwrite annotation?**에서 최종 경로를 확인한다. Save As에서는 파일 선택 창의 확인과 최종 대상 확인이 둘 다 나올 수 있다. 자동 저장에 확인이 필요하면 현재 이미지에 머물고 편집을 유지한다. 상태바 안내에 따라 Save에서 대상을 확인할 수 있다. 백업 사본처럼 현재 이미지의 기본 어노테이션 경로와 다른 곳에 Save As로 저장하면, 이후 기존 기본 파일에 다시 쓰기 전에 덮어쓰기 확인을 요청하고 확인 후 한 번 저장에 성공할 때까지 자동 저장을 멈춘다.
- COCO의 확인 범위는 현재 이미지 항목이다. 자동 COCO 로드, **Import COCO...** 또는 검증이 끝난 저장에서 연결된 항목이 그대로이면 바로 저장한다. **Open Annotation**으로 연 기존 항목이나 현재 캔버스와 연결되지 않은 기존 대상에는 쓰기 전에 확인을 받는다. 연결된 항목이 바뀌거나 사라졌거나 매칭이 모호해지면 저장을 거부하며, 새 경로로 내보내거나 이미지를 다시 열어 편집을 버릴 수 있다.
- 최근에 내보낸 사이드카가 다음 로드부터 편집 포맷이 될 수 있다. VOC 프로젝트에서 한 번 YOLO로 내보낸 경우 TXT가 최신이면 다음에 YOLO를 열며, 포맷을 바꿀 때까지 YOLO로 저장한다. 복제, 압축 해제, 동기화 도구가 수정 시각을 다시 부여할 수 있다. Windows 파일시스템의 시각 해상도에 따라 연달아 기록한 파일의 시각이 같을 수 있으며, 읽을 수 있는 XML이 동률에 있으면 XML이 우선한다.
- 최종 파일의 존재 여부, 경로 키, 장치·inode·크기·나노초 수정 시각을 writer 호출 직전에 다시 검사한다. COCO는 독립적인 병합 읽기 전후와 원자적 교체 직전에도 검사한다. 마지막 검사와 교체 사이에 외부 쓰기가 발생할 수 있다.

Windows에서는 더 깊게 미러링된 경로가 `MAX_PATH` 한도를 넘기 쉽다. 경로 길이로 저장이 실패하면 오류를 표시하고 편집을 유지한다. 파일 목록에서 이미지를 더블 클릭하면 자동 저장이 켜진 경우 자동 저장 규칙을 적용하고, 그 외에는 미저장 편집의 저장 여부를 묻는다. 저장 실패, 취소 또는 저장 폴더 선택으로 전환을 중단하면 열린 이미지의 행을 다시 선택한다.

---

## 1. PASCAL VOC (`.xml`)

구현: `libs/pascal_voc_io.py` (`PascalVocWriter` / `PascalVocReader`).

`lxml`로 pretty-print하며 들여쓰기는 **탭**이다(`pascal_voc_io.py:29-32`). 인코딩 `utf-8`(`DEFAULT_ENCODING`).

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
- `truncated` = 1 if `ymax==height or ymin==1 or xmax==width or xmin==1` else 0 (`pascal_voc_io.py:90-96`).
- `difficult` = `str(bool(difficult) & 1)` → `'0'`/`'1'` (`pascal_voc_io.py:97-98`).
- 좌표는 **절대 픽셀, 정규화 없음**.
- Reader는 `<object>`의 `name`/`difficult`/`bndbox`와 루트 `verified` 속성만 결과에 반영한다. `<filename>`은 이미지 식별에 쓰지 않는다. `size`/`pose`/`truncated`/`source`도 읽지 않으므로 라운드트립 시 writer 쪽 현재 상태에서 재생성된다.
- Reader는 루트가 `<annotation>`인지 확인하고 모든 객체의 이름과 박스 좌표를 검증한다. XML 문법이나 필수 객체 필드에 문제가 있으면 파일 전체를 거부한다. `<filename>`은 생략하거나 비워 둘 수 있다.

---

## 2. YOLO (`.txt` + `classes.txt`)

구현: `libs/yolo_io.py` (`YOLOWriter` / `YoloReader`).

라벨 txt — 한 줄당 박스 하나:

```
<class_index> <x_center> <y_center> <width> <height>
```

- 출력 포맷은 기본 `"%d %.6f %.6f %.6f %.6f\n"`이며, 6자리 반올림이 픽셀 경계를 바꾸거나 양의 축을 0으로 붕괴시킬 때만 `%.17g` 고정밀도로 대체하고, 저장 전 `parse_yolo_row`로 검증해 불가하면 `YoloSaveError`로 거부한다(`yolo_io.py:505, 638-687`).
- 모두 **0~1 정규화**:
  - `x_center = (x_min + x_max) / 2 / img_size[1]`
  - `y_center = (y_min + y_max) / 2 / img_size[0]`
  - `w = (x_max - x_min) / img_size[1]`
  - `h = (y_max - y_min) / img_size[0]` (`yolo_io.py:423-427`)
- 역변환(읽기): `cx ± w/2`, `cy ± h/2`를 `[0,1]`로 클램프 후 너비·높이를 곱하고 `round` (`yolo_io.py:558-564, 607-635`).

사이드카 `classes.txt` — 라벨 txt와 **같은 디렉터리**에 저장:

```
person
car
dog
```

- 한 줄당 클래스명, **줄 번호(0부터) = `class_index`**.
- 기존 인덱스는 중복과 내부 빈 줄까지 보존한다. 새 이름은 클래스 목록 순서, 박스 순서로 사본 끝에 추가한다. 새 박스는 같은 이름의 첫 번째 ID를 사용한다(`yolo_io.py:417-431, 464-470`).
- 기본 Reader는 어노테이션의 실제 경로 옆 사전을 읽는다(`yolo_io.py:521-524`). `classes.txt`를 `strip('\n').split('\n')`로 로드해 `self.classes[int(class_index)]`로 라벨 조회(`yolo_io.py:40,546,559`).

| 저장 조건 | 동작 |
|---|---|
| 루트에서 스캔한 이미지, 저장 루트 안의 출력 | `S/classes.txt`를 공통 할당에 쓰고 실제 TXT 옆에 조회용 `classes.txt`를 둔다. Save As도 이 조건이면 실제 출력 폴더를 포함한다. |
| 루트 아래 호환 사전 | 매번 현재 스캔에 대응하는 사전을 다시 읽고 가장 긴 순서를 기준으로 삼는다. 모든 기존 순서가 이 기준의 접두사여야 한다. 루트와 현재 폴더만 필요한 만큼 확장한다. |
| 단일 이미지, 바깥쪽 Save As, 루트 밖 이미지 | 실제 출력 옆의 사전만 쓴다. 하위 폴더 자체를 열면 그 폴더가 독립 루트다. 예를 들어 `R/train`과 `S/train`을 열면 루트 세션과 같은 인접 사전을 쓰고, `R/train`과 `S`를 열면 `S` 바로 아래에 쓴다. 루트를 다시 열면 호환 확장은 채택하고 다른 순서는 수동 조정 전까지 거부한다. |
| 사전의 읽기 결과가 그대로인 저장 | 클래스 파일은 원래 바이트를 보존한다. 파일 양끝의 개행만 있는 빈 줄은 인덱스를 차지하지 않아 사전 확장 시 없어질 수 있다. 내부 빈 줄과 유효한 이름의 공백은 유지한다. |
| 읽을 수 없거나 공백뿐인 사전, 호환되지 않는 순서, 정확히 읽어 들일 수 없는 후보, 예약 경로 `classes.txt` | 오류를 표시하고 쓰기 전에 저장을 거부한다. |
| 사전을 새로 쓸 폴더에 대응하는 기존 YOLO TXT가 있음 | 공백 이외의 내용이 있거나 읽기 또는 UTF-8 디코딩에 실패하면 고아 어노테이션 오류로 저장을 거부한다. 비어 있거나 공백뿐인 TXT가 있어도 사전을 만들 수 있다. 루트 사전이 없으면 스캔된 stem을 가진 기존 루트 플랫 파일도 검사한다. 기존 루트 사전이 유효하면 그 사전에 대응한 플랫 파일을 유지하면서 새 하위 사전을 만들 수 있다. |
| 최종 클래스 목록과 현재 이미지의 박스가 모두 비어 있음 | 빈 TXT를 저장한다. `classes.txt`는 만들거나 바꾸지 않는다. |

루트 `classes.txt`를 새로 만들 때, 하위 폴더에 `notes.png`가 있으면 루트의 무관한 문서 `R/notes.txt`도 검사한다(`S = R` 예시). 공백 이외의 내용이 있거나 읽기 또는 UTF-8 디코딩에 실패하면 고아 어노테이션 오류를 표시하고 저장을 거부한다. 어노테이션과 클래스 사전은 쓰지 않는다.

모든 출력은 먼저 각 대상 폴더의 임시 파일에 준비한다. 교체 순서는 루트 사전 → 인접 사전 → 라벨 TXT다. 나중 교체가 실패해도 이미 반영된 사전의 접두사는 이전에 유효했던 ID를 보존한다. 저장 트리 하나에 YOLO 쓰기 세션 하나를 사용한다. 동시 쓰기나 전원 장애에 대한 파일 간 트랜잭션은 제공하지 않는다. 스캔에서 얻은 경로 목록을 재사용하고 사전은 저장할 때마다 읽는다. `os.replace`로 교체할 `classes.txt`나 어노테이션이 심볼릭 링크라면 링크 자체가 일반 파일로 바뀌며 링크 대상의 내용은 유지된다(`YOLOWriter.save`, `yolo_io.py:433-510`).

주의:
- **difficult는 저장되지 않으며 읽을 때 항상 `False`** (`yolo_io.py:581-582`).
- 읽기(`yolo_io.py:545-546,567-569`)는 `utf-8-sig`로 수행해 BOM을 제거한다. 저장은 UTF-8을 사용한다. 라벨은 공백 구분 필드를 허용한다.
- `parse_yolo_format`은 공백 분리 5필드를 검증하고 **불량 라인(필드 수·숫자 변환·사용할 수 없는 좌표·클래스 인덱스 범위 오류)은 건너뛰며** `skipped_lines`로 집계한다. 비유한 좌표, `[0, 1]` 범위 밖의 중심/크기, `0x0` 크기, 오버플로, 빈 픽셀 범위로 붕괴하는 행은 건너뛴다(`yolo_io.py:566-635`, 포크 견고화 2026-07-07 — 상류는 단일 공백 5필드 강제 언패킹이라 한 줄만 틀려도 크래시). 디코딩 가능한 빈 TXT와 공백뿐인 TXT는 사전이 없거나 읽히지 않아도 박스 0개로 읽는다. 공백 외 내용이 있으면 읽을 수 있는 사전이 필요하다(`yolo_io.py:531-542`, `labelImg.py:6110-6130`). 저장 시에는 사전을 검증하며, 다른 사이드카와 함께 발견된 TXT의 불량 행을 버리는 저장에는 확인이 필요하다.

---

## 3. CreateML (`.json`)

구현: `libs/create_ml_io.py` (`CreateMLWriter` / `CreateMLReader`).

최상위가 **이미지 객체들의 리스트**다. `indent` 없이 한 줄로 직렬화된다(`create_ml_io.py:174-177`). 앱 기본 저장은 이미지 상대 경로를 반영한 `<stem>.json`(리스트에 항목 1개)이다. 같은 출력 파일을 재사용하면 여러 이미지를 누적할 수 있다.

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
  - 저장: `width = x_max-x_min`, `height = y_max-y_min`, `x = x_min + width/2`, `y = y_min + height/2` (`create_ml_io.py:179-199`).
  - 복원: `x_min = x - width/2`, `y_min = y - height/2`, `x_max = x + width/2`, `y_max = y + height/2` (`create_ml_io.py:223-230`).
- writer는 기존 파일을 읽어 같은 `image`가 있으면 **그 항목을 통째로 교체**, 없으면 append한다(병합 아님; `create_ml_io.py:160-177`). 단 기본 저장은 이미지별 파일이라 보통 항목 1개.

주의:
- Reader는 현재 이미지와 **매칭되는 항목**의 `verified`를 읽는다(`create_ml_io.py:213-221`; 2026-07-08 수정 — 이전에는 첫 항목에서 읽어 다중 이미지 파일에서 오표시).
- CreateML은 difficult를 저장하지 않으며, 읽을 때 모든 박스의 difficult는 `False`다.
- writer `__init__`은 `verified=False`지만(`create_ml_io.py:105`) 저장 경로 `LabelFile.save_create_ml_format`이 `writer.verified=self.verified`로 덮어쓴다(`labelFile.py:55`) → verified는 보존됨.
- CreateML JSON은 UTF-8로 읽고 쓴다(`create_ml_io.py:66-94`). 잘못된 JSON이나 항목은 빈 결과로 숨기지 않고 읽기 오류로 전파한다.

---

## 4. COCO (`.json`, 데이터셋 레벨)

구현: `libs/coco_io.py` (`COCOWriter` / `COCOReader`).

COCO 데이터셋 JSON은 여러 이미지의 `images`, `annotations`, `categories` 배열을 함께 담는다. 기본 대상은 `<save dir>/annotations.json`이며 저장 폴더를 지정하지 않으면 이미지가 있는 폴더를 사용한다. **Import COCO...**, **Export COCO...**, COCO **Save As**에서 명시적으로 대상을 지정할 수 있다. 저장 시 최신 데이터셋을 읽어 현재 이미지 항목과 병합한 뒤 파일을 원자적으로 교체한다.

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

### 이미지와 어노테이션 식별

`images[].file_name`은 데이터셋 JSON 위치 기준 상대 경로이며 구분자는 `/`다. 상대 경로를 계산할 수 없으면 basename을 사용한다. 읽기와 쓰기 모두 정확한 경로 매칭을 우선한다. 쓰기는 유일하게 일치하는 순수 basename 항목을 상대 경로로 옮겨 재사용한다. 읽기에서만 일치하는 다른 디렉터리의 basename 항목은 화면에 표시할 수 있다. 이 상태에서 저장하면 원본 항목을 보존하고 정확한 상대 경로를 가진 새 항목을 추가한다. 정확한 경로 후보, 레거시 후보, 선택된 이미지 ID가 각각 여러 이미지 행에 해당하면 해당 쓰기를 거부한다.

캔버스 박스는 원본 이미지의 어노테이션 행 순서로 식별한다. 이 순서에는 숨겨진 행도 포함된다. 기하가 같거나 어노테이션 ID가 중복 또는 누락되어도 별개 레코드로 취급한다. 이미지와 카테고리 참조는 문자열, 정수, 유한 실수 ID를 사용한다. 정수와 실수의 값은 같으면 매칭되며 문자열 숫자는 문자열로 매칭한다. 불리언, null, 비유한 수, 배열, 객체는 참조 매칭에서 제외한다.

### 좌표와 메타데이터 (Phase 5 `RECT`/`POLYGON`/`POINT` 포함)

COCO는 기본 사각형(`RECT`) 외에 단일 링 단순 폴리곤(`POLYGON`, `Ctrl+P`)과 단일 키포인트(`POINT`, `Ctrl+K`)의 네이티브 왕복 저장을 지원한다(`labelImg.py:3023-3045`, `libs/coco_io.py:194-302`). 비-COCO 포맷(VOC·YOLO·CreateML)은 저장 직전 `provisional` 제안을 먼저 걸러낸 뒤(`labelImg.py:3102`), 확정된 `POLYGON`/`POINT` 도형이 남아 있으면 조용한 바운딩박스 축소 없이 저장을 거부한다(`labelImg.py:3108-3112`). 따라서 아직 수락하지 않은 Smart Segment 미리보기/제안은 비-COCO 저장을 막지 않는다.

| 도형 종류 | 검증 및 직렬화 규칙 |
|---|---|
| `RECT` | 정수 변환 후 `[x, y, width, height]`의 `bbox`, `width * height`의 `area`, `iscrowd: 0`. |
| `POLYGON` | `is_simple_polygon(points, min_area=0.5)`로 6가지 불변식(≥3정점, 유한 좌표, 양의 면적, 중복/자기교차 변 없음, 180° 스파이크 없음) 검증. `segmentation: [[x1, y1, ...]]`, 파생 `bbox`·신발끈 면적 `area`, `iscrowd: 0` 기록. 다중 링·RLE 폴리곤은 기존 항목으로 로드 시 보호·보존된다. |
| `POINT` | 단일 유한 좌표 `(x, y)` 검증. `keypoints: [x, y, v]`(기본 `v=2`, 라운드트립 시 `v=1` 보존), `num_keypoints: 1`, `bbox: [x, y, 0, 0]`, `area: 0`. 다중 키포인트 항목은 기존 항목으로 보존된다. |

| 작업 | 대상 레코드 |
|---|---|
| 변경 없이 저장 | 원본 행과 순서 유지. 소수 좌표, 원본 면적, ID, 사용자 필드, 생략된 키 포함. |
| 라벨 변경 | `category_id` 갱신. `bbox`, `area`, `segmentation`, `keypoints`, `num_keypoints`, `score`와 다른 필드 유지. |
| 위치 또는 크기 변경 | 정수 변환 후 좌상단 기준 `[x, y, width, height]`의 `bbox`, `width * height`의 `area`, `iscrowd: 0` 기록. `segmentation`, `keypoints`, `num_keypoints`, `score` 제거. 나머지 필드와 ID 유지. |
| 삭제 | 해당 편집 가능 행만 제거. |
| 추가 또는 복제 | 새 ID, 이미지 ID, 카테고리 ID, `bbox`, `area`, `iscrowd: 0`으로 끝에 추가. |

기하 변경 여부는 로드할 때 화면 경계에 맞춘 후의 네 실수 경계 좌표와 현재 좌표를 절대 오차 `1e-9`로 비교한다. 표시 여부, 선택, 색, 확대 배율, difficult, verified는 이 비교에 영향을 주지 않는다. `difficult`와 `verified`는 다시 열면 `False`다.

`iscrowd`의 생략, null, 숫자 0, 불리언 false는 일반 행으로 처리한다. 그 외 값은 crowd다. 유효한 좌표와 이름을 가진 crowd 박스는 잠긴 점선으로 표시한다. `bbox`가 없거나 좌표 끝점이 비유한 값인 행, 카테고리 이름이 없거나 유효한 비어 있지 않은 문자열이 아닌 행은 숨긴다. crowd와 숨겨진 행은 COCO 병합에서 보존한다. 키가 존재하지만 형식이 잘못된 `bbox`는 로드와 병합 오류다.

### 새 ID와 저장 확인

새 ID는 각 배열에서 유한한 숫자 ID만 사용해 계산한 `floor(max(0, ...)) + 1`부터 증가시킨다. 어노테이션 ID의 최댓값에는 다른 이미지, 보호 행, 이번 저장에서 삭제될 행도 포함된다. 이미지 및 카테고리 ID는 어노테이션 배열의 숫자 참조도 예약하여 고아 행이나 미해결 카테고리 참조가 새 행을 가리키지 않게 한다. 남는 이미지, 카테고리, 어노테이션의 기존 ID와 추가 필드, 최상위 메타데이터를 보존한다. 이미지 크기는 현재 이미지에서 갱신한다.

연결된 항목에 저장할 때는 새 박스와 라벨이 바뀐 박스에 필요한 카테고리만 추가한다. 연결되지 않은 대상에는 편집 가능한 박스를 새 행으로 기록하며 평소처럼 사전 정의 클래스를 추가한다. 대상의 기존 편집 가능 행을 교체하기 전 확인하고 대상의 보호 행은 그대로 둔다. 원본 canvas의 crowd 박스는 연결되지 않은 COCO 대상에 쓰지 않는다.

항목 변경 확인에는 이미지 행, 그 이미지의 어노테이션 행, 참조하는 카테고리 행이 포함된다. 객체 키 순서를 무시하고 배열 순서와 JSON 스칼라 타입을 비교하므로 `1`에서 `1.0`으로 바뀌어도 변경으로 처리한다. 이 항목이 동일하면 다른 이미지에서 생긴 변경을 최신 데이터셋에 보존하며 저장한다. 파일 교체 후 결과 항목을 다시 읽어 직렬화된 내용과 비교한 뒤 캔버스 연결을 갱신한다. 이 확인에 실패하면 같은 대상에 다시 저장하기 전에 재로드해야 한다.

### JSON 콘텐츠 판별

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
