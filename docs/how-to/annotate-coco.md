# How-to: COCO(JSON) 라벨링

> **범위:** COCO(JSON) 포맷으로 라벨링하는 절차 — 이미지별 사이드카가 아니라 데이터셋 json 하나를 쓰는 방식, 저장 시 read-modify-write 병합, 출력 형식, `.json` 확장자 충돌(COCO vs CreateML), 알려진 한계를 다룬다. 포맷의 정확한 구조는 다루지 않는다([../reference/formats.md](../reference/formats.md)).
> **대상:** 사용자.
> **상태:** 구현 반영 — 기준일 2026-07-20.

COCO는 이 포크가 지원하는 4번째 포맷이며, 나머지 셋(PascalVOC/YOLO/CreateML)과 근본적으로 다르다.
**COCO는 이미지별 사이드카가 아니라 데이터셋 전체를 담는 파일 하나**다 — `images[]`/`annotations[]`/`categories[]`가
여러 이미지를 한 json에 함께 담는다. 그래서 이 앱도 COCO만은 "이미지 stem에서 유도한 파일"이 아니라
**고정된 데이터셋 json 하나**로 취급한다(`libs/coco_io.py:36-41`, `labelImg.py:1560, 2238-2255`).

## 절차

1. 앱을 실행한다.
2. 툴바 포맷 버튼(`Ctrl+Y`)을 세 번 눌러 **COCO**로 바꾼다(PascalVOC→YOLO→CreateML→**COCO**→PascalVOC 순환,
   `labelImg.py:2147-2158`).
3. `Open`/`Open Dir`로 이미지를 열고 박스를 그린다.
4. `Ctrl+S`로 저장한다.

> **Phase 5/6 확장:** COCO 포맷에서는 사각형(`w`)뿐 아니라 **폴리곤(`Ctrl+P`)**·**키포인트(`Ctrl+K`)**·**MobileSAM Smart Segment(`Ctrl+M`)** 로 생성한 폴리곤도 네이티브 `segmentation`/`keypoints` 필드로 저장·재로드할 수 있다(`labelImg.py:3023-3045`). 비-COCO 포맷(VOC·YOLO·CreateML)은 미수락(`provisional`) 제안을 제외한 뒤(`labelImg.py:3102`) 확정된 폴리곤/키포인트가 있으면 저장을 오류로 거부한다(`labelImg.py:3108-3112`).

## 데이터셋 json은 어디에 쓰이나

- **기본 대상**: `<저장 폴더>/annotations.json` — `Change Save Dir`로 지정한 저장 폴더(없으면 이미지가 있는
  폴더) 밑의 `annotations.json`(`COCO_DEFAULT_DATASET_NAME`, `libs/coco_io.py:42`)이다
  (`coco_dataset_target`, `labelImg.py:2238-2255`).
- **File → Import COCO...** / **File → Export COCO...**(`labelImg.py:1719-1722`, 단축키 없음)로 다른 json을
  명시적으로 고를 수 있다. 한 번 고르면 그 파일이 이후 저장·자동저장의 대상으로 세션 내내 고정된다
  (`self.coco_dataset_path`, `labelImg.py:1560, 6331-6340, 6360-6369`).
  - **Import COCO...**에서 현재 이미지의 항목을 불러온다. 이미지 항목이 없으면 상태바에 `No annotations for ...`를 표시하고, 현재 캔버스를 유지한 채 가져온 파일을 COCO 저장 대상으로 지정한다.
  - **Export COCO...**: 저장 대상 json을 고른 뒤(없는 파일이면 새로 만들어짐) **즉시 현재 이미지를 그 파일에
    병합 저장**한다.

각 이미지 행은 데이터셋 JSON 폴더 기준 상대 경로로 묶인다. 같은 basename 행이 모호하거나 저장 이름이
충돌하면 저장을 거부하고 해당 행을 메시지에 표시한다. 로드는 이미지 ID로 현재 이미지의 어노테이션을
찾는다. bare filename인 기존 행은 첫 저장 때 상대 경로로 이전한다. 연결을 확정할 수 없거나 새 이름이
다른 이미지에 붙으면 저장하지 않는다. 파일 동일성은 실경로를 비교한다. 파일 통계만 같고 실경로가 다르면
미확정으로 보고 저장을 거부한다.

## 기존 항목을 편집하고 저장하기

자동 로드나 **Import COCO...**로 읽은 이미지 항목에 저장하면 기존 박스의 ID와 순서를 유지한다. 편집하지 않은 박스는 원본 좌표와 모든 필드를 보존한다. 라벨만 바꾸면 카테고리 ID만 갱신한다. 편집 가능한 박스를 지우면 해당 레코드가 삭제되고, 복제하거나 새로 그린 박스에는 새 ID가 부여된다.

박스가 움직이거나 크기가 바뀌는 드래그는 저장되는 정수 좌표가 같아도 편집으로 처리한다. 이때 `bbox`와 `area`를 다시 계산하고 `iscrowd`를 `0`으로 기록하며 `segmentation`, `keypoints`, `num_keypoints`, `score`를 제거한다. 저장이 확인되면 세그멘테이션 또는 키포인트 데이터가 제거된 박스 수를 상태바에 표시한다. 라벨만 바꾼 경우에는 기하 정보와 다른 비기하 필드를 그대로 둔다.

위치와 카테고리 이름을 표시할 수 있는 crowd 박스는 점선으로 표시된다. 목록에서 표시 여부를 바꿀 수 있으며 이동, 크기 조절, 라벨 변경, 복제와 삭제는 잠겨 있다. `bbox`가 없거나 표시할 좌표를 계산할 수 없는 행, 카테고리를 찾을 수 없는 행, 카테고리 이름이 없거나 비어 있거나 문자열이 아닌 행은 숨기고 데이터셋에 보존한다. 숨긴 행 수는 상태바에서 확인할 수 있다. VOC, YOLO 또는 CreateML로 포맷을 바꿔 저장하면 crowd 도형은 일반 박스로 기록된다.

## 다른 대상에 저장하기

**Export COCO...**, **Save As**, **Change Save Dir** 등으로 원본과 다른 이미지 항목에 저장하면 편집 가능한 박스를 대상 데이터셋의 새 ID로 기록한다. 대상에 기존 이미지 항목이 있으면 확인 후 편집 가능한 행을 교체하고 보호 행을 보존한다. 원본의 표시된 crowd 박스는 이 저장에서 제외된다. 저장이 확인된 뒤 목록과 캔버스에서 제외된 박스를 제거하고, 상태바에 그 수와 출발·대상 경로를 표시한다.

이미지를 불러온 뒤 같은 데이터셋에서 해당 항목이 바뀌거나 사라지면 덮어쓰기를 중단한다. **Export COCO...**로 새 파일에 저장하거나 이미지를 다시 열어 편집을 버릴 수 있다. 파일 교체 후 저장 결과를 확인할 수 없다는 안내가 나오면 그 대상에 다시 저장하기 전에 이미지를 다시 연다. **Auto Save**는 같은 규칙으로 저장하며 확인 또는 재로드가 필요하면 이미지 이동을 멈춘다.

## 출력 형식

`annotations.json`(요지):

```json
{
  "images": [
    { "id": 1, "file_name": "train/0001.jpg", "width": 640, "height": 480 }
  ],
  "annotations": [
    { "id": 1, "image_id": 1, "category_id": 1, "bbox": [120, 80, 200, 150], "area": 30000, "iscrowd": 0 }
  ],
  "categories": [
    { "id": 1, "name": "person", "supercategory": "" }
  ]
}
```

- 새 박스와 위치·크기를 편집한 박스는 좌상단 기준 `[x, y, width, height]`의 `bbox`, `width * height`의 `area`, `iscrowd: 0`으로 저장된다.
- `file_name`은 파일 basename이 아니라 **데이터셋 json이 있는 폴더 기준 상대경로**다
  (`dataset_relative_name`, `libs/coco_io.py:63-94`). `Open Dir`는 하위 폴더까지 재귀로 스캔하므로
  (`os.walk`), `train/0001.jpg`와 `val/0001.jpg`처럼 같은 basename을 가진 두 이미지가 서로 다른 항목으로
  구분되게 하기 위한 설계다. 이미지 경로와 데이터셋 json이 같은 드라이브의 절대경로가 아니면(둘 중 하나가
  상대경로거나 Windows에서 드라이브가 다르면) basename으로 대체된다.
- 파일은 UTF-8, 2칸 들여쓰기, 운영체제의 줄바꿈으로 저장된다.

## `.json` 확장자 충돌 (COCO vs CreateML)

사이드카나 Open Annotation에서 `.json`을 열면 파일 내용을 확인해 COCO와 CreateML 리더 중 하나를 선택한다. Import COCO는 선택한 파일을 COCO로 검증하고, 성공한 뒤 포맷과 저장 대상을 갱신한다.

- 최상위가 `images`/`annotations`/`categories` 중 하나라도 가진 **dict**면 → COCO (`is_coco_dict`,
  `libs/coco_io.py:115-124`)
- 최상위가 **list**면 → CreateML

이미지를 열 때는 기본 위치, 소유권이 확인된 플랫 위치 순으로 사이드카를 확인한다. 각 위치에서는 가장 최신의 읽을 수 있는 사이드카를 연다. 시각이 같으면 VOC → YOLO → CreateML JSON 순서로 고른다. 읽을 수 없는 후보가 있거나 수정 시각을 확인할 수 없어 선택이 모호하면 해당 위치의 사이드카를 열지 않고 사용자의 선택을 기다린다. COCO로 판별된 JSON은 수정 시각 비교에서 제외한다.
사이드카가 선택되지 않으면 COCO 데이터셋을 확인한다(`_annotation_source`, `labelImg.py:3494-3522`).
[저장 경로와 자동 탐색](../reference/formats.md#저장-경로와-자동-탐색)
저장 대상으로 따로 지정하지 않은 기본 `annotations.json`이 다른 용도의 파일이면 조용히 건너뛰므로 COCO로 전환되지 않는다. COCO 구조의 기본 파일이 검증에 실패하면 오류를 표시하고 해당 파일에 덮어쓰기를 막으며 기존 포맷을 유지한다. 유효한 COCO 데이터셋에 현재 이미지 항목이 있으면 자동 로드 시 COCO로 전환한다. 섹션이 생략되면 빈 목록으로 처리한다. 목록이 아닌 섹션이나 형식이 잘못된 `bbox`는 로드와 병합 모두에서 오류로 처리한다.

## 한계 (정직하게 밝힘)

네트워크 경로는 데이터셋과 같은 공유 또는 원격 드라이브에 있는 경우에만 탐색한다. POSIX 네트워크
마운트는 감지하지 못한다. DFS referral/reparse point는 같은 공유 경로를 다른 위치로 보낼 수 있다.
CIFS `noserverino`, 같은 export의 별도 마운트(`st_dev` 다름), 겹치는 Samba 공유, overlayfs copy-up은
같은 파일이어도 다르게 취급될 수 있다. symlink된 데이터셋 폴더는 경로 관계 판정에 영향을 준다.
Windows per-directory case-sensitive 폴더에서 writer round trip은 대소문자 구분을 완전히 보장하지 않는다.

한 대의 Windows 시스템에서 측정한 비용은 일반 100,000행 데이터셋에서 이전 구현의 약 2.1배였다.
같은 이름에 `..` 경로 요소가 있는 2,000행 입력은 약 538ms, 같은 이름 2,000행은 약 158ms였다.
WSL에서 측정한 값은 각각 약 1.35배, 58ms, 10ms였다. 이는 해당 장비의 측정값이며 성능 보장은 아니다.

- `difficult`와 `verified` 플래그는 COCO에 저장되지 않는다. `difficult`는 저장 때 조용히 빠진다. **Verify**(Space)는 켜거나 끌 때마다 “Verified — note: COCO stores no verified/difficult flag…” 상태 메시지를 표시한다. 해제 동작에도 문구는 같다.
- **이미지 분류(Good/Bad, `g`/`b`)로 이미지를 옮기면 COCO 데이터셋의 항목은 그대로 남는다.** COCO는
  이미지별 사이드카가 없어서(다른 이미지들의 항목까지 들어있는 공용 파일이라) 함께 옮길 파일이 없다.
  분류 후 상태바에 "COCO dataset entry left in place; boxes were not moved" 라고 명시적으로 알린다
  (`labelImg.py:5313-5314`). 즉 이미지를 옮긴 뒤에는 데이터셋 json에 더 이상 존재하지 않는 경로를 가리키는
  고아 항목이 남으므로, 필요하면 수동으로 정리해야 한다. 같은 이유로 이미지 파일을 앱 밖에서 직접
  옮기거나 이름을 바꿔도 데이터셋 항목은 따라가지 않는다 — 새 경로는 새 항목으로 다시 저장해야 한다.
- COCO 저장에는 YOLO처럼 **"default class"(single-class) 기능이 참조되지 않는다**(다른 포맷과 동일한
  `shapes` 리스트를 그대로 넘길 뿐, single-class 로직은 캔버스 쪽 관심사).

관련: [annotate-yolo.md](annotate-yolo.md) · [annotate-createml.md](annotate-createml.md) ·
[../explanation/ml-assist-architecture.md](../explanation/ml-assist-architecture.md#7-coco-저장-경로가-다르다--데이터셋-레인)
