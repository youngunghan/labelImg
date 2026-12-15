# How-to: YOLO(txt) 라벨링

> **범위:** YOLO(txt + classes.txt) 포맷으로 라벨링하는 절차, 출력, 주의사항, CSV 내보내기 연결을 다룬다. 포맷의 정확한 구조는 다루지 않는다([../reference/formats.md](../reference/formats.md)). CSV 변환 상세는 [export-to-csv.md](export-to-csv.md)를 본다.
> **대상:** 사용자.
> **상태:** 구현 반영 — 기준일 2026-09-16.

YOLO 포맷은 이미지마다 `.txt`를 만들고 라벨 TXT 옆에 그 인덱스를 정의하는 `classes.txt`를 둔다. 좌표는 이미지 크기를 기준으로 정규화한다.

## 절차

1. **먼저** 학습에 쓸 클래스 목록을 정의한다(한 줄당 하나). 앱 실행 후 **File → Edit Default Classes**(`Ctrl+Shift+E`)로 편집하는 것을 권장하며, 저장 시 영속 클래스 파일에 즉시 기록된다. 이 파일은 소스 실행(`python labelImg.py`) 시 `data/predefined_classes.txt`, **빌드된 exe 실행 시에는 exe 옆의 `predefined_classes.txt`**다(첫 실행 때 번들 기본값이 한 번 복사될 뿐, 이후에는 저장소의 `data/predefined_classes.txt`를 고쳐도 exe에 반영되지 않는다).
2. 앱을 실행한다.
3. 툴바의 **Save 버튼 바로 아래 포맷 버튼**을 눌러(또는 `Ctrl+Y`) `PascalVOC`에서 **YOLO**로 바꾼다(VOC→YOLO→CreateML→COCO→VOC 순환).
4. 한 장은 `Open`, 데이터셋 전체는 `Open Dir`로 연다. 라벨을 별도 폴더에 둘 때는 `Change Save Dir`(`Ctrl+r`)를 연 뒤 지정한다. 이미지를 선택해 박스를 그린다.
5. 이미지마다 작업을 마치면 `Ctrl+s`로 저장한다.

## 출력

이미지가 `R/train/img001.png`라면 라벨은 `S/train/img001.txt`에, 조회용 사전은 `S/train/classes.txt`에 생긴다. 기본값 `S = R`이면 이미지 옆에 저장된다. 데이터셋을 루트에서 열었다면 `S/classes.txt`가 폴더 간 ID 할당을 공유한다.

`img001.txt` — 한 줄당 박스 하나:
```
0 0.306250 0.453333 0.462500 0.773333
```
형식은 `class_index x_center y_center width height`이고 모두 **0~1 정규화**(이미지 크기 기준).

`classes.txt` — 클래스 인덱스 정의(**첫 줄이 인덱스 0**, 이후 줄 순서대로 1, 2, …):
```
person
car
```

이미지의 라벨을 읽을 때는 그 TXT 옆의 `classes.txt`를 사용한다. Edit Default Classes로 목록 순서를 바꿔도 기존 ID는 유지되고 새 이름만 사전 끝에 추가된다. 읽은 순서가 그대로인 사전은 원본 바이트를 보존한다.

## 주의사항 (중요)

- **저장 거부**: 비어 있거나 읽을 수 없는 사전, 기존 사전 간 순서 충돌, 읽기 형식으로 되돌릴 수 없는 새 이름이 발견되면 쓰기 전에 중단한다. 사전이 없는 곳의 기존 TXT에 공백 이외의 내용이 있거나 읽기 또는 UTF-8 디코딩에 실패해도 중단한다. 비어 있거나 공백뿐인 TXT가 있어도 사전을 만들 수 있다. 루트 사전 없이 `notes.png`와 stem을 공유하는 루트 플랫 문서도 검사 대상이다. [사전 초기화와 저장 경로 규칙](../reference/formats.md#2-yolo-txt--classestxt)
- 하위 폴더를 직접 열고 대응하는 저장 하위 폴더를 선택하면 같은 인접 사전을 사용한다. 이후 루트에서 저장하면 호환 확장을 채택한다. 순서가 충돌하면 수동으로 조정해야 한다. 한 저장 트리에서 YOLO를 쓰는 세션은 하나만 둔다.
- 이전 플랫 라벨이 로드돼도 새 저장은 기본 경로를 사용한다. 플랫 파일은 그대로 남으므로 학습 입력에 이전 라벨이 섞일 수 있다.
- **YOLO 저장 시 `difficult` 플래그는 폐기된다.** 다시 읽으면 모든 박스가 `difficult=False`가 된다.
- (2026-07-08) `classes.txt`와 라벨 txt는 읽을 때 `utf-8-sig`를 사용해 BOM을 제거하고, 저장할 때 UTF-8을 쓴다. 비ASCII(한국어 등) 클래스명을 읽고 쓸 수 있다(`libs/yolo_io.py:293-294,313-315`).
- `classes.txt`가 없는 폴더의 txt는 UTF-8로 읽을 수 있는 빈 파일이나 공백뿐인 파일이면 박스 0개로 열리고, 그 외에는 에러 대화상자와 함께 이미지가 라벨 없이 표시된다(크래시하지 않음). 불량 행은 건너뛰고 상태바에 `Skipped N malformed rows and recovered M boxes.`로 알린다. NaN, 무한 중심 좌표, 음의 무한 너비·높이는 건너뛰지만 유한한 중심 좌표와 양의 무한 너비·높이는 경계에 맞게 잘려 박스로 유지된다(포크 견고화, `libs/yolo_io.py:262-348`, `labelImg.py:3581-3614`).

정확한 좌표 변환식·역변환은 [../reference/formats.md](../reference/formats.md#2-yolo-txt--classestxt).

## CSV로 내보내기

YOLO txt 묶음을 Google Cloud AutoML CSV로 바꾸려면 [export-to-csv.md](export-to-csv.md).

관련: [annotate-pascal-voc.md](annotate-pascal-voc.md) · [../explanation/annotation-formats.md](../explanation/annotation-formats.md)
