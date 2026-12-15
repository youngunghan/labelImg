# How-to: CreateML(JSON) 라벨링

> **범위:** CreateML(JSON) 포맷으로 라벨링하는 절차와 출력, 주의사항을 다룬다. 포맷의 정확한 구조는 다루지 않는다([../reference/formats.md](../reference/formats.md)). 다른 포맷은 [annotate-pascal-voc.md](annotate-pascal-voc.md)·[annotate-yolo.md](annotate-yolo.md)·[annotate-coco.md](annotate-coco.md)를 본다.
> **대상:** 사용자.
> **상태:** 구현 반영 — 기준일 2026-09-16.

CreateML 포맷은 Apple CreateML 객체 검출 학습용이다. JSON 최상위가 **이미지 객체들의 리스트**라는 점이 특징이다.

> **기본 저장 단위**는 이미지당 JSON 한 개다. `R/train/img001.jpg`를 `Ctrl+S`로 저장하면 `S/train/img001.json`이 생긴다(`save_file`, `labelImg.py:2784-2800`). 같은 출력 파일을 명시적으로 재사용하면 `CreateMLWriter`가 여러 이미지 항목을 누적할 수 있다.

## 절차

1. 앱을 실행한다.
2. 툴바 포맷 버튼을 눌러 **CreateML**로 바꾼다(VOC→YOLO→CreateML→COCO→VOC 순환).
3. `Open`/`Open Dir`로 이미지를 열고 박스를 그린다.
4. `Ctrl+s`로 저장한다. 기본값에서는 이미지 옆에 쓰고, `Change Save Dir`로 별도 루트를 지정한 경우에는 해당 루트 아래 같은 상대 경로에 쓴다.

## 출력

기본 저장 결과 — `img001.json`(이미지 1개짜리 리스트):

```json
[
  {
    "image": "img001.jpg",
    "verified": false,
    "annotations": [
      { "label": "face", "coordinates": { "x": 297.5, "y": 307.5, "width": 105, "height": 115 } }
    ]
  }
]
```

- `coordinates.x`/`y`는 박스 **중심**(절대 픽셀), `width`/`height`는 크기.
- 같은 출력 파일을 재사용하면 리스트에 여러 이미지가 쌓이고, 같은 `image`는 항목이 **통째로 교체**된다(기존 annotations는 사라짐, 병합 아님). 기본 `Ctrl+S`는 이미지별 파일이라 보통 1개 항목만 들어간다.
- 파일은 `indent` 없이 한 줄로 직렬화된다(사람이 읽기엔 불편).

## 주의사항

- CreateML은 difficult를 저장하지 않으며, 읽을 때 모든 박스의 difficult는 `False`다.
- Reader는 JSON 안에서 `"image"`가 현재 이미지 **basename과 일치하는 항목**의 `verified`를 읽는다(`output_list[0]`이 아니다) — 다중 이미지 JSON에서도 해당 이미지의 verified 플래그를 정확히 찾는다(`libs/create_ml_io.py:139-146`).
- Reader는 JSON 안에서 `image` 값이 현재 이미지 **basename과 정확히 일치**하는 항목만 로드한다(`libs/create_ml_io.py:144`). 이미지 파일명을 바꾸면 기존 JSON의 박스가 로드되지 않는다.
- `CreateMLWriter`는 `verified=False`로 시작하지만 저장 경로(`LabelFile.save_create_ml_format`)가 `writer.verified = self.verified`로 덮어쓰므로 verify 상태는 보존된다.

자동 로드는 기본 위치에서 가장 최신의 읽을 수 있는 사이드카를 연다. 시각이 같으면 VOC → YOLO → CreateML JSON 순서로 고른다. 읽을 수 없는 후보가 있거나 수정 시각을 확인할 수 없어 선택이 모호하면 해당 위치의 사이드카를 열지 않고 사용자의 선택을 기다린다. 기본 위치에 대상 사이드카가 없으면 스캔 목록에서 stem의 소유자가 유일할 때 플랫 CreateML JSON을 열 수 있다. 새로 저장해도 이전 플랫 JSON은 그대로 남는다. [탐색 규칙](../reference/formats.md#저장-경로와-자동-탐색)

정확한 구조·좌표식은 [../reference/formats.md](../reference/formats.md#3-createml-json).

관련: [annotate-pascal-voc.md](annotate-pascal-voc.md) · [annotate-yolo.md](annotate-yolo.md) · [../explanation/annotation-formats.md](../explanation/annotation-formats.md)
