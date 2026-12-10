# How-to: PASCAL VOC(XML) 라벨링

> **범위:** PASCAL VOC(XML) 포맷(기본 포맷)으로 라벨링하는 절차, 출력 예, 어노테이션 시각화(검수), 사전 정의 클래스를 다룬다. 포맷의 정확한 구조는 다루지 않는다([../reference/formats.md](../reference/formats.md)). 다른 포맷은 [annotate-yolo.md](annotate-yolo.md)·[annotate-createml.md](annotate-createml.md)·[annotate-coco.md](annotate-coco.md)를 본다.
> **대상:** 사용자.
> **상태:** 구현 반영 — 기준일 2026-09-16.

PASCAL VOC는 labelImg의 **기본 포맷**이다(ImageNet에서 쓰는 형식). 이미지마다 별도 `.xml`이 생긴다.

## 절차

1. 앱을 실행한다 → [install-and-build.md](install-and-build.md).
2. `File → Open Dir`(`Ctrl+u`)로 이미지 폴더를 연다. 폴더 선택 후 미저장 편집을 확인한다. 열기가 완료되면 저장 루트가 연 폴더로 설정되어 XML이 이미지 옆에 생긴다.
3. 다른 루트에 저장하려면 **폴더를 연 뒤에** `File → Change Save Dir`(`Ctrl+r`)로 지정한다. 미저장 편집이 있으면 먼저 저장할지 묻는다. Yes는 저장한 뒤 새 위치에서 현재 이미지 라벨을 다시 읽는다. No는 편집을 버리고 새 위치에서 현재 이미지를 다시 읽는다. 앱을 시작할 때는 명령줄 세 번째 인자로 준 `save_dir`가 유지된다.
4. `Create RectBox`(`w`)로 박스를 그리고 라벨을 입력한다.
5. 마우스 우드래그로 박스를 복사·이동할 수 있다.
6. `Ctrl+s`로 저장한다.

포맷이 YOLO/CreateML/COCO로 바뀌어 있다면 툴바의 포맷 버튼을 눌러 **PascalVOC**로 되돌린다(VOC→YOLO→CreateML→COCO→VOC 순환).

## 출력 예

예를 들어 `R/train/img001.jpg`는 `S/train/img001.xml`로 저장된다.

```xml
<annotation>
	<folder>images</folder>
	<filename>img001.jpg</filename>
	<path>/data/images/img001.jpg</path>
	<source><database>Unknown</database></source>
	<size><width>800</width><height>600</height><depth>3</depth></size>
	<segmented>0</segmented>
	<object>
		<name>person</name>
		<pose>Unspecified</pose>
		<truncated>0</truncated>
		<difficult>0</difficult>
		<bndbox><xmin>60</xmin><ymin>40</ymin><xmax>430</xmax><ymax>504</ymax></bndbox>
	</object>
</annotation>
```

- 좌표는 **절대 픽셀**(정수). 정규화 없음.
- 저장 시 xmin/ymin은 최소 1로 클램프되며(`libs/labelFile.py:212-216`), 박스가 이미지 경계에 닿으면 `truncated`가 자동으로 1로 기록된다(`libs/pascal_voc_io.py:93-99`).
- `difficult`는 보존된다(아래 참고).
- `verified` 플래그를 켜면 루트에 `verified="yes"`가 붙는다 → [verify-and-difficult.md](verify-and-difficult.md).

정확한 필드 규칙은 [../reference/formats.md](../reference/formats.md).

## 어노테이션 시각화(검수)

기존 라벨을 눈으로 확인하려면:
1. 라벨 `.xml`을 이미지와 **같은 폴더**, **같은 이름**으로 둔다.
2. `Open Dir`로 이미지 폴더를 연다.
3. File List에서 이미지를 고르면 박스·라벨이 표시된다.
4. `View → Display Labels`로 라벨 표시 on/off.

별도 저장 루트를 지정했다면 이미지의 상대 경로에 해당하는 기본 위치부터 확인한다. 그 위치에서 가장 최신의 읽을 수 있는 사이드카를 열며, 시각이 같으면 VOC → YOLO → CreateML JSON 순서로 고른다. 읽을 수 없는 후보가 있거나 수정 시각을 확인할 수 없어 선택이 모호하면 해당 위치의 사이드카를 열지 않고 사용자의 선택을 기다린다. 기본 위치에 대상 사이드카가 없을 때만 조건에 맞는 예전 플랫 파일을 확인한다. 저장은 기본 위치에서 이루어져 예전 플랫 XML이 그대로 남는다. 이미지 이동으로 플랫 XML의 절대 `<path>`가 달라지면 `File → Open Annotation`에서 직접 열 수 있다. [자동 탐색 및 플랫 파일 규칙](../reference/formats.md#저장-경로와-자동-탐색)

## 사전 정의 클래스

`data/predefined_classes.txt`(한 줄당 클래스명)를 편집해 라벨 입력창의 자동완성/리스트를 미리 채울 수 있다. 실행 시 두 번째 인자로 다른 클래스 파일을 줄 수도 있다:

```shell
python labelImg.py /data/images /data/my_classes.txt
```

클래스 목록은 `File → Edit Default Classes`(`Ctrl+Shift+E`)로 앱 안에서 편집·영구 저장할 수도 있다. ⚠️ 빌드된 exe에서는 `data/` 폴더가 아니라 **실행파일 옆의 `predefined_classes.txt`** 가 사용되며, 이 파일이 생성된 뒤에는 두 번째 인자가 무시된다(최초 1회 시드로만 사용) → 자세한 규칙은 [more-features.md](more-features.md#사전-정의-클래스-앱에서-편집-ctrlshifte) 참고.

관련: [annotate-yolo.md](annotate-yolo.md) · [annotate-createml.md](annotate-createml.md) · [../explanation/annotation-formats.md](../explanation/annotation-formats.md)
