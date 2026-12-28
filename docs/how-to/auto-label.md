# How-to: AI 자동 라벨링 (Auto-label)

> **범위:** AI 자동 라벨링(Auto-label) 사용법 — 설치(AI extra), 모델을 앱에 포함하지 않는 이유, 사용자 `.onnx` 모델 연결, 지원하는 모델 출력 형식, 미설정 시 AI 메뉴 상태, 제안 수락/거절 흐름을 다룬다. 내부 설계 근거는 다루지 않는다([../explanation/ml-assist-architecture.md](../explanation/ml-assist-architecture.md)).
> **대상:** 사용자.
> **상태:** 구현 반영 — 기준일 2026-07-21.

모델이 이미지를 보고 박스를 **제안**하면, 사람이 확인하고 받아들이거나 버리는 기능이다. 라벨링 자체를
대신하지는 않는다 — 제안은 받아들이기 전까지 절대 저장되지 않는다.

## 설치

기본 설치(`pyqt5`+`lxml`)에서는 **Model Settings 외의 AI 액션이 비활성화되어 있다** — 백엔드가
아무것도 설정되지 않았기 때문이다. 아래 [기본 상태](#기본-상태-미설정-시-모델-관련-ai-액션은-비활성화된다)를
먼저 읽을 것. **실제 모델**로 추론하려면 ONNX 런타임이 필요하다. 이 저장소는 PyPI에 배포되어 있지
않으므로, 이 저장소 루트에서 로컬 소스로 설치한다:

```shell
pip install -e ".[ai]"
```

(`pip install labelImg[ai]`는 이 포크와 무관한 업스트림 패키지를 PyPI에서 받아오므로 쓰지 말 것 —
그 패키지에는 이 문서가 설명하는 AI 코드가 전혀 없다.)

이 extra는 `onnxruntime>=1.15`와 `numpy`를 설치한다(`setup.py:27-29`). 기본 설치에는 포함되지 않는다 —
`labelImg`는 이 extra 없이도 순수 라벨링 도구로 완전히 동작한다.

**GitHub Release의 Windows exe를 쓰는 경우**는 이 단계가 필요 없다 — `labelImg.spec`이 빌드 시점에
onnxruntime + numpy를 이미 exe 안에 번들해 두었다(자세한 내용은
[`docs/how-to/install-and-build.md`](install-and-build.md#onnxruntime-onnx-런타임-번들)). 다만 그 exe에도
모델 가중치는 들어있지 않으므로, 아래 "모델은 앱에 포함돼 있지 않다" 절과 "내 `.onnx` 모델을 앱에
연결하기" 절은 exe 사용자에게도 그대로 적용된다.

## 모델은 앱에 포함돼 있지 않다 (그리고 왜)

**이 저장소는 모델 가중치를 배포하지 않는다.** 가장 흔한 기본값일 Ultralytics YOLOv5/v8 사전학습
가중치는 **AGPL-3.0**이고, 이 앱은 **MIT**다. AGPL 가중치를 MIT 앱에 번들하거나 그것에 의존하게 만들면
MIT 사용자가 기대하지 않는 라이선스 의무가 딸려온다. 그래서 labelImg는 **백엔드(코드, MIT)만** 제공하고
**가중치는 사용자가 직접 준비**한다. 자세한 라이선스 설명·permissive 대안(Apache-2.0 YOLOX 등)·Ultralytics
내보내기 방법은 [`data/models/README.md`](../../data/models/README.md)를 참고할 것.

## 내 `.onnx` 모델을 앱에 연결하기

**AI 메뉴 > Model Settings...** 에서 앱을 껐다 켤 필요 없이 바로 설정한다. 다이얼로그는
(`libs/assist/settings_dialog.py`의 `ModelSettingsDialog`, `AssistController.open_model_settings_dialog`가
연다) 기본적으로 두 항목(Backend, Model path)을 입력받으며, `MobileSAM (ONNX)` 선택 시 선택 항목인 Decoder path가 추가로 표시된다:

- **Backend**: `Disabled`(AI 끄기), `YOLO (ONNX)`, 또는 `MobileSAM (ONNX)`. `stub`(가짜 검출기, 테스트 전용)은 **의도적으로
  선택지에 없다** — 골라도 다음 실행에서 미설정으로 취급되는 값이라 UI로 노출하면 사용자가 고른 게
  조용히 무효화되는 모순이 생긴다(`_LEGACY_IMPLICIT_DEFAULT_BACKEND`, 아래
  [§기본 상태](#기본-상태-미설정-시-모델-관련-ai-액션은-비활성화된다)의 `StubBackend` 설명 참고).
- **Model path (.onnx)**: 직접 입력하거나 **Browse...** 버튼(`QFileDialog.getOpenFileName`, `*.onnx`로
  필터링)으로 고른다. `MobileSAM (ONNX)` 선택 시에는 **인코더** `.onnx` 경로를 지정한다.
- **Decoder path (.onnx)** (`MobileSAM (ONNX)` 선택 시 표시, 선택 사항): 비워 두면 인코더 옆의
  `<base>_decoder.onnx` 또는 유일한 `*decoder*.onnx`를 자동 탐색한다(`_discover_decoder_path`,
  `libs/inference/mobile_sam.py:84-125`).
  이 앱에는 모델 가중치가 들어있지 않다는 안내와
  [`data/models/README.md`](../../data/models/README.md) 링크가 다이얼로그 안에 함께 있다.

**OK**를 누르면 즉시 검증하고 — 경로가 비었거나 없거나 `.onnx`가 아니거나, onnxruntime이 이 설치에
없거나(다른 안내), 파일은 있지만 로드에 실패하거나(손상/미지원 형식) — 문제가 있으면 그 원인에 맞는
메시지를 보여주고 아무것도 적용/저장하지 않는다. 성공하면:

1. **그 자리에서 설정을 저장**한다(`AssistController.apply_model_settings`가 `settings.save()`를
   즉시 호출 — `closeEvent`가 나중에 저장해 줄 거라고 미루지 않는다. 즉 앱이 중간에 죽어도 방금 고른
   설정은 이미 디스크에 있다).
2. **백엔드를 그 자리에서 재구성**하고 `refresh_actions()`를 호출한다 — **재시작 없이** AI 액션(Auto-label
   Image 등)이 바로 활성화된다. `edit_classify_categories`가 분류 액션을 재빌드하는 것과 같은 방식이다.
3. 상태 표시줄에 결과를 알린다.

**Disabled**을 고르면 저장된 `model/backend` 키만 지우고 AI 액션을 다시 비활성화한다 — **모델
경로(`model/path`, 메모리상 `self.model_path`도 함께)는 그대로 남긴다.** 백엔드 이름 없이는 경로
혼자 아무것도 하지 못하므로(`AssistController.__init__`이 백엔드가 없으면 항상 `is_available()`을
False로 두고, `_build_backend`도 백엔드 이름이 없으면 아무것도 만들지 않는다) 남겨두는 것 자체는
무해하며, 대신 다음에 다시 켤 때 `.onnx` 파일을 또 찾아 지정할 필요 없이 백엔드만 다시 고르면 된다.
**Score Folder로 배치 채점이 도는 중에 Disabled를 골라도 안전하다** — `apply_model_settings`가
백엔드를 떨구기 전에 실행 중인 배치를 먼저 취소하고(`AssistController.apply_model_settings`,
`libs/assist/controller.py:427-459, 470-608`), 설령 그 취소가 다른 이유로 스킵되더라도 Score Folder
액션(배치를 멈출 유일한 컨트롤)은 백엔드 가용성과 무관하게 배치가 도는 동안 계속 눌린다
(`refresh_actions`, `:805-887`) — 그래서 스캔 도중 AI를 꺼도 취소 버튼이 회색으로 죽어버리는 일이
없다.

**모델을 교체(다른 `.onnx`로 다시 적용)해도 이전 모델의 흔적이 남지 않는다**: 화면에 떠 있던 제안
박스와 그 아래 추적 상태(`_dismissed` 등)는 교체 즉시 전부 지워지고(`AssistController.set_backend`,
`:427-459`), 교체 전에 이미 날아간 대화형(Ctrl+I) 요청이 교체 후에야 응답하면 조용히 버려진다 —
같은 이미지를 보고 있어도 이전 모델의 결과가 새 모델의 결과인 것처럼 Accept All로 커밋되는 일은
없다.
모델을 교체하거나 AI를 끄면 진행 중인 채점이 취소되고 이전 불확실성 점수와 순위가 지워지며, 불확실성순으로 정렬 중인 목록은 원래 순서로 돌아간다.

이 다이얼로그가 하는 일은 전부 `AssistController.apply_model_settings(backend_name, model_path)`라는
메서드 하나에 있다. 설정 pkl을 직접 바꾸는 스크립트도 쓸 수 있지만, 앱이 열린 동안 수정하면 종료 시
앱 메모리의 `model/path`와 `model/confThreshold` 값으로 덮어쓸 수 있다. 직접 수정은 앱을 닫은 상태에서 한다.

```python
from libs.settings import Settings
from libs.constants import SETTING_MODEL_BACKEND, SETTING_MODEL_PATH

settings = Settings()
settings.load()
settings[SETTING_MODEL_BACKEND] = 'yolo_onnx'
settings[SETTING_MODEL_PATH] = '/path/to/your/model.onnx'
settings.save()
```

키는 `model/backend` / `model/path` / `model/decoder_path` / `model/confThreshold`(`libs/constants.py:25-28`)다. 이후 앱을
실행하면 `AssistController`가 시작할 때 이 설정을 읽어 백엔드를 구성한다
(`AssistController.__init__`, `libs/assist/controller.py:185-359`). 신뢰도 임계값은 메뉴의 슬라이더로도
바로 조절되고, 앱 종료 시 그 값이 같은 설정에 다시 저장된다(`labelImg.py:3741`).

### 지원하는 모델 출력 형식

`yolo_onnx` 백엔드(`libs/inference/yolo_onnx.py`)는 Ultralytics의 두 내보내기 레이아웃을 **자동 판별**한다:

| 레이아웃 | 출력 shape | 내용 |
|---|---|---|
| YOLOv8 | `(1, 4+nc, N)` | `cx, cy, w, h` + 클래스별 점수(objectness 없음) |
| YOLOv5 | `(1, N, 5+nc)` | `cx, cy, w, h, objectness` + 클래스별 점수 |

두 레이아웃 중 어느 쪽으로도 애매하게 해석될 수 있는 출력 shape(예: 정사각형)를 만나면, 백엔드는
**추측하지 않고 에러를 던진다** — 잘못된 추측은 그럴듯해 보이는 틀린 박스를 조용히 만들어내기 때문이다.
앱은 출력 레이아웃을 자동 판별하며 설정 UI에서 `layout`, 입력 크기, 클래스 이름을 덮어쓸 수 없다.
이 값들은 `build_backend`/`YoloOnnxBackend`를 직접 호출하는 코드에서만 지정할 수 있다.
앱은 ONNX 메타데이터의 `names`가 없으면 모델 파일 옆 `classes.txt`를 줄 위치대로 읽는다.
BOM은 허용되고 내부 빈 줄은 클래스 ID 위치로 남으며 이름의 공백은 보존된다. 빈 슬롯의 검출은
건너뛰며 상태바에 `N skipped: blank class name`이 표시된다. 파일에 비공백 이름이 없으면
`class_N` 이름을 사용한다(`libs/inference/yolo_onnx.py:665-666, 897-899, 932-948`).

`[ai]` extra(`pip install -e ".[ai]"`)가 설치돼 있지 않으면(또는 `model_path`가 없거나 파일이
깨졌으면) `yolo_onnx` 백엔드는 그냥 구성에 실패하고 **AI 액션이 비활성화**된다 — 크래시하지 않는다(아래 참고).

## 기본 상태: 미설정 시 모델 관련 AI 액션은 비활성화된다

여기가 놓치기 쉬운 부분이다(과거에는 반대로 놓치기 쉬웠다 — 아래 참고). 백엔드를 한 번도 설정하지 않은
**기본 상태**에서 `AssistController`는 **어떤 백엔드도 자동으로 띄우지 않는다**:
`libs/inference/registry.py`의 `DEFAULT_BACKEND`는 `'stub'`가 아니라 **`None`**이고
(`registry.py:39`), 설정 파일에 `model/backend`가 없으면 `build_backend()`는 그냥 `None`을 반환한다
(`registry.py:151-218`). 즉:

- 기본 설치 상태(`pyqt5`+`lxml`만, `[ai]` extras도 설정도 없음)에서는 `Ctrl+I`를 눌러도 아무 일도
  일어나지 않는다 — Model Settings 외의 AI 액션은 처음부터 비활성화되어 있고, 액션 툴팁에 "No model backend
  configured" 안내가 뜬다(`NO_BACKEND_CONFIGURED_HINT`, `libs/assist/controller.py:95-98`,
  `_unavailable_hint`/`refresh_actions`, `libs/assist/controller.py:657-668, 805-887`).
- **AI 액션을 사용하려면** [위 절차](#내-onnx-모델을-앱에-연결하기)대로 **AI 메뉴 > Model Settings...**에서
  `YOLO (ONNX)`를 고르고 `.onnx` 파일 경로를 지정한다 — `pip install -e ".[ai]"`(onnxruntime+numpy,
  이 저장소 루트에서 실행)도 함께 필요하다. 둘 중 하나라도 빠지면(익스트라 미설치, 경로 미설정, 파일 손상 등)
  다이얼로그가 그 자리에서 원인이 다른 에러 메시지를 보여주고 아무것도 적용하지 않으며, 이미 AI가 켜져
  있었다면 그 상태 그대로 남는다 — `AssistController.apply_model_settings`가 실패를 반영하기 전에는 아무것도
  바꾸지 않기 때문이다. 다이얼로그를 거치지 않고 설정 파일을 직접 건드린 경우에는 `build_backend()`가
  예외 대신 `None`을 돌려주고, AI 액션은 계속 비활성 상태로 남으며 툴팁에 다른 안내
  (`BACKEND_UNAVAILABLE_HINT`, `libs/assist/controller.py:99-102`)가 뜬다.
- `libs/inference/stub.py`의 `StubBackend`(numpy/onnxruntime 없이 동작하는 결정론적 가짜 검출기,
  `predict`, `libs/inference/stub.py:146-180`)는 여전히 코드베이스에 있고 테스트 스위트를 구동하지만,
  더 이상 아무것도 설정하지 않았을 때 자동으로 선택되지 않는다. `'stub'`을 설정 파일에 써도
  레거시 값으로 간주해 무시한다. 코드 안에서 `AssistController.set_backend`를 호출할 때만 선택할 수 있다.

## 사용 흐름

1. **AI 메뉴**(`&AI`, `labelImg.py:1950, 1976`)에서 **Confidence Threshold** 슬라이더(`libs/assist/controller.py:755-787`)로 원하는 신뢰도
   임계값을 미리 맞춰도 되고, 나중에 결과를 보면서 조절해도 된다(0~100%, 기본 50%).
2. **`Ctrl+I`** (`Auto-label Image`) — 현재 이미지에 모델을 돌려 박스를 **제안**으로 올린다
   (`SHORTCUT_AUTO_LABEL`, `libs/assist/controller.py:66`). 이미지가 열려 있고 백엔드가 사용 가능할 때만
   활성화된다. 다시 누르면 이전 라운드의 제안을 지우고 새로 돌린다(`auto_label_image`,
   `libs/assist/controller.py:928-956`).
   더 최근의 Auto-label 요청이 들어오거나 모델이 바뀌면 이미지에 관계없이 이전 대화형 요청의 결과와 실패를 무시한다. 새 제안을 표시하기 전에 캔버스에 남은 제안도 지운다.
   사용자가 라벨 입력 중이거나 캔버스에서 박스를 그리는 동안 도착한 결과는 대기한다. 편집된 제안은 저장 가능한 일반 박스로 승격된다. 박스를 끌어 원래 위치로 되돌려도 편집으로 처리한다.
3. 제안 박스는 **점선 + 반투명**으로 그려져 실제 박스와 한눈에 구별된다(`Shape.provisional`,
   `libs/shape.py:62`,`111-112`,`132`,`159-162`). 각 제안에는 모델이 매긴 신뢰도(`Shape.confidence`)가 함께
   붙는다.
4. **Confidence Threshold** 슬라이더를 움직이면 이미 받은 검출 결과 중 임계값 이상인 것만 다시
   그려진다 — **모델을 다시 돌리지 않는다**(`AssistController.set_threshold`/`_sync_suggestions`,
   `libs/assist/controller.py:907-924`,`943-981`). 슬라이더는 탐색용이라 실시간으로 켜고 끌 수 있다.
5. **`Ctrl+Return`** (`Accept All Suggestions`) — 화면의 모든 제안을 한 번에 **진짜 박스로 승격**한다.
   승격된 박스는 점선/반투명이 풀리고 일반 색으로 바뀌며, 라벨이 클래스 목록에 없었다면 자동으로
   추가된다(`accept_all`, `libs/assist/controller.py:1264-1282`).
6. **`Ctrl+Backspace`** (`Reject All Suggestions`) — 화면의 모든 제안을 한 번에 버린다(`reject_all`,
   `libs/assist/controller.py:1284-1297`).
7. **개별 제안 수락 / 거절 (Phase 3)** — 캔버스 또는 라벨 목록에서 제안 박스 하나를 고른 뒤
   **`Ctrl+Shift+Return`** (`Accept Selected Suggestion`)으로 해당 박스만 확정하거나,
   **`Ctrl+Shift+Backspace`** (`Reject Selected Suggestion`)로 해당 박스만 폐기할 수 있다
   (`AI` 메뉴·캔버스 컨텍스트 메뉴·라벨 목록 컨텍스트 메뉴에서도 제공). 개별 거절된 제안은
   임계값을 내려도 되살아나지 않으며, 문서가 깨끗한 상태였다면 dirty로 바뀌지 않는다.
   물론 `Delete`로 개별적으로 지울 수도 있다(`discard_shape`).
8. **폴더 자동 라벨링 (Phase 3, 안전 기본값)** — **AI 메뉴 > Auto-label Folder**는 `m_img_list`의
   모든 이미지를 한 장씩 비동기로 추론한다(`libs/assist/batch_label.py`, `AssistController.auto_label_folder`).
   - **기존 어노테이션을 절대 덮어쓰지 않는다**: 이미 사이드카(읽을 수 있는 파일·손상된 파일 모두 포함)나
     COCO 항목이 있는 이미지는 `skipped`로 건너뛴다.
   - 임계값 미만·빈 클래스명·1픽셀 미만 붕괴 박스는 제외하며, 남은 검출이 없는 이미지는 빈 파일을 만들지 않고
     `empty`로 센다.
   - 현재 열린 이미지에 미저장 편집(`dirty`)이 있거나 **Score Folder**가 실행 중이면 시작을 거부한다.
   - 실행 중 **Auto-label Folder**를 다시 누르면 취소되며, 이미 저장된 파일은 유지되고 완료/취소 시
     `labeled / skipped / empty / failed` 요약을 상태 표시줄에 표시한다. 현재 열린 깨끗한 이미지가
     자동 라벨링되었다면 완료 시 자동으로 화면에 다시 로드된다.

## Smart Segment (MobileSAM, Phase 6)

- **모델 준비**: 가중치는 앱에 포함되지 않는다. 공식 MobileSAM 체크포인트를 검증해 동적 프롬프트
  인코더/디코더 ONNX 쌍으로 내보내려면 개발자용 스크립트 `tools/export_mobile_sam_onnx.py`를 사용한다
  (자세한 라이선스 및 내보내기 안내는 [`data/models/README.md`](../../data/models/README.md) 참고).
- **캐퍼빌리티 게이팅**: 백엔드별 추론 액션은 분리된다 — `YOLO (ONNX)`는 검출 추론 액션(`Ctrl+I`, `Auto-label Folder`, `Score Folder`)만 켜고, `MobileSAM (ONNX)`는 `Smart Segment (SAM)`(`Ctrl+M`)만 켠다. 일단 캔버스에 `provisional` 제안(박스 또는 폴리곤)이 생성되면 백엔드 종류와 무관하게 공용 제안 액션(`Accept Selected`, `Reject Selected`, `Accept All`, `Reject All`)이 활성화된다(`AssistController.refresh_actions`, `libs/assist/controller.py:805-887`).
- **대화형 워크플로**:
  1. `Ctrl+M`으로 Smart Segment 모드를 켠다(`SHORTCUT_SMART_SEGMENT`, `libs/assist/controller.py:81`).
  2. **좌클릭** = 전경(`+`), **우클릭 또는 `Shift+좌클릭`** = 배경(`-`), **`Backspace`** = 직전 프롬프트 취소.
  3. **`Return`** 으로 미리보기 마스크를 provisional `Shape.POLYGON` 제안으로 확정하고, **`Esc`** 로 모드를 취소한다.
  4. 확정된 폴리곤 제안은 기존 `Accept Selected`(`Ctrl+Shift+Return`) / `Accept All`(`Ctrl+Return`) / `Reject`
     수명주기를 그대로 타며, 수락 전에는 디스크에 저장되지 않는다(수락 후 저장은 **COCO** 포맷을 사용).

## 제안은 받아들이기 전까지 저장되지 않는다

`Ctrl+S`를 포함한 **모든** 저장 경로(수동 저장, 자동저장, Export COCO..., Verify)는 결국
`save_labels` 하나로 수렴하고, 그 안에 있는 **단 한 줄의 필터**가 `provisional`(아직 받아들이지 않은
제안) 상태인 도형을 어노테이션 파일에서 걸러낸다:

```python
canvas_shapes = [shape for shape in self.canvas.shapes if not shape.provisional]
```
(`labelImg.py:3102`)

그래서 저장 직전에 `Ctrl+I`로 제안만 띄워 놓고 파일을 닫아도, 받아들이지 않은 박스는 디스크에 한 번도
쓰이지 않는다. `Ctrl+Return`으로 승격해야 비로소 다른 박스들과 똑같이 저장 대상이 된다. 이 규칙은
포맷(VOC/YOLO/CreateML/COCO)과 무관하게 동일하다.

## 참고

- 예측은 UI 스레드를 막지 않는 별도 워커에서 돈다(`InferenceService`, 단일 워커 QThreadPool). 추론 중에
  다른 이미지로 넘어가면, 이미 떠난 이미지에 대한 느린 결과가 나중에 도착해도 **현재 이미지와 경로가
  다르면 조용히 버려진다**(`AssistController._is_current`, `libs/assist/controller.py:1085-1094`) — 새
  이미지에 엉뚱한 박스가 얹히는 사고를 막는다.
- `Ctrl+D`(Duplicate)로 제안을 복제하면 복제본도 `provisional`을 물려받아 그대로 점선/반투명으로
  남는다(`Shape.copy`, `libs/shape.py:266-270`,`234-236`) — 저장하려면 마찬가지로 받아들여야 한다.

관련: [../explanation/ml-assist-architecture.md](../explanation/ml-assist-architecture.md) ·
[../reference/shortcuts.md](../reference/shortcuts.md) · [annotate-coco.md](annotate-coco.md)
