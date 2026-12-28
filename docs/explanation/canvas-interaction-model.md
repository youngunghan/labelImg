# 캔버스 상호작용 모델

> **범위:** Canvas의 마우스·키보드·휠 상호작용 모델 — CREATE/EDIT 두 모드, 박스 그리기, 선택·이동·정점 편집, 정사각형 그리기, 렌더링(paintEvent), 줌·밝기·스크롤, 커서를 설명한다. 전체 구성은 다루지 않는다([architecture.md](architecture.md)), 단축키 표는 [../reference/shortcuts.md](../reference/shortcuts.md)를 본다.
> **대상:** 개발자.
> **상태:** 구현 반영 — 기준일 2026-07-20.

`Canvas`(`libs/canvas.py:27`)는 마우스·키보드·휠로 박스를 그리고 편집하는 모든 동작의 무대다. 핵심은 **두 모드(CREATE/EDIT)** 와 **선택 상태**가 같은 이벤트 핸들러의 분기를 결정한다는 점이다.

## 두 모드

```python
CREATE, EDIT = list(range(2))   # canvas.py:42
```

- `drawing()` = `mode == CREATE`, `editing()` = `mode == EDIT` (`canvas.py:105-109`). 초기 모드는 EDIT.
- `set_editing(value)`로 전환한다. CREATE로 들어갈 때(`value=False`) 하이라이트와 선택을 해제한다(`canvas.py:167-178`).
- MainWindow의 "Create RectBox"(단축키 `w`) 액션이 CREATE로, 박스를 다 그리면 다시 EDIT로 돌아온다.

## CREATE 모드 — 박스 그리기

사각형 전용으로 최적화돼 있어, **누르고-끌고-놓기(press-drag-release) 한 번**으로 4꼭짓점 박스가 만들어진다:

1. **버튼 누름**(`mousePressEvent` → `handle_drawing` 1차, `canvas.py:354-381`, `432-480`): `current = Shape()`를 만들고 시작점을 `add_point`, 미리보기선 `line`을 `[pos, pos]`로 초기화, `drawingPolygon.emit(True)`.
2. **드래그**(`mouseMoveEvent`, `canvas.py:207-261`): `line[1]`을 현재 위치로 갱신해 고무줄 사각형을 그린다. 픽셀맵 밖이면 좌표를 `[0,max]`로 클리핑한다. (시작점 흡인 `close_enough` 분기는 `len(current) > 1`을 요구하는데 드래그 중 `current`는 시작점 1개뿐이라 이 플로우에선 도달하지 않는다 — 과거 다각형 도구의 흔적.)
3. **버튼 놓음**(`mouseReleaseEvent` → `handle_drawing` 2차, `canvas.py:383-414`, `432-480`): 시작점과 놓은 지점(`line[1]`)을 대각으로 보고 `(max_x,min_y)`,`(target)`,`(min_x,max_y)` 세 점을 추가해 4점을 채운 뒤 `finalise`. **제자리 클릭**(이동 없이 누르고 놓기)은 4점이 모두 같아져 `finalise`의 1픽셀 미만 크기 가드(`canvas.py:749-766`)에 걸려 버려지고 `drawingPolygon(False)`가 emit되며, beginner 모드(기본)에선 `toggle_drawing_sensitive`(`labelImg.py:2488-2505`)가 CREATE 모드 자체를 취소하고 EDIT로 되돌린다.
4. **finalise**(`canvas.py:749-766`): 캔버스 좌표에서 폭 또는 높이가 1픽셀 미만이면 버리고, 아니면 `current.close()` 후 `shapes`에 추가하고 `newShape.emit()`한다. 라벨 입력을 취소하면 MainWindow가 `cancel_new_shape`(`canvas.py:908-911`)를 호출해 추가된 박스를 제거한다.

`Esc`는 그리던 박스를 취소하고, `Return`은 현재 도형이 3개 이상의 점을 가져 닫을 수 있을 때만 `finalise`한다. 드래그로 만드는 박스는 점 하나만 보유하므로 Return으로 확정되지 않는다(`canvas.py:481-482, 828-851`).

### 정사각형 그리기(draw_square)

`Ctrl` 키를 누르고 있으면(MainWindow의 `keyPressEvent`/`keyReleaseEvent`가 `set_drawing_shape_to_square` 토글, `labelImg.py:2112-2119`) 그리기 중 `line[1]`이 시작점 기준 정사각형 좌표로 강제된다(`canvas.py:244-253`). 포커스를 잃거나 창이 비활성화되면 캔버스는 옵션의 체크 상태로 돌아간다(`canvas.py:98-100`, `labelImg.py:2106-2110,6414-6420`).

## EDIT 모드 — 선택·이동·정점편집

마우스 이동/드래그의 동작은 **무엇이 선택/하이라이트돼 있는지**로 갈린다:

- **호버**(버튼 없이 이동): `shapes`(+선택 도형)를 역순으로 훑어 `nearest_vertex`로 정점을, 실패하면 `contains_point`로 도형을 하이라이트한다(`canvas.py:310-346`). 아무것도 안 걸리면 `for-else`의 `else`에서 하이라이트를 모두 해제한다.
- **좌클릭 드래그**(`canvas.py:278-308`):
  - 정점이 잡혀 있으면 → `bounded_move_vertex`(정점 이동) 후 `shapeMoved.emit`.
  - 도형이 선택돼 있으면 → `bounded_move_shape`(도형 전체 이동) 후 `shapeMoved.emit`.
  - 둘 다 아니면 → **패닝**(`scrollRequest` 두 방향 emit).
- **우클릭 드래그**(`canvas.py:264-275`): 선택 도형의 **그림자 복사본**(`selected_shape_copy`)을 만들어 이동한다. 마우스를 떼면 컨텍스트 메뉴로 "여기에 복사/이동"을 확정하거나 취소한다(`mouseReleaseEvent`, `canvas.py:383-393`). 비파괴 편집 UX다.

`RECT` 도형의 정점 이동은 경계 클리핑되고, 인접 두 정점이 축별로 동반 이동해 직사각형이 유지된다(`bounded_move_vertex`, `canvas.py:552-594`; 클리핑 `canvas.py:557-561`, 인접 정점 동반 이동 `canvas.py:583-594`). `draw_square` 모드에서는 `RECT` 도형에 한해 대각 반대 정점을 고정점으로 목표 위치가 정사각형 좌표로 강제된다(`canvas.py:567-573`). 방향키는 선택 도형을 1픽셀씩 이동한다(`move_one_pixel`, `canvas.py:863-876`).

> **Phase 5 일반화 완료**: `Canvas`는 `set_create_shape_type`(`canvas.py:115-116`)로 `Shape.RECT`·`Shape.POLYGON`(`Ctrl+P`)·`Shape.POINT`(`Ctrl+K`) 생성을 지원한다. 폴리곤은 클릭으로 정점을 쌓고 시작점 근처 클릭(스냅-클로즈 `close_enough`, `canvas.py:777-781`)·더블클릭(`mouseDoubleClickEvent`, `canvas.py:484-502`)·`Return`으로 `is_simple_polygon` 검증을 거쳐 닫으며, `Backspace`로 직전 정점을 취소한다(`canvas.py:839-845`). EDIT 모드에서 폴리곤 정점은 사각형 직교 제약 없이 자유 이동하며(`bounded_move_vertex`, `canvas.py:552-594`), `bounded_move_shape`(`canvas.py:596-616`)는 N개 정점의 외접 경계를 이미지 범위로 클램핑한다.

## SAM 프롬프트 오버레이 모드 (`prompt_mode`, Phase 6)

`set_prompt_mode(enabled)`(`canvas.py:118-134`)는 일반 CREATE/EDIT와 상호 배타적인 MobileSAM 입력 오버레이를 켠다. 진입 시 진행 중인 그리기를 취소하고 선택/하이라이트를 비우며, 우클릭 컨텍스트 메뉴를 억제해 배경 프롬프트로 해석한다.

- **마우스 입력**(`mousePressEvent`, `canvas.py:357-364`): 좌클릭 = 전경(`label=1`), 우클릭 또는 `Shift+좌클릭` = 배경(`label=0`) → `samPromptClicked(x, y, label)` emit.
- **키 입력**(`keyPressEvent`, `canvas.py:830-838`): `Backspace` → `samPromptUndo`, `Return` → `samPromptAccepted`, `Esc` → `samPromptCancelled`.
- **시각 피드백**: `set_prompt_points`(`canvas.py:136-138`)와 `set_prompt_preview`(`canvas.py:140-142`)가 전경/배경 마커와 실시간 예측 폴리곤 미리보기를 렌더링한다.

## 렌더링(paintEvent)

`paintEvent`(`canvas.py:654-730`)는 `p.scale(self.scale)`과 `p.translate(offset_to_center)`로 좌표계를 맞춘 뒤:
1. `pixmap`을 그리고, `overlay_color`가 있으면 `CompositionMode_Overlay`로 밝기 오버레이를 덮는다.
2. 보이는 `Shape`들을 그린다(`shape.fill = shape.selected or shape == h_shape`로 채움 여부 결정).
3. CREATE 모드에서 버튼 누름 전 호버 중이면 검은 십자선을(`canvas.py:715-718`), 드래그 중(`current`가 존재하는 동안)이면 실선 테두리에 빗금(`BDiagPattern`) 브러시로 채운 미리보기 사각형을(`canvas.py:689-698`) 그린다 — `prev_point`가 호버 시 설정되고 `current`가 생긴 뒤 첫 마우스 이동에서 비워지므로(`canvas.py:257`) 두 요소는 사실상 상호 배타적으로 나타난다.
4. 배경은 **verified면 연녹색**`QColor(184,239,38,128)`, 아니면 회색(`canvas.py:720-728`) — verify 플래그의 시각 신호다.

좌표 변환은 `transform_pos`(위젯→이미지: `point/scale - offset_to_center`)와 `out_of_pixmap`(범위 판정, 경계 포함)으로 한다(`canvas.py:732-734, 745-747`).

## 줌·밝기·스크롤(wheelEvent)

`wheelEvent`(`canvas.py:793-817`)는 수정자 조합으로 분기한다:
- `Ctrl + Shift + 휠` → `lightRequest`(밝기)
- `Ctrl + 휠` → `zoomRequest`(줌)
- 그 외 → `scrollRequest`(스크롤/패닝)

휠 입력은 120 단위로 모아 한 단계씩 처리한다. 방향이 바뀌면 이전 방향의 남은 델타를 버려 새 방향의 움직임이 지연되지 않는다(`_wheel_step`, `canvas.py:819-826`).

실제 줌 배율과 밝기는 MainWindow의 `ZoomWidget`/`LightWidget` 값으로 결정되고, `paint_canvas`(`labelImg.py:3643-3650`)가 `canvas.scale = 0.01*zoom_widget.value()`, `canvas.overlay_color = light_widget.color()`를 세팅한다. → [../reference/shortcuts.md](../reference/shortcuts.md) · [architecture.md](architecture.md)

## 커서

상태별 전역 override 커서로 피드백을 준다(`canvas.py:18-22`, `override_cursor`): 기본 화살표, 그리기 십자(Cross), 정점 근처 포인팅손, 도형 이동 닫힌손, 패닝 열린손.
