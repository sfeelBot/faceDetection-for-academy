# jo

강의 영상의 얼굴 영역을 자동으로 모자이크하는 도구입니다. 입력 영상은 읽기만 하며, 결과는 지정한 출력 폴더에 씁니다.

## 설치

Python 3.13 이상과 `ffmpeg`, `ffprobe`를 PATH에 준비합니다(예: `winget install Gyan.FFmpeg`). 의존성은 다음처럼 설치합니다.

```powershell
python -m venv .venv          # Python 3.13
.venv\Scripts\python -m pip install -r requirements.txt
```

검출 모델 파일은 배포하지 않습니다. SCRFD 500m ONNX 모델을 직접 받아 `work/models/scrfd_500m.onnx`에 둡니다. 이 모델 가중치는 비상업 용도로만 쓸 수 있습니다.

## 사용

```powershell
.\jo.cmd blur <입력 폴더> <출력 폴더>
.\jo.cmd blur <입력 폴더> <출력 폴더> --config jo.toml
.\jo.cmd blur <입력 폴더> <출력 폴더> --redetect
```

입력 폴더의 바로 아래에 있는 `.mp4`만 이름순으로 처리합니다. 출력 폴더는 입력 폴더와 같거나 그 안에 둘 수 없습니다.

설정 파일 예(`jo.toml`, 값은 기본값):

```toml
model = "work/models/scrfd_500m.onnx"
blocks = 8          # 얼굴당 최대 칸 수. 작을수록 강함
codec = "libx264"   # 또는 h264_nvenc
workers = 3         # 검출 프로세스 수
x264_threads = 4
detect_every = 1    # 1~4. 2 이상이면 N프레임마다 검출(아래 주의)
```

설정 파일의 키는 `model`, `blocks`(2~8), `codec`(`libx264` 또는 `h264_nvenc`), `workers`, `x264_threads`, `detect_every`, `review_score`, `review_ignore_edge`입니다. 상대 모델 경로는 설정 파일 기준입니다. 알 수 없는 키와 잘못된 값은 처리 전에 거부됩니다.

출력 폴더에는 영상, `faces.json`, `meta.json`, 검수 보고서, `STATUS.json`이 생깁니다. 같은 설정과 해시가 확인된 완료 영상은 재사용하며, 보정 JSON의 `approved`만 바뀐 경우 렌더링하지 않고 상태만 갱신합니다. 보정 내용이 바뀌면 다시 렌더링합니다.

`detect_every`를 2 이상으로 올리면 속도는 조금만 빨라지고(시험 영상 1개에서 2일 때 229초 → 210초) 누락 위험이 커집니다. 기본값 1을 권장합니다.

## 검수와 승인

검수 보고서는 다음 두 경우를 "확인할 구간"으로 표시합니다.

- 검출 점수가 `review_score`(기본 0.5)보다 낮은 상자
- 앞 프레임과 상자 수가 달라진 곳. `review_ignore_edge = true`(기본)면 화면 가장자리 5% 안의 상자는 무시합니다.

구간 밖에도 놓친 얼굴이 있을 수 있으므로 보고서의 "전체 영상 보기"로 전체를 확인할 수 있습니다.

1. `<이름>.report.html`과 출력 영상을 봅니다.
2. 고칠 곳이 있으면 출력 폴더에 `<이름>.manual.json`을 만들고 다시 실행합니다. 두 해시는 보고서의 조각에 있습니다. `add`는 가릴 박스, `remove`는 뺄 박스이며 `from`, `to`는 프레임 번호(양끝 포함), `box`는 `[x1, y1, x2, y2]`입니다.

```json
{"input_sha256": "...", "faces_sha256": "...",
 "add": [{"from": 720, "to": 730, "box": [180, 1000, 230, 1050]}],
 "remove": [], "approved": false}
```

3. 다시 렌더한 영상을 확인한 뒤 `approved`를 `true`로 바꾸고 한 번 더 실행합니다. `releasable`은 사람의 검수와 승인이 끝난 경우에만 true가 됩니다.

검출 누락 가능성이 있으므로 자동 결과를 무검수로 공개하지 마십시오. 보고서와 결과 영상에는 원본 내용이 포함될 수 있으므로 외부 공유에 주의하십시오.
