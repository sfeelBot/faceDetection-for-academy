# jo

강의 영상의 얼굴 영역을 자동으로 모자이크하는 도구입니다. 입력 영상은 읽기만 하며, 결과는 지정한 출력 폴더에 씁니다.

**[사용설명서 내려받기](https://github.com/sfeelBot/faceDetection-for-academy/releases/latest/download/faceDetection-manual.html)** — 화면 사진이 있는 HTML 파일 하나입니다. 받아서 브라우저로 엽니다.

![검수 화면](docs/images/review.png)

## 내려받기와 처음 설정

Windows 64비트용: https://github.com/sfeelBot/faceDetection-for-academy/releases/latest

FFmpeg 는 ZIP 에 들어 있습니다. **얼굴 검출 모델 파일 하나만** 직접 받아 넣으면 됩니다.

1. 배포 페이지에서 `faceDetection-for-academy-…-win-x64.zip` 을 받아 압축을 풀고, `faceDetection` 폴더 안의 `install.cmd` 를 실행해 설치할 폴더를 고릅니다.
2. 모델을 받습니다: [buffalo_sc.zip](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip) (InsightFace 공식 배포, 약 15MB). 압축을 풀고 `det_500m.onnx` 를 `scrfd_500m.onnx` 로 이름을 바꿉니다.
3. 프로그램 폴더의 `models` 폴더에 넣습니다.

   ```text
   faceDetection\
   ├─ faceDetection.exe
   ├─ ffmpeg.exe
   ├─ ffprobe.exe
   └─ models\
       └─ scrfd_500m.onnx   ← 여기
   ```

4. 설치 폴더의 `faceDetection.exe` 를 실행합니다. 서명하지 않은 파일이라 SmartScreen 경고가 뜰 수 있습니다(`추가 정보` → `실행`).

파일이 맞는지는 `Get-FileHash models\scrfd_500m.onnx` 결과가 `5E4447F50245BBD7966BD6C0FA52938C61474A04EC7DEF48753668A9D8B4EA3A` 인지로 확인합니다. 모델은 배포처 조건상 비상업 연구용이며 이 저장소와 ZIP 에 넣지 않습니다.

![작업 목록](docs/images/jobs.png)

## 새 버전으로 바꾸기

프로그램을 닫고, 새 ZIP 을 **다른 곳에** 푼 뒤 `faceDetection` 폴더 안의 `install.cmd` 를 실행해 지금 쓰는 프로그램 폴더를 고릅니다. 한 번 설치하면 다음부터는 그 폴더가 미리 선택됩니다. 이전 버전의 프로그램 파일(`faceDetection.exe`, `_internal`, `licenses`, `ffmpeg.exe`, `ffprobe.exe`)만 지우고 새로 넣습니다. `models` 폴더, 설정, 그 밖에 직접 둔 파일은 그대로입니다. 0.1.3 이하에서 올릴 때도 같습니다.

## 문제가 생기면

실행할 때마다 `%APPDATA%\faceDetection\logs` 에 로그 파일이 하나 생깁니다(`설정` → `로그 폴더 열기`). `run-*.log` 는 처리 과정, 단계별 시각, 오류 전체 내용이고 `gui-*.log` 는 창의 동작과 오류입니다. 종류별로 최근 20개만 남깁니다. 로그에는 영상 파일 이름과 폴더 경로가 들어가므로 남에게 보내기 전에 확인하세요.

## 모자이크와 블러

![원본, 모자이크, 블러](docs/images/styles.png)

## 동작 원리

1. **검출**: 모든 프레임에서 얼굴 검출 모델(SCRFD)이 얼굴 위치를 찾습니다.
2. **추적**: 앞뒤 프레임의 상자를 이어 붙이고, 잠깐 놓친 구간은 상자를 채웁니다. 카메라가 고정이라 얼굴이 갑자기 사라지기 어렵다는 점을 씁니다.
3. **재검사**: 빈 칠판에 남은 상자는 배경 화면과 비교해 지우고, 고개를 돌린 곳은 그 주변을 확대해 다시 검출합니다.
4. **모자이크**: 상자를 조금 넓혀 큰 칸으로 뭉갠 영상을 만듭니다. 음성은 다시 압축하지 않고 복사합니다.
5. **검수**: 검출 점수가 낮거나 상자 수가 바뀐 구간을 모아 보여 줍니다. 사람이 확인하고 승인해야 공개 가능으로 표시됩니다.

자동 검출은 얼굴을 놓칠 수 있습니다. 공개하기 전에 결과 영상을 직접 확인하세요.

## 소스에서 실행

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
style = "mosaic"    # 가리는 방식: mosaic(모자이크) 또는 blur(블러)
codec = "libx264"   # 또는 h264_nvenc
workers = 0         # 검출 프로세스 수. 0이면 자동
x264_threads = 0    # 인코더 스레드 수. 0이면 자동
detect_every = 1    # 1~4. 2 이상이면 N프레임마다 검출(아래 주의)
```

설정 파일의 키는 `model`, `blocks`(2~8), `codec`(`libx264` 또는 `h264_nvenc`), `workers`, `x264_threads`, `detect_every`, `review_score`, `review_ignore_edge`, `style`(`mosaic` 또는 `blur`)입니다. 상대 모델 경로는 설정 파일 기준입니다. 알 수 없는 키와 잘못된 값은 처리 전에 거부됩니다.

`workers`와 `x264_threads`는 적지 않거나 0이면 논리 CPU 수로 정합니다. 검출 프로세스는 CPU 수를 4로, x264 스레드는 3으로 나눈 값이며 각각 1~4개입니다(12개면 3과 4). 양수를 적으면 그 값을 씁니다.

`style = "blur"`는 영역을 `blocks`칸 이하로 줄인 뒤 부드럽게 늘리고 가우시안 블러를 적용합니다. 원본 픽셀을 그대로 흐리는 것이 아니며, 강도는 모자이크와 같이 `blocks`로 조절합니다. 방식을 바꾸면 다시 렌더링하므로 다시 승인해야 합니다.

출력 폴더에는 영상, `faces.json`, `meta.json`, 검수 보고서, `STATUS.json`이 생깁니다. 같은 설정과 해시가 확인된 완료 영상은 재사용하며, 보정 JSON의 `approved`만 바뀐 경우 렌더링하지 않고 상태만 갱신합니다. 보정 내용이 바뀌면 다시 렌더링합니다. 렌더링이 실행되면 `approved`는 `false`로 되돌아가므로, 새 출력을 확인한 뒤 다시 승인해야 합니다.

`detect_every`를 2 이상으로 올리면 속도는 조금만 빨라지고(시험 영상 1개에서 2일 때 229초 → 210초) 누락 위험이 커집니다. 기본값 1을 권장합니다.

## 창으로 사용(GUI)

인자 없이 실행하면 창이 열립니다.

```powershell
.\jo.cmd
```

- **작업 목록**: 원본 폴더와 출력 폴더를 고르고 `처리 시작`을 누릅니다. 처리 중에는 그 영상의 진행률과 예상 남은 시간이 나옵니다. 남은 시간은 이번 실행의 속도로 계산한 어림값이며 처음 30초 정도는 `계산 중`입니다. `중단`하면 실행 중인 작업을 끝내고 작업 폴더에 남은 가리지 않은 배경 이미지를 지웁니다.
- **검수**: 영상을 고르고 `검수하기`를 누릅니다. 구간을 확인하며 `확인하고 다음`을 누릅니다. `상자 추가`(화면에서 끌기)와 `상자 지우기`(상자 클릭)는 현재 프레임이 선택한 구간 안이면 구간 전체에, 밖이면 그 프레임부터 1초에 적용됩니다. 직접 그린 상자를 지우면 추가했던 범위 전체에서 없어집니다.
- 상자를 고치면 `다시 렌더`한 뒤에 `승인`할 수 있습니다. 모든 구간을 확인해야 `승인`이 켜집니다.
- **설정**: `가리는 방식`에서 모자이크(기본)나 블러를 고릅니다. 병렬 처리 개수는 자동이며 화면에 표시만 합니다. 설정은 `%APPDATA%\faceDetection\jo.toml`에 저장합니다. 마지막에 고른 폴더는 같은 곳의 `gui.json`에 저장합니다.

실행 파일은 `requirements-build.txt`를 설치한 뒤 `packaging\build.ps1 -OutDir <폴더>`로 만듭니다. 모델 파일은 포함되지 않으므로 `faceDetection.exe` 옆의 `models\scrfd_500m.onnx`에 직접 둡니다. `-FFmpeg <FFmpeg 빌드 폴더>` 를 주면 `ffmpeg.exe`, `ffprobe.exe` 를 함께 넣습니다.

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
