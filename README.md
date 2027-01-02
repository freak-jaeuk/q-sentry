# Q-SENTRY

CCTV 영상을 CPU만으로 분석해 침입·배회·선 통과를 찾고, 사건 기록과 스냅샷·클립을 남기는 파이썬 소프트웨어다.
**개발 중인 판이며, 실제 현장 영상으로 검증하지 않았다.**

*English summary: Q-SENTRY is a CPU-only CCTV analytics pipeline in Python: camera (RTSP, HTTP) and file ingest, D-FINE-N detection on
OpenVINO, tracking, zone and line rules, incidents, snapshots and clips. This is a development version. It has not
been validated on real CCTV footage. No licence has been chosen for the code yet: GitHub's Terms of Service let you
view and fork this repository on GitHub; any other use, modification or distribution of the code needs the copyright
holder's permission. The detector model (Apache-2.0, MIT) and the test photos (CC BY 2.0) have their own licences.*

## 하는 일

- **수집**: RTSP(TCP) 카메라, `http://` 등 그 밖의 네트워크 카메라(MJPEG, MPEG-TS, FLV, MP4, HLS, B-프레임이 없는 원시 H.264·H.265), 파일을 읽는다. 카메라는 연결이 끊기거나 멈추면 다시 연결한다. RTSP와 HTTP 카메라는 모의 카메라로만 시험했고(모의 카메라는 H.265를 보내지 않는다), 그 밖의 종류(`rtmp://`, `udp://` 등)는 시험하지 않았다.
- **탐지**: COCO로 학습된 D-FINE-N 모델을 OpenVINO로 CPU에서 돌린다. 사람, 자전거, 오토바이, 자동차, 버스, 트럭을 찾는다.
- **추적**: 채널마다 물체에 번호를 붙여 이어 간다.
- **규칙**: 구역, 선, 시간표를 정해 침입, 배회, 선 통과를 판정한다.
- **사건과 증거**: 사건을 JSONL 파일로 남기고, 그때의 스냅샷과 클립을 저장한다. 스냅샷과 클립은 보관 기간(기본 30일)이 지나면 지운다. 사건·결과 파일은 기간으로 지우지 않고, 실시간 모드에서 크기 한도를 넘으면 오래된 파일부터 지운다.
- **평가**: 정답 파일과 비교해 사건 단위로 채점한다(`python3 -m qsentry eval`).

아직 없는 것:

- 알림을 보내는 기능과 화면(대시보드)
- 카메라 가림·훼손 감지와 PTZ 카메라의 움직임 감지. 채널의 규칙을 잠시 멈추는 함수만 있다.
- 현장 영상으로 맞춘 기준값. 설정과 모델의 임계값은 모두 제안값이고, 평가 도구의 합격 기준은 개발 목표이지 이 소프트웨어가 달성한 성능이 아니다.

알아 둘 점: 한 채널이 한 시간에 남기는 경보는 기본 60건까지다(`max_alarms_per_hour`). 한도를 넘긴 동안 시작된 사건은 후보 기록(`candidates`)에만 남고, 한도가 풀린 뒤에도 경보를 내지 않는다. `0`으로 두면 한도가 없다.

## 실행

리눅스(x86-64)와 Python 3.13이 필요하다. 3.14에서는 시험하지 않았고, 3.15에는 여기서 쓰는 OpenVINO 2026.4.1 패키지가 없다. GPU는 쓰지 않는다. 패키지로 설치하는 방법은 아직 지원하지 않으므로 받은 폴더에서 바로 실행한다.

```bash
git clone https://github.com/freak-jaeuk/q-sentry.git && cd q-sentry
python3 -m venv .venv && . .venv/bin/activate
pip install "openvino==2026.4.1" "av==19.0.2" "numpy==2.4.6" "scipy==1.18.1" "PyYAML>=6.0"
export PYTHONPATH=src

# 자체 점검: 모델 무결성, 이미지 1장 추론, 디코더
python3 -m qsentry selftest --image tests/data/golden/000000192670.jpg --clip tests/data/clips/people_720p25_ibbp.mp4

# 시험 영상으로 구역·선·규칙·사건·스냅샷·클립까지 한 번 실행(결과는 out/example_rules/)
# 영상이 8초뿐이라 사건 뒤 20초를 채우지 못하므로, 클립 3개가 truncated로 나오는 것이 정상이다
python3 -m qsentry run -c configs/example_rules.yaml
```

모의 카메라를 띄우고 RTSP로 30초 받아 보려면 터미널 두 개를 쓴다. 두 번째 터미널에서도 같은 폴더에서 `. .venv/bin/activate`와 `export PYTHONPATH=src`를 먼저 실행한다.

```bash
# 첫 번째 터미널: 모의 카메라
python3 tools/rtsp_sim_camera.py --file tests/data/clips/people_720p25_ippp.mp4 --port 8554 --user operator --password change-me
# 두 번째 터미널
python3 -m qsentry run -c configs/example_rtsp.yaml --duration 30
```

설정 예시는 [`configs/`](configs/)에 있다. 설정 키의 뜻은 [`src/qsentry/common/config.py`](src/qsentry/common/config.py)의 첫머리와, 거기서 가리키는 `rules`, `events`, `media`, `track` 폴더의 `config.py`에 적었다. OpenVINO의 모델 변환 모듈은 불러올 때 사용 정보를 외부로 보낼 수 있는데, `qsentry`는 그 모듈을 막고 시작한다.

## 카메라 주소와 비밀번호

- 사용자 이름이나 비밀번호에 `/`, `?`, `#`, `@`, `%`, `[`, `]`가 있으면 `%2F`, `%3F`, `%23`, `%40`, `%25`, `%5B`, `%5D`로 바꿔 적는다. 예: 비밀번호가 `a/b@1`이면 `rtsp://admin:a%2Fb%401@192.0.2.10/stream1`. 이름과 비밀번호 사이의 `:`와 주소 앞의 `@`는 그대로 둔다.
- 로그, 상태 파일, 오류 문구에서는 주소의 로그인 정보와 `password=` 같은 매개변수의 값을 `***`로 가린다. 모든 형식을 알아보지는 못한다. 매개변수 이름이 `p`이거나, 로그인 정보가 경로에 `/이름:비밀번호/`로 들어 있거나, 녹화기가 만든 주소처럼 비밀 열쇠가 이름 없이 경로에 들어 있거나, 값 안에 `&`, `;`, 공백, 따옴표가 있으면 가려지지 않는 부분이 생길 수 있다. 주소를 잘못 쳤을 때도 그럴 수 있다. 로그를 밖으로 보내기 전에 확인한다.
- 스트림 정보를 보는 `python3 -m qsentry probe <주소>`는 비밀번호가 든 주소를 받지 않는다(위에 적은 대로 알아보지 못하는 형식은 막지 못한다). 명령줄은 실행하는 동안 같은 컴퓨터의 다른 사용자에게도 보이기 때문이다. 비밀번호가 든 주소는 `python3 -m qsentry probe -`를 실행해 입력하거나(화면에 보이지 않는다), `python3 -m qsentry probe -c <설정 파일> --channel <채널>`로 설정에 적은 것을 쓴다. `ssh`나 `docker exec`를 거쳐 `probe -`를 실행할 때는 그 명령에 `-t`를 붙인다(`ssh -t HOST ...`, `docker exec -it ...`). 없으면 친 주소가 화면에 보인다.
- 현장 설정 파일에는 비밀번호가 들어간다. 저장소에 올리지 않도록 `.gitignore`가 `configs/`에서 `example_*.yaml`만 남기고 모두 제외한다.

## 카메라 연결

- 실시간 모드(`pipeline.mode: live`, 기본값)에서는 `loop: true`를 적지 않은 네트워크 주소를 모두 카메라로 본다. 카메라가 없거나 비밀번호가 틀려도 실행은 끝나지 않고 계속 다시 연결한다. 로그인에 여러 번 실패하면 계정을 잠그는 카메라가 있으므로, 먼저 `probe`로 확인한다.
- 웹 서버에 있는 녹화 파일도 카메라로 보므로, 끝나면 처음부터 다시 읽는다(HLS로 된 녹화는 열지 않는다). 서버가 크기도 영상 길이도 알려 주지 않는 녹화는 2분 30초 뒤부터 점점 빨리 읽고, 5분 뒤부터는 4배 속도로 읽으면서, 보통 때 분석하는 그림의 3분의 1 남짓만 분석한다. 한 번만, 빠짐없이 분석하려면 내려받아서 파일 경로를 적는다. 카메라의 주소는 정지 사진이 아니라 영상을 보내는 것을 적는다.
- 기다리는 시간과 다시 연결하는 간격은 RTSP가 아닌 카메라도 설정의 `rtsp:`에서 정한다. 그림을 2초에 한 장보다 드물게 보내는 카메라가 있으면 `timeout_s`(기본 5초)를 그림 간격의 2.5배 이상으로 늘린다. 영상을 몇 초 분량씩 모아서 보내는 서버의 카메라가 자꾸 끊기면 그 분량의 두 배 이상으로 늘린다. 이 값은 모든 카메라에 함께 쓰이므로, 늘리면 다른 카메라가 멈춘 것도 그만큼 늦게 안다.
- `https://`와 `rtsps://`로 연결할 때는 카메라의 인증서를 확인하며, 확인을 끄는 설정은 없다. 위 안내대로 설치한 PyAV는 믿을 인증서를 `/etc/pki/tls/cert.pem`에서만 읽는다. 이 파일로 확인되지 않는 인증서(카메라가 스스로 서명한 것 등)를 쓰는 카메라는 열리지 않고, 로그에 `Peer certificate failed verification`이 남는다. 이 파일이 없는 리눅스(데비안·우분투 등)에서는 어떤 인증서로도 열리지 않으므로 먼저 만들어 둔다. 예를 들어 `/etc/ssl/certs/ca-certificates.crt`를 가리키는 링크로 만든다.
- B-프레임을 쓰는 카메라는 나중에 보여 줄 그림을 먼저 보낸다. 그런 그림은 그 앞의 그림이 모두 온 뒤에야 분석할 수 있어서, 초당 25장이면 0.2초, 초당 5장이면 1초까지 늦다. 이 시간은 이 프로그램의 설정으로 줄일 수 없으므로, 빨리 알아야 하는 카메라에서는 카메라 설정에서 B-프레임을 끈다. `probe`가 `has_b_frames`를 `true`로 보여 주면 B-프레임이 있을 수 있다.
- HLS 카메라는 영상을 몇 초짜리 구간으로 나누어 내보내므로, 사건에 적히는 시각이 실제보다 구간 길이의 1~2배쯤 늦다. 연결 직후에는 3~4배까지 늦다.

## 시험

```bash
QSENTRY_TEST_CPUS=0-7 tools/run_tests.sh      # 쓸 CPU 번호를 적는다
```

표준 `unittest`만 쓴다. 8개 논리 CPU에서 15~20분쯤 걸린다. 시험 2,315개 가운데 64개는 이 저장소에 넣지 않은 합성 영상을 쓰므로 전부 또는 일부를 건너뛴다. 성능 시험 1개는 `QSENTRY_PERF_SMOKE=1`일 때만 돈다. 정해진 시간 안의 처리량이나 지연을 보는 시험은 컴퓨터가 아주 바쁘면 실패할 수 있다.

## 구성

| 폴더 | 내용 |
|---|---|
| `src/qsentry/` | 제품 코드(`ingest` 수집, `infer` 추론, `track` 추적, `rules` 규칙, `events` 사건, `media` 스냅샷·클립, `transport` 프로세스 사이 전달, `eval` 평가) |
| `configs/` | 설정 예시 |
| `models/dfine-n-coco/` | 탐지기 모델과 그 라이선스 |
| `tests/`, `tools/` | 시험과 시험용 도구(RTSP·HTTP 모의 카메라 등) |

코드 주석에 나오는 `MUST-…`, `SHOULD-…`, `KPI-…`, `P2D-…`, `P2R-…`, `K01`, `R-S3` 같은 표시와 'analysis 6.1', 'design 9장' 같은 말은 이 저장소에 넣지 않은 명세서, 분석서, 설계 문서를 가리킨다. 'review', 'round', 'dev batch', 'lane', 'handoff', 'tester', 'builder'와 `P2`, `E1b`, `R1-2`, `S4` 같은 표시는 개발 중의 단계, 작업 묶음, 검토 항목을 가리킨다.

## 라이선스

- **이 저장소의 코드**: 아직 라이선스를 정하지 않았다. GitHub 이용약관에 따라 GitHub 안에서 보고 포크할 수는 있다. 그 밖에 쓰거나 고치거나 배포하려면 저작권자의 허락이 필요하다. 있는 그대로 공개하며 어떤 보증도 하지 않는다.
- **탐지기 모델**: D-FINE(Apache-2.0, 일부 배포본 MIT)의 공개 가중치를 OpenVINO 형식으로 바꾼 것이다. Copyright (c) 2024 The D-FINE Authors. D-FINE은 RT-DETR(Copyright (c) 2023 lyuwenyu)을 고쳐 만든 모델이다. 라이선스 원문은 [`models/dfine-n-coco/LICENSES/`](models/dfine-n-coco/LICENSES/)에 있고, 출처와 변환 방법은 `manifest.json`에 있다.
- **시험 이미지와 영상**: CC BY 2.0 사진 3장과, 그 가운데 한 장으로 만든 영상이다. 저작자는 [`tests/data/golden/ATTRIBUTION.md`](tests/data/golden/ATTRIBUTION.md)에 적었다.
- **PyAV**: PyPI의 `av` 휠에는 GPL 구성요소(libx264, libx265)를 포함한 FFmpeg가 들어 있고, 위 안내대로 설치하면 그 휠로 실행된다. 이 저장소에는 PyAV와 FFmpeg가 들어 있지 않다. 제품으로 배포할 때 쓸, GPL 구성요소가 없는 빌드는 아직 없다.
