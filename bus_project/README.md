# Real-Time Bus Detection — 시각장애인을 위한 버스 안내 시스템

카메라 → **버스 감지(YOLO)** → **번호판 탐지(YOLO)** → **번호 인식(EasyOCR)** → **번호 비교(버스위치정보 API)** → **접근 판단(박스 크기 변화)** → **음성 안내(TTS)**

2차 발표의 변경사항을 그대로 반영한 구조입니다.

| 구성 요소 | 이전 코드 (project.py) | 현재 코드 | 파일 |
|---|---|---|---|
| 인식 대상 | 노선번호 | 차량 번호판 | `plate_ocr.py` |
| 버스 감지 | 프레임 차이(움직임) | YOLOv8 사전학습 `bus` 클래스 + ByteTrack 추적 | `bus_detector.py` |
| 번호판 위치 | 노란색 HSV + 면적 임계값 | 공개 YOLO 번호판 가중치, **버스 박스 안에서만** | `plate_detector.py` |
| 번호 인식 | Tesseract (레거시) | EasyOCR(CRNN) + 허용문자 제한 + 번호판 정규식 + 여러 프레임 투표 | `plate_ocr.py`, `approach.py` |
| 번호 비교 | 읽은 번호 그대로 안내 | 버스위치정보 API로 노선 운행 차량번호를 받아 매칭 | `bus_api.py`, `matcher.py` |
| 접근 판단 | 화면 전체 광학흐름 | 해당 버스 박스 면적의 추세 (커지면 접근) | `approach.py` |
| 음성 안내 | gTTS 후 `open` (처리 멈춤) | 백그라운드 재생, 기다리는 버스만, 같은 안내는 한 번만 | `tts.py` |
| 테스트 | 영상 1개, 눈으로 확인 | 단계별 정확도표 (조건별) | `evaluate.py` |
| 개선 | 수동 임계값 조정 | EasyOCR 인식 모델만 번호판 데이터로 파인튜닝 | `finetune_ocr.py` |

---

## 1. 설치 (macOS + Homebrew 기준)

**Python 3.12** 를 쓰세요. (3.13/3.14는 일부 패키지 완성본이 없어 설치가 매우 오래 걸립니다.)

```bash
brew install python@3.12 python-tk@3.12      # python-tk = 화면 프로그램(app.py)용
cd bus_project                                # 이 폴더로 이동
python3.12 -m venv venv
source venv/bin/activate                      # 프롬프트 앞에 (venv) 가 붙으면 성공
pip install --upgrade pip
pip install --only-binary=:all: -r requirements.txt
```
다음부터는 `cd bus_project` → `source venv/bin/activate` 만 하면 됩니다.

처음 실행하면 아래 모델들이 자동으로 다운로드됩니다 (인터넷 필요, 한 번만).
- `yolov8n.pt` (버스 감지, Ultralytics)
- `weights/license-plate-finetune-v1n.pt` (번호판 탐지, HuggingFace `morsetechlab/yolov11-license-plate-detection`)
- EasyOCR 한국어 모델 (`~/.EasyOCR/model/`)

번호판 가중치를 못 받는 환경(오프라인 등)이면 **자동으로 색/모양 + EasyOCR 글자영역 기반 대체 탐지**로 동작합니다. 프로그램이 멈추지 않습니다.

## 2. 화면 프로그램

```bash
python app.py
```
1. **기다리는 버스 번호**를 입력하고 Enter. 여러 개를 넣을 수 있습니다 (`160, 273` 처럼 한 번에 입력해도 됨). 실행 중에도 추가·삭제할 수 있습니다.
2. **영상 소스** 선택: 데모(시뮬레이션 영상, 160·171·273번과 등록 안 된 버스가 차례로 지나감) / 카메라 / 영상 파일
3. **API** 선택: mock(인증키 없이 테스트, `mock_routes.json`) / seoul / tago
4. **▶ 시작** → 화면에 버스 박스·번호·상태가 표시되고, 기다리는 노선 버스만 음성으로 안내합니다. 안내 문장은 아래 기록 창에도 남습니다.

카메라를 처음 쓰면 macOS가 터미널의 카메라 권한을 물어봅니다 (시스템 설정 → 개인정보 보호 및 보안 → 카메라).

## 2-1. 시뮬레이션 (자동 검증, API 키·영상 없이)

```bash
python simulate.py
```

실제 버스 사진에 한국 번호판을 합성해 "다가옴 → 정차 → 떠남" 영상을 만들고, 실제 YOLO·EasyOCR·매칭·접근판단·TTS 파이프라인을 그대로 돌립니다.

| 시나리오 | 내용 | 기대 안내 |
|---|---|---|
| 01_target_day | 160번 버스, 주간, 접근→정차→떠남 | 접근 중 → 도착 → 떠남 |
| 02_other_route_day | 다른 노선 버스 | 안내 없음 |
| 03_target_night | 160번 버스, 야간 | 접근 중 → 도착 |
| 04_target_oblique | 160번 버스, 사선 촬영 | 접근 중 → 도착 |

결과: `sim_out/*.mp4` (박스·번호·상태가 표시된 영상), `sim_out/report.md` (기대 vs 실제 PASS/FAIL), `sim_out/<시나리오>/events.json` (프레임별 OCR·매칭·안내 로그).
`--save-audio` 를 붙이면 안내 음성을 mp3로 저장합니다. `--bus-image 내사진.jpg` 로 직접 찍은 버스 사진도 쓸 수 있습니다.

## 3. 실제 실행

```bash
# 인증키 없이 영상 테스트 (mock_routes.json 에 노선별 차량번호 작성)
python main.py --source bus_stop_video_12fps.mp4 --route 160 --api mock --show --save out.mp4

# 서울 실시간 API (공공데이터포털: 서울특별시_버스위치정보조회 서비스 활용신청)
export BUS_API_KEY="디코딩 인증키"
python main.py --source 0 --route 160 273 --api seoul --show

# 서울 외 지역 (국토교통부_(TAGO)_버스위치정보 + 버스노선정보 활용신청), 예: 대전=25
python main.py --source 0 --route 706 --api tago --city-code 25 --show
```

주요 옵션: `--ocr-weights weights/korean_g2_plate.pth` (파인튜닝 모델 사용), `--tts say` (macOS 오프라인 음성), `--announce-others` (다른 노선 버스도 안내), `--log events.json`.
`--route` 에 번호를 여러 개 줄 수 있고, 빼면 실행할 때 입력받습니다 (쉼표로 여러 개).

`mock_routes.json` 형식:
```json
{"160": ["서울74사3011", "서울74사3025"], "171": ["서울71사9087"]}
```

## 4. 단계별 정확도 측정 (2단계: 실제 사진으로 테스트)

정류장에서 찍은 사진을 한 폴더에 넣고 `labels.csv` 작성:
```
file,condition,has_bus,plate,in_route
IMG_001.jpg,day_front,1,서울74사3025,1
IMG_002.jpg,night_oblique,1,서울71사9087,0
IMG_003.jpg,day_front,0,,0
```
노선 차량 목록은 같은 폴더의 `route.json` (`{"160": [...]}`)에 둡니다.

```bash
python evaluate.py --data my_photos                     # 기본 EasyOCR 기준선
python evaluate.py --data my_photos --compare weights/korean_g2_plate.pth   # 파인튜닝 비교
```
→ `eval_out/<이름>.md` 에 조건별 **버스 감지 / 번호판 탐지 / 번호 인식 / 노선 매칭** 정확도표가 저장됩니다.
사진이 없으면 `python simulate.py --make-eval-set 25` 로 합성 평가 세트를 만들 수 있습니다.

## 5. 약점만 파인튜닝 (3단계)

EasyOCR 인식 모델(korean_g2, CRNN)만 번호판 데이터로 추가 학습합니다. YOLO는 그대로입니다.

```bash
# 검증 세트 (조건별 합성 번호판 crop)
python finetune_ocr.py --make-val data/val_crops --val-per-cond 50

# 학습: 합성(야간·사선 위주) + 실제 crop(AI Hub / 직접 촬영) 혼합
python finetune_ocr.py --synthetic 6000 --data data/my_crops --val data/val_crops --epochs 3

# 전/후 비교표
python evaluate.py --crops data/val_crops --compare weights/korean_g2_plate.pth
```
실제 crop 폴더 형식: 번호판만 잘라낸 이미지 + `labels.csv` (`file,text`).
학습이 끝나면 `weights/korean_g2_plate.pth` 와 `weights/korean_g2_plate_report.md` (전/후 비교)가 생깁니다.
Mac(M1/M2)은 자동으로 `mps`, NVIDIA는 `cuda` 를 씁니다.

## 6. 파일 구조

```
config.py           설정값 (임계값, 모델 경로, 허용 문자 등)
app.py              화면 프로그램 (버스 번호 여러 개 입력, 영상·안내 표시)
main.py             터미널 실행 진입점 (카메라/영상)
pipeline.py         전체 흐름 (BusGuide)
bus_detector.py     YOLO 버스 감지 + 추적
plate_detector.py   번호판 탐지 (YOLO / 대체 방식)
plate_ocr.py        EasyOCR 인식 + 정제 + 파인튜닝 가중치 로드
bus_api.py          서울 / TAGO / Mock 버스위치정보 API
matcher.py          번호 비교 (완전일치 / 숫자 전부 일치 + 한글 1글자 오차)
approach.py         버스별 상태 (박스 크기 추세, OCR 투표)
tts.py              음성 안내 (gTTS → say/pyttsx3)
draw.py             한글 라벨 표시
plate_synth.py      한국 번호판 합성 + 야간/사선 증강
simulate.py         시뮬레이션 + 평가용 사진 생성
evaluate.py         단계별 정확도표
finetune_ocr.py     EasyOCR CRNN 파인튜닝
```

## 참고 / 한계

- 노선 매칭은 지역명을 뺀 핵심부(`74사3025`)로 비교하고, 숫자는 전부 같아야 하고, OCR이 자주 틀리는 한글 용도기호(사·아·바·자)만 달라도 허용합니다. 번호가 한 자리라도 다른 버스는 절대 일치로 보지 않습니다 (같은 회사 버스는 번호가 연속인 경우가 많음).
- 접근 판단 임계값(`APPROACH_GROWTH`)은 12fps 기준입니다. 카메라 FPS가 많이 다르면 `config.py` 에서 조정하세요.
- 시뮬레이션의 번호판은 합성입니다. 실제 성능은 4번(실제 사진 평가)으로 측정해야 합니다.
- 번호판 YOLO 가중치는 AGPL-3.0 라이선스입니다 (Ultralytics / Roboflow / MorseTechLab 출처 표기).

## 7. 현재 검증 결과 (이 저장소에서 실제 실행한 값)

> 실험 환경: CPU, 번호판 YOLO 가중치 다운로드가 막힌 환경 → 번호판 탐지는 대체 방식(fallback)으로 측정.
> 학습·검증 데이터가 모두 **합성 번호판**이라 실제보다 높게 나옵니다. 발표용 최종 수치는 직접 찍은 사진으로 4·5번을 다시 돌려 얻으세요.

**시뮬레이션** (`sim_out/report.md`): 4/4 시나리오 PASS — 기다리는 버스만 "접근 중 → 도착 → 떠남" 안내, 다른 노선 버스는 안내 없음.

**번호 인식, 파인튜닝 전/후** (`eval_out/eval_crops.md`, 조건별 50장)

| 조건 | 기본 EasyOCR | 파인튜닝 EasyOCR |
|---|---|---|
| 주간 | 94.0% | 100.0% |
| 야간 | 88.0% | 100.0% |
| 사선 | 48.0% | 96.0% |
| 야간+사선 | 18.0% | 94.0% |
| 전체 | 62.0% | 97.5% |

학습 설정: 합성 6,000장(야간·사선 비중 55%), 2 epoch, CPU 약 8분.
단계별 정확도표(버스 감지 / 번호판 탐지 / 인식 / 매칭)는 `eval_out/eval_scene.md` 에 있습니다.
