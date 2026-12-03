"""
프로젝트 전체 설정값.
필요한 값만 여기서 바꾸면 나머지 모듈은 그대로 동작합니다.
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(BASE_DIR, "weights")
os.makedirs(WEIGHTS_DIR, exist_ok=True)

# ---------------------------------------------------------------
# 1. 버스 감지 (YOLO 사전학습 모델, COCO 'bus' 클래스 = 5)
# ---------------------------------------------------------------
BUS_YOLO_WEIGHTS = "yolov8n.pt"      # 처음 실행 시 자동 다운로드 (정확도 ↑: yolov8s.pt)
BUS_CLASSES = [5]                    # 5=bus  (한국 버스가 truck으로 잡히면 [5, 7])
BUS_CONF = 0.35
TRACKER_CFG = "bytetrack.yaml"       # ultralytics 내장 ByteTrack

# ---------------------------------------------------------------
# 2. 번호판 탐지 (공개 YOLO 번호판 가중치, 버스 박스 안에서만 탐지)
# ---------------------------------------------------------------
PLATE_HF_REPOS = [                   # 순서대로 다운로드 시도
    ("morsetechlab/yolov11-license-plate-detection", "license-plate-finetune-v1n.pt"),
    ("Nuurrr66/license-plate-detector", "license-plate-finetune-v1n.pt"),
]
PLATE_YOLO_WEIGHTS = os.path.join(WEIGHTS_DIR, "license-plate-finetune-v1n.pt")
PLATE_CONF = 0.25

# ---------------------------------------------------------------
# 3. 번호 인식 (EasyOCR, 내부 인식기 = 사전학습 CRNN)
# ---------------------------------------------------------------
OCR_LANGS = ["ko"]
FINETUNED_OCR_WEIGHTS = os.path.join(WEIGHTS_DIR, "korean_g2_plate.pth")  # finetune_ocr.py 결과
OCR_EVERY_N_FRAMES = 1               # 번호 확정 전 OCR 간격 (확정 후에는 5배로 늘림)
OCR_VOTES_TO_CONFIRM = 2             # 같은 번호가 N번 읽히면 확정

# 번호판에 나올 수 있는 글자만 허용 (오인식 감소)
PLATE_REGIONS = ["서울", "부산", "대구", "인천", "광주", "대전", "울산", "세종", "경기",
                 "강원", "충북", "충남", "전북", "전남", "경북", "경남", "제주"]
PLATE_HANGUL = "가나다라마거너더러머버서어저고노도로모보소오조구누두루무부수우주바사아자배하허호"
OCR_ALLOWLIST = "0123456789" + "".join(sorted(set("".join(PLATE_REGIONS) + PLATE_HANGUL)))

# ---------------------------------------------------------------
# 4. 번호 비교 (버스위치정보 API)
# ---------------------------------------------------------------
BUS_API_KEY = os.environ.get("BUS_API_KEY", "")   # 공공데이터포털 '디코딩' 인증키
API_CACHE_SEC = 20                                 # 같은 노선 재조회 간격

# ---------------------------------------------------------------
# 5. 접근 판단 (버스 박스 크기 변화)
# ---------------------------------------------------------------
APPROACH_WINDOW = 8                  # 최근 N개 박스로 추세 계산
APPROACH_GROWTH = 0.06               # 프레임당 log(면적) 증가율 > 이 값 → 접근
LEAVE_SHRINK = -0.06                 # 프레임당 log(면적) 감소율 < 이 값 → 멀어짐

# ---------------------------------------------------------------
# 6. 음성 안내
# ---------------------------------------------------------------
TTS_ENGINE = "auto"                  # auto | gtts | say | pyttsx3 | none
