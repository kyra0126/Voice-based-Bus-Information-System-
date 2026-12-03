"""화면 표시용 유틸 (OpenCV putText는 한글이 깨져서 PIL로 그림)."""
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",            # macOS
    "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
    "/Library/Fonts/NanumGothicBold.ttf",
    "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",    # Ubuntu fonts-nanum
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",    # Linux Noto CJK
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "C:/Windows/Fonts/malgunbd.ttf",                          # Windows
    "C:/Windows/Fonts/malgun.ttf",
]


def find_font():
    env = os.environ.get("KOREAN_FONT")
    if env and os.path.exists(env):
        return env
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("한글 폰트를 찾을 수 없습니다. KOREAN_FONT 환경변수로 .ttf 경로를 지정하세요.")


_font_cache = {}


def get_font(size):
    if size not in _font_cache:
        path = find_font()
        idx = 1 if path.endswith(".ttc") and "Noto" in path else 0   # Noto CJK: 1 = KR
        _font_cache[size] = ImageFont.truetype(path, size, index=idx)
    return _font_cache[size]


def draw_labels(frame, items):
    """items: [(x, y, text, (b,g,r))] — 박스 위에 한글 라벨."""
    if not items:
        return frame
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    font = get_font(max(16, frame.shape[0] // 40))
    for x, y, text, color in items:
        l, t, r, b = d.textbbox((x, y), text, font=font)
        d.rectangle([l - 3, t - 3, r + 3, b + 3], fill=(color[2], color[1], color[0]))
        d.text((x, y), text, font=font, fill=(255, 255, 255))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
